"""Composable circuit blocks with explicit parameter and input ownership."""

from collections.abc import Callable, Sequence
from copy import deepcopy
from functools import wraps

import torch
from torch import Tensor, nn

from .operations import CNOT, RX, RY, RZ, Operation, Rot
from .program import StatePreparation, flatten_operations
from .remapping import Remapping, Weight


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _wires(n_qubits, wires):
    result = tuple(range(n_qubits)) if wires is None else tuple(wires)
    if not result or len(set(result)) != len(result):
        raise ValueError("wires must be a nonempty sequence without duplicates.")
    if any(type(w) is not int or w < 0 or w >= n_qubits for w in result):
        raise ValueError(f"wires must be integers in [0, {n_qubits}).")
    return result


class Block(nn.Module):
    """Base for a quantum block that returns operations for the current inputs.

    Subclasses implement ``operations(inputs)``. Registered PyTorch parameters
    remain owned by the block. The returned operations carry differentiable
    tensor expressions, and never register their own parameters.
    """

    is_state_preparation = False

    def __init__(self, n_qubits: int):
        super().__init__()
        self.n_qubits = _positive_int(n_qubits, "n_qubits")
        # Track explicit .to()/.double() independently of authored gate constants
        # and integer metadata, including for parameter-free blocks.
        self.register_buffer("_reference", torch.empty(0), persistent=False)

    def operations(self, inputs: Tensor | None):
        raise NotImplementedError

    def forward(self, inputs: Tensor | None = None):
        """Build operations. Use QNN to execute and measure a quantum block."""
        return self.operations(inputs)

    def extra_repr(self):
        return f"n_qubits={self.n_qubits}"


class Sequential(Block):
    """Compose quantum blocks, passing the same classical input to every block.

    The quantum state continues through the whole sequence. Reusing the same
    block instance ties its weights, following normal PyTorch module identity.
    """

    def __init__(self, *blocks: Block):
        if not blocks or any(not isinstance(block, Block) for block in blocks):
            raise TypeError("Sequential expects one or more quantum Block instances.")
        super().__init__(max(block.n_qubits for block in blocks))
        self.blocks = nn.ModuleList(blocks)
        self.is_state_preparation = any(block.is_state_preparation for block in blocks)

    def operations(self, inputs):
        return tuple(op for block in self.blocks for op in flatten_operations(block(inputs)))


class AngleEmbedding(Block):
    """Apply one feature angle to each selected wire, preserving the current state.

    Inputs have shape ``(..., len(wires))`` and are physical angles in radians.
    Weight remapping never transforms input features.
    """

    def __init__(self, n_qubits: int, *, wires: Sequence[int] | None = None, rotation="Y"):
        super().__init__(n_qubits)
        self.wires = _wires(n_qubits, wires)
        self.n_features = len(self.wires)
        self.rotation = rotation.upper()
        if self.rotation not in ("X", "Y", "Z"):
            raise ValueError("rotation must be 'X', 'Y', or 'Z'.")

    def operations(self, inputs):
        if inputs is None or inputs.ndim < 1 or inputs.shape[-1] != self.n_features:
            raise ValueError(f"AngleEmbedding expects input shape (..., {self.n_features}).")
        if inputs.dtype not in (torch.float32, torch.float64):
            raise TypeError("AngleEmbedding expects real float32 or float64 inputs.")
        gate = {"X": RX, "Y": RY, "Z": RZ}[self.rotation]
        return tuple(gate(inputs[..., i], wires=w) for i, w in enumerate(self.wires))

    def extra_repr(self):
        return f"n_qubits={self.n_qubits}, wires={self.wires}, rotation={self.rotation}"


class AmplitudeEmbedding(Block):
    """Prepare amplitudes at circuit start, with explicit normalization/padding.

    This is state preparation, so it cannot appear after a gate or in a
    DataReuploading block. For repeated encoding use AngleEmbedding/custom gates.
    """

    is_state_preparation = True

    def __init__(self, n_qubits: int, *, normalize: bool = True, pad_with: float | None = None):
        super().__init__(n_qubits)
        self.normalize = normalize
        self.pad_with = pad_with
        self.n_features = 2**n_qubits

    def operations(self, inputs):
        if inputs is None or inputs.ndim < 1:
            raise ValueError("AmplitudeEmbedding requires input amplitudes.")
        if inputs.dtype not in (torch.float32, torch.float64, torch.complex64, torch.complex128):
            raise TypeError("Amplitude inputs must have float32/64 or complex64/128 dtype.")
        n_features = inputs.shape[-1]
        if n_features > self.n_features or n_features == 0:
            raise ValueError(f"Expected 1..{self.n_features} input amplitudes.")
        if n_features < self.n_features:
            if self.pad_with is None:
                raise ValueError("Short amplitude inputs require an explicit pad_with value.")
            inputs = torch.nn.functional.pad(
                inputs, (0, self.n_features - n_features), value=self.pad_with
            )
        norm = torch.linalg.vector_norm(inputs, dim=-1, keepdim=True)
        torch._assert_async(
            torch.all(torch.isfinite(norm) & (norm > 0)),
            "Amplitude input must have a finite, nonzero norm.",
        )
        if self.normalize:
            inputs = inputs / norm
        else:
            tolerance = 1e-6 if norm.dtype == torch.float32 else 1e-10
            torch._assert_async(
                torch.all((norm - 1).abs() <= tolerance),
                "Amplitude input must be normalized when normalize=False.",
            )
        return (StatePreparation(inputs),)


class _WeightedBlock(Block):
    @property
    def raw_weights(self):
        return self.weights.raw

    @property
    def effective_weights(self):
        return self.weights()


class StronglyEntangling(_WeightedBlock):
    """RZ-RY-RZ rotations followed by cyclic CNOT entanglers.

    Weight shape is ``(depth, len(wires), 3)``. The gate ordering and default
    ranges match PennyLane's StronglyEntanglingLayers. One wire has no entanglers.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 2,
        *,
        wires: Sequence[int] | None = None,
        ranges: Sequence[int] | None = None,
        remapping: Remapping = "tanh",
        init: Tensor | float | None = None,
    ):
        super().__init__(n_qubits)
        self.depth = _positive_int(depth, "depth")
        self.wires = _wires(n_qubits, wires)
        n = len(self.wires)
        if ranges is None:
            self.ranges = tuple(1 + i % (n - 1) if n > 1 else 0 for i in range(depth))
        else:
            self.ranges = tuple(ranges)
            if len(self.ranges) != depth:
                raise ValueError("ranges must contain one entry per layer.")
            if any(type(r) is not int or r < 0 for r in self.ranges):
                raise ValueError("ranges must contain nonnegative integers.")
            if n > 1 and any(r % n == 0 for r in self.ranges):
                raise ValueError("Entangling range must not be a multiple of the wire count.")
        self.weights = Weight((depth, n, 3), init=init, remapping=remapping)
        self._entangler_config = (tuple(self.wires), tuple(self.ranges), self.depth)
        self._entanglers = self._make_entanglers()

    def _make_entanglers(self):
        n = len(self.wires)
        if n == 1:
            return tuple(() for _ in range(self.depth))
        return tuple(
            tuple(
                (wire, self.wires[(i + self.ranges[layer]) % n])
                for i, wire in enumerate(self.wires)
            )
            for layer in range(self.depth)
        )

    def _current_entanglers(self):
        config = (tuple(self.wires), tuple(self.ranges), self.depth)
        if config != self._entangler_config:
            self._entanglers = self._make_entanglers()
            self._entangler_config = config
        return self._entanglers

    def operations(self, inputs):
        weights = self.weights()
        entanglers = self._current_entanglers()
        ops = []
        n = len(self.wires)
        for layer in range(self.depth):
            for i, wire in enumerate(self.wires):
                angles = weights[layer, i]
                ops.append(Rot(angles[0], angles[1], angles[2], wires=wire))
            if n > 1:
                ops.extend(CNOT(wires=wires) for wires in entanglers[layer])
        return tuple(ops)

    def extra_repr(self):
        return f"n_qubits={self.n_qubits}, depth={self.depth}, wires={self.wires}"


class BasicEntangler(_WeightedBlock):
    """Single-axis rotations and a CNOT ring (one CNOT for two wires)."""

    def __init__(
        self,
        n_qubits: int,
        depth: int = 2,
        *,
        wires: Sequence[int] | None = None,
        rotation: str = "X",
        remapping: Remapping = "tanh",
        init: Tensor | float | None = None,
    ):
        super().__init__(n_qubits)
        self.depth = _positive_int(depth, "depth")
        self.wires = _wires(n_qubits, wires)
        self.rotation = rotation.upper()
        if self.rotation not in ("X", "Y", "Z"):
            raise ValueError("rotation must be 'X', 'Y', or 'Z'.")
        self.weights = Weight((depth, len(self.wires)), init=init, remapping=remapping)
        self._entangler_config = tuple(self.wires)
        self._entanglers = self._make_entanglers()

    def _make_entanglers(self):
        n = len(self.wires)
        if n == 1:
            return ()
        edges = range(n) if n > 2 else range(1)
        return tuple((self.wires[i], self.wires[(i + 1) % n]) for i in edges)

    def _current_entanglers(self):
        if self._entangler_config != tuple(self.wires):
            self._entanglers = self._make_entanglers()
            self._entangler_config = tuple(self.wires)
        return self._entanglers

    def operations(self, inputs):
        weights = self.weights()
        entanglers = self._current_entanglers()
        gate = {"X": RX, "Y": RY, "Z": RZ}[self.rotation]
        ops = []
        n = len(self.wires)
        for layer in range(self.depth):
            ops.extend(gate(weights[layer, i], wires=w) for i, w in enumerate(self.wires))
            if n > 1:
                ops.extend(CNOT(wires=wires) for wires in entanglers)
        return tuple(ops)


class DataReuploading(Block):
    """Repeat encoding and ansatz on a single continuing quantum state.

    Default repeats have independent parameters with the supplied initial values.
    ``share_weights=True`` reuses the same embedding and ansatz objects. Repeated
    amplitude preparation is rejected because it would erase previous evolution.
    """

    def __init__(
        self, embedding: Block, ansatz: Block, num_repeats: int, *, share_weights: bool = False
    ):
        if not isinstance(embedding, Block) or not isinstance(ansatz, Block):
            raise TypeError("DataReuploading expects quantum embedding and ansatz Blocks.")
        _positive_int(num_repeats, "num_repeats")
        if embedding.is_state_preparation or ansatz.is_state_preparation:
            raise ValueError("DataReuploading requires gates, not amplitude state preparation.")
        super().__init__(max(embedding.n_qubits, ansatz.n_qubits))
        self.num_repeats = num_repeats
        self.share_weights = share_weights
        repeats = [(embedding, ansatz)] + [
            (embedding, ansatz) if share_weights else deepcopy((embedding, ansatz))
            for _ in range(num_repeats - 1)
        ]
        # Clone each pair together to preserve deliberate aliases inside a
        # repeat while keeping independent repeats separately trainable.
        self.embeddings = nn.ModuleList(pair[0] for pair in repeats)
        self.ansatze = nn.ModuleList(pair[1] for pair in repeats)

    def operations(self, inputs):
        ops = []
        for embedding, ansatz in zip(self.embeddings, self.ansatze):
            ops.extend(flatten_operations(embedding(inputs)))
            ops.extend(flatten_operations(ansatz(inputs)))
        return tuple(ops)

    def extra_repr(self):
        return (
            f"n_qubits={self.n_qubits}, num_repeats={self.num_repeats}, "
            f"share_weights={self.share_weights}"
        )


class _FixedOperation(Block):
    """Register a fixed gate as real buffers so .double() preserves its imaginary part."""

    def __init__(self, operation):
        super().__init__(max(operation.wires) + 1)
        if operation.matrix.requires_grad:
            raise ValueError(
                "A static Circuit cannot own a differentiable gate expression. "
                "Return that operation from a Block or @circuit function on each call."
            )
        self.wires, self.name = operation.wires, operation.name
        self._builtin = operation._builtin
        matrix = operation.matrix
        self.register_buffer("real", matrix.real.detach().clone())
        self.register_buffer(
            "imag",
            (matrix.imag if matrix.is_complex() else torch.zeros_like(matrix)).detach().clone(),
        )

    def operations(self, inputs):
        return (
            Operation(
                torch.complex(self.real, self.imag), self.wires, self.name, _builtin=self._builtin
            ),
        )


class Circuit(Sequential):
    """A static composition of Blocks and fixed Operations with an optional register size."""

    def __init__(self, *items: Block | Operation, n_qubits: int | None = None):
        if not items:
            Block.__init__(self, _positive_int(n_qubits, "n_qubits"))
            self.blocks = nn.ModuleList()
            return
        blocks = tuple(
            _FixedOperation(item) if isinstance(item, Operation) else item for item in items
        )
        super().__init__(*blocks)
        if n_qubits is not None:
            _positive_int(n_qubits, "n_qubits")
            if n_qubits < self.n_qubits:
                raise ValueError("n_qubits does not cover every circuit wire.")
            self.n_qubits = n_qubits


class _FunctionBlock(_WeightedBlock):
    def __init__(self, function, n_qubits, weights_shape, remapping, init):
        super().__init__(n_qubits)
        self.function = function
        self.weights = (
            None if weights_shape is None else Weight(weights_shape, remapping=remapping, init=init)
        )

    def operations(self, inputs):
        if self.weights is None:
            return flatten_operations(self.function(inputs))
        return flatten_operations(self.function(inputs, self.weights()))


def circuit(
    n_qubits: int,
    *,
    weights_shape: int | Sequence[int] | None = None,
    remapping: Remapping = "tanh",
    init: Tensor | float | None = None,
) -> Callable:
    """Turn an explicit operation-returning function into a quantum Block.

    With weights_shape the function receives ``(inputs, effective_weights)``.
    Without it the function receives only inputs and owns no trainable weights.
    The decorator returns a Block instance; use deepcopy for an independent copy.
    """
    _positive_int(n_qubits, "n_qubits")

    def decorate(function):
        block = _FunctionBlock(function, n_qubits, weights_shape, remapping, init)
        return wraps(function, updated=())(block)

    return decorate
