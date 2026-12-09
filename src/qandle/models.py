"""Ordinary PyTorch modules that embed, execute, and measure quantum circuits."""

import torch
from torch import Tensor, nn

from .blocks import AngleEmbedding, Block, Sequential, StronglyEntangling
from .functional import zero_state
from .observables import Expectation, PauliZ
from .program import Program, flatten_operations
from .remapping import Remapping


class QNN(nn.Module):
    """A differentiable classical-to-classical quantum neural network.

    Either provide ``embedding`` and/or ``ansatz``, or provide one composed
    ``circuit``. Measurement defaults to all local Z expectations. All leading
    input dimensions are batch dimensions, retained in the output.

    Device/dtype and compilation follow standard PyTorch: ``.to(...)``,
    ``.double()``, and ``torch.compile(model)``. There are no backend options.
    """

    def __init__(
        self,
        *,
        embedding: Block | None = None,
        ansatz: Block | None = None,
        measurement: nn.Module | None = None,
        circuit: Block | None = None,
    ):
        super().__init__()
        if circuit is not None:
            if embedding is not None or ansatz is not None:
                raise ValueError("Provide either circuit or embedding/ansatz, not both.")
            if not isinstance(circuit, Block):
                raise TypeError("circuit must be a quantum Block.")
            self.circuit = circuit
            self._has_components = False
        else:
            parts = [part for part in (embedding, ansatz) if part is not None]
            if not parts:
                raise ValueError("QNN requires a circuit or embedding/ansatz.")
            self.circuit = Sequential(*parts)
            self._has_components = True
            self._embedding_index = 0 if embedding is not None else None
            self._ansatz_index = len(parts) - 1 if ansatz is not None else None
        self.n_qubits = self.circuit.n_qubits
        self.measurement = Expectation(PauliZ.all()) if measurement is None else measurement
        if not isinstance(self.measurement, nn.Module) or not hasattr(
            self.measurement, "output_dim"
        ):
            raise TypeError("measurement must provide forward(state, n_qubits) and output_dim.")
        self.out_features = self.measurement.output_dim(self.n_qubits)
        # Inherit already-moved components as ordinary nested PyTorch modules do.
        # Keep a real anchor so complex fixed-gate buffers cannot be cast to real
        # accidentally by model.double()/to(dtype=...).
        anchors = tuple(m._reference for m in self.circuit.modules() if isinstance(m, Block))
        device = next((a.device for a in anchors if a.device.type != "cpu"), anchors[0].device)
        dtype = anchors[0].dtype
        for reference in anchors:
            dtype = torch.promote_types(dtype, reference.dtype)
        self.register_buffer(
            "_reference", torch.empty(0, device=device, dtype=dtype), persistent=False
        )

    @property
    def embedding(self):
        if not self._has_components or self._embedding_index is None:
            return None
        return self.circuit.blocks[self._embedding_index]

    @property
    def ansatz(self):
        if not self._has_components or self._ansatz_index is None:
            return None
        return self.circuit.blocks[self._ansatz_index]

    def program(self, inputs: Tensor | None = None) -> Program:
        """Inspect the current immutable operation program (with live tensor expressions)."""
        return Program(self.n_qubits, flatten_operations(self.circuit(inputs)))

    def forward(self, inputs: Tensor | None = None) -> Tensor:
        # Current parameters define precision/device, including after
        # load_state_dict(assign=True). Fixed high-precision gate constants and
        # integer metadata must never change a float32 model's output dtype.
        parameters = tuple(self.circuit.parameters())
        dtype = parameters[0].real.dtype if parameters else self._reference.dtype
        device = parameters[0].device if parameters else self._reference.device
        for parameter in parameters:
            if parameter.device != device:
                raise ValueError("Circuit parameters must be on the same device.")
            dtype = torch.promote_types(dtype, parameter.real.dtype)
        if dtype not in (torch.float32, torch.float64):
            raise TypeError("QNN supports real model dtypes float32 and float64.")
        if inputs is None:
            batch_shape = ()
        else:
            if not isinstance(inputs, Tensor) or inputs.ndim < 1:
                raise TypeError("QNN inputs must be a tensor with shape (..., features).")
            # Classical autocast layers can produce half/bfloat16 features. The
            # differentiable cast keeps quantum evolution at least complex64.
            if inputs.dtype in (torch.float16, torch.bfloat16):
                inputs = inputs.float()
            if inputs.dtype not in (
                torch.float32,
                torch.float64,
                torch.complex64,
                torch.complex128,
            ):
                raise TypeError("QNN inputs require float32/64 or complex64/128 dtype.")
            if inputs.device != device:
                raise ValueError("Input and model devices differ; use model.to(inputs.device).")
            batch_shape = inputs.shape[:-1]
            input_dtype = inputs.real.dtype
            dtype = torch.promote_types(dtype, input_dtype)
        state = zero_state(self.n_qubits, batch_shape, device=device, dtype=dtype)
        state = self.program(inputs).execute(state)
        return self.measurement(state, self.n_qubits)

    def extra_repr(self):
        return f"n_qubits={self.n_qubits}, out_features={self.out_features}"


class StronglyEntanglingLayer(QNN):
    """Drop-in ``(..., n_qubits) -> (..., n_qubits)`` trainable quantum layer.

    Defaults: Y angle encoding, strongly entangling rotations/CNOTs, local Z
    expectations, and pi*tanh weight remapping. No classical projection is hidden
    inside the layer; put nn.Linear before/after it when feature counts differ.
    """

    def __init__(
        self,
        n_qubits: int,
        depth: int = 2,
        *,
        remapping: Remapping = "tanh",
        init: Tensor | float | None = None,
    ):
        super().__init__(
            embedding=AngleEmbedding(n_qubits),
            ansatz=StronglyEntangling(n_qubits, depth, remapping=remapping, init=init),
        )
