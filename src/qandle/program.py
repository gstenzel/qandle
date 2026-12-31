"""Immutable per-call quantum program and exact local state-vector execution.

Programs contain live tensor expressions, not copied parameters. A fresh program
is lowered on every eager call; ``torch.compile`` captures this static structure
and reuses the tensor graph while optimizer weights and input values change.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache

import torch
from torch import Tensor

from .functional import apply_matrix
from .operations import _CNOT_VALUES, Operation

# A cached int64 permutation grows exponentially with the register. Keep the
# entire 32-entry cache below 64 KiB and use the generic local-matrix path for
# larger states, avoiding retained and transient register-sized index arrays.
_MAX_CACHED_CNOT_QUBITS = 8


@dataclass(frozen=True)
class StatePreparation:
    amplitudes: Tensor


def _make_cnot_permutation(n_qubits, control, target, device):
    indices = torch.arange(2**n_qubits, device=device)
    control_shift = n_qubits - 1 - control
    target_shift = n_qubits - 1 - target
    flip = ((indices >> control_shift) & 1) << target_shift
    return indices ^ flip


@lru_cache(maxsize=32)
def _cached_cnot_permutation(n_qubits, control, target, device):
    return _make_cnot_permutation(n_qubits, control, target, device)


def _batch_shapes_compatible(left, right):
    if left == right:
        return True
    try:
        torch.broadcast_shapes(left, right)
    except RuntimeError:
        return False
    return True


def _fixed_cnot_permutation(operation, state, n_qubits):
    """Return a basis permutation only for an unmodified built-in CNOT."""
    if (
        not operation._builtin
        or operation._gate_kind != "CNOT"
        or not state.is_complex()
        or state.ndim < 1
        or state.shape[-1] != 2**n_qubits
        or n_qubits > _MAX_CACHED_CNOT_QUBITS
        or torch.compiler.is_compiling()
    ):
        return None
    matrix = operation.matrix
    if matrix.shape != (4, 4) or matrix.requires_grad:
        return None
    expected = operation._fixed_matrix
    try:
        if expected is None:
            # Construct the independent reference only outside compiled
            # execution. Values, not identity/version, detect Tensor.data
            # mutations and remain valid for copied or reconstructed gates.
            expected = matrix.new_tensor(_CNOT_VALUES)
            object.__setattr__(operation, "_fixed_matrix", expected)
        if not matrix.equal(expected):
            return None
    except RuntimeError:
        return None
    control, target = operation.wires
    # Do not cache inference tensors: a later normal autograd graph cannot
    # save them for backward.
    if torch.is_inference_mode_enabled():
        return _make_cnot_permutation(n_qubits, control, target, state.device)
    return _cached_cnot_permutation(n_qubits, control, target, state.device)


def flatten_operations(items) -> tuple[Operation | StatePreparation, ...]:
    """Flatten explicitly returned operations; there is no ambient gate queue."""
    if isinstance(items, (Operation, StatePreparation)):
        return (items,)
    if isinstance(items, (Tensor, str, bytes)) or not isinstance(items, Iterable):
        raise TypeError("A circuit must return operations or an iterable of operations.")
    return tuple(op for item in items for op in flatten_operations(item))


@dataclass(frozen=True)
class Program:
    n_qubits: int
    operations: tuple[Operation | StatePreparation, ...]

    def __post_init__(self):
        for i, op in enumerate(self.operations):
            if isinstance(op, StatePreparation):
                if i != 0:
                    raise ValueError(
                        "Amplitude state preparation is only allowed at circuit start."
                    )
            elif any(w >= self.n_qubits for w in op.wires):
                raise ValueError(
                    f"Gate wires {op.wires} exceed the {self.n_qubits}-qubit register."
                )

    def _execute_one_wire(self, state: Tensor) -> Tensor:
        # Keep the original scalar path free of per-wire bookkeeping. This is
        # also the common case for small, deeply re-uploaded circuits.
        pending_matrix = None
        pending_wires = None
        pending_builtin = False
        for op in self.operations:
            if isinstance(op, StatePreparation):
                state = op.amplitudes.to(device=state.device, dtype=state.dtype)
                continue
            matrix = (
                op.matrix
                if op.matrix.device == state.device and op.matrix.dtype == state.dtype
                else op.matrix.to(device=state.device, dtype=state.dtype)
            )
            builtin = op._builtin and len(op.wires) == 1
            if len(op.wires) == 1:
                if pending_wires == op.wires:
                    try:
                        fused_matrix = matrix @ pending_matrix
                    except RuntimeError:
                        if _batch_shapes_compatible(matrix.shape[:-2], pending_matrix.shape[:-2]):
                            raise
                        # Let apply_matrix produce its public broadcasting
                        # error instead of failing in an intermediate matmul.
                        state = apply_matrix(
                            state,
                            pending_matrix,
                            pending_wires,
                            self.n_qubits,
                            _builtin=pending_builtin,
                        )
                        pending_matrix, pending_wires = matrix, op.wires
                        pending_builtin = builtin
                    else:
                        pending_matrix = fused_matrix
                        pending_builtin = pending_builtin and builtin
                else:
                    if pending_matrix is not None:
                        state = apply_matrix(
                            state,
                            pending_matrix,
                            pending_wires,
                            self.n_qubits,
                            _builtin=pending_builtin,
                        )
                    pending_matrix, pending_wires = matrix, op.wires
                    pending_builtin = builtin
            else:
                if pending_matrix is not None:
                    state = apply_matrix(
                        state,
                        pending_matrix,
                        pending_wires,
                        self.n_qubits,
                        _builtin=pending_builtin,
                    )
                    pending_matrix = pending_wires = None
                    pending_builtin = False
                state = apply_matrix(state, matrix, op.wires, self.n_qubits)
        if pending_matrix is not None:
            state = apply_matrix(
                state,
                pending_matrix,
                pending_wires,
                self.n_qubits,
                _builtin=pending_builtin,
            )
        return state

    def execute(self, state: Tensor) -> Tensor:
        """Apply local gates, fusing commuting one-wire operations.

        Fusion is exact and only constructs 2x2 matrices. It never caches a
        weight-dependent matrix across optimizer steps or builds a global unitary.
        Gates on distinct wires commute, so they can remain pending until the
        next entangling operation; this reduces state-vector applications in
        embeddings followed by local rotations.
        """
        if self.n_qubits == 1:
            return self._execute_one_wire(state)

        # Index pending matrices by wire. Unlike a single pending matrix, this
        # permits disjoint local gates to be fused across other wires.
        pending = [None] * self.n_qubits
        for op in self.operations:
            if isinstance(op, StatePreparation):
                state = op.amplitudes.to(device=state.device, dtype=state.dtype)
                continue
            permutation = (
                _fixed_cnot_permutation(op, state, self.n_qubits) if len(op.wires) > 1 else None
            )
            matrix = (
                None
                if permutation is not None
                else op.matrix
                if op.matrix.device == state.device and op.matrix.dtype == state.dtype
                else op.matrix.to(device=state.device, dtype=state.dtype)
            )
            builtin = op._builtin and len(op.wires) == 1
            if len(op.wires) == 1:
                wire = op.wires[0]
                previous = pending[wire]
                if previous is None:
                    pending[wire] = (matrix, builtin)
                else:
                    previous_matrix, previous_builtin = previous
                    try:
                        fused_matrix = matrix @ previous_matrix
                    except RuntimeError:
                        if _batch_shapes_compatible(matrix.shape[:-2], previous_matrix.shape[:-2]):
                            raise
                        # Let apply_matrix produce its public broadcasting
                        # error instead of failing in an intermediate matmul.
                        state = apply_matrix(
                            state,
                            previous_matrix,
                            (wire,),
                            self.n_qubits,
                            _builtin=previous_builtin,
                        )
                        pending[wire] = (matrix, builtin)
                    else:
                        pending[wire] = (
                            fused_matrix,
                            previous_builtin and builtin,
                        )
            else:
                for wire, previous in enumerate(pending):
                    if previous is not None:
                        pending_matrix, pending_builtin = previous
                        state = apply_matrix(
                            state,
                            pending_matrix,
                            (wire,),
                            self.n_qubits,
                            _builtin=pending_builtin,
                        )
                pending = [None] * self.n_qubits
                if permutation is not None:
                    state = state[..., permutation]
                else:
                    state = apply_matrix(state, matrix, op.wires, self.n_qubits)
        for wire, previous in enumerate(pending):
            if previous is not None:
                pending_matrix, pending_builtin = previous
                state = apply_matrix(
                    state,
                    pending_matrix,
                    (wire,),
                    self.n_qubits,
                    _builtin=pending_builtin,
                )
        return state

    def __repr__(self):
        lines = [f"Program(n_qubits={self.n_qubits}, operations={len(self.operations)})"]
        for op in self.operations:
            if isinstance(op, StatePreparation):
                lines.append("  StatePreparation")
            else:
                lines.append(f"  {op.name}{op.wires}")
        return "\n".join(lines)
