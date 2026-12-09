"""Immutable per-call quantum program and exact local state-vector execution.

Programs contain live tensor expressions, not copied parameters. A fresh program
is lowered on every eager call; ``torch.compile`` captures this static structure
and reuses the tensor graph while optimizer weights and input values change.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from torch import Tensor

from .functional import apply_matrix
from .operations import Operation


@dataclass(frozen=True)
class StatePreparation:
    amplitudes: Tensor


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

    def execute(self, state: Tensor) -> Tensor:
        """Apply local gates, fusing adjacent gates on the same single wire.

        Fusion is exact and only constructs 2x2 matrices. It never caches a
        weight-dependent matrix across optimizer steps or builds a global unitary.
        """
        pending_matrix = None
        pending_wires = None
        for op in self.operations:
            if isinstance(op, StatePreparation):
                state = op.amplitudes.to(device=state.device, dtype=state.dtype)
                continue
            matrix = op.matrix.to(device=state.device, dtype=state.dtype)
            if len(op.wires) == 1:
                if pending_wires == op.wires:
                    pending_matrix = matrix @ pending_matrix
                else:
                    if pending_matrix is not None:
                        state = apply_matrix(state, pending_matrix, pending_wires, self.n_qubits)
                    pending_matrix, pending_wires = matrix, op.wires
            else:
                if pending_matrix is not None:
                    state = apply_matrix(state, pending_matrix, pending_wires, self.n_qubits)
                    pending_matrix = pending_wires = None
                state = apply_matrix(state, matrix, op.wires, self.n_qubits)
        if pending_matrix is not None:
            state = apply_matrix(state, pending_matrix, pending_wires, self.n_qubits)
        return state

    def __repr__(self):
        lines = [f"Program(n_qubits={self.n_qubits}, operations={len(self.operations)})"]
        for op in self.operations:
            if isinstance(op, StatePreparation):
                lines.append("  StatePreparation")
            else:
                lines.append(f"  {op.name}{op.wires}")
        return "\n".join(lines)
