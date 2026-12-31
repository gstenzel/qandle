"""Differentiable local state-vector operations.

Wire zero is the most significant computational-basis bit. Leading dimensions
are ordinary PyTorch batch dimensions; gate and state batches broadcast together.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from numbers import Integral

import torch


def validate_n_qubits(n_qubits: int) -> int:
    if isinstance(n_qubits, bool) or not isinstance(n_qubits, Integral) or n_qubits < 1:
        raise ValueError("n_qubits must be a positive integer")
    return int(n_qubits)


def validate_wires(
    wires: int | Iterable[int],
    n_qubits: int | None = None,
    *,
    num_wires: int | None = None,
) -> tuple[int, ...]:
    """Normalize ordered, unique wire indices and check their bounds."""
    if isinstance(wires, Integral) and not isinstance(wires, bool):
        result = (int(wires),)
    else:
        try:
            result = tuple(wires)
        except TypeError as exc:
            raise TypeError("wires must be an integer or an iterable of integers") from exc
    if any(isinstance(w, bool) or not isinstance(w, Integral) or w < 0 for w in result):
        raise ValueError("wire indices must be non-negative integers")
    result = tuple(int(w) for w in result)
    if len(set(result)) != len(result):
        raise ValueError("wire indices must be unique")
    if num_wires is not None and len(result) != num_wires:
        raise ValueError(f"expected {num_wires} wires, got {len(result)}")
    if n_qubits is not None:
        validate_n_qubits(n_qubits)
        if any(w >= n_qubits for w in result):
            raise ValueError(f"wire index outside the {n_qubits}-qubit register")
    return result


def complex_dtype(dtype: torch.dtype) -> torch.dtype:
    """Choose complex64/128 without discarding float64 precision."""
    if dtype in (torch.float64, torch.complex128):
        return torch.complex128
    if dtype in (torch.float16, torch.bfloat16, torch.float32, torch.complex64):
        return torch.complex64
    raise TypeError(f"expected a floating-point or complex dtype, got {dtype}")


def zero_state(
    n_qubits: int,
    batch_shape: tuple[int, ...] = (),
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Create ``|0...0>`` with shape ``(*batch_shape, 2**n_qubits)``."""
    n_qubits = validate_n_qubits(n_qubits)
    state = torch.zeros((*batch_shape, 2**n_qubits), device=device, dtype=complex_dtype(dtype))
    state[..., 0] = 1
    return state


def validate_state(state: torch.Tensor, n_qubits: int | None = None) -> int:
    if not isinstance(state, torch.Tensor) or state.ndim < 1:
        raise ValueError("state must be a tensor with a trailing state-vector dimension")
    size = state.shape[-1]
    if n_qubits is not None:
        n_qubits = validate_n_qubits(n_qubits)
        if size != 2**n_qubits:
            raise ValueError(f"expected {2**n_qubits} amplitudes, got {size}")
        complex_dtype(state.dtype)
        return n_qubits
    if size < 2 or size & (size - 1):
        raise ValueError("state's last dimension must be a positive power of two, at least two")
    inferred = size.bit_length() - 1
    complex_dtype(state.dtype)
    return inferred


@lru_cache(maxsize=128)
def _cached_wire_layout(n_qubits, wires):
    other_wires = tuple(w for w in range(n_qubits) if w not in wires)
    order = other_wires + wires
    inverse = tuple(order.index(w) for w in range(n_qubits))
    return order, inverse


def apply_matrix(
    state: torch.Tensor,
    matrix: torch.Tensor,
    wires: int | Iterable[int],
    n_qubits: int | None = None,
    *,
    _builtin: bool = False,
) -> torch.Tensor:
    """Apply a local matrix without constructing a register-sized matrix.

    ``matrix`` has shape ``(..., 2**k, 2**k)``. Its leading dimensions and
    ``state.shape[:-1]`` follow ordinary broadcasting, including paired batches.
    The first entry in ``wires`` is the local matrix's most significant bit.
    The state selects execution precision; matrices are converted to its device
    and corresponding complex dtype without detaching their gradients. The private
    ``_builtin`` flag enables a narrower inference path only for built-in
    one-wire gates; custom matrices and autograd-active execution use the
    general permutation path.
    """
    n_qubits = validate_state(state, n_qubits)
    wires = validate_wires(wires, n_qubits)
    if not isinstance(matrix, torch.Tensor) or matrix.ndim < 2:
        raise ValueError("matrix must be a tensor with at least two dimensions")
    local_dim = 2 ** len(wires)
    if matrix.shape[-2:] != (local_dim, local_dim):
        raise ValueError(f"matrix for {len(wires)} wires must end in ({local_dim}, {local_dim})")
    complex_dtype(matrix.dtype)
    dtype = complex_dtype(state.dtype)
    if state.dtype != dtype:
        state = state.to(dtype=dtype)
    if matrix.device != state.device or matrix.dtype != dtype:
        matrix = matrix.to(device=state.device, dtype=dtype)
    try:
        batch_shape = torch.broadcast_shapes(state.shape[:-1], matrix.shape[:-2])
    except RuntimeError as exc:
        raise ValueError("state and gate batch dimensions must broadcast together") from exc
    if state.shape[:-1] != batch_shape:
        state = state.expand(*batch_shape, 2**n_qubits)
    batch_ndim = len(batch_shape)
    if _builtin and len(wires) == 1 and not torch.is_grad_enabled():
        # Moving just the target axis is equivalent to permuting all wires,
        # but avoids constructing and applying the full wire ordering twice.
        wire = wires[0]
        tensor = state.reshape(*batch_shape, *((2,) * n_qubits))
        tensor = tensor.movedim(batch_ndim + wire, -1)
        rows = tensor.reshape(*batch_shape, 2 ** (n_qubits - 1), 2)
        rows = torch.matmul(rows, matrix.transpose(-1, -2))
        tensor = rows.reshape(*batch_shape, *((2,) * n_qubits))
        tensor = tensor.movedim(-1, batch_ndim + wire)
        return tensor.reshape(*batch_shape, 2**n_qubits)
    if torch.compiler.is_compiling():
        other_wires = tuple(w for w in range(n_qubits) if w not in wires)
        order = other_wires + wires
        inverse = tuple(order.index(w) for w in range(n_qubits))
    else:
        order, inverse = _cached_wire_layout(n_qubits, wires)
    tensor = state.reshape(*batch_shape, *((2,) * n_qubits))
    tensor = tensor.permute(*range(batch_ndim), *(batch_ndim + w for w in order))
    rows = tensor.reshape(*batch_shape, 2 ** (n_qubits - len(wires)), local_dim)
    # Matrices act on column vectors; the final axis is represented as rows here.
    rows = torch.matmul(rows, matrix.transpose(-1, -2))
    tensor = rows.reshape(*batch_shape, *((2,) * n_qubits))
    tensor = tensor.permute(*range(batch_ndim), *(batch_ndim + w for w in inverse))
    return tensor.reshape(*batch_shape, 2**n_qubits)
