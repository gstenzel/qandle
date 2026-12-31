"""Immutable local gates with explicit physical angles and differentiable matrices."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from functools import wraps

import torch
import torch.nn.functional as F

from .functional import complex_dtype, validate_wires


_CNOT_VALUES = (
    (1, 0, 0, 0),
    (0, 1, 0, 0),
    (0, 0, 0, 1),
    (0, 0, 1, 0),
)


@dataclass(frozen=True, eq=False)
class Operation:
    """A local operation. Tensors remain attached to their original autograd graph."""

    matrix: torch.Tensor
    wires: tuple[int, ...]
    name: str = "Unitary"
    _builtin: bool = field(default=False, repr=False, compare=False)
    _gate_kind: str | None = field(default=None, repr=False, compare=False)
    _fixed_matrix: torch.Tensor | None = field(default=None, repr=False, compare=False)
    _wires_validated: bool = field(default=False, repr=False, compare=False)

    def __post_init__(self):
        wires = self.wires if self._wires_validated else validate_wires(self.wires)
        object.__setattr__(self, "wires", wires)
        if not isinstance(self.matrix, torch.Tensor) or self.matrix.ndim < 2:
            raise ValueError("an operation matrix must be a tensor with at least two dimensions")
        dim = 2 ** len(wires)
        if self.matrix.shape[-2:] != (dim, dim):
            raise ValueError(f"operation on {len(wires)} wires requires a ({dim}, {dim}) matrix")
        complex_dtype(self.matrix.dtype)
        if self._gate_kind == "CNOT":
            # CNOT metadata is initialized lazily during execution. Clear any
            # caller-supplied value so private constructor fields cannot forge
            # a fixed gate, and avoid inference/version APIs during tracing.
            object.__setattr__(self, "_fixed_matrix", None)


def _angle(theta: float | torch.Tensor) -> torch.Tensor:
    # Keep authored Python constants precise until the state selects a dtype.
    # Existing tensors retain their dtype, device, and autograd identity.
    theta = (
        theta if isinstance(theta, torch.Tensor) else torch.as_tensor(theta, dtype=torch.float64)
    )
    if theta.is_complex():
        raise TypeError("rotation angles must be real")
    if not theta.is_floating_point():
        theta = theta.to(torch.get_default_dtype())
    if theta.dtype in (torch.float16, torch.bfloat16):
        theta = theta.float()
    return theta


def _matrix(a, b, c, d):
    return torch.stack((torch.stack((a, b), dim=-1), torch.stack((c, d), dim=-1)), dim=-2)


def RX(theta, wires) -> Operation:
    """X rotation by a physical angle in radians (no weight remapping)."""
    theta = _angle(theta)
    wires = validate_wires(wires, num_wires=1)
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    return Operation(
        _matrix(c + 0j, -1j * s, -1j * s, c + 0j),
        wires,
        "RX",
        _builtin=True,
        _wires_validated=True,
    )


def RY(theta, wires) -> Operation:
    """Y rotation by a physical angle in radians (no weight remapping)."""
    theta = _angle(theta)
    wires = validate_wires(wires, num_wires=1)
    c, s = torch.cos(theta / 2), torch.sin(theta / 2)
    return Operation(
        _matrix(c, -s, s, c),
        wires,
        "RY",
        _builtin=True,
        _wires_validated=True,
    )


def RZ(theta, wires) -> Operation:
    """Z rotation by a physical angle in radians (no weight remapping)."""
    theta = _angle(theta)
    wires = validate_wires(wires, num_wires=1)
    phase = torch.exp(-0.5j * theta)
    zero = torch.zeros_like(phase)
    return Operation(
        _matrix(phase, zero, zero, phase.conj()),
        wires,
        "RZ",
        _builtin=True,
        _wires_validated=True,
    )


def Rot(phi, theta, omega, wires) -> Operation:
    """RZ(phi), then RY(theta), then RZ(omega), fused into one local matrix."""
    wires = validate_wires(wires, num_wires=1)
    values = (phi, theta, omega)
    reference = next((value for value in values if isinstance(value, torch.Tensor)), None)
    if reference is not None:
        values = tuple(
            value
            if isinstance(value, torch.Tensor)
            else torch.as_tensor(value, dtype=reference.real.dtype, device=reference.device)
            for value in values
        )
    phi, theta, omega = torch.broadcast_tensors(*(_angle(value) for value in values))
    dtype = complex_dtype(
        torch.promote_types(phi.dtype, torch.promote_types(theta.dtype, omega.dtype))
    )
    if torch.is_grad_enabled():
        # Build the same three matrices inline, avoiding repeated angle and
        # operation validation while retaining the product's autograd graph.
        phase_omega = torch.exp(-0.5j * omega)
        zero_omega = torch.zeros_like(phase_omega)
        omega_matrix = _matrix(phase_omega, zero_omega, zero_omega, phase_omega.conj()).to(dtype)
        cosine = torch.cos(theta / 2)
        sine = torch.sin(theta / 2)
        theta_matrix = _matrix(cosine, -sine, sine, cosine).to(dtype)
        phase_phi = torch.exp(-0.5j * phi)
        zero_phi = torch.zeros_like(phase_phi)
        phi_matrix = _matrix(phase_phi, zero_phi, zero_phi, phase_phi.conj()).to(dtype)
        matrix = omega_matrix @ theta_matrix @ phi_matrix
        return Operation(matrix, wires, "Rot", _builtin=True, _wires_validated=True)
    # Form RZ(omega) @ RY(theta) @ RZ(phi) directly for inference. Keep each
    # angle's original precision until its phase is promoted to the matrix dtype.
    phase_phi = torch.exp(-0.5j * phi).to(dtype)
    phase_omega = torch.exp(-0.5j * omega).to(dtype)
    cosine = torch.cos(theta / 2)
    sine = torch.sin(theta / 2)
    matrix = _matrix(
        phase_omega * cosine * phase_phi,
        -phase_omega * sine * phase_phi.conj(),
        phase_omega.conj() * sine * phase_phi,
        phase_omega.conj() * cosine * phase_phi.conj(),
    )
    return Operation(matrix, wires, "Rot", _builtin=True, _wires_validated=True)


def _constant(matrix, wires, name: str, num_wires: int, *, gate_kind=None) -> Operation:
    dtype = complex_dtype(torch.get_default_dtype()) if name == "Y" else torch.get_default_dtype()
    return Operation(
        torch.tensor(matrix, dtype=dtype),
        validate_wires(wires, num_wires=num_wires),
        name,
        _builtin=True,
        _gate_kind=gate_kind,
    )


def H(wires) -> Operation:
    # Keep irrational constants in double precision until execution chooses the
    # state's dtype. Constructing in float32 would lose precision before .double().
    matrix = torch.tensor([[1, 1], [1, -1]], dtype=torch.float64) / (2**0.5)
    return Operation(matrix, validate_wires(wires, num_wires=1), "H", _builtin=True)


def X(wires) -> Operation:
    return _constant([[0, 1], [1, 0]], wires, "X", 1)


def Y(wires) -> Operation:
    return _constant([[0, -1j], [1j, 0]], wires, "Y", 1)


def Z(wires) -> Operation:
    return _constant([[1, 0], [0, -1]], wires, "Z", 1)


def CNOT(wires) -> Operation:
    """Controlled X; ``wires=(control, target)``."""
    return _constant(
        _CNOT_VALUES,
        wires,
        "CNOT",
        2,
        gate_kind="CNOT",
    )


def Toffoli(wires) -> Operation:
    """Controlled-controlled X; ``wires=(control0, control1, target)``.

    The target flips only when both controls are one. This is a local 8x8
    operation, independent of the enclosing register size and wire positions.
    """
    return _constant(
        [
            [1, 0, 0, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 1],
            [0, 0, 0, 0, 0, 0, 1, 0],
        ],
        wires,
        "Toffoli",
        3,
    )


CCX = Toffoli


def CZ(wires) -> Operation:
    return _constant([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, -1]], wires, "CZ", 2)


def SWAP(wires) -> Operation:
    return _constant([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], wires, "SWAP", 2)


def Unitary(matrix: torch.Tensor, wires) -> Operation:
    """Supply a local unitary. Shape is checked; the caller guarantees unitarity."""
    return Operation(matrix, validate_wires(wires))


def adjoint(op: Operation) -> Operation:
    """Return the conjugate transpose while preserving parameter gradients."""
    if not isinstance(op, Operation):
        raise TypeError("adjoint expects an Operation")
    return Operation(op.matrix.mH, op.wires, f"Adjoint({op.name})")


def controlled(op: Operation, controls) -> Operation:
    """Control a local operation on the all-ones state of the control wires."""
    if not isinstance(op, Operation):
        raise TypeError("controlled expects an Operation")
    controls = validate_wires(controls)
    if not controls:
        raise ValueError("controlled requires at least one control wire")
    if set(controls).intersection(op.wires):
        raise ValueError("control and target wires must be disjoint")
    dim = op.matrix.shape[-1]
    full_dim = dim * 2 ** len(controls)
    eye = torch.eye(dim, device=op.matrix.device, dtype=op.matrix.dtype)
    full_eye = torch.eye(full_dim, device=op.matrix.device, dtype=op.matrix.dtype)
    matrix = full_eye + F.pad(op.matrix - eye, (full_dim - dim, 0, full_dim - dim, 0))
    return Operation(matrix, controls + op.wires, f"Controlled({op.name})")


def operation(*, num_wires: int) -> Callable:
    """Decorate a differentiable matrix function; call it with ``wires=...``.

    The decorated matrix function receives its ordinary arguments, without wires.
    Its result must end in ``(2**num_wires, 2**num_wires)``.
    """
    if isinstance(num_wires, bool) or not isinstance(num_wires, int) or num_wires < 1:
        raise ValueError("num_wires must be a positive integer")

    def decorate(fn):
        @wraps(fn)
        def make_operation(*args, wires, **kwargs):
            resolved = validate_wires(wires, num_wires=num_wires)
            return Operation(fn(*args, **kwargs), resolved, fn.__name__)

        make_operation.num_wires = num_wires
        return make_operation

    return decorate


def decomposition(*, num_wires: int) -> Callable:
    """Decorate a gate decomposition receiving an explicit ``wires`` tuple."""
    if isinstance(num_wires, bool) or not isinstance(num_wires, int) or num_wires < 1:
        raise ValueError("num_wires must be a positive integer")

    def decorate(fn):
        @wraps(fn)
        def make_operations(*args, wires, **kwargs):
            resolved = validate_wires(wires, num_wires=num_wires)
            result = tuple(flatten_operations(fn(*args, wires=resolved, **kwargs)))
            if any(w not in resolved for op in result for w in op.wires):
                raise ValueError("a decomposition used a wire outside its declared wires")
            return result

        make_operations.num_wires = num_wires
        return make_operations

    return decorate


def flatten_operations(operations: Operation | Iterable) -> Iterable[Operation]:
    """Flatten nested operation lists, including decorated decompositions."""
    if isinstance(operations, Operation):
        yield operations
        return
    if isinstance(operations, (str, bytes, torch.Tensor)):
        raise TypeError("a circuit must yield Operation objects")
    try:
        iterator = iter(operations)
    except TypeError as exc:
        raise TypeError("a circuit must yield Operation objects") from exc
    for item in iterator:
        yield from flatten_operations(item)
