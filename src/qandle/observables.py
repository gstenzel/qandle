"""Pauli observables and terminal measurements with stable output dimensions."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Real

import torch
from torch import nn

from .functional import validate_n_qubits, validate_state, validate_wires


@dataclass(frozen=True)
class _Product:
    left: object
    right: object


def _multiply_coefficients(left, right):
    if isinstance(left, Real) and left == 1:
        return right
    if isinstance(right, Real) and right == 1:
        return left
    if isinstance(left, Real) and isinstance(right, Real):
        return left * right
    return _Product(left, right)


@dataclass(frozen=True)
class _Term:
    coefficient: float | torch.Tensor | _Product
    factors: tuple[tuple[int, str], ...]


@dataclass(frozen=True, eq=False)
class Observable:
    """A real linear combination of Pauli products on explicitly ordered wires."""

    terms: tuple[_Term, ...]

    def __matmul__(self, other):
        if not isinstance(other, Observable):
            return NotImplemented
        terms = []
        for left in self.terms:
            for right in other.terms:
                if {w for w, _ in left.factors}.intersection(w for w, _ in right.factors):
                    raise ValueError("tensor-product observables must use disjoint wires")
                terms.append(
                    _Term(
                        _multiply_coefficients(left.coefficient, right.coefficient),
                        left.factors + right.factors,
                    )
                )
        return Observable(tuple(terms))

    def __add__(self, other):
        if isinstance(other, Real) and other == 0:
            return self
        if not isinstance(other, Observable):
            return NotImplemented
        return Observable(self.terms + other.terms)

    def __radd__(self, other):
        return self.__add__(other)

    def __mul__(self, coefficient):
        if isinstance(coefficient, torch.Tensor):
            if coefficient.ndim != 0 or coefficient.is_complex():
                raise ValueError("observable coefficients must be real scalars")
            if coefficient.requires_grad and not coefficient.is_leaf:
                raise ValueError(
                    "use a leaf Parameter as a coefficient and compose scaling with observable arithmetic"
                )
        elif not isinstance(coefficient, Real):
            return NotImplemented
        return Observable(
            tuple(
                _Term(_multiply_coefficients(t.coefficient, coefficient), t.factors)
                for t in self.terms
            )
        )

    def __rmul__(self, coefficient):
        return self.__mul__(coefficient)

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        if not isinstance(other, Observable):
            return NotImplemented
        return self + -other


@dataclass(frozen=True)
class _AllPaulis:
    axis: str


class _Pauli(Observable):
    axis: str

    def __init__(self, wire: int):
        wire = validate_wires(wire, num_wires=1)[0]
        super().__init__((_Term(1.0, ((wire, self.axis),)),))

    @classmethod
    def all(cls):
        """Measure this Pauli separately on every register wire."""
        return _AllPaulis(cls.axis)


class PauliX(_Pauli):
    axis = "X"


class PauliY(_Pauli):
    axis = "Y"


class PauliZ(_Pauli):
    axis = "Z"


def _abs2(state):
    return state.real.square() + state.imag.square() if state.is_complex() else state.square()


def _pauli_expectation(state, factors, n_qubits):
    """Evaluate a Pauli string by bit permutations, without a dense observable."""
    indices = torch.arange(2**n_qubits, device=state.device)
    parity = torch.zeros_like(indices)
    flip_mask = 0
    n_y = 0
    for wire, axis in factors:
        validate_wires(wire, n_qubits)
        shift = n_qubits - 1 - wire
        if axis in ("X", "Y"):
            flip_mask |= 1 << shift
        if axis in ("Y", "Z"):
            parity = parity ^ ((indices >> shift) & 1)
        n_y += axis == "Y"
    signs = 1 - 2 * parity
    if not flip_mask:
        return (_abs2(state) * signs).sum(dim=-1)
    phase = signs * ((-1j) ** n_y) if n_y else signs
    permuted = state[..., indices ^ flip_mask]
    return (state.conj() * permuted * phase).sum(dim=-1).real


class Expectation(nn.Module):
    """Exact expectations stacked on the last axis, even for one observable.

    Pass one observable, a sequence of observables, or ``PauliZ.all()``.
    Scalar tensor coefficients remain differentiable; passed Parameters are
    registered, and other tensor coefficients are buffers.
    """

    def __init__(self, observables=None):
        super().__init__()
        if observables is None:
            observables = PauliZ.all()
        if isinstance(observables, (Observable, _AllPaulis)):
            observables = (observables,)
        else:
            observables = tuple(observables)
        if not observables:
            raise ValueError("Expectation requires at least one observable")
        specs = []
        self._coefficient_index = 0
        for obs in observables:
            if isinstance(obs, _AllPaulis):
                specs.append(obs)
                continue
            if not isinstance(obs, Observable):
                raise TypeError("Expectation expects Pauli observables")
            terms = []
            for term in obs.terms:
                coefficient = self._register_coefficient(term.coefficient)
                terms.append((term.factors, coefficient))
            if not terms:
                raise ValueError("an observable must contain at least one term")
            specs.append(tuple(terms))
        self._specs = tuple(specs)

    def _register_coefficient(self, coefficient):
        if isinstance(coefficient, _Product):
            return (
                self._register_coefficient(coefficient.left),
                self._register_coefficient(coefficient.right),
            )
        name = f"_coefficient_{self._coefficient_index}"
        self._coefficient_index += 1
        if isinstance(coefficient, nn.Parameter):
            self.register_parameter(name, coefficient)
        elif isinstance(coefficient, torch.Tensor):
            self.register_buffer(name, coefficient)
        else:
            # Preserve authored decimal precision until the state selects a dtype.
            self.register_buffer(name, torch.tensor(coefficient, dtype=torch.float64))
        return name

    def _coefficient_value(self, spec, reference):
        if isinstance(spec, tuple):
            return self._coefficient_value(spec[0], reference) * self._coefficient_value(
                spec[1], reference
            )
        return getattr(self, spec).to(device=reference.device, dtype=reference.dtype)

    def output_dim(self, n_qubits: int) -> int:
        n_qubits = validate_n_qubits(n_qubits)
        count = 0
        for spec in self._specs:
            if isinstance(spec, _AllPaulis):
                count += n_qubits
            else:
                for factors, _ in spec:
                    validate_wires(tuple(w for w, _ in factors), n_qubits)
                count += 1
        return count

    def forward(self, state: torch.Tensor, n_qubits: int) -> torch.Tensor:
        n_qubits = validate_state(state, n_qubits)
        values = []
        for spec in self._specs:
            if isinstance(spec, _AllPaulis):
                values.extend(
                    _pauli_expectation(state, ((w, spec.axis),), n_qubits) for w in range(n_qubits)
                )
            else:
                value = None
                for factors, coefficient_spec in spec:
                    term = _pauli_expectation(state, factors, n_qubits)
                    coefficient = self._coefficient_value(coefficient_spec, term)
                    term = coefficient * term
                    value = term if value is None else value + term
                values.append(value)
        return torch.stack(values, dim=-1)


class Probabilities(nn.Module):
    """Joint or marginal probabilities in the requested wire order."""

    def __init__(self, wires=None):
        super().__init__()
        self.wires = None if wires is None else validate_wires(wires)

    def output_dim(self, n_qubits: int) -> int:
        n_qubits = validate_n_qubits(n_qubits)
        wires = (
            tuple(range(n_qubits)) if self.wires is None else validate_wires(self.wires, n_qubits)
        )
        return 2 ** len(wires)

    def forward(self, state: torch.Tensor, n_qubits: int) -> torch.Tensor:
        n_qubits = validate_state(state, n_qubits)
        wires = (
            tuple(range(n_qubits)) if self.wires is None else validate_wires(self.wires, n_qubits)
        )
        probabilities = _abs2(state)
        batch_shape = state.shape[:-1]
        batch_ndim = len(batch_shape)
        other_wires = tuple(w for w in range(n_qubits) if w not in wires)
        tensor = probabilities.reshape(*batch_shape, *((2,) * n_qubits))
        order = wires + other_wires
        tensor = tensor.permute(*range(batch_ndim), *(batch_ndim + w for w in order))
        return tensor.reshape(*batch_shape, 2 ** len(wires), 2 ** len(other_wires)).sum(dim=-1)


class State(nn.Module):
    """Return the state vector, preserving its leading batch dimensions."""

    def output_dim(self, n_qubits: int) -> int:
        return 2 ** validate_n_qubits(n_qubits)

    def forward(self, state: torch.Tensor, n_qubits: int) -> torch.Tensor:
        validate_state(state, n_qubits)
        return state
