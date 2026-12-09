"""Small independent local-operator/measurement oracles, at most four qubits."""

import pennylane as qml
import pytest
import torch

from qandle import functional as f
from qandle import operations as ops
from qandle.observables import Expectation, PauliX, PauliY, PauliZ, Probabilities


def random_state(n_qubits, batch_shape=()):
    generator = torch.Generator().manual_seed(74 + n_qubits)
    real = torch.randn(*batch_shape, 2**n_qubits, generator=generator, dtype=torch.float64)
    imag = torch.randn(*batch_shape, 2**n_qubits, generator=generator, dtype=torch.float64)
    state = torch.complex(real, imag)
    return state / state.norm(dim=-1, keepdim=True)


@pytest.mark.parametrize("n_qubits", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "gate,reference",
    [(ops.H, qml.Hadamard), (ops.X, qml.PauliX), (ops.Y, qml.PauliY), (ops.Z, qml.PauliZ)],
)
def test_fixed_local_gates_match_pennylane(n_qubits, gate, reference):
    state = random_state(n_qubits, (2,))
    wire = n_qubits - 1
    operation = gate(wire)
    actual = f.apply_matrix(state, operation.matrix, operation.wires, n_qubits)
    oracle = qml.matrix(reference(wires=wire), wire_order=range(n_qubits))
    oracle = torch.as_tensor(oracle, dtype=torch.complex128)
    expected = state @ oracle.T
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("n_qubits", [1, 2, 3, 4])
@pytest.mark.parametrize("gate,reference", [(ops.RX, qml.RX), (ops.RY, qml.RY), (ops.RZ, qml.RZ)])
def test_rotation_batches_and_angle_gradients_match_pennylane(n_qubits, gate, reference):
    state = random_state(n_qubits, (2,)).requires_grad_()
    theta = torch.tensor([0.29, -0.43], dtype=torch.float64, requires_grad=True)
    wire = n_qubits - 1
    operation = gate(theta, wire)
    actual = f.apply_matrix(state, operation.matrix, operation.wires, n_qubits)
    oracle = qml.matrix(reference(theta, wires=wire), wire_order=range(n_qubits))
    expected = torch.einsum("bij,bj->bi", oracle.to(torch.complex128), state)
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
    projection = random_state(n_qubits, (2,)).conj()
    actual_grads = torch.autograd.grad((projection * actual).real.sum(), (theta, state))
    expected_grads = torch.autograd.grad((projection * expected).real.sum(), (theta, state))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad, atol=2e-12, rtol=2e-12)


@pytest.mark.parametrize("n_qubits", [2, 3, 4])
@pytest.mark.parametrize(
    "gate,reference", [(ops.CNOT, qml.CNOT), (ops.CZ, qml.CZ), (ops.SWAP, qml.SWAP)]
)
def test_two_wire_gates_respect_reversed_wire_order(n_qubits, gate, reference):
    state = random_state(n_qubits)
    wires = (n_qubits - 1, 0)
    operation = gate(wires)
    actual = f.apply_matrix(state, operation.matrix, wires, n_qubits)
    oracle = torch.as_tensor(
        qml.matrix(reference(wires=wires), wire_order=range(n_qubits)), dtype=state.dtype
    )
    torch.testing.assert_close(actual, oracle @ state, atol=2e-12, rtol=2e-12)


def test_adjoint_and_multiple_controls_preserve_gradients():
    theta = torch.tensor(0.391, dtype=torch.float64, requires_grad=True)
    state = random_state(4, (1, 2))
    operation = ops.adjoint(ops.controlled(ops.RY(theta, 1), controls=(3, 0)))
    actual = f.apply_matrix(state, operation.matrix, operation.wires, 4)
    reference = qml.adjoint(qml.ctrl(qml.RY(theta, wires=1), control=(3, 0)))
    oracle = qml.matrix(reference, wire_order=range(4)).to(state.dtype)
    expected = state @ oracle.T
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)
    (actual_grad,) = torch.autograd.grad(actual.real.sum(), theta)
    (expected_grad,) = torch.autograd.grad(expected.real.sum(), theta)
    torch.testing.assert_close(actual_grad, expected_grad, atol=2e-12, rtol=2e-12)


def test_pauli_hamiltonian_and_permuted_marginals_match_pennylane():
    state = random_state(4)
    measurement = Expectation(
        [
            0.7 * (PauliX(3) @ PauliY(0)) - 0.31 * PauliZ(2),
            PauliY(3) @ PauliY(1),
            PauliZ(0) @ PauliZ(2),
        ]
    )
    references = (
        0.7 * (qml.PauliX(3) @ qml.PauliY(0)) - 0.31 * qml.PauliZ(2),
        qml.PauliY(3) @ qml.PauliY(1),
        qml.PauliZ(0) @ qml.PauliZ(2),
    )
    expected = []
    for reference in references:
        matrix = torch.as_tensor(qml.matrix(reference, wire_order=range(4)), dtype=state.dtype)
        expected.append(torch.vdot(state, matrix @ state).real)
    torch.testing.assert_close(measurement(state, 4), torch.stack(expected), atol=2e-12, rtol=2e-12)

    @qml.qnode(qml.device("default.qubit", wires=4), interface="torch")
    def oracle():
        qml.StatePrep(state, wires=range(4))
        return qml.probs(wires=(3, 0))

    torch.testing.assert_close(Probabilities((3, 0))(state, 4), oracle(), atol=2e-12, rtol=2e-12)


def test_learned_observable_coefficients_are_owned_and_recomputed():
    coefficient = torch.nn.Parameter(torch.tensor(0.37, dtype=torch.float64))
    measurement = Expectation(0.7 * (coefficient * PauliZ(0)) + coefficient * PauliZ(1))
    assert tuple(measurement.parameters()) == (coefficient,)
    state = f.zero_state(2, dtype=torch.float64)
    optimizer = torch.optim.SGD(measurement.parameters(), lr=0.1)
    for _ in range(2):
        optimizer.zero_grad()
        measurement(state, 2).sum().backward()
        torch.testing.assert_close(coefficient.grad, torch.tensor(1.7, dtype=torch.float64))
        optimizer.step()


def test_execution_precision_is_selected_by_state():
    for dtype, expected_dtype in [
        (torch.float32, torch.complex64),
        (torch.float64, torch.complex128),
    ]:
        state = f.zero_state(1, dtype=dtype)
        gate = ops.H(0)
        actual = f.apply_matrix(state, gate.matrix, gate.wires, 1)
        assert actual.dtype == expected_dtype
        expected = torch.ones(2, dtype=torch.float64) / (2**0.5)
        torch.testing.assert_close(actual, expected.to(expected_dtype), atol=0, rtol=0)


@pytest.mark.parametrize("gate,reference", [(ops.RX, qml.RX), (ops.RY, qml.RY), (ops.RZ, qml.RZ)])
def test_python_angle_constants_preserve_double_precision(gate, reference):
    state = random_state(1)
    operation = gate(0.391, 0)
    actual = f.apply_matrix(state, operation.matrix, operation.wires, 1)
    theta = torch.tensor(0.391, dtype=torch.float64)
    expected = qml.matrix(reference(theta, wires=0)).to(state.dtype) @ state
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-12)


def test_invalid_local_wires_and_batches_raise_clear_errors():
    with pytest.raises(ValueError, match="unique"):
        ops.CNOT((0, 0))
    with pytest.raises(ValueError, match="disjoint"):
        ops.controlled(ops.X(0), controls=0)
    with pytest.raises(ValueError, match="outside"):
        f.apply_matrix(f.zero_state(2), ops.X(2).matrix, 2, 2)
    with pytest.raises(ValueError, match="broadcast"):
        f.apply_matrix(f.zero_state(1, (2,)), ops.RX(torch.ones(3), 0).matrix, 0, 1)
