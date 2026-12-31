"""Toffoli truth-table and independent PennyLane checks on at most four qubits."""

import pennylane as qml
import pytest
import torch

import qandle as q


def test_toffoli_truth_table_and_ccx_alias():
    assert q.CCX is q.Toffoli
    operation = q.Toffoli(wires=(0, 1, 2))
    states = torch.eye(8, dtype=torch.complex128)
    actual = q.functional.apply_matrix(states, operation.matrix, operation.wires, 3)
    # All basis states are unchanged except |110> <-> |111>.
    expected = states[[0, 1, 2, 3, 4, 5, 7, 6]]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert operation.matrix.shape == (8, 8)
    assert operation.name == "Toffoli"
    torch.testing.assert_close(
        q.functional.apply_matrix(actual, operation.matrix, operation.wires, 3),
        states,
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("n_qubits,wires", [(3, (2, 0, 1)), (4, (3, 1, 0)), (4, (2, 0, 3))])
def test_toffoli_complex_batches_and_state_gradients_match_pennylane(n_qubits, wires):
    generator = torch.Generator().manual_seed(41)
    state = torch.randn(2, 1, 2**n_qubits, generator=generator, dtype=torch.complex128)
    state = (state / state.norm(dim=-1, keepdim=True)).requires_grad_()
    operation = q.Toffoli(wires)
    actual = q.functional.apply_matrix(state, operation.matrix, operation.wires, n_qubits)
    oracle = torch.as_tensor(
        qml.matrix(qml.Toffoli(wires=wires), wire_order=range(n_qubits)), dtype=state.dtype
    )
    expected = state @ oracle.T
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    projection = torch.randn(state.shape, generator=generator, dtype=state.dtype)
    actual_gradient = torch.autograd.grad((actual * projection).real.sum(), state)[0]
    expected_gradient = torch.autograd.grad((expected * projection).real.sum(), state)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=0, atol=0)


@pytest.mark.parametrize("n_qubits,wires", [(3, (0, 1, 2)), (4, (3, 0, 2))])
def test_toffoli_qnn_outputs_input_and_weight_gradients_match_pennylane(n_qubits, wires):
    control0, control1, target = wires

    @q.circuit(n_qubits, weights_shape=(3,))
    def circuit(inputs, weights):
        return (
            q.RY(inputs[..., 0], control0),
            q.RY(inputs[..., 1], control1),
            q.RX(inputs[..., 2], target),
            q.RZ(weights[0], control0),
            q.RY(weights[1], target),
            q.Toffoli(wires),
            q.RX(weights[2], target),
        )

    model = q.QNN(
        circuit=circuit,
        measurement=q.Expectation([q.PauliX(control0), q.PauliY(target), q.PauliZ(target)]),
    ).double()
    with torch.no_grad():
        circuit.raw_weights.copy_(torch.tensor([-0.22, 0.31, 0.14], dtype=torch.float64))
    inputs = torch.tensor([[0.7, -0.5, 0.3], [0.2, 0.9, -0.4]], dtype=torch.float64)
    inputs.requires_grad_()
    reference_inputs = inputs.detach().clone().requires_grad_()
    reference_weights = circuit.raw_weights.detach().clone().requires_grad_()

    @qml.qnode(qml.device("default.qubit", wires=n_qubits), interface="torch")
    def reference(features, raw_weights):
        weights = torch.pi * torch.tanh(raw_weights)
        qml.RY(features[0], wires=control0)
        qml.RY(features[1], wires=control1)
        qml.RX(features[2], wires=target)
        qml.RZ(weights[0], wires=control0)
        qml.RY(weights[1], wires=target)
        qml.Toffoli(wires=wires)
        qml.RX(weights[2], wires=target)
        return (
            qml.expval(qml.PauliX(control0)),
            qml.expval(qml.PauliY(target)),
            qml.expval(qml.PauliZ(target)),
        )

    actual = model(inputs)
    expected = torch.stack(
        [torch.stack(reference(row, reference_weights)) for row in reference_inputs]
    )
    torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-11)
    coefficients = torch.tensor([[0.3, -0.5, 0.8], [-0.2, 0.6, 0.4]], dtype=torch.float64)
    actual_gradients = torch.autograd.grad(
        (actual * coefficients).sum(), (inputs, circuit.raw_weights)
    )
    expected_gradients = torch.autograd.grad(
        (expected * coefficients).sum(), (reference_inputs, reference_weights)
    )
    for actual_gradient, expected_gradient in zip(
        actual_gradients, expected_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, expected_gradient, rtol=3e-9, atol=3e-10)


@pytest.mark.parametrize("wires", [(0, 1), (0, 1, 2, 3), (0, 0, 1), (0, 1, -1), (0, 1, True)])
def test_toffoli_rejects_invalid_wires(wires):
    with pytest.raises((ValueError, TypeError)):
        q.Toffoli(wires)
