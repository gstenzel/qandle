"""Tiny, independent PennyLane oracles for the three public QML workflows.

Every oracle uses at most four qubits.  References use PennyLane gates and
explicit remapping formulas, never Qandle-generated matrices or mapped weights.
"""

import math

import pennylane as qml
import pytest
import torch
from torch import nn

import qandle as q


def _map(raw, remapping):
    if remapping == "tanh":
        return math.pi * torch.tanh(raw)
    if remapping is None:
        return raw
    return remapping(raw)


def _initialize(model):
    """Different deterministic values for each owned parameter tensor."""
    model.double()
    with torch.no_grad():
        for i, parameter in enumerate(model.parameters()):
            parameter.copy_(
                torch.linspace(-0.49 + 0.07 * i, 0.61 + 0.03 * i, parameter.numel())
                .reshape(parameter.shape)
                .to(parameter)
            )
    return model


def _reference_batch(qnode, inputs, parameters):
    rows = inputs.reshape(-1, inputs.shape[-1])
    outputs = [qnode(row, *parameters) for row in rows]
    outputs = [torch.stack(out) if isinstance(out, (list, tuple)) else out for out in outputs]
    return torch.stack(outputs).reshape(*inputs.shape[:-1], *outputs[0].shape)


def _loss(outputs):
    coefficients = torch.linspace(0.13, 0.91, outputs.numel(), dtype=torch.float64)
    coefficients = coefficients.reshape(outputs.shape).to(outputs.device)
    value = (outputs.real * coefficients).sum()
    if outputs.is_complex():
        value = value + (outputs.imag * coefficients.flip(-1)).sum()
    return value


def _check_vjp(model, inputs, qnode, parameters=None):
    """Check outputs and one nonuniform VJP for inputs and every raw weight."""
    inputs = inputs.detach().clone().requires_grad_()
    reference_inputs = inputs.detach().clone().requires_grad_()
    parameters = tuple(model.parameters()) if parameters is None else tuple(parameters)
    reference_parameters = tuple(p.detach().clone().requires_grad_() for p in parameters)
    actual = model(inputs)
    expected = _reference_batch(qnode, reference_inputs, reference_parameters)
    assert actual.shape == expected.shape
    torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-11)
    actual_gradients = torch.autograd.grad(_loss(actual), (inputs, *parameters))
    reference_gradients = torch.autograd.grad(
        _loss(expected), (reference_inputs, *reference_parameters)
    )
    for actual_gradient, reference_gradient in zip(
        actual_gradients, reference_gradients, strict=True
    ):
        torch.testing.assert_close(actual_gradient, reference_gradient, rtol=3e-9, atol=3e-10)


@pytest.mark.parametrize("n_qubits", [1, 2, 3, 4])
@pytest.mark.parametrize("remapping", ["tanh", None])
def test_drop_in_layer_matches_pennylane_outputs_and_gradients(n_qubits, remapping):
    model = _initialize(q.StronglyEntanglingLayer(n_qubits, depth=2, remapping=remapping))

    @qml.qnode(qml.device("default.qubit", wires=n_qubits), interface="torch")
    def reference(inputs, raw_weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qml.StronglyEntanglingLayers(_map(raw_weights, remapping), wires=range(n_qubits))
        return tuple(qml.expval(qml.PauliZ(wire)) for wire in range(n_qubits))

    inputs = torch.linspace(-0.7, 0.8, 2 * n_qubits, dtype=torch.float64).reshape(2, n_qubits)
    _check_vjp(model, inputs, reference)


def test_complete_classical_quantum_model_matches_pennylane():
    """The shortcut really works between ordinary classical torch modules."""
    model = _initialize(
        nn.Sequential(nn.Linear(3, 2), q.StronglyEntanglingLayer(2, depth=2), nn.Linear(2, 1))
    )

    @qml.qnode(qml.device("default.qubit", wires=2), interface="torch")
    def quantum(inputs, raw_weights):
        qml.AngleEmbedding(inputs, wires=(0, 1), rotation="Y")
        qml.StronglyEntanglingLayers(math.pi * torch.tanh(raw_weights), wires=(0, 1))
        return qml.expval(qml.PauliZ(0)), qml.expval(qml.PauliZ(1))

    def reference(inputs, pre_weight, pre_bias, raw_weights, post_weight, post_bias):
        embedded = torch.nn.functional.linear(inputs, pre_weight, pre_bias)
        values = torch.stack(quantum(embedded, raw_weights))
        return torch.nn.functional.linear(values, post_weight, post_bias)

    inputs = torch.tensor([[0.2, -0.5, 0.7], [-0.3, 0.1, 0.4]], dtype=torch.float64)
    _check_vjp(model, inputs, reference)


@pytest.mark.parametrize("remapping", ["tanh", None, lambda weights: 0.7 * torch.sin(weights)])
def test_composed_embeddings_ansatze_and_observables_match_pennylane(remapping):
    model = _initialize(
        q.QNN(
            embedding=q.AngleEmbedding(4, rotation="X"),
            ansatz=q.Sequential(
                q.StronglyEntangling(4, depth=1, remapping=remapping),
                q.StronglyEntangling(4, depth=2, remapping=remapping),
            ),
            measurement=q.Expectation([q.PauliX(0), q.PauliZ(3), q.PauliY(1) @ q.PauliZ(2)]),
        )
    )

    @qml.qnode(qml.device("default.qubit", wires=4), interface="torch")
    def reference(inputs, first_weights, second_weights):
        qml.AngleEmbedding(inputs, wires=range(4), rotation="X")
        qml.StronglyEntanglingLayers(_map(first_weights, remapping), wires=range(4))
        qml.StronglyEntanglingLayers(_map(second_weights, remapping), wires=range(4))
        return (
            qml.expval(qml.PauliX(0)),
            qml.expval(qml.PauliZ(3)),
            qml.expval(qml.PauliY(1) @ qml.PauliZ(2)),
        )

    inputs = torch.linspace(-0.8, 0.4, 8, dtype=torch.float64).reshape(2, 4)
    _check_vjp(model, inputs, reference)


@pytest.mark.parametrize("share_weights", [False, True])
@pytest.mark.parametrize("n_qubits", [1, 3])
def test_data_reuploading_matches_pennylane_outputs_and_gradients(n_qubits, share_weights):
    repeated = q.DataReuploading(
        q.AngleEmbedding(n_qubits, rotation="Y"),
        q.StronglyEntangling(n_qubits, depth=1),
        3,
        share_weights=share_weights,
    )
    model = _initialize(q.QNN(circuit=repeated, measurement=q.Expectation(q.PauliZ.all())))

    @qml.qnode(qml.device("default.qubit", wires=n_qubits), interface="torch")
    def reference(inputs, *weights):
        for repeat in range(3):
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            raw_weights = weights[0] if share_weights else weights[repeat]
            qml.StronglyEntanglingLayers(math.pi * torch.tanh(raw_weights), wires=range(n_qubits))
        return tuple(qml.expval(qml.PauliZ(wire)) for wire in range(n_qubits))

    inputs = torch.linspace(-0.4, 0.8, 2 * n_qubits, dtype=torch.float64).reshape(2, n_qubits)
    _check_vjp(model, inputs, reference)


def test_custom_matrix_and_decomposition_gates_match_pennylane():
    @q.operation(num_wires=1)
    def custom_euler(theta, phi):
        # RY(theta) @ PhaseShift(phi): complex and nonsymmetric, so a hidden
        # transpose/conjugation convention cannot accidentally pass this test.
        cosine, sine = torch.cos(theta / 2), torch.sin(theta / 2)
        phase = torch.exp(1j * phi)
        return torch.stack(
            (
                torch.stack((cosine + 0j, -sine * phase), dim=-1),
                torch.stack((sine + 0j, cosine * phase), dim=-1),
            ),
            dim=-2,
        )

    @q.decomposition(num_wires=2)
    def custom_zz(theta, *, wires):
        control, target = wires
        return (
            q.CNOT(wires=(control, target)),
            q.RZ(theta, wires=target),
            q.CNOT(wires=(control, target)),
        )

    class CustomAnsatz(q.Block):
        def __init__(self):
            super().__init__(2)
            self.weight = q.Weight((2,), init=torch.tensor([-0.2, 0.3]))

        def operations(self, inputs):
            theta = self.weight()
            return (
                q.RY(inputs[..., 0], wires=0),
                q.H(wires=1),
                custom_euler(theta[0] + inputs[..., 1], 0.6 * theta[1], wires=0),
                custom_zz(theta[1], wires=(1, 0)),
            )

    model = _initialize(
        q.QNN(
            circuit=CustomAnsatz(),
            measurement=q.Expectation([q.PauliX(0), q.PauliY(1), q.PauliZ(0) @ q.PauliX(1)]),
        )
    )

    @qml.qnode(qml.device("default.qubit", wires=2), interface="torch")
    def reference(inputs, raw_weights):
        theta = math.pi * torch.tanh(raw_weights)
        qml.RY(inputs[0], wires=0)
        qml.Hadamard(wires=1)
        qml.PhaseShift(0.6 * theta[1], wires=0)
        qml.RY(theta[0] + inputs[1], wires=0)
        qml.IsingZZ(theta[1], wires=(1, 0))
        return (
            qml.expval(qml.PauliX(0)),
            qml.expval(qml.PauliY(1)),
            qml.expval(qml.PauliZ(0) @ qml.PauliX(1)),
        )

    inputs = torch.tensor([[0.4, -0.7], [-0.3, 0.6]], dtype=torch.float64)
    _check_vjp(model, inputs, reference)


@pytest.mark.parametrize("remapping", ["tanh", None])
def test_decorated_circuit_matches_pennylane(remapping):
    @q.circuit(n_qubits=3, weights_shape=(2,), remapping=remapping)
    def circuit(inputs, weights):
        return (
            q.RX(inputs[..., 0], wires=2),
            q.RY(inputs[..., 1] + weights[0], wires=0),
            q.CNOT(wires=(0, 2)),
            q.RZ(weights[1], wires=2),
            q.H(wires=2),
            q.H(wires=1),
        )

    model = _initialize(q.QNN(circuit=circuit, measurement=q.Probabilities(wires=(2, 0))))

    @qml.qnode(qml.device("default.qubit", wires=3), interface="torch")
    def reference(inputs, raw_weights):
        theta = _map(raw_weights, remapping)
        qml.RX(inputs[0], wires=2)
        qml.RY(inputs[1] + theta[0], wires=0)
        qml.CNOT(wires=(0, 2))
        qml.RZ(theta[1], wires=2)
        qml.Hadamard(wires=2)
        qml.Hadamard(wires=1)
        return qml.probs(wires=(2, 0))

    inputs = torch.tensor([[0.2, 0.7], [-0.6, 0.3]], dtype=torch.float64)
    _check_vjp(model, inputs, reference)


def test_amplitude_preparation_and_state_readout_match_pennylane():
    # PennyLane converts scalar padding through its default torch dtype before
    # promotion. A binary-exact value keeps the oracle independent of rounding.
    model = _initialize(
        q.QNN(
            embedding=q.AmplitudeEmbedding(3, normalize=True, pad_with=0.125),
            ansatz=q.StronglyEntangling(3, depth=1),
            measurement=q.State(),
        )
    )

    @qml.qnode(qml.device("default.qubit", wires=3), interface="torch")
    def reference(inputs, raw_weights):
        qml.AmplitudeEmbedding(inputs, wires=range(3), normalize=True, pad_with=0.125)
        qml.StronglyEntanglingLayers(math.pi * torch.tanh(raw_weights), wires=range(3))
        return qml.state()

    inputs = torch.tensor(
        [[0.2, -0.5, 0.7, 0.1, 0.4, -0.8], [-0.3, 0.1, 0.6, -0.4, 0.2, 0.9]],
        dtype=torch.float64,
    )
    _check_vjp(model, inputs, reference)


@pytest.mark.parametrize("n_qubits", [1, 2, 3, 4])
def test_basic_entangler_matches_pennylane(n_qubits):
    model = _initialize(
        q.QNN(
            embedding=q.AngleEmbedding(n_qubits),
            ansatz=q.BasicEntangler(n_qubits, depth=2),
        )
    )

    @qml.qnode(qml.device("default.qubit", wires=n_qubits), interface="torch")
    def reference(inputs, raw_weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
        qml.BasicEntanglerLayers(math.pi * torch.tanh(raw_weights), wires=range(n_qubits))
        return tuple(qml.expval(qml.PauliZ(wire)) for wire in range(n_qubits))

    inputs = torch.linspace(-0.2, 0.7, n_qubits, dtype=torch.float64)
    _check_vjp(model, inputs, reference)


def test_sparse_ordered_wires_and_hamiltonian_readout_match_pennylane():
    model = _initialize(
        q.QNN(
            embedding=q.AngleEmbedding(4, wires=(3, 0), rotation="Y"),
            ansatz=q.StronglyEntangling(4, wires=(3, 0), depth=2),
            measurement=q.Expectation(
                [0.7 * q.PauliZ(3) - 0.2 * (q.PauliX(0) @ q.PauliY(3)), q.PauliZ(2)]
            ),
        )
    )

    @qml.qnode(qml.device("default.qubit", wires=4), interface="torch")
    def reference(inputs, raw_weights):
        qml.AngleEmbedding(inputs, wires=(3, 0), rotation="Y")
        qml.StronglyEntanglingLayers(math.pi * torch.tanh(raw_weights), wires=(3, 0))
        return (
            qml.expval(0.7 * qml.PauliZ(3) - 0.2 * (qml.PauliX(0) @ qml.PauliY(3))),
            qml.expval(qml.PauliZ(2)),
        )

    inputs = torch.tensor([[0.3, -0.5], [0.7, 0.2]], dtype=torch.float64)
    _check_vjp(model, inputs, reference)
