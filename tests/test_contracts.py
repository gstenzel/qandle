"""Public PyTorch, batching, ownership, and remapping contracts."""

import copy
import math

import pytest
import torch

import qandle as q


@pytest.mark.parametrize("batch_shape", [(), (1,), (2,), (2, 1, 3)])
@pytest.mark.parametrize("n_qubits", [1, 4])
def test_leading_batch_dimensions_and_singleton_outputs_are_preserved(batch_shape, n_qubits):
    torch.manual_seed(31)
    model = q.StronglyEntanglingLayer(n_qubits, depth=2).double()
    inputs = torch.randn(*batch_shape, n_qubits, dtype=torch.float64)
    outputs = model(inputs)
    assert outputs.shape == (*batch_shape, n_qubits)
    assert outputs.dtype == torch.float64
    rows = inputs.reshape(-1, n_qubits)
    individually = torch.stack([model(row) for row in rows]).reshape(outputs.shape)
    torch.testing.assert_close(outputs, individually)


@pytest.mark.parametrize(
    "measurement, expected_features",
    [
        (q.Expectation(q.PauliZ(0)), 1),
        (q.Probabilities(wires=(0,)), 2),
        (q.State(), 4),
    ],
)
def test_measurement_outputs_preserve_batch_and_feature_axes(measurement, expected_features):
    model = q.QNN(
        embedding=q.AngleEmbedding(2),
        ansatz=q.StronglyEntangling(2, depth=1),
        measurement=measurement,
    ).double()
    result = model(torch.tensor([[0.2, 0.4]], dtype=torch.float64))
    assert result.shape == (1, expected_features)


def test_weight_remapping_is_visible_and_differentiable():
    weight = q.Weight((3,), init=torch.tensor([-0.7, 0.2, 1.1])).double()
    assert isinstance(weight.raw, torch.nn.Parameter)
    assert list(weight.parameters()) == [weight.raw]
    expected = math.pi * torch.tanh(weight.raw)
    torch.testing.assert_close(weight(), expected)
    torch.testing.assert_close(weight.effective, expected)
    gradient = torch.autograd.grad(weight().sum(), weight.raw)[0]
    torch.testing.assert_close(gradient, math.pi * (1 - torch.tanh(weight.raw).square()))


@pytest.mark.parametrize("remapping", [None, lambda weights: 0.3 * torch.sin(weights)])
def test_weight_remapping_can_be_disabled_or_overridden(remapping):
    weight = q.Weight((2,), init=torch.tensor([0.3, -0.5]), remapping=remapping).double()
    expected = weight.raw if remapping is None else remapping(weight.raw)
    torch.testing.assert_close(weight(), expected)
    assert weight().requires_grad


def test_model_inherits_owned_parameter_precision():
    ansatz = q.StronglyEntangling(2, depth=1).double()
    model = q.QNN(embedding=q.AngleEmbedding(2), ansatz=ansatz)
    inputs = torch.tensor([[0.3, -0.6]], dtype=torch.float32)
    outputs = model(inputs)
    assert outputs.dtype == torch.float64
    assert model.ansatz.raw_weights is ansatz.raw_weights


def test_checkpoint_cannot_silently_change_weight_mapping():
    original = q.StronglyEntanglingLayer(2, depth=1, remapping="tanh")
    incompatible = q.StronglyEntanglingLayer(2, depth=1, remapping=None)
    with pytest.raises(ValueError, match="(?i)remapping"):
        incompatible.load_state_dict(original.state_dict(), strict=True)


@pytest.mark.parametrize("share_weights", [False, True])
def test_reuploading_parameter_ownership_and_initial_values(share_weights):
    original = q.StronglyEntangling(2, depth=1).double()
    with torch.no_grad():
        original.raw_weights.fill_(0.42)
    repeated = q.DataReuploading(q.AngleEmbedding(2), original, 3, share_weights=share_weights)
    parameters = [ansatz.raw_weights for ansatz in repeated.ansatze]
    assert len(parameters) == 3
    for parameter in parameters:
        torch.testing.assert_close(parameter, original.raw_weights)
    assert len({id(parameter) for parameter in parameters}) == (1 if share_weights else 3)
    assert len(list(repeated.parameters())) == (1 if share_weights else 3)
    assert parameters[0] is original.raw_weights
    if not share_weights:
        with torch.no_grad():
            parameters[1].add_(0.5)
        torch.testing.assert_close(parameters[0], torch.full_like(parameters[0], 0.42))
        torch.testing.assert_close(parameters[2], torch.full_like(parameters[2], 0.42))


def test_reusing_a_block_in_sequence_keeps_parameter_identity():
    shared = q.StronglyEntangling(2, depth=1)
    repeated = q.Sequential(shared, shared)
    assert tuple(repeated.parameters()) == tuple(shared.parameters())
    independent = q.Sequential(shared, copy.deepcopy(shared))
    assert len(tuple(independent.parameters())) == 2 * len(tuple(shared.parameters()))


@pytest.mark.parametrize("repeats", [0, -1, 1.5, True])
def test_invalid_reuploading_repeat_counts_are_rejected(repeats):
    with pytest.raises((ValueError, TypeError)):
        q.DataReuploading(q.AngleEmbedding(2), q.StronglyEntangling(2, depth=1), repeats)


def test_state_preparation_cannot_silently_reset_a_reuploading_circuit():
    with pytest.raises((ValueError, TypeError), match="(?i)state|amplitude|prepar|reupload"):
        q.DataReuploading(q.AmplitudeEmbedding(2), q.StronglyEntangling(2, depth=1), 2)


def test_state_dict_round_trip_preserves_trained_model_and_input_gradients():
    def create():
        return q.QNN(
            circuit=q.DataReuploading(q.AngleEmbedding(3), q.StronglyEntangling(3, depth=2), 2),
            measurement=q.Expectation([q.PauliZ(0), q.PauliX(2)]),
        ).double()

    torch.manual_seed(5)
    original = create()
    inputs = torch.tensor([[0.2, -0.4, 0.7]], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam(original.parameters(), lr=0.01)
    optimizer.zero_grad()
    original(inputs).square().sum().backward()
    optimizer.step()

    restored = create()
    restored.load_state_dict(original.state_dict(), strict=True)
    expected = original(inputs)
    actual = restored(inputs)
    torch.testing.assert_close(actual, expected)
    expected_gradient = torch.autograd.grad(expected.sum(), inputs)[0]
    actual_gradient = torch.autograd.grad(actual.sum(), inputs)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient)


def test_primitive_angles_remain_physical_angles_and_external_gradients_survive():
    @q.circuit(n_qubits=1)
    def circuit(inputs):
        return (q.RY(2 * inputs[..., 0], wires=0),)

    model = q.QNN(circuit=circuit, measurement=q.Expectation(q.PauliZ(0))).double()
    inputs = torch.tensor([[0.8], [-0.5]], dtype=torch.float64, requires_grad=True)
    outputs = model(inputs)
    torch.testing.assert_close(outputs, torch.cos(2 * inputs))
    gradient = torch.autograd.grad(outputs.sum(), inputs)[0]
    torch.testing.assert_close(gradient, -2 * torch.sin(2 * inputs))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
def test_cuda_device_and_input_gradients_follow_standard_torch_semantics():
    model = q.StronglyEntanglingLayer(2, depth=1).double().cuda()
    inputs = torch.tensor([[0.2, -0.1]], dtype=torch.float64, device="cuda", requires_grad=True)
    result = model(inputs)
    assert result.device.type == "cuda"
    result.sum().backward()
    assert inputs.grad is not None
    assert all(parameter.grad is not None for parameter in model.parameters())
