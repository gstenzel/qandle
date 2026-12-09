"""Regression checks for real PyTorch model composition and lifecycle."""

import torch
from torch import nn

import qandle as q


def test_fixed_precision_constants_do_not_promote_a_float_model():
    quantum = q.QNN(circuit=q.Circuit(q.H(0), q.StronglyEntangling(2, depth=1)))
    inputs = torch.randn(2, 2)
    assert quantum(inputs).dtype == torch.float32
    nn.Sequential(quantum, nn.Linear(2, 1))(inputs).sum().backward()


def test_integer_buffers_do_not_set_quantum_precision():
    class ScaledEmbedding(q.Block):
        def __init__(self):
            super().__init__(1)
            self.register_buffer("scale", torch.tensor(2))

        def operations(self, inputs):
            return q.RY(self.scale * inputs[..., 0], wires=0)

    model = q.QNN(circuit=ScaledEmbedding())
    inputs = torch.tensor([[0.3], [0.7]])
    torch.testing.assert_close(model(inputs), torch.cos(2 * inputs))


def test_independent_repeats_preserve_internal_parameter_sharing():
    shared = q.StronglyEntangling(1, depth=1)
    repeated = q.DataReuploading(shared, shared, 3)
    for embedding, ansatz in zip(repeated.embeddings, repeated.ansatze, strict=True):
        assert embedding is ansatz
    assert len(tuple(repeated.parameters())) == 3


def test_assigning_checkpoint_updates_execution_precision():
    source = q.StronglyEntanglingLayer(2, depth=1).double()
    restored = q.StronglyEntanglingLayer(2, depth=1)
    restored.load_state_dict(source.state_dict(), assign=True)
    inputs = torch.tensor([[0.3, -0.5]])
    result = restored(inputs)
    assert result.dtype == torch.float64
    torch.testing.assert_close(result, source(inputs))


def test_parameter_free_double_model_preserves_constant_precision():
    model = q.QNN(circuit=q.Circuit(q.H(0)).double(), measurement=q.State())
    actual = model()
    expected = torch.ones(2, dtype=torch.complex128) / 2**0.5
    torch.testing.assert_close(actual, expected, rtol=2e-15, atol=2e-15)


def test_hybrid_autocast_preserves_classical_and_quantum_gradients():
    model = nn.Sequential(nn.Linear(3, 2), q.StronglyEntanglingLayer(2, depth=1), nn.Linear(2, 1))
    inputs = torch.randn(4, 3, requires_grad=True)
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        loss = model(inputs).float().square().mean()
    loss.backward()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
    for parameter in model.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_scalar_weight_supports_custom_gate_parameters():
    scalar = q.Weight((), init=0.3).double()
    torch.testing.assert_close(scalar(), torch.pi * torch.tanh(scalar.raw))
    scalar().backward()
    assert scalar.raw.grad is not None
