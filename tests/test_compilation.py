"""The same public models train under full-graph PyTorch compilation.

No alternate/eager compiler backend is selected: this exercises default Inductor
and catches stale mapped weights as well as detached gradients after compilation.
"""

from copy import deepcopy

import pytest
import torch

import qandle as q


def _drop_in():
    return q.StronglyEntanglingLayer(2, depth=1)


def _composition():
    return q.QNN(
        circuit=q.DataReuploading(q.AngleEmbedding(2), q.StronglyEntangling(2, depth=1), 2),
        measurement=q.Expectation([q.PauliX(0), q.PauliY(0) @ q.PauliZ(1)]),
    )


def _custom():
    @q.operation(num_wires=1)
    def phase(angle):
        one = torch.ones_like(angle)
        zero = torch.zeros_like(angle)
        diagonal = torch.complex(torch.cos(angle), torch.sin(angle))
        return torch.stack((torch.stack((one + 0j, zero + 0j)), torch.stack((zero + 0j, diagonal))))

    @q.circuit(2, weights_shape=(2,))
    def custom(inputs, weights):
        return (
            q.RY(inputs[..., 0], wires=0),
            q.RX(inputs[..., 1], wires=1),
            q.controlled(phase(weights[0], wires=1), controls=0),
            q.RY(weights[1], wires=0),
        )

    return q.QNN(circuit=custom, measurement=q.Expectation(q.PauliX.all()))


@pytest.mark.parametrize("create_model", [_drop_in, _composition, _custom])
def test_fullgraph_compiled_training_matches_eager_across_optimizer_steps(create_model):
    torch.manual_seed(7)
    model = create_model().double()
    eager = deepcopy(model)
    compiled = torch.compile(model, fullgraph=True)
    assert tuple(compiled.parameters()) == tuple(model.parameters())
    optimizer = torch.optim.SGD(model.parameters(), lr=0.07)
    reference_optimizer = torch.optim.SGD(eager.parameters(), lr=0.07)

    for step in range(2):
        inputs = torch.tensor([[0.3, -0.5], [0.7, 0.2]], dtype=torch.float64) + step * 0.1
        inputs.requires_grad_()
        reference_inputs = inputs.detach().clone().requires_grad_()
        optimizer.zero_grad()
        reference_optimizer.zero_grad()
        actual = compiled(inputs)
        expected = eager(reference_inputs)
        torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-11)
        coefficients = torch.tensor([[0.3, -0.6], [0.8, 0.2]], dtype=torch.float64)
        (actual * coefficients).sum().backward()
        (expected * coefficients).sum().backward()
        torch.testing.assert_close(inputs.grad, reference_inputs.grad, rtol=3e-9, atol=3e-10)
        for parameter, reference in zip(model.parameters(), eager.parameters(), strict=True):
            torch.testing.assert_close(parameter.grad, reference.grad, rtol=3e-9, atol=3e-10)
        optimizer.step()
        reference_optimizer.step()
