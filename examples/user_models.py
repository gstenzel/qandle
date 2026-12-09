"""Three executable PyTorch/QML workflows; every circuit has at most four qubits."""

import torch
from torch import nn

import qandle as q


def drop_in_model():
    return nn.Sequential(
        nn.Linear(6, 4),
        q.StronglyEntanglingLayer(n_qubits=4, depth=2),
        nn.Linear(4, 2),
    )


def composed_model():
    return q.QNN(
        circuit=q.DataReuploading(
            q.AngleEmbedding(n_qubits=3, rotation="Y"),
            q.StronglyEntangling(n_qubits=3, depth=2),
            num_repeats=3,
        ),
        measurement=q.Expectation([q.PauliZ(0), q.PauliX(1) @ q.PauliZ(2)]),
    )


@q.operation(num_wires=1)
def phase_shift(theta):
    """A differentiable complex matrix, created without detaching theta."""
    zero = torch.zeros_like(
        theta, dtype=torch.complex128 if theta.dtype == torch.float64 else torch.complex64
    )
    one = torch.ones_like(zero)
    phase = torch.exp(1j * theta)
    return torch.stack(
        (torch.stack((one, zero), dim=-1), torch.stack((zero, phase), dim=-1)), dim=-2
    )


def custom_model():
    @q.circuit(n_qubits=2, weights_shape=(2,))
    def circuit(inputs, weights):
        return (
            q.RY(inputs[..., 0], wires=0),
            q.RX(inputs[..., 1], wires=1),
            phase_shift(weights[0], wires=0),
            q.CNOT(wires=(0, 1)),
            q.RY(weights[1], wires=1),
        )

    return q.QNN(circuit=circuit, measurement=q.Expectation([q.PauliX(0), q.PauliZ(1)]))


def main():
    torch.manual_seed(7)
    for name, model, input_features in (
        ("drop-in", drop_in_model(), 6),
        ("composition", composed_model(), 3),
        ("custom operations", custom_model(), 2),
    ):
        model = model.double()
        inputs = torch.randn(5, input_features, dtype=torch.float64, requires_grad=True)
        output = model(inputs)
        output.square().mean().backward()
        assert output.shape == (5, 2)
        assert inputs.grad is not None and torch.isfinite(inputs.grad).all()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        print(f"{name}: {tuple(inputs.shape)} -> {tuple(output.shape)}, gradients verified")


if __name__ == "__main__":
    main()
