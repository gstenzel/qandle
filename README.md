# Qandle

Qandle lets you put quantum circuits inside PyTorch models. A circuit is an ordinary
`nn.Module`: it takes a batch of features, returns a batch of measurements, and trains
together with the classical layers around it. Version 1.0 has a new simulation core and is faster
than ever.

```bash
pip install qandle
```

You need Python 3.12 or later. PyTorch is the only dependency.

```python
import torch
from torch import nn
import qandle as q

model = nn.Sequential(
    nn.Linear(32, 4),
    q.StronglyEntanglingLayer(n_qubits=4, depth=2),
    nn.Linear(4, 2),
)

output = model(torch.randn(16, 32))  # (16, 2)
output.square().mean().backward()
```

`StronglyEntanglingLayer` encodes one feature per qubit as a rotation angle, applies a
trainable entangling circuit, and returns one Pauli-Z expectation value per qubit. If that is all
you need, you can stop reading here and treat it like any other layer.

The full documentation is at [gstenzel.github.io/qandle](https://gstenzel.github.io/qandle/).

## Building your own model

When you want to choose the parts yourself, a `QNN` combines an embedding, an ansatz, and a
measurement. Observables can be multiplied and added, so you can measure correlations between
qubits as well as single ones:

```python
model = q.QNN(
    embedding=q.AngleEmbedding(n_qubits=3, rotation="Y"),
    ansatz=q.StronglyEntangling(n_qubits=3, depth=2),
    measurement=q.Expectation([q.PauliZ(0), q.PauliX(1) @ q.PauliZ(2)]),
)

output = model(torch.randn(16, 3))  # (16, 2)
```

Blocks can also be chained with `q.Sequential` or repeated. Data reuploading, where the input is
encoded again before each round of trainable gates, looks like this:

```python
model = q.QNN(
    circuit=q.DataReuploading(
        q.AngleEmbedding(n_qubits=3),
        q.StronglyEntangling(n_qubits=3, depth=2),
        num_repeats=3,
    ),
    measurement=q.Expectation(q.PauliZ.all()),
)
```

Each repeat gets its own weights unless you pass `share_weights=True`. The
[composition guide](https://gstenzel.github.io/qandle/composition.html) covers the other blocks
and measurements.

## Writing a circuit gate by gate

For anything the building blocks don't cover, write a function that returns gates. The decorator
creates the trainable weights and turns the function into a block:

```python
@q.circuit(n_qubits=2, weights_shape=(2,))
def custom(inputs, weights):
    return (
        q.RY(inputs[..., 0], wires=0),
        q.RX(inputs[..., 1], wires=1),
        q.RZ(weights[0], wires=0),
        q.CNOT(wires=(0, 1)),
        q.RY(weights[1], wires=1),
    )


model = q.QNN(circuit=custom, measurement=q.Expectation([q.PauliX(0), q.PauliZ(1)]))
```

You can define new gates too, either from a matrix or from existing gates, and they stay
differentiable. The
[guide to custom operations](https://gstenzel.github.io/qandle/custom-operations.html) shows how.

## Weights and angles

Rotation angles are periodic, while optimizers work with unbounded numbers. By default, Qandle
therefore trains a raw weight and uses `pi * tanh(raw)` as the angle. This idea comes from
[Kölle et al., "Improving Convergence for Quantum Variational Classifiers using Weight
Re-Mapping"](https://arxiv.org/abs/2212.14807). You can inspect both values, choose another
function, or turn the mapping off:

```python
ansatz = q.StronglyEntangling(n_qubits=3, depth=2)
ansatz.raw_weights        # what the optimizer updates
ansatz.effective_weights  # the angles the gates receive

q.StronglyEntangling(n_qubits=3, depth=2, remapping=torch.sin)
q.StronglyEntangling(n_qubits=3, depth=2, remapping=None)
```

Only trainable weights are mapped. Input features and angles you pass to a gate yourself are used
as they are. More on this, including checkpoints and precision, is in
[weights and training](https://gstenzel.github.io/qandle/weights-and-training.html).

## What to expect from the simulation

Qandle simulates the exact state vector and computes gradients with PyTorch autograd. Gates are
applied directly to the qubits they act on, so no matrix for the whole register is ever built.
The state itself still doubles in size with every qubit. Hardware backends and sampling with a
finite number of shots are not included.

All leading dimensions of the input are treated as batch dimensions and preserved. Wire 0 is the
most significant bit, as in PennyLane. Moving a model with `.to(device)`, switching to
`.double()`, saving a `state_dict()`, and `torch.compile` work as usual.

## Performance

Qandle 1.0 is several times faster than 0.1. It also beat PennyLane's `default.qubit` in all 40
configurations we ran on an RTX 3090:

| Qandle 1.0 | Median speedup | Range |
|---|---|---|
| with `torch.compile` | 1.8× | 1.4× to 2.4× |
| without compilation | 1.5× | 1.2× to 2.4× |

The configurations cover 4 to 14 qubits, batch sizes 1 and 32, and one or four entangling layers,
each with and without the backward pass. Both libraries ran at single precision with PyTorch 2.15,
against PennyLane 0.45.1. Compilation time is not included.

You can measure your own circuits and hardware with the included `qandle-benchmark` command. The
[benchmarking guide](https://gstenzel.github.io/qandle/benchmarking.html) explains how.

## Coming from 0.x

Version 1.0 has a new API and a new simulation core. Models written for 0.x need to be ported, and
the [migration guide](https://gstenzel.github.io/qandle/migration.html) lists what replaces what.

## Contributing

The tests check outputs and gradients against PennyLane on small circuits. To run them from a
checkout:

```bash
pip install -e '.[dev]'
pytest
```

[CONTRIBUTING.md](https://github.com/gstenzel/qandle/blob/main/CONTRIBUTING.md) explains the
architecture and the remaining checks. Bug reports and questions are welcome in the
[issues](https://github.com/gstenzel/qandle/issues).

## Citation

If you use Qandle in your research, please cite the
[original paper](https://arxiv.org/abs/2404.09213). Its implementation and benchmarks refer to the
0.x design.

```bibtex
@misc{qandle2024,
  title={Qandle: Accelerating State Vector Simulation Using Gate-Matrix Caching and Circuit Splitting},
  author={Gerhard Stenzel and Sebastian Zielinski and Michael Kölle and Philipp Altmann and Jonas Nüßlein and Thomas Gabor},
  year={2024},
  eprint={2404.09213},
  archivePrefix={arXiv},
  primaryClass={quant-ph}
}
```

Qandle is released under the
[MIT license](https://github.com/gstenzel/qandle/blob/main/LICENSE).
