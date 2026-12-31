# QANDLE

**QANDLE** provides composable, differentiable quantum layers for PyTorch. Start with a
complete layer, assemble an embedding and ansatz, or define custom gates without changing
the training loop.

This branch introduces the **breaking 0.2 API**. The previous circuit builder, global
configuration, and splitter API have been replaced. See the [migration guide](docs/migration.md).

## Installation

Python 3.12 or later and PyTorch 2.2 or later are required. Install this checkout with:

```bash
python -m pip install -e .
```

PennyLane is used for independent numerical tests and is not a runtime dependency.

## 1. Add a quantum layer to a classical model

```python
import torch
from torch import nn
import qandle as q

model = nn.Sequential(
    nn.Linear(32, 4),
    q.StronglyEntanglingLayer(n_qubits=4, depth=2),
    nn.Linear(4, 2),
)

inputs = torch.randn(16, 32)
output = model(inputs)  # (16, 2)
output.square().mean().backward()
```

`StronglyEntanglingLayer` includes Y-angle embedding, a trainable strongly entangling
ansatz, and one Z expectation per qubit. Its input and output both have shape
`(..., n_qubits)`. The preceding classical layer chooses the input features; QANDLE does
not add a hidden classical projection.

## 2. Compose a QML model

```python
model = q.QNN(
    embedding=q.AngleEmbedding(n_qubits=3, rotation="Y"),
    ansatz=q.StronglyEntangling(n_qubits=3, depth=2),
    measurement=q.Expectation([q.PauliZ(0), q.PauliX(1) @ q.PauliZ(2)]),
)

output = model(torch.randn(16, 3))  # (16, 2)
```

Use `q.Sequential(*blocks)` to combine quantum blocks. For repeated encoding, use the
same three-part semantics through a single circuit block:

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

Reuploading initializes the quantum state once, then applies each embedding and ansatz to
the evolving state. Repeats have independent weights by default, initialized to the supplied
block's values. Set `share_weights=True` to reuse the same weights across all repeats.

## 3. Define a custom circuit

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

The decorator owns trainable raw weights and passes their remapped values to the function.
Circuit functions return operations explicitly. Use `q.Block` for stateful Python modules,
`q.operation(num_wires=...)` for differentiable local matrix gates, or
`q.decomposition(num_wires=...)` for gates expressed in terms of other operations.
The [custom-operation guide](docs/custom-operations.md) shows all three.

## Weight remapping is part of the model

Quantum weights use `pi * tanh(raw)` by default. Optimizers update unconstrained raw
parameters; the differentiable map produces physical rotation angles. It is applied once,
at the weight-owning boundary. Input features and explicit primitive-gate angles are
already physical values and are never implicitly remapped.

```python
ansatz = q.StronglyEntangling(n_qubits=3, depth=2)
raw = ansatz.raw_weights  # registered nn.Parameter
angles = ansatz.effective_weights  # differentiable pi * tanh(raw)

unmapped = q.StronglyEntangling(n_qubits=3, depth=2, remapping=None)
custom_map = q.StronglyEntangling(n_qubits=3, depth=2, remapping=torch.sin)
```

Custom blocks use `q.Weight(shape, remapping=...)` to get the same behavior;
`q.Weight(())` owns a single scalar weight. See
[weight remapping and training](docs/weights-and-training.md) for parameter ownership,
sharing, initialization, device movement, and serialization.

## Shapes, execution, and compilation

- Inputs follow `(..., features)`, and every leading batch dimension is preserved.
- Expectations return `(..., observables)`, including a trailing dimension of one.
- `q.Probabilities(wires=...)` returns marginal probabilities in the requested wire order;
  `q.State()` returns the complex state vector.
- Wire zero is the most significant computational-basis bit, matching PennyLane.
- `.parameters()`, `.to(...)`, `.double()`, and `state_dict()` use normal PyTorch behavior.
- Gradients propagate through classical inputs and quantum raw parameters.
- Float16/bfloat16 features from classical autocast are promoted to float32 at the QNN
  boundary. Quantum evolution uses complex64 or complex128; `.half()` quantum models
  are not supported.
- Gate execution acts on local state axes, without constructing full-register gate matrices.

Owned quantum parameters and input precision determine execution precision; fixed gate
constants and integer metadata do not change it. Use `.double()` for a float64 model.

Use ordinary `torch.compile(model)` when suitable for your workload. QANDLE exposes no
backend-specific options. Compilation cost, supported PyTorch operations, and acceleration
depend on the installed PyTorch version and hardware; this release does not claim a
particular speedup. Execution uses an exact state vector and PyTorch autograd. Shot-based
hardware execution, approximate simulation, and an adjoint differentiation backend are
outside this API release.

## Development and numerical checks

```bash
python -m pip install -e '.[dev]'
pytest
python examples/user_models.py
ruff check src tests examples docs/conf.py
ruff format --check src tests examples docs/conf.py
sphinx-build -W -b html docs docs/_build/html
python -m build
```

The tests compare outputs and gradients against PennyLane on small circuits with at most
four qubits, including the three user workflows, reuploading, remapping, and custom gates.
See [CONTRIBUTING.md](CONTRIBUTING.md) for the architecture and verification workflow.

## Benchmarking

Run Qandle and PennyLane independently across circuit sizes, batches, depths,
devices, precision, reuploading, and eager/compiled execution:

```bash
python -m pip install -e '.[benchmark]'
qandle-benchmark run \
  --database benchmark-results/comparison.sqlite \
  --qubits 4 8 12 --batch-sizes 1 32 --depths 1 4 \
  --devices cpu cuda:0 --dtypes float64 \
  --modes forward forward_backward --qandle-execution eager compiled
```

Every case runs in a fresh process with a timeout and host-memory budget. OOMs,
crashes, and unsupported devices are recorded without discarding earlier results.
SQLite stores raw samples, metadata, and retry history transactionally; interrupted
runs can resume, and results export to CSV or JSONL. Add `--dry-run` to inspect a
grid first. See the [benchmarking guide](docs/benchmarking.md) for memory limits,
independent Python environments, precision differences, and result analysis.

## Documentation and citation

The API guides live in [docs](docs/index.md). The published project documentation is at
[https://gstenzel.github.io/qandle/](https://gstenzel.github.io/qandle/).

The original simulator paper is available on [arXiv](https://arxiv.org/abs/2404.09213).
Its implementation and performance results describe the earlier architecture.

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

## License

[MIT](LICENSE).
