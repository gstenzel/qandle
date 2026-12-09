# Compose embedding, ansatz, and measurement

The complete layer is a convenience wrapper around the same components used for custom
QML models:

```python
import qandle as q

model = q.QNN(
    embedding=q.AngleEmbedding(n_qubits=4, rotation="Y"),
    ansatz=q.StronglyEntangling(n_qubits=4, depth=3),
    measurement=q.Expectation([q.PauliZ(0), q.PauliZ(1) @ q.PauliZ(3)]),
)
```

This model receives `(..., 4)` real-valued features and returns `(..., 2)` expectations.
`StronglyEntangling` is a quantum block. `StronglyEntanglingLayer` additionally includes
input embedding and final measurement, making it suitable for a classical `nn.Sequential`.

## Sequential quantum blocks

Use `q.Sequential` to concatenate blocks within one quantum evolution:

```python
first = q.StronglyEntangling(n_qubits=4, depth=1)
second = q.StronglyEntangling(n_qubits=4, depth=2)
model = q.QNN(
    embedding=q.AngleEmbedding(n_qubits=4),
    ansatz=q.Sequential(first, second),
    measurement=q.Expectation(q.PauliZ.all()),
)
```

A quantum block produces operations for a common register; it does not measure between
children. Reusing the same block instance ties its parameters:

```python
shared = q.StronglyEntangling(n_qubits=4, depth=1)
tied = q.Sequential(shared, shared)
```

Create separate instances or explicitly copy a module when weights should be independent.
Classical `torch.nn.Sequential` belongs around complete QNN modules and classical layers;
`q.Sequential` belongs inside a quantum circuit.

## Fixed operations alongside blocks

Use `Circuit` to mix blocks with fixed gate operations:

```python
circuit = q.Circuit(
    q.H(wires=0),
    q.AngleEmbedding(n_qubits=2),
    q.StronglyEntangling(n_qubits=2, depth=1),
    n_qubits=2,
)
model = q.QNN(circuit=circuit)
```

A fixed operation is registered as tensor buffers so device and precision changes follow
the module. A parameter-derived operation must be constructed inside a block or circuit
function on each evaluation; storing it as a static operation would retain stale autograd
expressions across training steps.

## Data reuploading

`q.DataReuploading(embedding, ansatz, num_repeats)` handles the repeated input routing:

```python
circuit = q.DataReuploading(
    q.AngleEmbedding(n_qubits=3, rotation="Y"),
    q.StronglyEntangling(n_qubits=3, depth=2),
    num_repeats=3,
)
model = q.QNN(circuit=circuit, measurement=q.Expectation(q.PauliZ.all()))
```

A forward pass initializes one all-zero state. Each repeat applies the embedding to the
current state, followed by that repeat's ansatz. Each embedding receives the original input
features. Measurement happens after the final repeat.

The default `share_weights=False` creates independent parameter objects while retaining
the supplied blocks' initial numerical values. Independent repeats can therefore start
identically and subsequently learn different values. `share_weights=True` uses the same
modules and weights across repeats; autograd accumulates all their contributions.

```python
shared_circuit = q.DataReuploading(
    q.AngleEmbedding(n_qubits=3),
    q.StronglyEntangling(n_qubits=3, depth=2),
    num_repeats=3,
    share_weights=True,
)
```

Amplitude embedding prepares a state and therefore cannot be a reuploading embedding.
It is supported as initial state preparation only. A custom reuploading embedding must
produce operations that act on the current state.

## Measurement and shapes

| Measurement | Output shape | Meaning |
|---|---|---|
| `q.Expectation(q.PauliZ.all())` | `(..., n_qubits)` | One local Z expectation per wire |
| `q.Expectation(q.PauliZ(0))` | `(..., 1)` | One expectation; the last dimension remains |
| `q.Expectation([q.PauliX(0), q.PauliZ(1)])` | `(..., 2)` | Ordered expectations |
| `q.Probabilities()` | `(..., 2**n_qubits)` | Full computational-basis probabilities |
| `q.Probabilities(wires=(2, 0))` | `(..., 4)` | Marginal probabilities, wire 2 first |
| `q.State()` | `(..., 2**n_qubits)` | Complex state vector |

These measurements are exact differentiable state-vector calculations, not samples.
Local Z expectation is `P(0) - P(1)` and differs from the old API's `MeasureProbability`
(which returned `P(0)`).

Wire zero is the most significant computational-basis bit. For a requested wire order
`(2, 0)`, the four probability entries correspond to those wires' values `00, 01, 10, 11`.
Observable order determines the final output axis. Tensor products use `@`, for example
`q.PauliX(0) @ q.PauliZ(2)`.
