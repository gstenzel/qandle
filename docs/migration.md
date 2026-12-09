# Migrating from QANDLE 0.1

Version 0.2 deliberately changes the public API. The old implementation coupled circuit
construction, parameter creation, global-matrix execution, and measurement. The replacement
separates these responsibilities so that convenience layers and custom operations can use
the same semantics.

Compatibility aliases for the old `Circuit(layers=...)`, unbuilt/built operators, splitter,
global `config`, and QASM export are not provided. Earlier code and tutorial notebooks
remain available in Git history. Rewrite models using the interfaces below and compare
predictions before resuming an existing experiment.

| Previous concept | 0.2 replacement |
|---|---|
| `Circuit(layers=[...])` containing embedding, gates, and measurement | `QNN(embedding=..., ansatz=..., measurement=...)` or `QNN(circuit=..., measurement=...)` |
| Parameterless `RX(qubit=...)` creates a trainable gate | A block owns `Weight`; call `RX(weight(), wires=...)` with a physical angle |
| Named rotation input through `name=...` and forward keyword arguments | Use `inputs` explicitly inside a custom block or `@circuit` function |
| `config.DEFAULT_MAPPING` | Per-block or per-weight `remapping`, enabled by default |
| `MeasureProbability` giving per-wire `P(0)` | `Expectation(PauliZ.all())` gives `2 * P(0) - 1`; use `Probabilities` for basis probabilities |
| `MeasureState` | `State()` |
| Implicit state recreation by angle embedding | `AngleEmbedding` applies rotations to the current state |
| Reuploading assembled from input names | `DataReuploading(embedding, ansatz, num_repeats)` |
| Full-register gate matrices and splitter settings | Internal local gate application, without public backend options |
| Arbitrary custom gate represented as a global matrix | `Unitary(local_matrix, wires=...)`, `@operation`, or `@decomposition` |

## Parameters and checkpoints

State-dict keys and parameter layout have changed. Recreate the new model explicitly and
transfer old weights only after checking rotation order, remapping, qubit convention, and
measurement meaning. There is no automatic conversion that can infer these choices safely.

Numeric constants passed to gate constructors are constants. They no longer implicitly
become trainable parameters. This avoids silently making data or physical constants
trainable. Quantum blocks and `Weight` helpers register the parameters that the optimizer
should update.

## Measurements and shape changes

The default complete layer returns Z expectations rather than `P(0)`. This changes the
numerical scale of features supplied to a following classical layer. Output dimensions
are stable, including singleton batch dimensions and a one-observable final dimension.

Wire zero is the most significant computational-basis bit. Custom matrices use the
conventional column-vector action on ordered wire axes. Verify old nonsymmetric or complex
custom gates against an independent simulator instead of assuming their former storage
conventions carry over.

## Scope

The first rewrite focuses on differentiable QML models, exact state-vector evolution,
local gate application, and ordinary PyTorch compilation. An adjoint differentiation
implementation, accelerator-specific execution controls, hardware shot sampling, and
approximate state representations require separate validated work. Their future addition
should preserve the model API introduced here.
