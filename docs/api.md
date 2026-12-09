# Public API

## Complete PyTorch models

| Interface | Role |
|---|---|
| `StronglyEntanglingLayer(n_qubits, depth=...)` | Complete angle-embedding, ansatz, and local-Z layer |
| `QNN(embedding=..., ansatz=..., measurement=...)` | Three-part QML composition |
| `QNN(circuit=..., measurement=...)` | Execute a composed/custom circuit block and measure it |

Choose either `circuit` or the explicit embedding/ansatz composition. Measurement is a
separate final step. Public constructors do not select a simulator backend or gradient
engine; placement uses standard PyTorch device movement.

## Quantum blocks and parameters

| Interface | Role |
|---|---|
| `Block(n_qubits)` | Base class; implement `operations(inputs)` |
| `Sequential(*blocks)` | Concatenate quantum operations, preserving module identity |
| `Circuit(*blocks_or_fixed_operations, n_qubits=...)` | Compose blocks with fixed gate operations |
| `AngleEmbedding(n_qubits, rotation="Y")` | Apply input rotations to the current state |
| `AmplitudeEmbedding(n_qubits)` | Initial state preparation from amplitudes |
| `StronglyEntangling(n_qubits, depth=..., remapping="tanh")` | Trainable RZ–RY–RZ/CNOT template |
| `BasicEntangler(n_qubits, depth=..., rotation="X")` | Single-axis rotations followed by a CNOT ring |
| `DataReuploading(embedding, ansatz, num_repeats, share_weights=False)` | Repeat input encoding and ansatz within one evolution |
| `Weight(shape, init=..., remapping="tanh")` | Registered raw parameter and differentiable remapping |
| `circuit(n_qubits, weights_shape=..., remapping="tanh")` | Decorator creating a circuit block |

The optional `wires` argument selects ordered wires for embeddings and built-in ansätze.
A complete `QNN` exposes `n_qubits` and `out_features`. Its `program(inputs)` method
constructs an inspectable operation program for the current inputs and weights; it must
not be retained as a replacement for forward evaluation across optimizer steps.

Use `raw_weights` and `effective_weights` on built-in trainable circuit blocks. Custom
blocks can own one or more `Weight` helpers, each exposing `raw` and `effective`.

## Gates and extensions

| Interface | Role |
|---|---|
| `RX(theta, wires)`, `RY(theta, wires)`, `RZ(theta, wires)` | Single-qubit rotation using a physical angle |
| `Rot(phi, theta, omega, wires)` | RZ–RY–RZ rotation |
| `H(wires)`, `X(wires)`, `Y(wires)`, `Z(wires)` | Fixed single-qubit gates |
| `CNOT(wires)`, `CZ(wires)`, `SWAP(wires)` | Two-qubit gates on ordered wires |
| `Toffoli(wires)`, `CCX(wires)` | Controlled-controlled X on `(control0, control1, target)` |
| `Unitary(matrix, wires)` | Differentiable local matrix gate |
| `operation(num_wires=...)` | Decorate a local matrix-valued function |
| `decomposition(num_wires=...)` | Decorate a function returning existing operations |
| `adjoint(operation)` | Adjoint of a local unitary |
| `controlled(operation, controls=...)` | Add control wires to a local unitary |

Gate constructors do not own parameters. Operation objects carry physical matrices and
wire metadata for the current evaluation. Do not retain parameter-derived operations
across optimizer steps; construct them within a block's `operations` call.

For example, `q.Toffoli(wires=(3, 0, 2))` flips wire 2 only when wires 3 and 0 are
both one. The ordered wires need not be adjacent. `q.CCX` is an alias for the same
gate; both use a local 8×8 matrix, including in larger registers.

## Observables and measurement

`PauliX(wire)`, `PauliY(wire)`, and `PauliZ(wire)` describe observables. The gate functions
`X`, `Y`, and `Z` instead describe state evolution. Use `@` for tensor products on distinct
wires and `PauliZ.all()` for the local-Z collection across the register.

`Expectation(observable_or_sequence)` returns ordered expectation values.
`Probabilities(wires=None)` returns computational-basis probabilities or marginals, and
`State()` returns the complex state vector. See [composition](composition.md) for precise
shape and wire-order conventions.
