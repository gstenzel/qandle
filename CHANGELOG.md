# Changelog

## 1.0.0

Qandle 1.0 is faster than ever. It has a new simulation core and a new API. In 40 GPU
configurations with 4 to 14 qubits, it was faster than PennyLane's `default.qubit` every time, by a
median of 1.8× with `torch.compile` (RTX 3090, single precision).

Models written for 0.x need to be ported; the
[migration guide](https://gstenzel.github.io/qandle/migration.html) lists the replacements.

- `StronglyEntanglingLayer` works as a drop-in layer between classical PyTorch layers.
- `QNN` combines an embedding, an ansatz, and a measurement. `DataReuploading`, `Sequential`, and
  `Circuit` build larger circuits from blocks.
- `@circuit`, `@operation`, and `@decomposition` define custom circuits and differentiable gates.
- Trainable weights are mapped to rotation angles with `pi * tanh(raw)` by default. The mapping can
  be replaced or turned off.
- Gates act directly on their own qubits, and single-qubit gates are combined before they are
  applied. The circuit splitter and full-register gate matrices are gone.
- Measurements include Pauli expectation values, probabilities, and the full state.
- `qandle-benchmark` compares Qandle and PennyLane in isolated, resumable runs.
- OpenQASM export has been removed.
- Python 3.12 or later is required.
