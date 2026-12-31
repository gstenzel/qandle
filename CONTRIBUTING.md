# Contributing to QANDLE

QANDLE is a PyTorch-first library for quantum machine learning. Keep its three entry points consistent:
complete classical-to-classical layers, composition of quantum blocks, and custom
operations. The native execution semantics are shared by all three.

## Development setup

Use Python 3.12 or later. For CPU-only development, install the CPU wheel first:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev]'
```

Use the appropriate PyTorch installation for your hardware when testing accelerators.
The package has one runtime dependency, PyTorch. PennyLane is an independent test oracle;
it must not be used by QANDLE's runtime implementation.

## Architecture and invariants

Trainable blocks own `nn.Parameter` objects. `q.Weight` converts raw weights into physical
angles through a differentiable map. Blocks expand into local operations, and the executor
applies those operations to the state. Measurement modules convert the final state into
classical tensors. Never reconstruct parameters during decomposition, fusion, or execution.

Preserve these contracts when extending the implementation:

- Default remapping is `pi * tanh(raw)`, applied exactly once to owned quantum weights.
- Runtime gate arguments retain their autograd history and are not implicitly remapped.
- Embeddings used for reuploading act on the current state; they do not initialize it again.
- One quantum register uses wire zero as its most significant bit.
- Arbitrary leading batch dimensions and singleton output dimensions are preserved.
- A small gate is applied on its local wires; do not construct a global gate matrix.
- Reusing a module ties parameters according to PyTorch's normal identity semantics.
- Public options describe the quantum model; backend-specific settings remain internal.

The [API documentation](docs/api.md) identifies public interfaces. The
[migration guide](docs/migration.md) explains the deliberate removal of the earlier API.

## Verify changes

```bash
ruff check src tests examples docs/conf.py
ruff format --check src tests examples docs/conf.py
pytest --cov=qandle --cov-report=term-missing
python examples/user_models.py
sphinx-build -W --keep-going -b html docs docs/_build/html  # needs Python 3.13
python -m build
```

For quantum semantics, add small independent PennyLane comparisons, using no more than
four qubits for ordinary correctness tests. Compare both values and input/raw-weight
gradients. Include a nonsymmetric complex gate when changing matrix application so that
a transpose or conjugation error cannot pass unnoticed. Use double precision for tight
numerical comparisons; exercise the default dtype where conversion itself is relevant.

Compilation checks should establish numerical and gradient equivalence. Do not equate
successful graph capture with a measured speedup. GPU performance claims need timed
warmups, separate compilation costs, and forward/backward memory measurements on the
reported hardware.

## Documentation and releases

Keep executable examples and README snippets aligned with the API. Sphinx reads plain
Markdown via MyST; the documentation build does not execute notebooks. Earlier notebooks
remain available in Git history, since they describe a different architecture.

The CI workflow tests supported Python versions, runs examples, builds documentation, and
builds distributions. The release workflow checks that the tag matches `pyproject.toml`,
builds distributions, transfers them to the publish job, and publishes only for explicit
version tags. When preparing a release, update the version in
`pyproject.toml`, `src/qandle/__init__.py`, and `uv.lock` together, and add a changelog entry.
