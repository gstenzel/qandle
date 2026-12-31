# QANDLE: quantum layers for PyTorch

QANDLE combines a convenient classical-to-classical layer with composable quantum blocks
and differentiable custom operations. All three interfaces use the same local gate
execution and PyTorch parameter ownership.

This documentation describes version 1.0, which has a new simulation core and is faster than
ever. If you have models written for 0.x, start with the [migration guide](migration.md).

```{toctree}
:maxdepth: 2

quickstart
composition
custom-operations
weights-and-training
benchmarking
api
migration
```
