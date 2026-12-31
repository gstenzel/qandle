# Weight remapping and training

Quantum weight remapping is enabled by default and belongs to the trainable model.
For raw parameter `r`, the default effective angle is

```text
angle = pi * tanh(r)
```

The optimizer updates `r`; autograd differentiates through the mapping as well as the
quantum evolution. Large absolute raw weights approach the ends of the interval and have
smaller mapping derivatives. The mapping follows
[Kölle et al. (2022)](https://arxiv.org/abs/2212.14807), who compare it with other functions for
variational classifiers. This is a modeling choice, not a guarantee of better
optimization on every task.

## Built-in ansätze

```python
import torch
import qandle as q

ansatz = q.StronglyEntangling(n_qubits=3, depth=2)
raw = ansatz.raw_weights
angles = ansatz.effective_weights

unmapped = q.StronglyEntangling(n_qubits=3, depth=2, remapping=None)
sine_mapped = q.StronglyEntangling(n_qubits=3, depth=2, remapping=torch.sin)
```

For the strongly entangling template, raw weights have shape `(depth, n_qubits, 3)`. Each
triple supplies the angles of an RZ–RY–RZ rotation. Entangling CNOTs follow the template's
wire order and range schedule; a one-qubit block has no entangling gates.

The map is applied once before these effective angles reach the gate primitives. Neither
`q.RX(theta, wires=0)` nor any other primitive guesses whether `theta` should be remapped.
Constants, input-derived angles, already remapped parameters, and arbitrary differentiable
expressions all have explicit physical meanings at this boundary.

## Custom weights

```python
weight = q.Weight((2,), init=torch.tensor([0.1, -0.2]))
raw_parameter = weight.raw
physical_angles = weight()

scalar_weight = q.Weight((), init=0.1)
physical_angle = scalar_weight()  # scalar tensor, shape ()
```

`init` specifies raw parameter values, not desired effective angles. With the default map,
raw `0.1` becomes `pi * tanh(0.1)`. To initialize from a desired interior effective angle,
calculate its inverse mapping explicitly or disable remapping.

Assign the helper as an attribute of a `q.Block` subclass so that PyTorch registers its
parameters. An arbitrary tensor supplied to a gate stays an expression in the caller's
autograd graph; the gate does not take ownership by wrapping it in another parameter.

Input features are not quantum weights. They are passed to embeddings unchanged. Feature
scaling belongs in explicit preprocessing or a learnable classical module. This preserves
gradients from the quantum layer into preceding classical layers.

## Sharing and reuploading

Repeating one block object shares its parameters. Creating or copying blocks gives distinct
parameters. `DataReuploading` makes the choice explicit with `share_weights`:

- `False`, the default: independent copies, preserving the supplied initial values.
- `True`: the same blocks are used for each repeat, and their gradients accumulate.

Independent repeats preserve any intentional parameter sharing between their embedding
and ansatz. Do not infer independence from different list positions; module identity is
what matters.
Repeated embedding must preserve the ongoing quantum state. Reuploading does not reset or
reprepare amplitudes between ansätze.

## Training, saving, and moving models

Ordinary PyTorch workflows apply:

```python
model = q.StronglyEntanglingLayer(n_qubits=3, depth=2).double()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
inputs = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
optimizer.zero_grad()
loss = model(inputs).square().mean()
loss.backward()
optimizer.step()
state = model.state_dict()

restored = q.StronglyEntanglingLayer(n_qubits=3, depth=2).double()
restored.load_state_dict(state)
```

Recreate the same architecture and remapping configuration before loading a state dict.
Weights record the remapping identity in the state dictionary and reject a different
identity when loading. This guards against silently switching the built-in mapping.
State dictionaries do not serialize the Python architecture or an arbitrary remapping
function; recreate custom callable behavior explicitly. Define custom callables at module
scope when saving other artifacts that require pickling; prefer explicit construction plus state dictionaries for
training checkpoints.

Use `.to(device)` or `.double()` on the complete model. Align input dtype and device with
the model, as for other PyTorch layers. Optimizers receive raw parameters; inspect
effective weights separately when reporting learned physical angles.


## Precision and classical autocast

Execution precision follows the current owned quantum parameters and input dtype, including
after `load_state_dict(..., assign=True)`. Fixed gate constants and integer buffers used for
metadata do not promote the model's output. Parameter-free blocks follow their module dtype;
use `.double()` on the complete model when double precision is required.

A preceding classical layer may emit float16 or bfloat16 features under `torch.autocast`.
The QNN boundary promotes these features to float32 without detaching them, so gradients
still reach the classical layer. Quantum evolution uses at least complex64, or complex128
for double precision. Keep quantum parameters in float32 or float64; explicitly converting
the quantum model with `.half()` is unsupported.

Standard `torch.compile(model)` can capture the circuit's tensor operations. Compilation
and a successful backward pass do not establish a performance improvement: PyTorch's
complex-operator code generation can still be slower than eager execution. Measure the
complete training workload on the target hardware before selecting a compilation policy.
