# Add a quantum layer

Install this checkout with Python 3.12 or later:

```bash
python -m pip install -e .
```

A complete quantum layer is an ordinary PyTorch module:

```python
import torch
from torch import nn
import qandle as q

model = nn.Sequential(
    nn.Linear(20, 4),
    q.StronglyEntanglingLayer(n_qubits=4, depth=2),
    nn.Linear(4, 3),
)

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
inputs = torch.randn(8, 20)
labels = torch.randint(0, 3, (8,))
optimizer.zero_grad()
loss = nn.functional.cross_entropy(model(inputs), labels)
loss.backward()
optimizer.step()
```

`StronglyEntanglingLayer` performs Y-angle embedding, applies its trainable strongly
entangling ansatz, and returns local Z expectations. The quantum layer consumes exactly
one feature per qubit and returns one value per qubit. The surrounding classical layers
handle projection and the final task-specific output.

The model preserves all leading dimensions. For example, an input of shape `(batch,
sequence, 20)` returns `(batch, sequence, 3)`. A single unbatched example has shape `(20,)`.
A batch of one retains its batch dimension.

Quantum weights are remapped by default through `pi * tanh(raw)`. Input features are
physical rotation angles; if they need rescaling, apply an explicit classical transform
before the quantum layer. See [weight remapping](weights-and-training.md).

## Device and precision

Use standard PyTorch operations:

```python
model = model.double()
inputs = inputs.double()
output = model(inputs)
```

Move both the model and inputs to the desired device with `.to(device)`. Float32 inputs
and weights use complex64 state vectors; float64 uses complex128. Half-precision features
from classical autocast are promoted to float32 at the quantum boundary while preserving
gradients. Quantum model parameters themselves remain float32 or float64. Backend-specific
options are not part of the public interface.

## Compilation

For a fixed circuit structure, use `torch.compile(model)` through the ordinary PyTorch
interface. Measure its compilation cost and steady-state behavior separately. Successful
capture establishes compatibility, not a speed guarantee. Quantum topology should remain
independent of input tensor values; numerical inputs and weights vary during training.
