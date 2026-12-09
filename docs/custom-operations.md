# Custom circuits, blocks, and gates

Custom circuits share the same parameter and execution semantics as predefined ansätze.
The circuit description is explicit: return gate operations or yield them from a block.
There is no ambient global gate queue.

## A trainable circuit function

```python
import qandle as q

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

The decorated block owns its raw weights. The `weights` argument receives their effective
values, remapped once before the function is called. Override `remapping=None` or pass a
custom differentiable callable to the decorator when required. An input-only circuit omits
`weights_shape` and declares a function accepting just `inputs`.

The decorated object is a module instance. Reusing it ties its parameters. To create several
independent instances of the same architecture, define the decorated function within a
factory, as shown in `examples/user_models.py`.

Keep circuit structure determined by Python metadata, such as the number of qubits and
layers. Input-dependent numerical values can remain tensors throughout the construction.
Branching in Python on tensor values can prevent `torch.compile` from capturing the circuit.

## A reusable block with owned weights

Subclass `q.Block` when the quantum component needs its own methods or several weight
families:

```python
class MyAnsatz(q.Block):
    def __init__(self):
        super().__init__(n_qubits=2)
        self.angles = q.Weight((2,))

    def operations(self, inputs):
        theta = self.angles()
        return (
            q.RX(theta[0], wires=0),
            q.CNOT(wires=(0, 1)),
            q.RY(theta[1], wires=1),
        )
```

`q.Weight` owns an unconstrained `nn.Parameter` named `raw`. Calling it returns a
differentiable remapped tensor. Use this same helper for parameters in custom embeddings
or custom gates whenever they represent trainable quantum weights.

## A differentiable local matrix

`q.operation` wraps a matrix-valued function. It never creates or detaches parameters:

```python
import torch

@q.operation(num_wires=1)
def phase_shift(theta):
    phase = torch.exp(1j * theta)
    zero = torch.zeros_like(phase)
    one = torch.ones_like(phase)
    return torch.stack(
        (torch.stack((one, zero), dim=-1),
         torch.stack((zero, phase), dim=-1)),
        dim=-2,
    )
```

Use `phase_shift(theta, wires=0)` in the operations returned by a block or circuit function.
`theta` is a physical angle and is not remapped again. A gate on `k` wires must return a
matrix of shape `(..., 2**k, 2**k)`. Its leading dimensions broadcast with the state's
leading batch dimensions.

Build differentiable matrices using operations such as `torch.stack`, `torch.exp`, and
`torch.zeros_like`. Wrapping tensor expressions in `torch.tensor([...])` copies their
values and loses the autograd relationship. Respect device and dtype when introducing
constants; `*_like` constructors are useful for this.

Use `q.Unitary(matrix, wires=...)` when a matrix is already available. Matrix gates must
represent unitary evolution. The caller is responsible for a mathematically valid custom
unitary; shape validation does not make an arbitrary matrix unitary.

## Decomposition into built-in operations

A decomposition keeps a custom gate expressed in known operations:

```python
@q.decomposition(num_wires=2)
def zz_rotation(theta, *, wires):
    a, b = wires
    return (
        q.CNOT(wires=(a, b)),
        q.RZ(theta, wires=b),
        q.CNOT(wires=(a, b)),
    )
```

Call `zz_rotation(theta, wires=(0, 1))` in a circuit. Decomposition retains differentiable
references to its arguments. It must not create a new `nn.Parameter` from a received
weight, tensor slice, or expression.

`q.adjoint(operation)` forms the local unitary's adjoint and
`q.controlled(operation, controls=...)` adds controls. Parameters remain owned by the
surrounding block. These transforms operate on quantum operations, not measurement or
state-preparation steps.
