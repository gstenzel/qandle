"""Differentiable maps from unconstrained optimizer weights to gate angles.

Remapping belongs to a :class:`Weight`, never to a gate or an input feature.
Consequently a composed angle is never accidentally mapped a second time.
"""

from collections.abc import Callable, Sequence

import torch
from torch import Tensor, nn


def tanh(raw: Tensor) -> Tensor:
    """The qW-Map convention: ``pi * tanh(raw)`` radians."""
    return torch.pi * torch.tanh(raw)


def identity(raw: Tensor) -> Tensor:
    """Use raw weights directly as angles in radians."""
    return raw


Remapping = str | Callable[[Tensor], Tensor] | None


class Weight(nn.Module):
    """Own raw trainable weights and expose their differentiable mapped values.

    ``init`` is an initial value, not an external differentiable expression.
    Explicit angle expressions should be passed directly to gate constructors.
    Reuse a Weight/module object to tie parameters. ``state_dict`` records the
    mapping identity so a checkpoint cannot silently change its angle convention.
    """

    def __init__(
        self,
        shape: int | Sequence[int],
        *,
        init: Tensor | float | None = None,
        remapping: Remapping = "tanh",
    ):
        super().__init__()
        if isinstance(shape, int):
            shape = (shape,)
        self.shape = tuple(shape)
        if any(type(n) is not int or n < 1 for n in self.shape):
            raise ValueError("Weight shape must contain positive integers.")
        if init is None:
            raw = torch.empty(self.shape).uniform_(-0.1, 0.1)
        elif isinstance(init, Tensor):
            if tuple(init.shape) != self.shape:
                raise ValueError(
                    f"Expected initial weights of shape {self.shape}, got {init.shape}."
                )
            if init.dtype not in (torch.float32, torch.float64):
                raise TypeError("Quantum weights must have dtype float32 or float64.")
            raw = init.detach().clone()
        else:
            raw = torch.full(self.shape, float(init))
        self.raw = nn.Parameter(raw)
        if remapping is None or remapping == "identity":
            self.remapping = identity
            self._mapping_id = "identity"
        elif remapping == "tanh":
            self.remapping = tanh
            self._mapping_id = "tanh"
        elif callable(remapping):
            self.remapping = remapping
            self._mapping_id = (
                f"{getattr(remapping, '__module__', type(remapping).__module__)}."
                f"{getattr(remapping, '__qualname__', type(remapping).__qualname__)}"
            )
        else:
            raise ValueError("remapping must be 'tanh', None, 'identity', or a callable.")

    def forward(self) -> Tensor:
        # Built-in maps have already guaranteed the output contract. Avoid a
        # Python callable dispatch and validation on every model forward, but
        # retain the general path for custom or reassigned callables.
        if self.remapping is tanh:
            angles = torch.pi * torch.tanh(self.raw)
            if self.raw.dtype in (torch.float32, torch.float64):
                # Built-in maps preserve shape, dtype, and device for the
                # supported dtypes, so retain the cheap original fast path.
                return angles
        elif self.remapping is identity:
            if self.raw.dtype in (torch.float32, torch.float64):
                return self.raw
            angles = self.raw
        else:
            angles = self.remapping(self.raw)
            if not isinstance(angles, Tensor) or angles.shape != self.raw.shape:
                raise ValueError("Weight remapping must return a tensor with the raw weight shape.")
        # Unsupported built-in dtypes and custom maps retain general validation.
        if angles.dtype not in (torch.float32, torch.float64) or angles.device != self.raw.device:
            raise ValueError("Weight remapping must return real angles on the raw weight device.")
        return angles

    @property
    def effective(self) -> Tensor:
        """Mapped angles, still attached to the autograd graph."""
        return self()

    def get_extra_state(self):
        return {"remapping": self._mapping_id}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError(
                "Checkpoint weight remapping differs from this model. "
                "Construct the model with the same remapping before loading its weights."
            )

    def extra_repr(self) -> str:
        return f"shape={self.shape}, remapping={self._mapping_id}"
