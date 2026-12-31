"""Regression tests for built-in weight-remapping fast paths."""

import pytest
import torch

import qandle as q


@pytest.mark.parametrize("mapping", [None, "tanh"])
def test_builtin_remapping_fast_path_preserves_values_and_gradients(mapping):
    weight = q.Weight((2, 2), init=torch.tensor([[0.2, -0.3], [0.4, 0.5]]), remapping=mapping)
    expected = weight.raw if mapping is None else torch.pi * torch.tanh(weight.raw)
    actual = weight()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    projection = torch.randn_like(actual)
    actual_grad = torch.autograd.grad((actual * projection).sum(), weight.raw, retain_graph=True)[0]
    expected_grad = torch.autograd.grad((expected * projection).sum(), weight.raw)[0]
    torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)


def test_reassigned_custom_remapping_keeps_general_validation():
    weight = q.Weight((2,), remapping="tanh")
    weight.remapping = lambda raw: 2 * raw
    torch.testing.assert_close(weight(), 2 * weight.raw)

    weight.remapping = lambda raw: raw[:1]
    with pytest.raises(ValueError, match="raw weight shape"):
        weight()


@pytest.mark.parametrize("mapping", [None, "tanh"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_builtin_remapping_retains_dtype_validation(mapping, dtype):
    weight = q.Weight((2,), remapping=mapping).to(dtype=dtype)
    with pytest.raises(ValueError, match="real angles"):
        weight()
