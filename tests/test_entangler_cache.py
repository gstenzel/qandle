"""Regression tests for cached fixed entangler metadata."""

import pytest
import torch

import qandle as q


def test_strongly_entangling_cache_tracks_wire_and_range_changes():
    block = q.StronglyEntangling(3, depth=2, wires=(0, 1, 2), ranges=(1, 2))
    block.operations(None)
    block.wires = (2, 1, 0)
    block.ranges = (2, 1)

    actual = [op.wires for op in block.operations(None) if op.name == "CNOT"]
    expected = [
        (wire, block.wires[(i + block.ranges[layer]) % len(block.wires)])
        for layer in range(block.depth)
        for i, wire in enumerate(block.wires)
    ]
    assert actual == expected


def test_basic_entangler_cache_tracks_wire_changes():
    block = q.BasicEntangler(3, depth=2, wires=(0, 1, 2))
    block.operations(None)
    block.wires = (2, 1, 0)

    actual = [op.wires for op in block.operations(None) if op.name == "CNOT"]
    expected = [
        (block.wires[i], block.wires[(i + 1) % len(block.wires)])
        for _ in range(block.depth)
        for i in range(len(block.wires))
    ]
    assert actual == expected


def test_basic_entangler_cache_tracks_in_place_list_changes():
    block = q.BasicEntangler(3, depth=1, wires=(0, 1, 2))
    block.wires = [0, 1, 2]
    block.operations(None)
    block.wires[0] = 2
    block.wires[2] = 0

    actual = [op.wires for op in block.operations(None) if op.name == "CNOT"]
    expected = [
        (block.wires[i], block.wires[(i + 1) % len(block.wires)]) for i in range(len(block.wires))
    ]
    assert actual == expected


@pytest.mark.parametrize("block_type", [q.BasicEntangler, q.StronglyEntangling])
def test_returned_entanglers_are_independent_across_calls_and_layers(block_type):
    block = block_type(2, depth=2)
    first = [op for op in block.operations(None) if op.name == "CNOT"]
    original = first[0].matrix.clone()
    first[0].matrix.copy_(torch.eye(4))
    assert torch.equal(first[-1].matrix, original)
    again = [op for op in block.operations(None) if op.name == "CNOT"]
    assert all(torch.equal(op.matrix, original) for op in again)
