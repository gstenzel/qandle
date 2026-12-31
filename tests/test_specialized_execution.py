"""Regression tests for specialized execution and measurement."""

import pytest
import torch

import qandle as q
from qandle import observables as observables_module
from qandle import program as program_module
from qandle.functional import apply_matrix, complex_dtype
from qandle.observables import _pauli_expectation


@pytest.mark.parametrize("n_qubits", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("batch_shape", [(), (2, 3)])
def test_builtin_one_wire_program_matches_generic_outputs_and_gradients(n_qubits, batch_shape):
    torch.manual_seed(900 + n_qubits)
    state = torch.randn(*batch_shape, 2**n_qubits, dtype=torch.complex128, requires_grad=True)
    angles = torch.randn(*batch_shape, 3, dtype=torch.float64, requires_grad=True)
    projection = torch.randn_like(state)

    for wire in range(n_qubits):
        with torch.no_grad():
            inference_operation = q.Rot(angles[..., 0], angles[..., 1], angles[..., 2], wire)
            inference_actual = q.Program(n_qubits, (inference_operation,)).execute(state)
            inference_expected = apply_matrix(
                state,
                inference_operation.matrix,
                inference_operation.wires,
                n_qubits,
                _builtin=False,
            )
        torch.testing.assert_close(inference_actual, inference_expected, rtol=2e-12, atol=2e-12)

        operation = q.Rot(angles[..., 0], angles[..., 1], angles[..., 2], wire)
        actual = q.Program(n_qubits, (operation,)).execute(state)
        expected = apply_matrix(state, operation.matrix, operation.wires, n_qubits)
        torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)

        actual_grads = torch.autograd.grad(
            (actual * projection).real.sum(), (state, angles), retain_graph=True
        )
        expected_grads = torch.autograd.grad((expected * projection).real.sum(), (state, angles))
        for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
            torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-10, atol=2e-11)


def test_custom_operation_disables_builtin_path_during_fusion(monkeypatch):
    flags = []
    original = program_module.apply_matrix

    def recording_apply(state, matrix, wires, n_qubits=None, *, _builtin=False):
        flags.append(_builtin)
        return original(state, matrix, wires, n_qubits, _builtin=_builtin)

    monkeypatch.setattr(program_module, "apply_matrix", recording_apply)
    theta = torch.tensor(0.37, dtype=torch.float64, requires_grad=True)
    state = q.functional.zero_state(1, dtype=torch.float64)
    custom = q.Unitary(torch.eye(2, dtype=torch.complex128), 0)

    q.Program(1, (q.RY(theta, 0), custom, q.RZ(theta, 0))).execute(state)
    assert flags == [False]

    flags.clear()
    q.Program(1, (q.RY(theta, 0), q.RZ(theta, 0))).execute(state)
    assert flags == [True]

    flags.clear()
    with torch.no_grad():
        q.Program(1, (q.RY(theta, 0), custom, q.RZ(theta, 0))).execute(state)
    assert flags == [False]

    flags.clear()
    with torch.no_grad():
        q.Program(1, (q.RY(theta, 0), q.RZ(theta, 0))).execute(state)
    assert flags == [True]


def test_direct_rot_preserves_mixed_precision_and_gradients():
    angles = [
        torch.tensor([0.2, -0.3], dtype=dtype, requires_grad=True)
        for dtype in (torch.float32, torch.float64, torch.float32)
    ]
    phi, theta, omega = angles
    with torch.no_grad():
        direct = q.Rot(phi, theta, omega, 0).matrix
    actual = q.Rot(phi, theta, omega, 0).matrix
    dtype = complex_dtype(
        torch.promote_types(phi.dtype, torch.promote_types(theta.dtype, omega.dtype))
    )
    expected = (
        q.RZ(omega, 0).matrix.to(dtype)
        @ q.RY(theta, 0).matrix.to(dtype)
        @ q.RZ(phi, 0).matrix.to(dtype)
    )
    assert direct.dtype == actual.dtype == expected.dtype == torch.complex128
    torch.testing.assert_close(direct, expected, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)

    projection = torch.randn_like(actual)
    actual_grads = torch.autograd.grad((actual * projection).real.sum(), angles)
    expected_grads = torch.autograd.grad((expected * projection).real.sum(), angles)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("n_qubits", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("batch_shape", [(), (2, 3)])
def test_all_z_measurement_matches_generic_outputs_and_gradients(n_qubits, batch_shape):
    torch.manual_seed(1200 + n_qubits)
    state = torch.randn(*batch_shape, 2**n_qubits, dtype=torch.complex128, requires_grad=True)
    measurement = q.Expectation(q.PauliZ.all())
    expected = torch.stack(
        [_pauli_expectation(state, ((wire, "Z"),), n_qubits) for wire in range(n_qubits)],
        dim=-1,
    )
    with torch.no_grad():
        inference_actual = measurement(state, n_qubits)
    torch.testing.assert_close(inference_actual, expected, rtol=2e-12, atol=2e-12)

    actual = measurement(state, n_qubits)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)
    projection = torch.randn_like(actual)
    actual_grad = torch.autograd.grad((actual * projection).sum(), state, retain_graph=True)[0]
    expected_grad = torch.autograd.grad((expected * projection).sum(), state)[0]
    torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-12, atol=2e-12)


def test_all_z_measurement_preserves_mixed_observable_order():
    n_qubits = 3
    state = torch.randn(2, 2**n_qubits, dtype=torch.complex128, requires_grad=True)
    measurement = q.Expectation([q.PauliX(0), q.PauliZ.all(), q.PauliY(n_qubits - 1)])
    expected_values = [_pauli_expectation(state, ((0, "X"),), n_qubits)]
    expected_values.extend(
        _pauli_expectation(state, ((wire, "Z"),), n_qubits) for wire in range(n_qubits)
    )
    expected_values.append(_pauli_expectation(state, ((n_qubits - 1, "Y"),), n_qubits))
    expected = torch.stack(expected_values, dim=-1)
    actual = measurement(state, n_qubits)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)
    projection = torch.randn_like(actual)
    actual_grad = torch.autograd.grad((actual * projection).sum(), state, retain_graph=True)[0]
    expected_grad = torch.autograd.grad((expected * projection).sum(), state)[0]
    torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-12, atol=2e-12)


def test_commuting_one_wire_fusion_matches_sequential_execution():
    torch.manual_seed(1400)
    n_qubits = 3
    state = torch.randn(2, 3, 2**n_qubits, dtype=torch.complex128, requires_grad=True)
    angles = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
    operations = (
        q.RY(angles[0, 0], 0),
        q.RY(angles[1, 0], 1),
        q.Rot(angles[2, 0], angles[2, 1], angles[2, 2], 0),
        q.Rot(angles[3, 0], angles[3, 1], angles[3, 2], 1),
        q.CNOT((0, 2)),
        q.RZ(angles[0, 1], 2),
    )

    actual = q.Program(n_qubits, operations).execute(state)
    expected = state
    for operation in operations:
        expected = apply_matrix(expected, operation.matrix, operation.wires, n_qubits)
    torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-11)

    projection = torch.randn_like(actual)
    actual_grads = torch.autograd.grad(
        (actual * projection).real.sum(), (state, angles), retain_graph=True
    )
    expected_grads = torch.autograd.grad((expected * projection).real.sum(), (state, angles))
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-8, atol=2e-9)


@pytest.mark.parametrize("n_qubits", [2, 3, 4])
def test_fixed_cnot_program_matches_generic_outputs_and_gradients(n_qubits):
    torch.manual_seed(1500 + n_qubits)
    state = torch.randn(2, 2**n_qubits, dtype=torch.complex128, requires_grad=True)
    operation = q.CNOT((n_qubits - 1, 0))
    actual = q.Program(n_qubits, (operation,)).execute(state)
    expected = apply_matrix(state, operation.matrix, operation.wires, n_qubits)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)

    projection = torch.randn_like(actual)
    actual_grad = torch.autograd.grad((actual * projection).real.sum(), state, retain_graph=True)[0]
    expected_grad = torch.autograd.grad((expected * projection).real.sum(), state)[0]
    torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-10, atol=2e-11)


@pytest.mark.parametrize("mutation", ["copy_", "data_copy_", "data_assign"])
def test_fixed_cnot_matrix_mutation_uses_generic_execution(mutation):
    state = torch.randn(4, dtype=torch.complex128)
    operation = q.CNOT((0, 1))
    with torch.no_grad():
        if mutation == "copy_":
            operation.matrix.copy_(torch.eye(4))
        elif mutation == "data_copy_":
            operation.matrix.data.copy_(torch.eye(4))
        else:
            operation.matrix.data = torch.eye(4)

    actual = q.Program(2, (operation,)).execute(state)
    expected = apply_matrix(state, operation.matrix, operation.wires, 2)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize(
    "kwargs", [{"_gate_kind": "CNOT"}, {"_gate_kind": "CNOT", "_builtin": True}]
)
def test_private_cnot_metadata_cannot_forge_fixed_execution(kwargs):
    state = torch.randn(4, dtype=torch.complex128)
    operation = q.Operation(torch.eye(4), (0, 1), "CNOT", **kwargs)
    actual = q.Program(2, (operation,)).execute(state)
    expected = apply_matrix(state, operation.matrix, operation.wires, 2)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)


@pytest.mark.parametrize("n_qubits", [1, 2, 3])
@pytest.mark.parametrize("batch_shape", [(0,), (2, 0)])
def test_builtin_one_wire_empty_gate_batch(n_qubits, batch_shape):
    state = torch.randn(2**n_qubits, dtype=torch.complex128)
    operation = q.RY(torch.empty(batch_shape, dtype=torch.float64), 0)
    with torch.no_grad():
        actual = q.Program(n_qubits, (operation,)).execute(state)
        expected = apply_matrix(state, operation.matrix, operation.wires, n_qubits)
    assert actual.shape == (*batch_shape, 2**n_qubits)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)


def test_inference_mode_cache_population_does_not_poison_autograd():
    program_module._cached_cnot_permutation.cache_clear()
    observables_module._cached_z_signs.cache_clear()
    try:
        state = torch.randn(4, dtype=torch.complex128, requires_grad=True)
        operation = q.CNOT((0, 1))
        with torch.inference_mode():
            q.Program(2, (operation,)).execute(state)
        q.Program(2, (operation,)).execute(state).real.sum().backward()
        assert state.grad is not None

        measurement_state = torch.randn(4, dtype=torch.complex128, requires_grad=True)
        measurement = q.Expectation(q.PauliZ.all())
        with torch.inference_mode():
            measurement(measurement_state, 2)
        measurement(measurement_state, 2).real.sum().backward()
        assert measurement_state.grad is not None
    finally:
        program_module._cached_cnot_permutation.cache_clear()
        observables_module._cached_z_signs.cache_clear()


def test_cnot_uses_generic_path_above_cache_limit(monkeypatch):
    # Lower the limit so the fallback is tested with only three qubits.
    monkeypatch.setattr(program_module, "_MAX_CACHED_CNOT_QUBITS", 2)
    program_module._cached_cnot_permutation.cache_clear()
    state = torch.randn(8, dtype=torch.complex128, requires_grad=True)
    operation = q.CNOT((0, 2))
    actual = q.Program(3, (operation,)).execute(state)
    expected = apply_matrix(state, operation.matrix, operation.wires, 3)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual.real.sum(), state, retain_graph=True)[0],
        torch.autograd.grad(expected.real.sum(), state)[0],
    )
    assert program_module._cached_cnot_permutation.cache_info().currsize == 0


def test_inference_constructed_cnot_remains_executable():
    with torch.inference_mode():
        operation = q.CNOT((0, 1))
    state = torch.randn(4, dtype=torch.complex128, requires_grad=True)
    q.Program(2, (operation,)).execute(state).real.sum().backward()
    assert state.grad is not None


@pytest.mark.parametrize("n_qubits", [1, 2, 3])
def test_incompatible_fusion_preserves_broadcast_error(n_qubits):
    state = torch.randn(2**n_qubits, dtype=torch.complex128)
    operations = (
        q.RY(torch.tensor([0.1, 0.2]), 0),
        q.RY(torch.tensor([0.3, 0.4, 0.5]), 0),
    )
    with pytest.raises(ValueError, match="broadcast"):
        q.Program(n_qubits, operations).execute(state)


def test_fusion_supports_compatible_gate_batches():
    state = torch.randn(2, 4, dtype=torch.complex128, requires_grad=True)
    operations = (
        q.RY(torch.tensor(0.2, dtype=torch.float64), 0),
        q.RY(torch.tensor([0.3, 0.4], dtype=torch.float64), 0),
    )
    actual = q.Program(2, operations).execute(state)
    expected = state
    for operation in operations:
        expected = apply_matrix(expected, operation.matrix, operation.wires, 2)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)


def test_coefficient_only_autograd_with_mixed_all_z_observable():
    n_qubits = 3
    coefficient = torch.nn.Parameter(torch.tensor(0.37, dtype=torch.float64))
    measurement = q.Expectation([coefficient * q.PauliX(0), q.PauliZ.all()])
    state = torch.randn(2, 2**n_qubits, dtype=torch.complex128)
    actual = measurement(state, n_qubits)
    expected_values = [coefficient * _pauli_expectation(state, ((0, "X"),), n_qubits)]
    expected_values.extend(
        _pauli_expectation(state, ((wire, "Z"),), n_qubits) for wire in range(n_qubits)
    )
    expected = torch.stack(expected_values, dim=-1)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)

    projection = torch.randn_like(actual)
    actual_grad = torch.autograd.grad((actual * projection).sum(), coefficient)[0]
    expected_grad = torch.autograd.grad((expected * projection).sum(), coefficient)[0]
    torch.testing.assert_close(actual_grad, expected_grad, rtol=2e-12, atol=2e-12)


def test_inference_constructor_discards_forged_fixed_matrix():
    matrix = torch.eye(4)
    with torch.inference_mode():
        operation = q.Operation(
            matrix,
            (0, 1),
            "CNOT",
            _builtin=True,
            _gate_kind="CNOT",
            _fixed_matrix=(matrix, matrix._version, matrix),
        )
    state = torch.randn(4, dtype=torch.complex128)
    actual = q.Program(2, (operation,)).execute(state)
    expected = apply_matrix(state, operation.matrix, operation.wires, 2)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-12)


def test_fullgraph_compilation_constructs_cnot():
    @q.circuit(2)
    def circuit(inputs):
        return (q.CNOT((0, 1)),)

    model = q.QNN(circuit=circuit).double()
    compiled = torch.compile(model, fullgraph=True, backend="eager")
    inputs = torch.tensor([0.2, 0.3], dtype=torch.float64)
    actual = compiled(inputs)
    expected = model(inputs)
    torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-11)
