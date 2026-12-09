"""Tiny correctness and isolation checks for the benchmark adapters."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
import torch

from qandle_benchmarks import worker


def case(**changes):
    result = {
        "framework": "qandle",
        "n_qubits": 2,
        "batch_size": 2,
        "depth": 1,
        "reuploads": 1,
        "device": "cpu",
        "dtype": "float64",
        "mode": "forward_backward",
        "execution": "eager",
        "pennylane_device": "default.qubit",
        "diff_method": "backprop",
        "batch_method": "broadcast",
        "remapping": "tanh",
        "seed": 31,
        "warmup": 0,
        "repeats": 2,
        "threads": 1,
    }
    result.update(changes)
    return result


def assert_checksums_match(left, right, tolerance):
    assert left["shape"] == right["shape"]
    assert left["prefix"] == pytest.approx(right["prefix"], abs=tolerance, rel=tolerance)
    for metric in ("sum", "sum_squares", "max_abs"):
        assert left[metric] == pytest.approx(right[metric], abs=tolerance, rel=tolerance)


@pytest.mark.parametrize("mode", ["forward", "forward_backward"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("reuploads", [1, 2])
def test_independent_adapters_generate_same_problem_and_numerical_results(mode, dtype, reuploads):
    config = case(mode=mode, dtype=dtype, reuploads=reuploads)
    actual = worker.run_case(config)
    reference = worker.run_case({**config, "framework": "pennylane"})
    assert actual["status"] == "ok", actual
    assert reference["status"] == "ok", reference
    tolerance = 2e-6 if dtype == "float32" else 2e-11
    for name in ("input_checksum", "raw_weights_checksum", "output_checksum"):
        assert_checksums_match(actual["metrics"][name], reference["metrics"][name], tolerance)
    if mode == "forward_backward":
        assert_checksums_match(
            actual["metrics"]["input_gradient_checksum"],
            reference["metrics"]["input_gradient_checksum"],
            tolerance,
        )
        for left, right in zip(
            actual["metrics"]["weight_gradient_checksums"],
            reference["metrics"]["weight_gradient_checksums"],
            strict=True,
        ):
            assert_checksums_match(left, right, tolerance)
    else:
        assert "input_gradient_checksum" not in actual["metrics"]
    for result in (actual, reference):
        metrics = result["metrics"]
        assert len(metrics["samples_s"]) == config["repeats"]
        assert all(sample > 0 for sample in metrics["samples_s"])
        assert metrics["first_call_s"] > 0
        assert metrics["warmup_samples_s"] == []
        assert metrics["peak_torch_gpu_allocated_bytes"] is None
        assert metrics["peak_native_gpu_allocated_bytes"] is None
        json.dumps(result, allow_nan=False)
    assert reference["environment"]["simulation_dtype"] == "complex128"
    assert reference["environment"]["output_dtype"] == "float64"
    assert actual["environment"]["simulation_dtype"] == (
        "complex64" if dtype == "float32" else "complex128"
    )


def test_lightning_adjoint_loop_preserves_inputs_and_raw_weight_gradients():
    config = case(reuploads=2)
    actual = worker.run_case(config)
    reference = worker.run_case(
        {
            **config,
            "framework": "pennylane",
            "pennylane_device": "lightning.qubit",
            "diff_method": "adjoint",
            "batch_method": "loop",
        }
    )
    if reference["status"] == "skipped":
        pytest.skip(reference["reason"])
    assert reference["status"] == "ok", reference
    for name in ("output_checksum", "input_gradient_checksum"):
        assert_checksums_match(actual["metrics"][name], reference["metrics"][name], 2e-11)
    for left, right in zip(
        actual["metrics"]["weight_gradient_checksums"],
        reference["metrics"]["weight_gradient_checksums"],
        strict=True,
    ):
        assert_checksums_match(left, right, 2e-11)
    assert reference["environment"]["batch_method"] == "loop"
    assert reference["environment"]["differentiation"] == "adjoint"


def test_compiled_qandle_worker_has_equivalent_results_and_separate_first_call():
    config = case(n_qubits=1, batch_size=1, warmup=1)
    eager = worker.run_case(config)
    compiled = worker.run_case({**config, "execution": "compiled"})
    assert compiled["status"] == "ok", compiled
    for name in ("output_checksum", "input_gradient_checksum"):
        assert_checksums_match(eager["metrics"][name], compiled["metrics"][name], 2e-11)
    assert len(compiled["metrics"]["warmup_samples_s"]) == 1
    assert len(compiled["metrics"]["samples_s"]) == 2
    assert compiled["metrics"]["first_call_s"] > 0


@pytest.mark.parametrize("framework", ["qandle", "pennylane"])
def test_worker_subprocess_imports_only_selected_framework(tmp_path, framework):
    config = case(framework=framework, mode="forward", repeats=1)
    path = tmp_path / "case.json"
    path.write_text(json.dumps(config))
    code = (
        "import json,sys; from pathlib import Path; "
        "from qandle_benchmarks.worker import run_case; "
        "assert 'torch' not in sys.modules; "
        "assert 'qandle' not in sys.modules and 'pennylane' not in sys.modules; "
        "result=run_case(json.loads(Path(sys.argv[1]).read_text())); "
        f"assert '{'pennylane' if framework == 'qandle' else 'qandle'}' not in sys.modules; "
        "print(json.dumps(result))"
    )
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    completed = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=45,
        check=True,
    )
    result = json.loads(completed.stdout)
    assert result["status"] == "ok", result


def test_worker_command_writes_a_complete_json_result(tmp_path):
    configuration = tmp_path / "case.json"
    result_file = tmp_path / "result.json"
    configuration.write_text(json.dumps(case(mode="forward", repeats=1)))
    subprocess.run(
        [
            sys.executable,
            str(Path(worker.__file__)),
            "--config",
            str(configuration),
            "--result",
            str(result_file),
        ],
        capture_output=True,
        text=True,
        timeout=45,
        check=True,
    )
    result = json.loads(result_file.read_text())
    assert result["status"] == "ok", result
    assert not list(tmp_path.glob(".result.json.*"))


def test_unavailable_cuda_is_skipped_without_a_cpu_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    result = worker.run_case(case(device="cuda:0"))
    assert result["status"] == "skipped"
    assert "no CPU fallback" in result["reason"]
    assert "samples_s" not in result["metrics"]


@pytest.mark.parametrize("override, expected_index", [(None, 1), ("cuda:0", 0)])
def test_cuda_mapping_and_memory_preflight_precede_allocations(
    monkeypatch, override, expected_index
):
    # Fake the CUDA discovery interface only; the memory preflight must skip the
    # case before any actual CUDA tensors or framework simulator are allocated.
    if override is None:
        monkeypatch.delenv("QANDLE_BENCH_EFFECTIVE_DEVICE", raising=False)
    else:
        monkeypatch.setenv("QANDLE_BENCH_EFFECTIVE_DEVICE", override)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    selected = []
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: selected.append(device.index))
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(name="synthetic", total_memory=64, major=9, minor=0),
    )
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (64, 64))
    result = worker.run_case(case(device="cuda:1"))
    assert result["status"] == "skipped"
    assert "minimum dense state" in result["reason"]
    assert selected == [expected_index]
    assert result["environment"]["actual_device"] == f"cuda:{expected_index}"
    assert result["metrics"]["minimum_state_bytes"] == 128
    assert "input_checksum" not in result["metrics"]


def test_worker_records_compile_cache_policy(monkeypatch):
    monkeypatch.setenv("QANDLE_BENCH_COMPILE_CACHE", "fresh_per_attempt")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "/unused/test-cache")
    monkeypatch.setenv("TRITON_CACHE_DIR", "/unused/test-triton")
    # A missing GPU returns before any compilation/cache use, but after reporting
    # the parent-provided cache policy. No files are created at these paths.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    result = worker.run_case(case(device="cuda:0"))
    assert result["environment"]["compile_cache_policy"] == "fresh_per_attempt"
    assert result["environment"]["torchinductor_cache_dir"] == "/unused/test-cache"


def test_cpu_gpu_backend_mismatch_is_skipped():
    result = worker.run_case(case(framework="pennylane", pennylane_device="lightning.gpu"))
    assert result["status"] == "skipped"
    assert "CUDA" in result["reason"]


@pytest.mark.parametrize(
    "changes, reason",
    [
        ({"pennylane_device": "lightning.qubit", "diff_method": "backprop"}, "Lightning"),
        (
            {"pennylane_device": "default.qubit", "diff_method": "adjoint", "device": "cuda:0"},
            "CPU execution",
        ),
    ],
)
def test_unsupported_differentiation_device_pairs_are_skipped(changes, reason):
    result = worker.run_case(case(framework="pennylane", **changes))
    assert result["status"] == "skipped"
    assert reason in result["reason"]
    assert result["metrics"]["stage"] == "validation"


@pytest.mark.parametrize(
    "exception, status",
    [
        (MemoryError("synthetic allocation failure"), "oom"),
        (RuntimeError("CUDA out of memory"), "oom"),
        (RuntimeError("unrelated numerical error"), "error"),
    ],
)
def test_handled_failures_are_reported_without_real_large_allocations(
    monkeypatch, exception, status
):
    def fail(*args):
        raise exception

    monkeypatch.setattr(worker, "_execute", fail)
    result = worker.run_case(case())
    assert result["status"] == status
    assert result["error"]["type"] == type(exception).__name__
    json.dumps(result, allow_nan=False)


def test_result_serialization_never_replaces_a_previous_file_with_invalid_json(tmp_path):
    target = tmp_path / "result.json"
    target.write_text('{"previous": true}\n')
    with pytest.raises(ValueError):
        worker._atomic_json(target, {"invalid": float("nan")})
    assert json.loads(target.read_text()) == {"previous": True}
    assert not list(tmp_path.glob(".result.json.*"))


@pytest.mark.skipif(os.name != "posix", reason="Process-group parent guards are POSIX-only")
def test_parent_guard_refuses_to_signal_an_unisolated_caller():
    code = (
        "import os,sys; from qandle_benchmarks.worker import _install_parent_guard; "
        "os.environ['QANDLE_BENCH_PARENT_PID']=str(os.getppid()); "
        "assert os.getpgrp()!=os.getpid(); "
        "assert _install_parent_guard()=='none'; "
        "assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], capture_output=True, timeout=15, check=True)


@pytest.mark.skipif(os.name != "posix", reason="Process-group parent guards are POSIX-only")
def test_worker_and_helper_exit_when_the_controller_is_killed(tmp_path):
    ready = tmp_path / "worker-ready.json"
    spawned = tmp_path / "worker-spawned.json"
    worker_code = """
import json, os, subprocess, sys, time
from pathlib import Path
from qandle_benchmarks.worker import _install_parent_guard
mode = _install_parent_guard()
assert 'torch' not in sys.modules
helper = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])
Path(sys.argv[1]).write_text(json.dumps({
    'worker': os.getpid(), 'helper': helper.pid, 'guard': mode,
}))
while True:
    time.sleep(1)
"""
    controller_code = f"""
import json, os, subprocess, sys, time
from pathlib import Path
environment = dict(os.environ, QANDLE_BENCH_PARENT_PID=str(os.getpid()))
worker = subprocess.Popen(
    [sys.executable, '-c', {worker_code!r}, sys.argv[1]],
    env=environment, start_new_session=True,
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
)
Path(sys.argv[2]).write_text(json.dumps({{'worker': worker.pid}}))
while True:
    time.sleep(1)
"""
    controller = subprocess.Popen(
        [sys.executable, "-c", controller_code, str(ready), str(spawned)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    worker_pid = helper_pid = None

    def active(pid):
        try:
            return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False

    try:
        deadline = time.monotonic() + 10
        while not ready.exists() and time.monotonic() < deadline:
            assert controller.poll() is None, "Disposable test controller exited during setup"
            time.sleep(0.05)
        assert ready.exists(), "Isolated worker did not report readiness"
        description = json.loads(ready.read_text())
        worker_pid, helper_pid = description["worker"], description["helper"]
        assert description["guard"] in ("linux_prctl", "posix_watchdog")
        assert os.getpgid(worker_pid) == worker_pid
        assert os.getpgid(helper_pid) == worker_pid
        controller.kill()
        controller.wait(timeout=5)
        deadline = time.monotonic() + 10
        while (active(worker_pid) or active(helper_pid)) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not active(worker_pid), "Worker survived its controller"
        assert not active(helper_pid), "Compiler-like helper survived its controller"
    finally:
        if controller.poll() is None:
            controller.kill()
        controller.wait(timeout=5)
        if worker_pid is None and spawned.exists():
            worker_pid = json.loads(spawned.read_text())["worker"]
        if worker_pid is not None:
            # Only clean up a group whose known test worker/helper still belongs
            # to that isolated group. Never target this test runner's own group.
            for pid in (worker_pid, helper_pid):
                if pid is None:
                    continue
                try:
                    if os.getpgid(pid) == worker_pid and worker_pid != os.getpgrp():
                        os.killpg(worker_pid, signal.SIGKILL)
                        break
                except ProcessLookupError:
                    pass
