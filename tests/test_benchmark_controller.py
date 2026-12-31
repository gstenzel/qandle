"""Exercise benchmark failure isolation with tiny, disposable Python workers.

No test deliberately exhausts host or GPU memory. The memory-limit case allocates
64 MiB in a subprocess and relies on a much smaller configured RSS budget.
"""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from qandle_benchmarks.controller import DatabaseLock, _stop_process_tree, run_attempt

FAKE_WORKER = r"""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

parser = argparse.ArgumentParser()
parser.add_argument("action")
parser.add_argument("--config", required=True)
parser.add_argument("--result", required=True)
args = parser.parse_args()
config = json.loads(Path(args.config).read_text())
result_path = Path(args.result)
result_path.parent.mkdir(parents=True, exist_ok=True)
(result_path.parent / "worker.pid").write_text(str(os.getpid()))

def result(status="ok", **extra):
    payload = {
        "status": status,
        "metrics": {"samples_s": [0.001, 0.002]},
        "environment": {
            "pid": os.getpid(),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        **extra,
    }
    result_path.write_text(json.dumps(payload))

if args.action == "ok":
    result()
elif args.action == "oom":
    try:
        raise MemoryError("simulated allocation failure")
    except MemoryError as error:
        result("oom", reason=str(error))
    sys.exit(1)
elif args.action == "skip":
    result("skipped", reason="simulated unavailable GPU")
elif args.action == "crash":
    print("simulated native backend failure", flush=True)
    sys.exit(7)
elif args.action == "false_success":
    result()
    sys.exit(9)
elif args.action == "kill":
    os.kill(os.getpid(), signal.SIGKILL)
elif args.action == "timeout":
    time.sleep(30)
elif args.action == "memory":
    allocation = bytearray(64 * 1024 * 1024)
    for offset in range(0, len(allocation), 4096):
        allocation[offset] = 1
    time.sleep(30)
elif args.action == "descendant":
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    (result_path.parent / "descendant.pid").write_text(str(child.pid))
    time.sleep(30)
elif args.action == "descendant_exit":
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    (result_path.parent / "descendant.pid").write_text(str(child.pid))
    result()
elif args.action == "descendant_exit_stubborn":
    ready = result_path.parent / "descendant.ready"
    child_code = (
        "import signal,sys,time; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "Path(sys.argv[1]).write_text('ready'); time.sleep(30)"
    )
    child = subprocess.Popen([sys.executable, "-c", child_code, str(ready)])
    while not ready.exists():
        time.sleep(0.01)
    (result_path.parent / "descendant.pid").write_text(str(child.pid))
    result()
elif args.action == "logs":
    for _ in range(128):
        sys.stdout.write("noise " * 2048)
    sys.stdout.flush()
    print("FINAL_LOG_MARKER", file=sys.stderr, flush=True)
    result()
elif args.action == "bad_json":
    result_path.write_text("{not valid json")
elif args.action == "unknown_status":
    result("invented_status")
elif args.action == "huge_result":
    with result_path.open("wb") as stream:
        for _ in range(128):
            stream.write(b"x" * 65536)
else:
    raise ValueError(args.action)
"""


@pytest.fixture
def fake_worker(tmp_path):
    script = tmp_path / "fake_worker.py"
    script.write_text(FAKE_WORKER)
    return script


@pytest.fixture
def benchmark_config():
    return {
        "framework": "qandle",
        "n_qubits": 2,
        "batch_size": 1,
        "depth": 1,
        "reuploads": 1,
        "device": "cpu",
        "dtype": "float64",
        "mode": "forward",
        "execution": "eager",
        "pennylane_device": "default.qubit",
        "diff_method": "backprop",
        "batch_method": "broadcast",
        "remapping": "tanh",
        "seed": 7,
        "warmup": 0,
        "repeats": 2,
        "threads": 1,
    }


def _attempt(fake_worker, benchmark_config, directory, action, **kwargs):
    return run_attempt(
        benchmark_config,
        workdir=directory,
        timeout_s=kwargs.pop("timeout_s", 5.0),
        max_rss_bytes=kwargs.pop("max_rss_bytes", None),
        worker_command=[sys.executable, str(fake_worker), action],
        poll_interval_s=kwargs.pop("poll_interval_s", 0.02),
        **kwargs,
    )


def _is_alive(pid):
    import psutil

    try:
        process = psutil.Process(pid)
        return process.is_running() and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


@pytest.mark.parametrize("action,status", [("ok", "ok"), ("oom", "oom"), ("skip", "skipped")])
def test_worker_results_survive_process_isolation(
    fake_worker, benchmark_config, tmp_path, action, status
):
    result = _attempt(fake_worker, benchmark_config, tmp_path / action, action)
    assert result["status"] == status
    assert result["environment"]["pid"] != os.getpid()
    assert result["metrics"]["samples_s"] == [0.001, 0.002]
    assert result["wall_seconds"] > 0
    assert Path(result["log_path"]).exists()
    assert result["returncode"] == (1 if action == "oom" else 0)
    if status != "ok":
        assert result["reason"]


@pytest.mark.parametrize(
    "action", ["crash", "false_success", "bad_json", "unknown_status", "huge_result"]
)
def test_bad_workers_are_recorded_and_do_not_prevent_the_next_case(
    fake_worker, benchmark_config, tmp_path, action
):
    failed = _attempt(fake_worker, benchmark_config, tmp_path / action, action)
    assert failed["status"] in {"error", "crashed"}
    assert failed["reason"]
    succeeding = _attempt(fake_worker, benchmark_config, tmp_path / "next", "ok")
    assert succeeding["status"] == "ok"


@pytest.mark.skipif(os.name != "posix", reason="POSIX signal semantics")
def test_sigkill_is_not_mislabeled_as_a_confirmed_oom(fake_worker, benchmark_config, tmp_path):
    result = _attempt(fake_worker, benchmark_config, tmp_path / "killed", "kill")
    assert result["status"] == "killed"
    assert result["returncode"] == -signal.SIGKILL
    assert result["reason"]


def test_timeout_terminates_and_reaps_worker(fake_worker, benchmark_config, tmp_path):
    directory = tmp_path / "timeout"
    result = _attempt(fake_worker, benchmark_config, directory, "timeout", timeout_s=0.5)
    assert result["status"] == "timeout"
    pid = int((directory / "worker.pid").read_text())
    assert not _is_alive(pid)
    assert result["reason"]


def test_host_memory_guard_stops_a_bounded_allocation(fake_worker, benchmark_config, tmp_path):
    result = _attempt(
        fake_worker,
        benchmark_config,
        tmp_path / "memory",
        "memory",
        max_rss_bytes=40 * 1024 * 1024,
    )
    assert result["status"] == "memory_limit"
    assert result["peak_process_tree_rss_bytes"] > 40 * 1024 * 1024
    assert result["reason"]


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group cleanup")
def test_timeout_also_terminates_descendant_processes(fake_worker, benchmark_config, tmp_path):
    directory = tmp_path / "descendant"
    result = _attempt(fake_worker, benchmark_config, directory, "descendant", timeout_s=1.0)
    assert result["status"] == "timeout"
    descendant_pid = int((directory / "descendant.pid").read_text())
    deadline = time.monotonic() + 2.0
    while _is_alive(descendant_pid) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not _is_alive(descendant_pid)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group cleanup")
@pytest.mark.parametrize("action", ["descendant_exit", "descendant_exit_stubborn"])
def test_normal_worker_exit_still_cleans_unobserved_descendants(
    fake_worker, benchmark_config, tmp_path, action
):
    directory = tmp_path / action
    result = _attempt(
        fake_worker,
        benchmark_config,
        directory,
        action,
        poll_interval_s=0.25,
    )
    assert result["status"] == "ok"
    descendant_pid = int((directory / "descendant.pid").read_text())
    try:
        deadline = time.monotonic() + 2.0
        while _is_alive(descendant_pid) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not _is_alive(descendant_pid)
    finally:
        if _is_alive(descendant_pid):
            os.kill(descendant_pid, signal.SIGKILL)


def test_large_stdout_is_drained_and_only_bounded_tail_is_retained(
    fake_worker, benchmark_config, tmp_path
):
    result = _attempt(
        fake_worker,
        benchmark_config,
        tmp_path / "logs",
        "logs",
        log_tail_bytes=4096,
    )
    assert result["status"] == "ok"
    log = Path(result["log_path"]).read_bytes()
    assert len(log) <= 4096
    assert b"FINAL_LOG_MARKER" in log


def test_cpu_worker_does_not_inherit_gpu_visibility(
    fake_worker, benchmark_config, tmp_path, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,7")
    result = _attempt(fake_worker, benchmark_config, tmp_path / "cpu", "ok")
    assert result["environment"]["cuda_visible_devices"] == ""
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3,7"


def test_cuda_worker_selects_requested_logical_gpu_without_loading_cuda(
    fake_worker, benchmark_config, tmp_path, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,7")
    benchmark_config["device"] = "cuda:1"
    result = _attempt(fake_worker, benchmark_config, tmp_path / "cuda", "ok")
    assert result["environment"]["cuda_visible_devices"] == "7"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3,7"


def test_controller_import_does_not_load_quantum_frameworks():
    code = (
        "import json, sys; import qandle_benchmarks.controller; "
        "print(json.dumps({name: name in sys.modules "
        "for name in ('torch', 'pennylane', 'qandle')}))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=10, check=True
    )
    assert json.loads(completed.stdout) == {"torch": False, "pennylane": False, "qandle": False}


def test_database_lock_excludes_a_second_controller_and_releases_normally(tmp_path):
    database = tmp_path / "results.sqlite"
    code = (
        "import sys; from qandle_benchmarks.controller import DatabaseLock; "
        "lock = DatabaseLock(sys.argv[1]); lock.__enter__(); "
        "print('acquired'); lock.__exit__(None, None, None)"
    )
    command = [sys.executable, "-c", code, str(database)]
    with DatabaseLock(database):
        refused = subprocess.run(command, capture_output=True, text=True, timeout=5, check=False)
        assert refused.returncode != 0
        assert "Another benchmark controller" in refused.stderr
    acquired = subprocess.run(command, capture_output=True, text=True, timeout=5, check=True)
    assert acquired.stdout.strip() == "acquired"


@pytest.mark.skipif(os.name != "posix", reason="POSIX signal semantics")
def test_killed_controller_cannot_leave_a_permanent_database_lock(tmp_path):
    database = tmp_path / "results.sqlite"
    marker = tmp_path / "locked"
    code = (
        "import sys,time; from pathlib import Path; "
        "from qandle_benchmarks.controller import DatabaseLock; "
        "lock=DatabaseLock(sys.argv[1]); lock.__enter__(); "
        "Path(sys.argv[2]).write_text('locked'); time.sleep(30)"
    )
    child = subprocess.Popen([sys.executable, "-c", code, str(database), str(marker)])
    try:
        deadline = time.monotonic() + 5.0
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert marker.exists()
        child.kill()
        child.wait(timeout=5)
        with DatabaseLock(database):
            pass
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=5)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
def test_group_permission_error_is_not_hidden_for_live_members(monkeypatch):
    child = SimpleNamespace(pid=1234, wait=lambda timeout: 0)
    process = SimpleNamespace(info={"pid": 1235, "status": "running"})
    fake_psutil = SimpleNamespace(
        wait_procs=lambda processes, timeout: ([], []),
        process_iter=lambda attrs: iter([process]),
        STATUS_ZOMBIE="zombie",
    )

    def kill_group(pid, sig):
        if sig == signal.SIGKILL:
            raise PermissionError("signal denied")

    monkeypatch.setattr(os, "killpg", kill_group)
    monkeypatch.setattr(os, "getpgid", lambda pid: child.pid)
    with pytest.raises(PermissionError, match="signal denied"):
        _stop_process_tree(child, {}, fake_psutil)
