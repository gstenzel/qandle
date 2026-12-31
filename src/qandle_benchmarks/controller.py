"""Bounded, process-isolated benchmark supervision (no Torch/PennyLane imports)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from datetime import UTC, datetime
from pathlib import Path

from .config import minimum_tensor_memory

MAX_RESULT_BYTES = 1024 * 1024
WORKER_STATUSES = {"ok", "oom", "error", "skipped"}


def _psutil():
    try:
        import psutil
    except ImportError as error:
        raise RuntimeError(
            "Install benchmarking dependencies with pip install 'qandle[benchmark]'."
        ) from error
    return psutil


class DatabaseLock:
    """One active sweep controller per database; OS releases the lock on death.

    Keep the lock file rather than unlinking it, which would let two processes
    acquire locks on different inodes for the same database pathname.
    """

    def __init__(self, database):
        self.path = Path(str(Path(database).resolve()) + ".lock")
        self.stream = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+b")
        try:
            if os.name == "posix":
                import fcntl

                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            else:
                import msvcrt

                if self.path.stat().st_size == 0:
                    self.stream.write(b"\0")
                    self.stream.flush()
                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            self.stream.close()
            self.stream = None
            raise RuntimeError(f"Another benchmark controller holds {self.path}.") from error
        return self

    def __exit__(self, *_):
        if self.stream is not None:
            if os.name == "posix":
                import fcntl

                fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
            else:
                import msvcrt

                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            self.stream.close()
            self.stream = None


def _cgroup_available_bytes():
    """Read the current process's Linux cgroup memory allowance when exposed."""
    candidates = [
        (Path("/sys/fs/cgroup/memory.max"), Path("/sys/fs/cgroup/memory.current")),
        (
            Path("/sys/fs/cgroup/memory/memory.limit_in_bytes"),
            Path("/sys/fs/cgroup/memory/memory.usage_in_bytes"),
        ),
    ]
    try:
        for line in Path("/proc/self/cgroup").read_text().splitlines():
            _, controllers, relative = line.split(":", 2)
            if controllers == "" and ".." not in Path(relative).parts:
                directory = Path("/sys/fs/cgroup") / relative.lstrip("/")
                candidates.append((directory / "memory.max", directory / "memory.current"))
    except (OSError, ValueError):
        pass
    limits = []
    for maximum, current in candidates:
        try:
            limits.append(
                max(0, int(maximum.read_text().strip()) - int(current.read_text().strip()))
            )
        except (OSError, ValueError):
            continue
    return min(limits) if limits else None


def default_rss_limit_bytes() -> int:
    """At most 8 GiB or half the available host/cgroup RAM, whichever is smaller."""
    available = _psutil().virtual_memory().available
    cgroup_available = _cgroup_available_bytes()
    if cgroup_available is not None:
        available = min(available, cgroup_available)
    limit = min(8 * 1024**3, int(available * 0.5))
    if limit <= 0:
        raise RuntimeError("No available host memory for a benchmark worker.")
    return limit


def collect_run_metadata() -> dict:
    psutil = _psutil()
    metadata = {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "hostname": socket.gethostname(),
        "controller_pid": os.getpid(),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "logical_cpus": psutil.cpu_count(),
        "physical_cpus": psutil.cpu_count(logical=False),
        "host_total_memory_bytes": psutil.virtual_memory().total,
        "host_available_memory_bytes": psutil.virtual_memory().available,
        "cgroup_available_memory_bytes": _cgroup_available_bytes(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "source_root": str(Path(__file__).resolve().parents[2]),
    }
    directory = Path(__file__).resolve().parent
    try:
        revision = (
            subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=directory,
                capture_output=True,
                timeout=5,
                check=True,
            )
            .stdout.decode()
            .strip()
        )
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=directory,
            capture_output=True,
            timeout=5,
            check=True,
        ).stdout
        diff = subprocess.run(
            ["git", "diff", "HEAD", "--binary"],
            cwd=directory,
            capture_output=True,
            timeout=5,
            check=True,
        ).stdout
        metadata.update(
            git_commit=revision,
            git_dirty=bool(status),
            tracked_diff_sha256=hashlib.sha256(diff).hexdigest(),
        )
    except (OSError, subprocess.SubprocessError):
        metadata.update(git_commit=None, git_dirty=None, tracked_diff_sha256=None)
    return metadata


def _worker_environment(config):
    environment = os.environ.copy()
    threads = str(config["threads"])
    for variable in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        environment[variable] = threads
    environment["PYTHONUNBUFFERED"] = "1"
    environment["QANDLE_BENCH_PARENT_PID"] = str(os.getpid())
    # Separate interpreters still execute the source tree containing this runner.
    source = str(Path(__file__).resolve().parents[1])
    existing_path = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = source + (os.pathsep + existing_path if existing_path else "")
    if config["device"] == "cpu":
        environment["CUDA_VISIBLE_DEVICES"] = ""
        environment["QANDLE_BENCH_EFFECTIVE_DEVICE"] = "cpu"
    else:
        ordinal = int(config["device"].split(":", 1)[1])
        inherited = environment.get("CUDA_VISIBLE_DEVICES")
        if inherited is None:
            visible = str(ordinal)
        else:
            choices = [item.strip() for item in inherited.split(",") if item.strip()]
            visible = choices[ordinal] if ordinal < len(choices) else ""
        environment["CUDA_VISIBLE_DEVICES"] = visible
        environment["QANDLE_BENCH_EFFECTIVE_DEVICE"] = "cuda:0"
    return environment


class _LogTail:
    def __init__(self, pipe, maximum):
        self.pipe, self.maximum = pipe, maximum
        self.data = bytearray()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._read, daemon=True)

    def _read(self):
        try:
            while chunk := self.pipe.read(16384):
                with self.lock:
                    self.data.extend(chunk)
                    if len(self.data) > self.maximum:
                        del self.data[: -self.maximum]
        except (OSError, ValueError):
            pass

    def start(self):
        self.thread.start()

    def save(self, destination):
        self.thread.join(timeout=1)
        with self.lock:
            destination.write_bytes(bytes(self.data))
        # Do not block on closing a pipe whose orphan writer has not exited.
        if not self.thread.is_alive():
            self.pipe.close()


def _sample_process_tree(process, tracked, psutil):
    try:
        processes = [process, *process.children(recursive=True)]
    except psutil.Error:
        processes = []
    for item in processes:
        tracked[item.pid] = item
    total = 0
    for item in tuple(tracked.values()):
        try:
            if item.is_running():
                total += item.memory_info().rss
        except psutil.Error:
            continue
    return total


def _signal_process_group(group_id, sig, psutil):
    try:
        os.killpg(group_id, sig)
    except ProcessLookupError:
        pass
    except PermissionError:
        # macOS can return EPERM for a group made up solely of orphaned
        # zombies. Suppress it only after checking that no live group
        # member remains; do not hide a genuine failure to kill a worker.
        for process in psutil.process_iter(["pid", "status"]):
            try:
                same_group = os.getpgid(process.info["pid"]) == group_id
            except ProcessLookupError:
                continue
            if same_group and process.info["status"] != psutil.STATUS_ZOMBIE:
                raise


def _stop_process_tree(child, tracked, psutil):
    """Stop workers and compiler descendants, including inherited stdout writers."""
    live = []
    for process in tuple(tracked.values()):
        try:
            if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                live.append(process)
        except psutil.Error:
            pass
    if os.name == "posix":
        _signal_process_group(child.pid, signal.SIGTERM, psutil)
    else:
        for process in live:
            try:
                process.terminate()
            except psutil.Error:
                pass
    # Popen must reap its direct child to preserve the true exit status. psutil
    # only waits for descendants; it can otherwise reap the worker first.
    descendants = [process for process in live if process.pid != child.pid]
    _, alive = psutil.wait_procs(descendants, timeout=0.25)
    # A worker can spawn helpers and exit between monitor polls. Kill the group
    # after the grace period even if those descendants were never sampled.
    # Give the leader the same grace period and reap it if it exited. On macOS,
    # signaling a group containing only a zombie can raise EPERM. Remaining
    # descendants retain the group and still receive SIGKILL.
    try:
        child.wait(timeout=0.25)
    except subprocess.TimeoutExpired:
        pass
    if os.name == "posix":
        _signal_process_group(child.pid, signal.SIGKILL, psutil)
    for process in alive:
        try:
            process.kill()
        except psutil.Error:
            pass
    if child.poll() is None:
        child.kill()
    try:
        child.wait(timeout=2)
    except subprocess.TimeoutExpired:
        pass


def _read_result(path):
    if path.stat().st_size > MAX_RESULT_BYTES:
        raise ValueError("Worker result exceeds the 1 MiB result limit.")

    def reject_constant(value):
        raise ValueError(f"Non-finite JSON value: {value}")

    result = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    if not isinstance(result, dict) or result.get("status") not in WORKER_STATUSES:
        raise ValueError("Worker returned an invalid result status.")
    if not isinstance(result.get("metrics", {}), dict) or not isinstance(
        result.get("environment", {}), dict
    ):
        raise TypeError("Worker metrics/environment must be JSON objects.")
    return result


def run_attempt(
    config: dict,
    *,
    workdir: Path,
    timeout_s: float,
    max_rss_bytes: int | None,
    worker_command=None,
    poll_interval_s: float = 0.05,
    log_tail_bytes: int = 262144,
) -> dict:
    """Execute exactly one independent case; failures become persistable results.

    The deadline includes interpreter startup, imports, compilation and warmup.
    RSS is sampled across descendants (shared pages may be counted repeatedly).
    This guard is not an OS reservation; SQLite durability also covers a host
    killing the controller itself. A bare SIGKILL is not proof of an OOM.
    """
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be finite and positive.")
    if not math.isfinite(poll_interval_s) or poll_interval_s <= 0 or log_tail_bytes < 1:
        raise ValueError("Polling interval and log-tail size must be positive.")
    if max_rss_bytes is not None and max_rss_bytes < 1:
        raise ValueError("max_rss_bytes must be positive or None.")
    psutil = _psutil()
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    config_path, result_path = workdir / "config.json", workdir / "result.json"
    log_path = workdir / "worker.log"
    config_path.write_text(json.dumps(config, sort_keys=True, allow_nan=False), encoding="utf-8")
    # Attempt directories are unique in normal runs. Never accept a stale result
    # if callers intentionally reuse a directory for a new worker.
    result_path.unlink(missing_ok=True)
    log_path.write_bytes(b"")
    started = time.monotonic()
    minimum = minimum_tensor_memory(config)
    common = {
        "returncode": None,
        "log_path": str(log_path),
        "peak_process_tree_rss_bytes": None,
        "memory_lower_bounds": minimum,
        "max_process_tree_rss_bytes": max_rss_bytes,
        "timeout_s": timeout_s,
        "rss_measurement": "sampled_sum_of_process_tree_rss",
        "rss_poll_interval_s": poll_interval_s,
    }
    if max_rss_bytes is not None and minimum["minimum_host_tensor_bytes"] > max_rss_bytes:
        return {
            **common,
            "status": "skipped",
            "reason": "Minimum host tensor memory exceeds the configured RSS budget.",
            "metrics": {},
            "environment": {},
            "wall_seconds": time.monotonic() - started,
        }
    prefix = (
        list(worker_command)
        if worker_command is not None
        else [sys.executable, str(Path(__file__).with_name("worker.py"))]
    )
    command = [*prefix, "--config", str(config_path), "--result", str(result_path)]
    tracked = {}
    child = None
    tail = None
    result = None
    peak_rss = 0
    worker_exit = None
    compile_cache = None
    try:
        environment = _worker_environment(config)
        if config["framework"] == "qandle" and config["execution"] == "compiled":
            compile_cache = tempfile.TemporaryDirectory(prefix="compile-cache-", dir=workdir)
            environment["TORCHINDUCTOR_CACHE_DIR"] = str(Path(compile_cache.name) / "inductor")
            environment["TRITON_CACHE_DIR"] = str(Path(compile_cache.name) / "triton")
            environment["QANDLE_BENCH_COMPILE_CACHE"] = "fresh_per_attempt"
        child = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=environment,
            start_new_session=(os.name == "posix"),
        )
        process = psutil.Process(child.pid)
        tracked[child.pid] = process
        tail = _LogTail(child.stdout, log_tail_bytes)
        tail.start()
        while True:
            peak_rss = max(peak_rss, _sample_process_tree(process, tracked, psutil))
            worker_exit = child.poll()
            if worker_exit is not None:
                break
            if max_rss_bytes is not None and peak_rss > max_rss_bytes:
                result = {
                    "status": "memory_limit",
                    "reason": "Worker process-tree RSS exceeded the configured host-memory budget.",
                }
                break
            if time.monotonic() - started > timeout_s:
                result = {
                    "status": "timeout",
                    "reason": "Worker exceeded the case deadline (including setup/compilation).",
                }
                break
            time.sleep(poll_interval_s)
        if result is None:
            try:
                result = _read_result(result_path)
            except (OSError, ValueError, TypeError, UnicodeError) as error:
                result = {
                    "status": "error",
                    "reason": f"Worker did not produce a valid result: {error}",
                }
            if worker_exit is not None and worker_exit < 0:
                result = {
                    "status": "killed",
                    "reason": f"Worker terminated by signal {-worker_exit}; OOM is unconfirmed.",
                    "signal": -worker_exit,
                    "possible_oom": worker_exit == -getattr(signal, "SIGKILL", 9),
                }
            elif worker_exit != 0 and result["status"] in {"ok", "skipped"}:
                result = {
                    "status": "error",
                    "reason": f"Worker exited with code {worker_exit} despite reporting success/skip.",
                }
    except KeyboardInterrupt:
        result = {"status": "interrupted", "reason": "Benchmark interrupted by the user."}
    except (OSError, psutil.Error) as error:
        result = {"status": "error", "reason": f"Could not supervise benchmark worker: {error}"}
    finally:
        if child is not None:
            _stop_process_tree(child, tracked, psutil)
            # psutil.wait_procs can reap a process; preserve its original observed
            # return code, particularly for native SIGKILL/OOM crashes.
            if worker_exit is None:
                worker_exit = child.returncode
        if tail is not None:
            tail.save(log_path)
        if compile_cache is not None:
            try:
                compile_cache.cleanup()
            except OSError as error:
                result["cleanup_warning"] = f"Could not remove temporary compiler cache: {error}"
    result.setdefault("metrics", {})
    result.setdefault("environment", {})
    return {
        **result,
        **common,
        "returncode": worker_exit,
        "peak_process_tree_rss_bytes": peak_rss if peak_rss else None,
        "wall_seconds": time.monotonic() - started,
    }
