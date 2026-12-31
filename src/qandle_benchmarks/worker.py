"""One independent benchmark case, executed in a disposable subprocess.

This module imports only the standard library until ``run_case`` selects an
adapter. In particular, a PennyLane case never imports Qandle and vice versa.
The parent controller supplies resource limits and persists the resulting JSON.

Both adapters draw data identically with a CPU ``torch.Generator``: normal
inputs of shape (batch, qubits), followed by uniform raw weights in [-0.1, 0.1)
of shape (reuploads, depth, qubits, 3). The requested dtype participates in data
generation. Measurements are local Z expectations; the training loss is the
mean squared expectation. Timings include gradient clearing, forward, loss,
and backward for training, with no optimizer update. Inference uses no_grad.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import importlib.metadata
import json
import math
import os
import platform
import signal
import statistics
import sys
import tempfile
import time
import traceback
from pathlib import Path


class _SkippedCase(Exception):
    """The requested environment/backend combination cannot execute here."""


def _install_parent_guard():
    """Best-effort cleanup of this isolated worker group if its controller dies.

    Only the controller opts in, and the worker must lead its own process group.
    Consequently a standalone invocation cannot accidentally signal its caller's
    shell. Linux uses a kernel parent-death signal without a polling thread.
    """
    mode_variable = "QANDLE_BENCH_PARENT_GUARD"
    os.environ[mode_variable] = "none"
    requested_parent = os.environ.get("QANDLE_BENCH_PARENT_PID")
    if requested_parent is None or os.name != "posix":
        return "none"
    try:
        parent_pid = int(requested_parent)
    except ValueError:
        return "none"
    worker_pid = os.getpid()
    if parent_pid <= 0 or parent_pid == worker_pid or os.getpgrp() != worker_pid:
        return "none"

    def terminate_group(signum=None, frame=None):
        # A later fork or process-group change must not let an inherited handler
        # signal an unrelated group. os._exit still safely stops this process.
        if os.getpid() == worker_pid and os.getpgrp() == worker_pid:
            os.killpg(worker_pid, signal.SIGKILL)
        os._exit(128 + signal.SIGKILL)

    previous_handler = signal.signal(signal.SIGTERM, terminate_group)
    if sys.platform.startswith("linux"):
        try:
            import ctypes

            libc = ctypes.CDLL(None, use_errno=True)
            prctl = libc.prctl
            prctl.argtypes = [
                ctypes.c_int,
                ctypes.c_ulong,
                ctypes.c_ulong,
                ctypes.c_ulong,
                ctypes.c_ulong,
            ]
            prctl.restype = ctypes.c_int
            # PR_SET_PDEATHSIG = 1. The handler also terminates compiler helpers
            # that inherited this worker's isolated process group.
            if prctl(1, signal.SIGTERM, 0, 0, 0) == 0:
                os.environ[mode_variable] = "linux_prctl"
                if os.getppid() != parent_pid:
                    terminate_group()
                return "linux_prctl"
        except (AttributeError, OSError):
            pass

    # Other POSIX platforms, or a restricted prctl implementation, use a small
    # watchdog. Restore SIGTERM's earlier meaning because this fallback does not
    # receive the Linux parent-death signal.
    signal.signal(signal.SIGTERM, previous_handler)
    import threading

    def watch_parent():
        while os.getppid() == parent_pid:
            time.sleep(0.25)
        terminate_group()

    os.environ[mode_variable] = "posix_watchdog"
    if os.getppid() != parent_pid:
        terminate_group()
    threading.Thread(target=watch_parent, name="benchmark-parent-guard", daemon=True).start()
    return "posix_watchdog"


def _utc_now():
    return dt.datetime.now(dt.UTC).isoformat()


def _version(distribution):
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _peak_rss_bytes():
    try:
        import resource

        maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(maximum if sys.platform == "darwin" else maximum * 1024)
    except (ImportError, OSError):
        return None


def _is_oom(exception):
    if isinstance(exception, MemoryError):
        return True
    name = type(exception).__name__.lower()
    message = str(exception).lower()
    return "outofmemory" in name or any(
        marker in message
        for marker in ("out of memory", "cannot allocate memory", "std::bad_alloc")
    )


def _percentile(samples, fraction):
    ordered = sorted(samples)
    position = (len(ordered) - 1) * fraction
    lower, upper = math.floor(position), math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def _summarize(samples, batch_size):
    median = statistics.median(samples)
    return {
        "samples_s": samples,
        "median_s": median,
        "mean_s": statistics.mean(samples),
        "std_s": statistics.pstdev(samples),
        "min_s": min(samples),
        "max_s": max(samples),
        "p10_s": _percentile(samples, 0.1),
        "p90_s": _percentile(samples, 0.9),
        "samples_per_second": batch_size / median if median > 0 else None,
    }


def _checksum(value):
    """Small numerical summaries, outside timed regions, not equivalence proofs."""
    if value is None:
        return None
    if value.is_complex():
        raise ValueError("Benchmark outputs and gradients must be real.")
    flat = value.detach().to(device="cpu").flatten()
    # Accumulate in double even when the adapter deliberately uses single precision.
    summary = flat.double()
    return {
        "sum": summary.sum().item(),
        "sum_squares": summary.square().sum().item(),
        "max_abs": summary.abs().max().item() if summary.numel() else 0.0,
        "prefix": summary[:16].tolist(),
        "shape": list(value.shape),
    }


def _validate(config):
    for key in ("n_qubits", "batch_size", "depth", "reuploads", "repeats", "threads"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(config["warmup"]) is not int or config["warmup"] < 0:
        raise ValueError("warmup must be a nonnegative integer")
    for key, allowed in {
        "framework": ("qandle", "pennylane"),
        "dtype": ("float32", "float64"),
        "mode": ("forward", "forward_backward"),
        "execution": ("eager", "compiled"),
        "remapping": ("tanh", "none"),
    }.items():
        if config[key] not in allowed:
            raise ValueError(f"Unsupported {key}: {config[key]!r}")
    if config["device"] != "cpu" and not config["device"].startswith("cuda:"):
        raise ValueError("device must be cpu or an indexed CUDA device")
    if config["framework"] == "pennylane":
        if config["execution"] != "eager":
            raise _SkippedCase("Compilation is currently benchmarked only for Qandle.")
        if config["batch_method"] not in ("broadcast", "loop"):
            raise ValueError("PennyLane batch_method must be broadcast or loop")
        if config["diff_method"] not in ("backprop", "adjoint"):
            raise ValueError("PennyLane diff_method must be backprop or adjoint")
        if config["pennylane_device"] not in (
            "default.qubit",
            "lightning.qubit",
            "lightning.gpu",
        ):
            raise ValueError("Unsupported PennyLane device")
        if config["pennylane_device"] == "lightning.qubit" and config["device"] != "cpu":
            raise _SkippedCase("lightning.qubit executes on CPU; select device=cpu.")
        if config["pennylane_device"] == "lightning.gpu" and config["device"] == "cpu":
            raise _SkippedCase("lightning.gpu requires an explicit CUDA device.")
        if (
            config["pennylane_device"].startswith("lightning")
            and config["diff_method"] == "backprop"
        ):
            raise _SkippedCase(
                "Lightning does not support backprop; select adjoint differentiation."
            )
        if (
            config["pennylane_device"] == "default.qubit"
            and config["device"].startswith("cuda:")
            and config["diff_method"] == "adjoint"
        ):
            raise _SkippedCase(
                "default.qubit adjoint is a CPU execution path; CUDA benchmarks require backprop."
            )


@contextlib.contextmanager
def _default_dtype(torch, dtype):
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def _qandle_adapter(config, torch, raw, device, dtype):
    import qandle as q

    mapping = None if config["remapping"] == "none" else "tanh"
    n_qubits, depth = config["n_qubits"], config["depth"]
    if config["reuploads"] == 1:
        model = q.StronglyEntanglingLayer(n_qubits, depth=depth, remapping=mapping)
        model = model.to(device=device, dtype=dtype)
        parameters = [model.ansatz.raw_weights]
    else:
        repeated = q.DataReuploading(
            q.AngleEmbedding(n_qubits),
            q.StronglyEntangling(n_qubits, depth=depth, remapping=mapping),
            config["reuploads"],
        )
        model = q.QNN(circuit=repeated).to(device=device, dtype=dtype)
        parameters = [block.raw_weights for block in repeated.ansatze]
    with torch.no_grad():
        for parameter, initial in zip(parameters, raw, strict=True):
            parameter.copy_(initial)
    model.train(config["mode"] == "forward_backward")
    if config["execution"] == "compiled":
        model = torch.compile(model, fullgraph=True)
    metadata = {
        "framework_version": q.__version__,
        "installed_distribution_version": _version("qandle"),
        "framework_source": str(Path(q.__file__).resolve()),
        "backend": "qandle.statevector",
        "differentiation": "torch.autograd",
        "batch_method": "broadcast",
        "simulation_dtype": "complex128" if dtype == torch.float64 else "complex64",
        "simulation_dtype_source": "Qandle state precision selected from model and inputs",
    }
    return model, parameters, lambda: [p.grad for p in parameters], metadata


def _pennylane_adapter(config, torch, raw, device, dtype):
    import numpy as np
    import pennylane as qml

    backend = config["pennylane_device"]
    device_kwargs = {"wires": config["n_qubits"], "shots": None}
    if backend != "default.qubit":
        device_kwargs["c_dtype"] = np.complex128 if dtype == torch.float64 else np.complex64
    try:
        simulator = qml.device(backend, **device_kwargs)
    except (ImportError, qml.exceptions.DeviceError) as error:
        raise _SkippedCase(f"PennyLane device {backend} is unavailable: {error}") from error

    weights = torch.nn.Parameter(raw.to(device=device, dtype=dtype))
    # default.qubit always starts from a CPU |0> state and never moves it, so CUDA
    # parameters raise a device mismatch. An explicit CUDA |0> StatePrep puts the
    # whole simulation on the GPU. Lightning handles its own device placement.
    gpu_state_prep = device.type == "cuda" and backend == "default.qubit"
    if gpu_state_prep:
        zero_state = torch.zeros(
            2 ** config["n_qubits"],
            dtype=torch.complex128 if dtype == torch.float64 else torch.complex64,
            device=device,
        )
        zero_state[0] = 1

    @qml.qnode(simulator, interface="torch", diff_method=config["diff_method"])
    def circuit(inputs, raw_weights):
        if gpu_state_prep:
            qml.StatePrep(zero_state, wires=range(config["n_qubits"]))
        angles = (
            torch.pi * torch.tanh(raw_weights) if config["remapping"] == "tanh" else raw_weights
        )
        for repeat in range(config["reuploads"]):
            qml.AngleEmbedding(inputs, wires=range(config["n_qubits"]), rotation="Y")
            qml.StronglyEntanglingLayers(angles[repeat], wires=range(config["n_qubits"]))
        return tuple(qml.expval(qml.PauliZ(wire)) for wire in range(config["n_qubits"]))

    def forward(inputs):
        if config["batch_method"] == "loop":
            return torch.stack([torch.stack(circuit(row, weights), dim=-1) for row in inputs])
        return torch.stack(circuit(inputs, weights), dim=-1)

    def gradients():
        return [None] * config["reuploads"] if weights.grad is None else list(weights.grad)

    # default.qubit initializes NumPy complex128 |0> and converts it to Torch.
    # Unlike Lightning it exposes no c_dtype option. Reporting this distinction
    # prevents a float32 parameter request from being mistaken for equal simulator
    # precision. No hidden state-preparation operation is added to alter it.
    simulation_dtype = (
        "complex128"
        if (backend == "default.qubit" and not gpu_state_prep) or dtype == torch.float64
        else "complex64"
    )
    metadata = {
        "framework_version": qml.__version__,
        "installed_distribution_version": _version("pennylane"),
        "framework_source": str(Path(qml.__file__).resolve()),
        "backend": backend,
        "backend_version": _version(
            "pennylane-lightning-gpu" if backend == "lightning.gpu" else "pennylane-lightning"
        )
        if backend.startswith("lightning")
        else qml.__version__,
        "differentiation": config["diff_method"],
        "batch_method": config["batch_method"],
        "simulation_dtype": simulation_dtype,
        "simulation_dtype_source": (
            "explicit CUDA StatePrep |0> in the parameter precision (extra first op)"
            if gpu_state_prep
            else "default.qubit complex128 zero initialization"
            if backend == "default.qubit"
            else "explicit Lightning c_dtype"
        ),
        "gpu_state_prep": gpu_state_prep,
    }
    return forward, [weights], gradients, metadata


def _execute(config, environment, metrics):
    _validate(config)
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = str(config["threads"])

    metrics["stage"] = "imports"
    import_start = time.perf_counter()
    import torch

    environment.update(
        torch_version=torch.__version__,
        torch_cuda_version=torch.version.cuda,
        parameter_dtype=config["dtype"],
        requested_device=config["device"],
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        effective_device_override=os.environ.get("QANDLE_BENCH_EFFECTIVE_DEVICE"),
        compile_cache_policy=os.environ.get("QANDLE_BENCH_COMPILE_CACHE", "pytorch_default_shared"),
        torchinductor_cache_dir=os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
        triton_cache_dir=os.environ.get("TRITON_CACHE_DIR"),
    )
    torch.set_num_threads(config["threads"])
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        # Unit tests can invoke multiple cases in one interpreter. Actual sweeps
        # start a fresh process for each case, so this is not a fallback policy.
        pass
    environment.update(
        torch_threads=torch.get_num_threads(),
        torch_interop_threads=torch.get_num_interop_threads(),
        omp_num_threads=os.environ["OMP_NUM_THREADS"],
        mkl_num_threads=os.environ["MKL_NUM_THREADS"],
    )
    is_cuda = config["device"].startswith("cuda:")
    if is_cuda:
        metrics["stage"] = "gpu_preflight"
        if not torch.cuda.is_available():
            raise _SkippedCase("CUDA is unavailable in this worker; no CPU fallback was used.")
        # The controller restricts visibility and explicitly marks the remapping.
        # Standalone worker invocations retain the requested logical CUDA index.
        device = torch.device(os.environ.get("QANDLE_BENCH_EFFECTIVE_DEVICE", config["device"]))
        if device.type != "cuda":
            raise ValueError("A CUDA benchmark must not be remapped to a CPU device.")
        if device.index is None or device.index >= torch.cuda.device_count():
            raise _SkippedCase(f"Requested CUDA device {device} is unavailable in this worker.")
        torch.cuda.set_device(device)
        properties = torch.cuda.get_device_properties(device)
        environment.update(
            actual_device=str(device),
            gpu_name=properties.name,
            gpu_total_memory_bytes=properties.total_memory,
            gpu_compute_capability=[properties.major, properties.minor],
        )
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        # This is deliberately a lower bound: training graphs, compiler buffers,
        # observable workspaces, and native backend allocations need more memory.
        complex_bytes = (
            16
            if (
                config["dtype"] == "float64"
                or config["framework"] == "pennylane"
                and config["pennylane_device"] == "default.qubit"
            )
            else 8
        )
        states = (
            config["batch_size"]
            if (config["framework"] == "qandle" or config["batch_method"] == "broadcast")
            else 1
        )
        minimum_state_bytes = states * 2 ** config["n_qubits"] * complex_bytes
        metrics["minimum_state_bytes"] = minimum_state_bytes
        environment["gpu_free_memory_bytes_before_setup"] = free_bytes
        environment["gpu_total_memory_bytes"] = total_bytes
        if minimum_state_bytes > free_bytes:
            raise _SkippedCase(
                f"The minimum dense state needs {minimum_state_bytes} GPU bytes, "
                f"but only {free_bytes} bytes are free before setup."
            )
    else:
        device = torch.device("cpu")
        environment["actual_device"] = "cpu"

    # Import the selected package only, and account for its import separately.
    metrics["stage"] = "imports"
    if config["framework"] == "qandle":
        import qandle  # noqa: F401
    else:
        import pennylane  # noqa: F401
    metrics["import_s"] = time.perf_counter() - import_start

    setup_start = time.perf_counter()
    metrics["stage"] = "setup"
    dtype = getattr(torch, config["dtype"])
    with _default_dtype(torch, dtype):
        generator = torch.Generator(device="cpu").manual_seed(config["seed"])
        inputs = torch.randn(
            config["batch_size"], config["n_qubits"], generator=generator, dtype=dtype
        ).to(device=device)
        raw = (
            torch.rand(
                config["reuploads"],
                config["depth"],
                config["n_qubits"],
                3,
                generator=generator,
                dtype=dtype,
            )
            * 0.2
            - 0.1
        )
        is_training = config["mode"] == "forward_backward"
        inputs.requires_grad_(is_training)
        adapter = _qandle_adapter if config["framework"] == "qandle" else _pennylane_adapter
        forward, parameters, gradients, metadata = adapter(config, torch, raw, device, dtype)
        environment.update(metadata)
        environment["input_generation"] = (
            "CPU Generator(seed): randn inputs, then rand*0.2-0.1 weights"
        )
        environment["input_dtype"] = str(inputs.dtype).removeprefix("torch.")
        metrics["input_checksum"] = _checksum(inputs)
        metrics["raw_weights_checksum"] = _checksum(raw)
        del raw

        def synchronize():
            if is_cuda:
                torch.cuda.synchronize(device)

        def step():
            if is_training:
                inputs.grad = None
                for parameter in parameters:
                    parameter.grad = None
                output = forward(inputs)
                output.square().mean().backward()
            else:
                with torch.no_grad():
                    output = forward(inputs)
            return output.detach()

        def timed_step():
            synchronize()
            started = time.perf_counter()
            output = step()
            synchronize()
            return output, time.perf_counter() - started

        synchronize()
        metrics["setup_s"] = time.perf_counter() - setup_start
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(device)
        metrics["stage"] = "first_call"
        first_output, metrics["first_call_s"] = timed_step()
        if tuple(first_output.shape) != (config["batch_size"], config["n_qubits"]):
            raise ValueError(f"Unexpected benchmark output shape: {tuple(first_output.shape)}")
        if not torch.isfinite(first_output).all().item():
            raise ValueError("Benchmark produced nonfinite outputs.")
        environment["output_dtype"] = str(first_output.dtype).removeprefix("torch.")
        environment["output_device"] = str(first_output.device)
        metrics["output_checksum"] = _checksum(first_output)
        if is_training:
            if inputs.grad is None or any(p.grad is None for p in parameters):
                raise ValueError("Training benchmark did not compute all input/weight gradients.")
            if not torch.isfinite(inputs.grad).all().item() or any(
                not torch.isfinite(p.grad).all().item() for p in parameters
            ):
                raise ValueError("Benchmark produced nonfinite gradients.")
            metrics["input_gradient_checksum"] = _checksum(inputs.grad)
            metrics["weight_gradient_checksums"] = [_checksum(gradient) for gradient in gradients()]
        del first_output
        metrics["stage"] = "warmup"
        metrics["warmup_samples_s"] = []
        for _ in range(config["warmup"]):
            _, elapsed = timed_step()
            metrics["warmup_samples_s"].append(elapsed)
        metrics["warmup_s"] = sum(metrics["warmup_samples_s"])
        if is_cuda:
            metrics["initial_peak_torch_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated(
                device
            )
            metrics["initial_peak_torch_gpu_reserved_bytes"] = torch.cuda.max_memory_reserved(
                device
            )
            torch.cuda.reset_peak_memory_stats(device)
        metrics["stage"] = "measurement"
        samples = []
        for _ in range(config["repeats"]):
            _, elapsed = timed_step()
            samples.append(elapsed)
        metrics.update(_summarize(samples, config["batch_size"]))
        metrics["peak_torch_gpu_allocated_bytes"] = (
            torch.cuda.max_memory_allocated(device) if is_cuda else None
        )
        metrics["peak_torch_gpu_reserved_bytes"] = (
            torch.cuda.max_memory_reserved(device) if is_cuda else None
        )
        # Native simulator allocations are outside the Torch allocator. An
        # unmeasured peak must remain null rather than appearing as zero memory.
        metrics["peak_native_gpu_allocated_bytes"] = None
        environment["gpu_memory_scope"] = (
            "torch_allocator_only; native Lightning allocations are not measured"
            if is_cuda
            and config["framework"] == "pennylane"
            and config["pennylane_device"] == "lightning.gpu"
            else "torch_allocator_only"
            if is_cuda
            else "not_applicable"
        )
        environment["timing_scope"] = (
            "gradient_clear+forward+mean_square_loss+backward; no optimizer"
            if is_training
            else "forward under torch.no_grad"
        )
        environment["synchronization"] = (
            "torch.cuda.synchronize before/after each sample" if is_cuda else "CPU wall clock"
        )
        metrics["stage"] = "complete"


def run_case(config: dict) -> dict:
    """Execute a case; return JSON-compatible diagnostics for handled failures.

    OS kills, native aborts, and controller-enforced limits cannot be caught here;
    the supervisor records those separately from this result protocol.
    """
    started = time.perf_counter()
    environment = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_model": _cpu_model(),
        "logical_cpu_count": os.cpu_count(),
        "worker_pid": os.getpid(),
        "parent_guard": os.environ.get("QANDLE_BENCH_PARENT_GUARD", "none"),
        "started_at": _utc_now(),
    }
    metrics = {"stage": "validation"}
    result = {"status": "ok", "metrics": metrics, "environment": environment}
    try:
        _execute(config, environment, metrics)
    except _SkippedCase as exception:
        result.update(status="skipped", reason=str(exception))
    except ModuleNotFoundError as exception:
        result.update(status="skipped", reason=f"Required package is unavailable: {exception}")
    except Exception as exception:  # noqa: BLE001 - worker failure is a structured result
        result.update(
            status="oom" if _is_oom(exception) else "error",
            reason=str(exception)[:8192],
            error={
                "type": type(exception).__name__,
                "message": str(exception)[:8192],
                "traceback": "".join(traceback.format_exception(exception))[-16000:],
            },
        )
    metrics["worker_peak_rss_bytes"] = _peak_rss_bytes()
    metrics["worker_total_s"] = time.perf_counter() - started
    environment["finished_at"] = _utc_now()
    return result


def _atomic_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, allow_nan=False, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    _install_parent_guard()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--result", required=True, type=Path)
    arguments = parser.parse_args(argv)
    with arguments.config.open(encoding="utf-8") as handle:
        config = json.load(handle)
    result = run_case(config)
    _atomic_json(arguments.result, result)
    print(json.dumps({"status": result["status"], "stage": result["metrics"]["stage"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
