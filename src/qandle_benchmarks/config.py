"""Framework-independent experiment grids, with no numerical imports."""

from __future__ import annotations

import itertools
import math
import re


def normalize_device(device: str) -> str:
    if device in ("gpu", "cuda"):
        return "cuda:0"
    if device == "cpu" or re.fullmatch(r"cuda:[0-9]+", device):
        return device
    raise ValueError(f"Unsupported device {device!r}; use cpu or cuda:N.")


def _choices(values, allowed, name):
    values = tuple(dict.fromkeys(values))
    if not values or any(value not in allowed for value in values):
        raise ValueError(f"{name} must contain values from {sorted(allowed)}.")
    return values


def _positive(values, name, maximum=None):
    values = tuple(dict.fromkeys(values))
    if not values or any(type(value) is not int or value < 1 for value in values):
        raise ValueError(f"{name} must contain positive integers.")
    if maximum is not None and max(values) > maximum:
        raise ValueError(f"{name} must be at most {maximum}.")
    return values


def generate_cases(
    *,
    frameworks=("qandle", "pennylane"),
    qubits=(4, 8),
    batch_sizes=(1, 16),
    depths=(1, 4),
    reuploads=(1,),
    devices=("cpu",),
    dtypes=("float64",),
    modes=("forward_backward",),
    qandle_execution=("eager",),
    pennylane_devices=("default.qubit",),
    pennylane_diff_method="auto",
    pennylane_batch_method="auto",
    remapping="tanh",
    seed=42,
    warmup=2,
    repeats=5,
    threads=1,
) -> list[dict]:
    """Expand a Cartesian workload grid with independent framework variants.

    GPU availability is checked by the isolated worker, never by importing a
    framework in the sweep controller. Unsupported combinations become recorded
    skips. A grid is capped at 100,000 cases to protect controller memory.
    """
    frameworks = _choices(frameworks, {"qandle", "pennylane"}, "frameworks")
    qubits = _positive(qubits, "qubits", 62)
    batch_sizes = _positive(batch_sizes, "batch_sizes")
    depths = _positive(depths, "depths")
    reuploads = _positive(reuploads, "reuploads")
    devices = tuple(dict.fromkeys(normalize_device(device) for device in devices))
    if not devices:
        raise ValueError("devices cannot be empty.")
    dtypes = _choices(dtypes, {"float32", "float64"}, "dtypes")
    modes = _choices(modes, {"forward", "forward_backward"}, "modes")
    executions = _choices(qandle_execution, {"eager", "compiled"}, "qandle_execution")
    pl_devices = _choices(
        pennylane_devices,
        {"default.qubit", "lightning.qubit", "lightning.gpu"},
        "pennylane_devices",
    )
    _choices((pennylane_diff_method,), {"auto", "backprop", "adjoint"}, "pennylane_diff_method")
    _choices((pennylane_batch_method,), {"auto", "broadcast", "loop"}, "pennylane_batch_method")
    _choices((remapping,), {"tanh", "none"}, "remapping")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63).")
    if type(warmup) is not int or not 0 <= warmup <= 10000:
        raise ValueError("warmup must be an integer in [0, 10000].")
    _positive((repeats,), "repeats", 10000)
    _positive((threads,), "threads")
    variants = []
    if "qandle" in frameworks:
        variants.extend(
            {
                "framework": "qandle",
                "execution": execution,
                "pennylane_device": "",
                "diff_method": "autograd",
                "batch_method": "native",
            }
            for execution in executions
        )
    if "pennylane" in frameworks:
        for plugin in pl_devices:
            diff = "backprop" if plugin == "default.qubit" else "adjoint"
            batch = "broadcast" if plugin == "default.qubit" else "loop"
            variants.append(
                {
                    "framework": "pennylane",
                    "execution": "eager",
                    "pennylane_device": plugin,
                    "diff_method": diff
                    if pennylane_diff_method == "auto"
                    else pennylane_diff_method,
                    "batch_method": batch
                    if pennylane_batch_method == "auto"
                    else pennylane_batch_method,
                }
            )
    axes = (qubits, batch_sizes, depths, reuploads, devices, dtypes, modes)
    count = math.prod(len(axis) for axis in axes) * len(variants)
    if count > 100000:
        raise ValueError(f"The grid has {count} cases; split it into sweeps of at most 100000.")
    cases = []
    for n, batch, depth, uploads, device, dtype, mode in itertools.product(*axes):
        common = {
            "n_qubits": n,
            "batch_size": batch,
            "depth": depth,
            "reuploads": uploads,
            "device": device,
            "dtype": dtype,
            "mode": mode,
            "remapping": remapping,
            "seed": seed,
            "warmup": warmup,
            "repeats": repeats,
            "threads": threads,
        }
        cases.extend({**common, **variant} for variant in variants)
    return cases


def minimum_tensor_memory(config: dict) -> dict:
    """Conservative lower bounds, never a promise about peak/autograd memory.

    Looping PennyLane workers need at least one state, not a simultaneous batch.
    Their backward graphs can still retain many states. default.qubit currently
    uses complex128 even with float32 inputs, unlike Qandle/Lightning.
    """
    real_bytes = 8 if config["dtype"] == "float64" else 4
    complex_bytes = 2 * real_bytes
    if config["framework"] == "pennylane" and config["pennylane_device"] == "default.qubit":
        complex_bytes = 16
    batch_states = (
        1
        if config["framework"] == "pennylane" and config["batch_method"] == "loop"
        else config["batch_size"]
    )
    state_bytes = (2 ** config["n_qubits"]) * complex_bytes * batch_states
    inputs_bytes = config["batch_size"] * config["n_qubits"] * real_bytes
    weights_bytes = config["reuploads"] * config["depth"] * config["n_qubits"] * 3 * real_bytes
    host_bytes = inputs_bytes + weights_bytes
    if config["device"] == "cpu":
        host_bytes += state_bytes
    return {"minimum_state_bytes": state_bytes, "minimum_host_tensor_bytes": host_bytes}
