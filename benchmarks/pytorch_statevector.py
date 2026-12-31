#!/usr/bin/env python3
"""Benchmark Qandle's PyTorch state-vector models with torch.utils.benchmark.

Run from any directory with the repository virtual environment, for example:
    .venv/bin/python benchmarks/pytorch_statevector.py --label baseline
    .venv/bin/python benchmarks/pytorch_statevector.py --label optimized

Results are JSON, including every raw Timer sample. A non-baseline run also
writes a matched-configuration comparison when baseline results are available.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
from pathlib import Path

import torch
from torch.utils.benchmark import Timer

import qandle as q


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = ROOT / "benchmark-results" / "pytorch-statevector"
N_QUBITS = (1, 2, 3, 4, 5)
BATCH_SHAPES = ((), (4,), (2, 3))
DEPTHS = (1, 2, 4)
MODES = ("inference", "forward_backward")


def _git(*args: str) -> str:
    return subprocess.run(
        ("git", *args), cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def _source_metadata() -> dict:
    # Hash the package actually imported, which may be a separate baseline
    # snapshot supplied through PYTHONPATH rather than this checkout.
    package_dir = Path(q.__file__).resolve().parent
    source_files = sorted(package_dir.glob("*.py"))
    source_files.append(Path(__file__).resolve())
    digest = hashlib.sha256()
    for path in source_files:
        digest.update(path.name.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return {
        "repository": str(ROOT),
        "commit": _git("rev-parse", "HEAD"),
        "imported_qandle": str(package_dir),
        "source_files_sha256": digest.hexdigest(),
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "checkout_modified_files": sorted(set(
            _git("diff", "--name-only").splitlines()
            + _git("diff", "--cached", "--name-only").splitlines()
        )),
    }


def _summary(samples: list[float]) -> dict:
    return {
        "samples_seconds": samples,
        "count": len(samples),
        "min_seconds": min(samples),
        "mean_seconds": statistics.fmean(samples),
        "median_seconds": statistics.median(samples),
        "stdev_seconds": statistics.stdev(samples) if len(samples) > 1 else 0.0,
        "max_seconds": max(samples),
    }


def _finite_tensor(value: torch.Tensor) -> bool:
    return bool(torch.isfinite(value).all().item())


def _sanity_check(
    model: q.QNN,
    inputs: torch.Tensor,
    parameters: tuple[torch.Tensor, ...],
    parameter_names: tuple[str, ...],
    batch_shape: tuple[int, ...],
    mode: str,
) -> tuple[dict, object]:
    expected_shape = (*batch_shape, model.n_qubits)
    if mode == "inference":
        with torch.no_grad():
            output = model(inputs)
        gradients = ()
    else:
        output = model(inputs)
        loss = output.square().mean()
        gradients = torch.autograd.grad(loss, (inputs, *parameters))

    assert output.shape == expected_shape, (output.shape, expected_shape)
    assert _finite_tensor(output), "non-finite output"
    if mode == "forward_backward":
        assert output.requires_grad, "training output is detached"
        assert len(gradients) == len(parameters) + 1
        for gradient in gradients:
            assert _finite_tensor(gradient), "non-finite gradient"
        gradient_norms = {
            name: float(gradient.norm())
            for name, gradient in zip(("inputs", *parameter_names), gradients, strict=True)
        }
        loss_value = float(loss.detach())
    else:
        assert not output.requires_grad, "no_grad inference built an autograd graph"
        gradient_norms = {}
        loss_value = float(output.square().mean())
    check = {
        "passed": True,
        "output_shape": list(output.shape),
        "output_dtype": str(output.dtype),
        "output_l2_norm": float(output.detach().norm()),
        "scalar_loss": loss_value,
        "all_outputs_finite": True,
        "all_gradients_finite": mode == "forward_backward",
        "gradient_l2_norms": gradient_norms,
        "output_values": output.detach().cpu().tolist(),
        "gradient_values": {
            name: gradient.detach().cpu().tolist()
            for name, gradient in zip(("inputs", *parameter_names), gradients, strict=False)
        },
    }
    return check, output


def _run_mode(
    *,
    model: q.QNN,
    inputs: torch.Tensor,
    parameters: tuple[torch.Tensor, ...],
    parameter_names: tuple[str, ...],
    batch_shape: tuple[int, ...],
    mode: str,
    repeats: int,
    warmups: int,
    threads: int,
) -> dict:
    def run() -> None:
        if mode == "inference":
            with torch.no_grad():
                model(inputs)
        else:
            loss = model(inputs).square().mean()
            torch.autograd.grad(loss, (inputs, *parameters))

    check, _ = _sanity_check(
        model, inputs, parameters, parameter_names, batch_shape, mode
    )
    for _ in range(warmups):
        run()

    # This Torch version's Timer.timeit() returns one raw sample and performs
    # its own small warmup. Reusing the Timer gives a consistent number=1 for
    # every repetition while retaining all samples in the durable JSON file.
    timer = Timer(
        stmt="run()",
        globals={"run": run},
        label=f"Qandle StronglyEntanglingLayer {mode}",
        num_threads=threads,
    )
    samples = []
    for _ in range(repeats):
        measurement = timer.timeit(number=1)
        samples.extend(float(sample) for sample in measurement.raw_times)
    assert len(samples) == repeats
    return {
        "sanity_check": check,
        "timer": "torch.utils.benchmark.Timer.timeit(number=1)",
        "number_per_sample": 1,
        "repeats": repeats,
        "warmups": warmups,
        "automatic_timer_warmups_per_repeat": 2,
        **_summary(samples),
    }


def _configuration_id(n_qubits: int, batch_shape: tuple[int, ...], depth: int) -> str:
    batch = "unbatched" if not batch_shape else "x".join(str(size) for size in batch_shape)
    return f"{n_qubits}q_depth{depth}_batch-{batch}"


def _configuration_seed(seed: int, config_id: str) -> int:
    seed_bytes = hashlib.sha256(f"{seed}:{config_id}".encode()).digest()[:8]
    return int.from_bytes(seed_bytes, "big")


def benchmark(args: argparse.Namespace) -> dict:
    dtype = getattr(torch, args.dtype)
    torch.set_default_dtype(dtype)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    n_qubits_values = tuple(args.qubits)

    configurations = []
    for n_qubits in n_qubits_values:
        for depth in DEPTHS:
            for batch_shape in BATCH_SHAPES:
                config_id = _configuration_id(n_qubits, batch_shape, depth)
                # Derive a stable seed from the configuration, independent of
                # the order or subset selected for this run.
                seed = _configuration_seed(args.seed, config_id)
                torch.manual_seed(seed)
                model = q.StronglyEntanglingLayer(
                    n_qubits, depth=depth, remapping="tanh", init=None
                ).to(dtype=dtype)
                inputs = torch.randn(
                    *batch_shape,
                    n_qubits,
                    dtype=dtype,
                    device="cpu",
                    requires_grad=True,
                )
                named_parameters = tuple(model.named_parameters())
                parameter_names = tuple(name for name, _ in named_parameters)
                parameters = tuple(parameter for _, parameter in named_parameters)
                print(f"Benchmarking {config_id}", flush=True)
                modes = {
                    mode: _run_mode(
                        model=model,
                        inputs=inputs,
                        parameters=parameters,
                        parameter_names=parameter_names,
                        batch_shape=batch_shape,
                        mode=mode,
                        repeats=args.repeats,
                        warmups=args.warmups,
                        threads=args.threads,
                    )
                    for mode in MODES
                }
                configurations.append(
                    {
                        "id": config_id,
                        "seed": seed,
                        "n_qubits": n_qubits,
                        "batch_shape": list(batch_shape),
                        "depth": depth,
                        "model": "q.StronglyEntanglingLayer",
                        "remapping": "tanh",
                        "parameter_count": sum(p.numel() for p in parameters),
                        "modes": modes,
                    }
                )

    return {
        "schema_version": 1,
        "label": args.label,
        "metadata": {
            "source": _source_metadata(),
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "node": platform.node(),
            "device": "cpu",
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "command": [sys.executable, *sys.argv],
        },
        "settings": {
            "seed": args.seed,
            "per_configuration_seed": "sha256(seed:configuration_id), first 8 bytes",
            "dtype": args.dtype,
            "default_dtype": str(torch.get_default_dtype()),
            "n_qubits": list(n_qubits_values),
            "batch_shapes": [list(shape) for shape in BATCH_SHAPES],
            "depths": list(DEPTHS),
            "modes": list(MODES),
            "model": "q.StronglyEntanglingLayer(n_qubits, depth=depth, remapping='tanh', init=None)",
            "repeats": args.repeats,
            "warmups": args.warmups,
            "timer_threads": args.threads,
            "timer_number_per_sample": 1,
        },
        "configurations": configurations,
    }


def _geometric_mean(values: list[float]) -> float:
    return math.exp(statistics.fmean(math.log(value) for value in values))


def _validate_numerics(before: dict, after: dict, dtype: str, config_id: str, mode: str):
    tolerance = {"float32": (1e-4, 2e-6), "float64": (1e-9, 1e-11)}
    rtol, atol = tolerance[dtype]
    expected = before["sanity_check"]
    actual = after["sanity_check"]
    if expected["gradient_values"].keys() != actual["gradient_values"].keys():
        raise ValueError(f"gradient names differ for {config_id}, {mode}")
    pairs = [(expected["output_values"], actual["output_values"])]
    pairs.extend(
        (expected["gradient_values"][name], actual["gradient_values"][name])
        for name in expected["gradient_values"]
    )
    try:
        for left, right in pairs:
            torch.testing.assert_close(
                torch.as_tensor(left, dtype=getattr(torch, dtype)),
                torch.as_tensor(right, dtype=getattr(torch, dtype)),
                rtol=rtol,
                atol=atol,
            )
    except AssertionError as exc:
        raise ValueError(f"outputs or gradients differ for {config_id}, {mode}: {exc}") from exc


def write_comparison(results_dir: Path, optimized: dict) -> None:
    baseline_path = results_dir / "baseline" / "results.json"
    if optimized["label"] == "baseline" or not baseline_path.exists():
        return
    baseline = json.loads(baseline_path.read_text())
    # Do not let an old report masquerade as the result of a failed comparison.
    for name in ("comparison.json", "comparison.md"):
        (results_dir / name).unlink(missing_ok=True)
    if baseline.get("schema_version") != optimized.get("schema_version"):
        raise ValueError("benchmark schema versions do not match")
    if baseline.get("settings") != optimized.get("settings"):
        raise ValueError("benchmark settings do not match")
    for key in (
        "python_version", "torch_version", "platform", "processor", "node", "device",
        "torch_num_threads", "torch_num_interop_threads",
    ):
        if key not in baseline["metadata"] or baseline["metadata"][key] != optimized["metadata"].get(key):
            raise ValueError(f"benchmark metadata does not match: {key}")
    if baseline["metadata"]["source"].get("benchmark_sha256") != optimized["metadata"]["source"].get("benchmark_sha256") or not baseline["metadata"]["source"].get("benchmark_sha256"):
        raise ValueError("benchmark script hashes do not match")
    baseline_configs = {config["id"]: config for config in baseline["configurations"]}
    optimized_configs = {config["id"]: config for config in optimized["configurations"]}
    if (
        len(baseline_configs) != len(baseline["configurations"])
        or len(optimized_configs) != len(optimized["configurations"])
        or baseline_configs.keys() != optimized_configs.keys()
        or not baseline_configs
    ):
        raise ValueError("benchmark configurations do not match")
    n_qubits_values = tuple(optimized["settings"]["n_qubits"])
    rows = []
    for optimized_config in optimized["configurations"]:
        baseline_config = baseline_configs[optimized_config["id"]]
        for key in ("seed", "n_qubits", "batch_shape", "depth", "model", "remapping", "parameter_count"):
            if baseline_config.get(key) != optimized_config.get(key):
                raise ValueError(f"benchmark configuration {optimized_config['id']} differs: {key}")
        for mode in MODES:
            _validate_numerics(
                baseline_config["modes"][mode], optimized_config["modes"][mode],
                optimized["settings"]["dtype"], optimized_config["id"], mode,
            )
            before = baseline_config["modes"][mode]["mean_seconds"]
            after = optimized_config["modes"][mode]["mean_seconds"]
            rows.append(
                {
                    "id": optimized_config["id"],
                    "n_qubits": optimized_config["n_qubits"],
                    "batch_shape": optimized_config["batch_shape"],
                    "depth": optimized_config["depth"],
                    "mode": mode,
                    "baseline_mean_seconds": before,
                    "optimized_mean_seconds": after,
                    "speedup": before / after,
                    "change_percent": (after / before - 1) * 100,
                }
            )
    comparison = {
        "baseline": "baseline/results.json",
        "optimized": f"{optimized['label']}/results.json",
        "speedup_definition": "baseline mean seconds / optimized mean seconds; values above 1 are faster",
        "overall": {
            mode: {
                "geometric_mean_speedup": _geometric_mean(
                    [row["speedup"] for row in rows if row["mode"] == mode]
                ),
                "mean_change_percent": statistics.fmean(
                    row["change_percent"] for row in rows if row["mode"] == mode
                ),
            }
            for mode in MODES
        },
        "by_n_qubits": [
            {
                "n_qubits": n_qubits,
                "mode": mode,
                "geometric_mean_speedup": _geometric_mean(
                    [
                        row["speedup"]
                        for row in rows
                        if row["mode"] == mode and row["n_qubits"] == n_qubits
                    ]
                ),
            }
            for n_qubits in n_qubits_values
            for mode in MODES
        ],
        "largest_speedup": max(rows, key=lambda row: row["speedup"]),
        "largest_regression": min(rows, key=lambda row: row["speedup"]),
        "configurations": rows,
    }
    (results_dir / "comparison.json").write_text(json.dumps(comparison, indent=2) + "\n")

    lines = [
        "# PyTorch state-vector benchmark comparison",
        "",
        f"Baseline: `{comparison['baseline']}`; optimized: `{comparison['optimized']}`.",
        "Speedup is baseline mean time divided by optimized mean time; values above 1 are faster.",
        "",
        "| Mode | Geometric-mean speedup | Mean change |",
        "|---|---:|---:|",
    ]
    for mode in MODES:
        overall = comparison["overall"][mode]
        lines.append(
            f"| {mode} | {overall['geometric_mean_speedup']:.4f}x | "
            f"{overall['mean_change_percent']:+.2f}% |"
        )
    lines.extend(
        [
            "",
            "| Qubits | Mode | Geometric-mean speedup |",
            "|---:|---|---:|",
        ]
    )
    for row in comparison["by_n_qubits"]:
        lines.append(
            f"| {row['n_qubits']} | {row['mode']} | {row['geometric_mean_speedup']:.4f}x |"
        )
    for title, key in (("Largest speedup", "largest_speedup"), ("Largest regression", "largest_regression")):
        row = comparison[key]
        lines.extend(
            [
                "",
                f"**{title}:** {row['id']}, {row['mode']}: {row['speedup']:.4f}x "
                f"({row['change_percent']:+.2f}%).",
            ]
        )
    lines.extend(["", "All matched raw samples and per-configuration statistics are in the JSON files."])
    (results_dir / "comparison.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True, help="result directory name, e.g. baseline")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument(
        "--qubits",
        type=int,
        nargs="+",
        choices=range(1, 6),
        default=list(N_QUBITS),
        help="qubit counts to benchmark (1-5; default: all)",
    )
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    args = parser.parse_args()
    if args.label in ("", ".", "..") or Path(args.label).name != args.label:
        parser.error("--label must be a single directory name")
    if args.repeats < 2 or args.warmups < 0 or args.threads < 1:
        parser.error("require repeats >= 2, warmups >= 0, and threads >= 1")

    results_dir = args.results_dir.resolve()
    output_dir = results_dir / args.label
    output_dir.mkdir(parents=True, exist_ok=True)
    result = benchmark(args)
    output_path = output_dir / "results.json"
    output_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {output_path}")
    write_comparison(results_dir, result)
    comparison_path = results_dir / "comparison.md"
    if comparison_path.exists():
        print(f"Wrote {comparison_path}")


if __name__ == "__main__":
    main()
