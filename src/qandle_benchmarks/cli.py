"""Independent, resumable quantum-simulator benchmark sweeps.

The command-line controller imports no torch, Qandle, or PennyLane. The selected
framework is loaded only inside its fresh worker process, optionally using a
different Python environment for each framework.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sqlite3
import sys
import traceback
from collections import Counter
from pathlib import Path

from .storage import ResultsStore

DEFAULT_DATABASE = "benchmark-results/results.sqlite"


def _positive_int(value):
    integer = int(value)
    if integer < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return integer


def _nonnegative_int(value):
    integer = int(value)
    if integer < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return integer


def _positive_float(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be finite and greater than zero")
    return number


def _rss_gib(value):
    number = _positive_float(value)
    if number < 1 / 2**30 or number > sys.maxsize / 2**30:
        raise argparse.ArgumentTypeError(
            "RSS budget must be between one byte and sys.maxsize bytes"
        )
    if int(number * 2**30) > sys.maxsize:
        raise argparse.ArgumentTypeError("RSS budget exceeds sys.maxsize bytes")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qandle-benchmark",
        description="Benchmark Qandle and PennyLane in isolated processes with durable results.",
    )
    parser.add_argument("--database", default=DEFAULT_DATABASE, help="SQLite result database")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="create and execute a new sweep")
    resume = commands.add_parser("resume", help="continue a saved run without discarding history")
    listing = commands.add_parser("list", help="list saved runs")
    export = commands.add_parser("export", help="export result attempts as CSV or JSONL")
    for command in (run, resume, listing, export):
        command.add_argument("--database", default=argparse.SUPPRESS, help="SQLite result database")

    run.add_argument(
        "--frameworks", nargs="+", choices=("qandle", "pennylane"), default=("qandle", "pennylane")
    )
    run.add_argument("--qubits", nargs="+", type=_positive_int, default=(4, 8))
    run.add_argument("--batch-sizes", nargs="+", type=_positive_int, default=(1, 16))
    run.add_argument("--depths", nargs="+", type=_positive_int, default=(1, 4))
    run.add_argument("--reuploads", nargs="+", type=_positive_int, default=(1,))
    run.add_argument(
        "--devices", nargs="+", default=("cpu",), help="cpu and/or cuda:N (one worker at a time)"
    )
    run.add_argument("--dtypes", nargs="+", choices=("float32", "float64"), default=("float64",))
    run.add_argument(
        "--modes", nargs="+", choices=("forward", "forward_backward"), default=("forward_backward",)
    )
    run.add_argument(
        "--qandle-execution", nargs="+", choices=("eager", "compiled"), default=("eager",)
    )
    run.add_argument(
        "--pennylane-devices",
        nargs="+",
        default=("default.qubit",),
        choices=("default.qubit", "lightning.qubit", "lightning.gpu"),
    )
    run.add_argument(
        "--pennylane-diff-method", choices=("auto", "backprop", "adjoint"), default="auto"
    )
    run.add_argument(
        "--pennylane-batch-method", choices=("auto", "broadcast", "loop"), default="auto"
    )
    run.add_argument("--remapping", choices=("tanh", "none"), default="tanh")
    run.add_argument("--seed", type=_nonnegative_int, default=42)
    run.add_argument("--warmup", type=_nonnegative_int, default=2)
    run.add_argument("--repeats", type=_positive_int, default=5)
    run.add_argument("--threads", type=_positive_int, default=1)
    run.add_argument(
        "--timeout",
        type=_positive_float,
        default=120.0,
        help="wall-time limit in seconds per worker, including imports and compilation",
    )
    run.add_argument(
        "--max-rss-gib",
        type=_rss_gib,
        help="aggregate worker/process-tree host RSS cap; default min(8 GiB, half available memory)",
    )
    run.add_argument(
        "--qandle-python", default=sys.executable, help="Python executable for Qandle cases"
    )
    run.add_argument(
        "--pennylane-python", default=sys.executable, help="Python executable for PennyLane cases"
    )
    run.add_argument(
        "--dry-run",
        action="store_true",
        help="print the resolved manifest without creating files or running workers",
    )

    resume.add_argument("--run-id", default="latest")
    resume.add_argument(
        "--retry-failed",
        action="store_true",
        help="also retry OOM, timeout, error, killed, and skipped cases",
    )
    listing.add_argument("--json", action="store_true", help="print machine-readable run metadata")
    export.add_argument("--format", choices=("csv", "jsonl"), default="csv")
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--run-id", help="export this run; omit for all runs")
    export.add_argument(
        "--latest-only", action="store_true", help="export only the latest attempt for each case"
    )
    return parser


def _interpreter(value: str) -> str:
    candidate = os.path.expanduser(value)
    executable = shutil.which(candidate)
    if executable is None:
        raise ValueError(f"Python executable not found: {value!r}.")
    return str(Path(executable).absolute())


def _settings(args) -> dict:
    from .controller import default_rss_limit_bytes

    return {
        "timeout_s": args.timeout,
        "max_rss_bytes": (
            default_rss_limit_bytes() if args.max_rss_gib is None else int(args.max_rss_gib * 2**30)
        ),
        "rss_limit_policy": "auto" if args.max_rss_gib is None else "explicit",
        "interpreters": {
            "qandle": _interpreter(args.qandle_python),
            "pennylane": _interpreter(args.pennylane_python),
        },
    }


def _cases(args):
    from .config import generate_cases

    return generate_cases(
        frameworks=args.frameworks,
        qubits=args.qubits,
        batch_sizes=args.batch_sizes,
        depths=args.depths,
        reuploads=args.reuploads,
        devices=args.devices,
        dtypes=args.dtypes,
        modes=args.modes,
        qandle_execution=args.qandle_execution,
        pennylane_devices=args.pennylane_devices,
        pennylane_diff_method=args.pennylane_diff_method,
        pennylane_batch_method=args.pennylane_batch_method,
        remapping=args.remapping,
        seed=args.seed,
        warmup=args.warmup,
        repeats=args.repeats,
        threads=args.threads,
    )


def _summary(store: ResultsStore, run_id: str, database: Path) -> int:
    statuses = Counter(record["status"] for record in store.iter_results(run_id, latest_only=True))
    counts = (
        ", ".join(f"{status}={count}" for status, count in sorted(statuses.items()))
        or "no attempts"
    )
    print(f"Run {run_id}: {counts}\nDatabase: {database}", flush=True)
    return int(any(status not in ("ok", "skipped") for status in statuses))


def _execute_run(store, run_id, database, *, retry_failed=False):
    from .controller import collect_run_metadata, default_rss_limit_bytes, run_attempt

    run = store.get_run(run_id)
    settings = run["settings"]
    effective_max_rss = settings["max_rss_bytes"]
    if settings.get("rss_limit_policy") == "auto":
        effective_max_rss = min(effective_max_rss, default_rss_limit_bytes())
    invocation_metadata = collect_run_metadata()
    cases = store.pending_cases(run_id, retry_failed=retry_failed)
    store.set_run_status(run_id, "running")
    worker = str(Path(__file__).with_name("worker.py").resolve())
    artifacts = database.parent / f"{database.name}.artifacts" / run_id
    print(f"Run {run_id}: {len(cases)} pending of {run['case_count']} cases", flush=True)
    try:
        for case in cases:
            config = case["config"]
            attempt_id = store.start_attempt(run_id, case["case_id"])
            workdir = artifacts / case["case_id"] / attempt_id
            command = [settings["interpreters"][config["framework"]], worker]
            try:
                result = run_attempt(
                    config,
                    workdir=workdir,
                    timeout_s=settings["timeout_s"],
                    max_rss_bytes=effective_max_rss,
                    worker_command=command,
                )
            except KeyboardInterrupt:
                result = {"status": "interrupted", "reason": "Interrupted by the user."}
            except Exception:  # noqa: BLE001 - record one failed worker and continue the sweep.
                result = {
                    "status": "error",
                    "reason": "Controller could not start or collect this worker.",
                    "error": traceback.format_exc(),
                }
            # Retain provenance for this invocation even when resuming an old
            # manifest from a newer checkout. Worker metadata identifies the
            # actual framework versions in its separate Python environment.
            result["controller_metadata"] = invocation_metadata
            result["resource_limits"] = {
                "timeout_s": settings["timeout_s"],
                "max_rss_bytes": effective_max_rss,
                "rss_limit_policy": settings.get("rss_limit_policy", "explicit"),
            }
            if result.get("log_path"):
                result["log_path"] = os.path.relpath(result["log_path"], database.parent)
            store.finish_attempt(attempt_id, result)
            reason = str(result.get("reason", "")).replace("\n", " ")[:240]
            print(
                f"[{case['ordinal'] + 1}/{run['case_count']}] {config['framework']} "
                f"{config['device']} n={config['n_qubits']} batch={config['batch_size']} "
                f"depth={config['depth']} -> {result['status']}"
                + (f": {reason}" if reason else ""),
                flush=True,
            )
            if result["status"] == "interrupted":
                store.set_run_status(run_id, "interrupted")
                _summary(store, run_id, database)
                return 130
    except KeyboardInterrupt:
        # Includes interruption between workers or during an atomic DB write.
        # The controller lock is still held here; only our stale attempts exist.
        store.recover_interrupted(run_id)
        store.set_run_status(run_id, "interrupted")
        _summary(store, run_id, database)
        return 130
    store.set_run_status(run_id, "completed")
    return _summary(store, run_id, database)


def _run(args, database):
    from .controller import DatabaseLock, collect_run_metadata

    cases = _cases(args)
    settings = _settings(args)
    if args.dry_run:
        print(
            json.dumps({"case_count": len(cases), "cases": cases, "settings": settings}, indent=2)
        )
        return 0
    with DatabaseLock(database), ResultsStore(database) as store:
        run_id = store.create_run(cases, settings, collect_run_metadata())
        return _execute_run(store, run_id, database)


def _require_database(database):
    if not database.is_file():
        raise ValueError(f"Benchmark database does not exist: {database}")


def _resume(args, database):
    from .controller import DatabaseLock

    _require_database(database)
    with DatabaseLock(database), ResultsStore(database) as store:
        run_id = store.get_run(args.run_id)["run_id"]
        recovered = store.recover_interrupted(run_id)
        if recovered:
            print(f"Recovered {recovered} interrupted worker attempt(s).", flush=True)
        return _execute_run(store, run_id, database, retry_failed=args.retry_failed)


def _list(args, database):
    _require_database(database)
    with ResultsStore(database) as store:
        runs = store.list_runs()
    if args.json:
        print(json.dumps(runs, indent=2))
    else:
        for run in runs:
            print(
                f"{run['run_id']}  {run['created_at']}  {run['status']}  cases={run['case_count']}"
            )
        if not runs:
            print("No benchmark runs have been recorded.")
    return 0


def _export(args, database):
    _require_database(database)
    with ResultsStore(database) as store:
        count = store.export(args.output, args.format, args.run_id, args.latest_only)
    print(f"Exported {count} attempt(s) to {args.output}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    database = Path(args.database).expanduser().resolve()
    try:
        return {"run": _run, "resume": _resume, "list": _list, "export": _export}[args.command](
            args, database
        )
    except KeyboardInterrupt:
        print("Benchmark interrupted.", file=sys.stderr)
        return 130
    except (ValueError, KeyError, RuntimeError, OSError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
