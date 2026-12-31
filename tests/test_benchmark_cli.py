"""CLI manifests, isolated dispatch, restart histories, and exports."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from qandle_benchmarks import cli, controller
from qandle_benchmarks.config import generate_cases
from qandle_benchmarks.storage import ResultsStore, case_id


@pytest.fixture
def fake_controller(monkeypatch):
    calls = []
    monkeypatch.setattr(controller, "default_rss_limit_bytes", lambda: 2**30)
    monkeypatch.setattr(controller, "collect_run_metadata", lambda: {"git_commit": "test-source"})

    def run(config, **options):
        calls.append((config, options))
        options["workdir"].mkdir(parents=True, exist_ok=True)
        log = options["workdir"] / "worker.log"
        log.write_text(f"independent {config['framework']} worker")
        return {
            "status": "ok",
            "metrics": {"median_s": 0.1, "samples_s": [0.09, 0.11]},
            "environment": {"output_dtype": "float64"},
            "log_path": str(log),
        }

    monkeypatch.setattr(controller, "run_attempt", run)
    return calls


def _small_run(database, *additional):
    return [
        "run",
        "--database",
        str(database),
        "--qubits",
        "2",
        "--batch-sizes",
        "1",
        "--depths",
        "1",
        "--warmup",
        "0",
        "--repeats",
        "1",
        *additional,
    ]


def _saved_settings():
    return {
        "timeout_s": 2.5,
        "max_rss_bytes": 2**30,
        "interpreters": {"qandle": sys.executable, "pennylane": sys.executable},
    }


def test_dry_run_resolves_axes_without_creating_database(tmp_path, fake_controller, capsys):
    database = tmp_path / "not-created" / "results.sqlite"
    arguments = _small_run(
        database,
        "--devices",
        "cpu",
        "cuda:0",
        "--qandle-execution",
        "eager",
        "compiled",
        "--modes",
        "forward",
        "forward_backward",
        "--dtypes",
        "float32",
        "float64",
        "--dry-run",
    )
    assert cli.main(arguments) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["case_count"] == 24
    assert len(manifest["cases"]) == 24
    assert manifest["settings"]["max_rss_bytes"] == 2**30
    assert not database.parent.exists()
    assert not fake_controller
    assert {
        case["execution"] for case in manifest["cases"] if case["framework"] == "pennylane"
    } == {"eager"}


def test_run_dispatches_each_framework_separately_and_commits_results(tmp_path, fake_controller):
    database = tmp_path / "results.sqlite"
    assert cli.main(_small_run(database, "--timeout", "3.5", "--max-rss-gib", "2")) == 0
    assert [config["framework"] for config, _ in fake_controller] == ["qandle", "pennylane"]
    for config, options in fake_controller:
        assert options["timeout_s"] == 3.5
        assert options["max_rss_bytes"] == 2 * 2**30
        assert Path(options["worker_command"][0]).absolute() == Path(sys.executable).absolute()
        assert Path(options["worker_command"][1]).name == "worker.py"
    with ResultsStore(database) as store:
        run = store.get_run()
        assert run["status"] == "completed"
        records = list(store.iter_results(run["run_id"]))
        assert len(records) == 2
        assert all(record["status"] == "ok" for record in records)
        assert all(
            record["result"]["controller_metadata"]["git_commit"] == "test-source"
            for record in records
        )
        for record in records:
            assert not Path(record["result"]["log_path"]).is_absolute()
            assert (database.parent / record["result"]["log_path"]).is_file()


def test_resume_preserves_failed_attempts_and_only_retries_requested_cases(
    tmp_path, fake_controller
):
    database = tmp_path / "resume.sqlite"
    cases = generate_cases(qubits=(2, 3), batch_sizes=(1,), depths=(1,), warmup=0, repeats=1)
    with ResultsStore(database) as store:
        run = store.create_run(cases, _saved_settings(), {"git_commit": "original-source"})
        success = store.start_attempt(run, case_id(cases[0]))
        store.finish_attempt(success, {"status": "ok"})
        interrupted = store.start_attempt(run, case_id(cases[1]))
        oom = store.start_attempt(run, case_id(cases[2]))
        store.finish_attempt(oom, {"status": "oom", "reason": "test OOM"})
    assert cli.main(["resume", "--database", str(database)]) == 1
    assert [config for config, _ in fake_controller] == [cases[1], cases[3]]
    assert all(options["timeout_s"] == 2.5 for _, options in fake_controller)
    with ResultsStore(database) as store:
        records = list(store.iter_results(run))
        assert (
            next(row for row in records if row["attempt_id"] == interrupted)["status"]
            == "interrupted"
        )
        assert next(row for row in records if row["attempt_id"] == oom)["status"] == "oom"
        assert len(records) == 5
        assert store.get_run(run)["metadata"]["git_commit"] == "original-source"

    fake_controller.clear()
    assert cli.main(["resume", "--database", str(database), "--run-id", run, "--retry-failed"]) == 0
    assert [config for config, _ in fake_controller] == [cases[2]]
    with ResultsStore(database) as store:
        assert len(list(store.iter_results(run))) == 6
        assert all(row["status"] == "ok" for row in store.iter_results(run, latest_only=True))


def test_interruption_is_saved_and_later_resume_finishes_remaining_cases(
    tmp_path, fake_controller, monkeypatch
):
    database = tmp_path / "interrupted.sqlite"
    successful_runner = controller.run_attempt

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(controller, "run_attempt", interrupt)
    assert cli.main(_small_run(database)) == 130
    with ResultsStore(database) as store:
        assert store.get_run()["status"] == "interrupted"
        assert [row["status"] for row in store.iter_results()] == ["interrupted"]
    monkeypatch.setattr(controller, "run_attempt", successful_runner)
    assert cli.main(["resume", "--database", str(database)]) == 0
    assert len(fake_controller) == 2
    with ResultsStore(database) as store:
        assert [row["status"] for row in store.iter_results()] == ["interrupted", "ok", "ok"]


def test_one_controller_error_does_not_abort_the_other_framework(
    tmp_path, fake_controller, monkeypatch
):
    database = tmp_path / "error.sqlite"
    successful_runner = controller.run_attempt

    def fail_one(config, **options):
        if config["framework"] == "qandle":
            raise OSError("test spawn failure")
        return successful_runner(config, **options)

    monkeypatch.setattr(controller, "run_attempt", fail_one)
    assert cli.main(_small_run(database)) == 1
    with ResultsStore(database) as store:
        records = list(store.iter_results())
        assert [row["status"] for row in records] == ["error", "ok"]
        assert "test spawn failure" in records[0]["result"]["error"]
        assert store.get_run()["status"] == "completed"


def test_list_and_export_commands(tmp_path, fake_controller, capsys):
    database = tmp_path / "commands.sqlite"
    assert cli.main(_small_run(database)) == 0
    capsys.readouterr()
    assert cli.main(["--database", str(database), "list", "--json"]) == 0
    runs = json.loads(capsys.readouterr().out)
    assert len(runs) == 1 and runs[0]["case_count"] == 2
    csv_path = tmp_path / "summary.csv"
    jsonl_path = tmp_path / "full.jsonl"
    assert (
        cli.main(
            ["export", "--database", str(database), "--output", str(csv_path), "--latest-only"]
        )
        == 0
    )
    assert (
        cli.main(
            [
                "export",
                "--database",
                str(database),
                "--output",
                str(jsonl_path),
                "--format",
                "jsonl",
            ]
        )
        == 0
    )
    with csv_path.open(newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 2
    assert len(jsonl_path.read_text().splitlines()) == 2


def test_read_commands_do_not_create_a_missing_database(tmp_path, capsys):
    database = tmp_path / "missing.sqlite"
    assert cli.main(["list", "--database", str(database)]) == 2
    assert "does not exist" in capsys.readouterr().err
    assert not database.exists()


def test_existing_controller_lock_prevents_a_second_run(tmp_path, fake_controller, capsys):
    database = tmp_path / "locked.sqlite"
    with controller.DatabaseLock(database):
        assert cli.main(_small_run(database)) == 2
    assert "Another benchmark controller" in capsys.readouterr().err
    assert not fake_controller
    assert not database.exists()


def test_parser_rejects_invalid_timing_and_memory_limits():
    assert cli.build_parser().parse_args(["run"]).dtypes == ("float64",)
    for flag, value in (
        ("--repeats", "0"),
        ("--warmup", "-1"),
        ("--timeout", "nan"),
        ("--max-rss-gib", "0"),
        ("--max-rss-gib", "1e308"),
        ("--max-rss-gib", "1e-30"),
    ):
        with pytest.raises(SystemExit) as error:
            cli.build_parser().parse_args(["run", flag, value])
        assert error.value.code == 2


def test_dry_run_controller_does_not_import_quantum_frameworks(tmp_path):
    source = Path(__file__).resolve().parents[1] / "src"
    script = """
import sys
from qandle_benchmarks.cli import main
assert main(['run', '--qubits', '2', '--batch-sizes', '1', '--depths', '1',
             '--max-rss-gib', '1', '--dry-run']) == 0
assert not {'torch', 'pennylane', 'qandle'} & set(sys.modules)
"""
    environment = os.environ | {"PYTHONPATH": str(source)}
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "benchmark-results").exists()


@pytest.mark.parametrize("policy", ["auto", "explicit"])
def test_resume_rechecks_auto_memory_cap_but_preserves_explicit_budget(
    tmp_path, fake_controller, monkeypatch, policy
):
    database = tmp_path / "budget.sqlite"
    cases = generate_cases(frameworks=("qandle",), qubits=(2,), batch_sizes=(1,), depths=(1,))
    settings = _saved_settings() | {"rss_limit_policy": policy}
    with ResultsStore(database) as store:
        run = store.create_run(cases, settings, {})
    monkeypatch.setattr(controller, "default_rss_limit_bytes", lambda: 2**29)
    assert cli.main(["resume", "--database", str(database)]) == 0
    expected = 2**29 if policy == "auto" else 2**30
    assert fake_controller[0][1]["max_rss_bytes"] == expected
    with ResultsStore(database) as store:
        result = next(store.iter_results(run))["result"]
        assert result["resource_limits"]["max_rss_bytes"] == expected
        assert store.get_run(run)["settings"]["max_rss_bytes"] == 2**30
