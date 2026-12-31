"""Durable histories and restart/export behavior without numerical frameworks."""

import csv
import json
import sqlite3

import pytest

from qandle_benchmarks import storage as storage_module
from qandle_benchmarks.storage import ResultsStore, case_id


def _case(framework="qandle", **changes):
    case = {"framework": framework, "n_qubits": 4, "batch_size": 2, "depth": 1, "dtype": "float32"}
    return case | changes


def _ok(**changes):
    return {
        "status": "ok",
        "metrics": {"median_s": 0.125, "samples_s": [0.1, 0.15], "peak_gpu_allocated_bytes": None},
        "environment": {"simulation_dtype": "complex128", "output_dtype": "float64"},
    } | changes


def test_case_identity_is_canonical_and_includes_framework():
    assert case_id(_case()) == case_id(dict(reversed(list(_case().items()))))
    assert case_id(_case()) != case_id(_case("pennylane"))
    assert case_id(_case()) != case_id(_case(dtype="float64"))
    with pytest.raises(ValueError):
        case_id(_case(depth=float("nan")))


def test_completed_results_survive_reopen_and_interrupted_worker_is_retried(tmp_path):
    path = tmp_path / "results.sqlite"
    cases = [_case(), _case("pennylane"), _case(n_qubits=8)]
    with ResultsStore(path) as store:
        run = store.create_run(cases, {"timeout_s": 30}, {"git_sha": "abc"})
        finished = store.start_attempt(run, case_id(cases[0]))
        store.finish_attempt(finished, _ok())
        lost = store.start_attempt(run, case_id(cases[1]))
        # A separately opened connection sees both writes before a process could die.
        with sqlite3.connect(path) as database:
            assert database.execute("SELECT count(*) FROM attempts").fetchone()[0] == 2
            assert database.execute("PRAGMA journal_mode").fetchone()[0] == "wal"

    with ResultsStore(path) as resumed:
        assert resumed.get_run()["run_id"] == run
        assert resumed.get_run()["settings"] == {"timeout_s": 30}
        assert resumed.get_run()["case_count"] == 3
        assert resumed.recover_interrupted(run) == 1
        assert resumed.recover_interrupted(run) == 0
        pending = resumed.pending_cases(run)
        assert [row["config"] for row in pending] == cases[1:]
        retry = resumed.start_attempt(run, case_id(cases[1]))
        resumed.finish_attempt(retry, _ok(metrics={"median_s": 0.2}))
        history = list(resumed.iter_results(run))
        assert [row["attempt_id"] for row in history] == [finished, lost, retry]
        assert [row["status"] for row in history] == ["ok", "interrupted", "ok"]
        assert [row["latest"] for row in history] == [True, False, True]
        assert history[0]["result"] == _ok()
        assert len(list(resumed.iter_results(run, latest_only=True))) == 2


@pytest.mark.parametrize("status", ["oom", "memory_limit", "timeout", "killed", "error", "skipped"])
def test_terminal_failures_are_kept_and_only_explicitly_retried(tmp_path, status):
    with ResultsStore(tmp_path / "history.sqlite") as store:
        case = _case()
        run = store.create_run([case], {}, {})
        attempt = store.start_attempt(run, case_id(case))
        store.finish_attempt(attempt, {"status": status, "reason": "controlled test failure"})
        assert store.pending_cases(run) == []
        assert len(store.pending_cases(run, retry_failed=True)) == 1
        with pytest.raises(ValueError, match="immutable"):
            store.finish_attempt(attempt, _ok())
        retry = store.start_attempt(run, case_id(case))
        store.finish_attempt(retry, _ok())
        assert store.pending_cases(run, retry_failed=True) == []
        history = list(store.iter_results(run))
        assert [row["attempt_number"] for row in history] == [1, 2]
        assert [row["status"] for row in history] == [status, "ok"]


def test_invalid_result_and_duplicate_manifest_do_not_partially_commit(tmp_path):
    with ResultsStore(tmp_path / "atomic.sqlite") as store:
        case = _case()
        with pytest.raises(ValueError, match="duplicate"):
            store.create_run([case, case], {}, {})
        assert store.list_runs() == []
        run = store.create_run([case], {}, {})
        attempt = store.start_attempt(run, case_id(case))
        with pytest.raises(ValueError):
            store.finish_attempt(attempt, _ok(metrics={"median_s": float("inf")}))
        assert next(store.iter_results(run))["status"] == "running"
        with pytest.raises(ValueError, match="running attempt"):
            store.start_attempt(run, case_id(case))
        store.finish_attempt(attempt, _ok())
        assert next(store.iter_results(run))["status"] == "ok"


def test_exports_preserve_raw_timings_precision_failure_history_and_nulls(tmp_path):
    path = tmp_path / "data.sqlite"
    with ResultsStore(path) as store:
        cases = [_case(), _case("pennylane")]
        metadata = {"git_sha": "abcdef", "machine": {"cpu": "example"}}
        run = store.create_run(cases, {"timeout_s": 45}, metadata)
        first = store.start_attempt(run, case_id(cases[0]))
        store.finish_attempt(first, {"status": "oom", "reason": "out of memory", "returncode": -9})
        second = store.start_attempt(run, case_id(cases[0]))
        first_result = _ok(new_future_field={"values": [1, None, "a,b\nc"]})
        store.finish_attempt(second, first_result)
        third = store.start_attempt(run, case_id(cases[1]))
        store.finish_attempt(third, _ok(metrics={"median_s": 0.5, "samples_s": [0.4, 0.6]}))
        store.set_run_status(run, "completed")

        csv_path = tmp_path / "export" / "results.csv"
        jsonl_path = tmp_path / "export" / "results.jsonl"
        assert store.export(csv_path, "csv", run) == 3
        assert store.export(jsonl_path, "jsonl", run) == 3
        assert store.export(tmp_path / "latest.csv", "csv", run, latest_only=True) == 2
        with csv_path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert rows[1]["config.framework"] == "qandle"
        assert rows[2]["config.framework"] == "pennylane"
        assert json.loads(rows[1]["metrics.samples_s"]) == [0.1, 0.15]
        assert rows[1]["metrics.peak_gpu_allocated_bytes"] == ""
        assert rows[1]["environment.simulation_dtype"] == "complex128"
        assert json.loads(rows[1]["result_json"]) == first_result
        assert json.loads(rows[1]["metadata_json"]) == metadata
        full = [json.loads(line) for line in jsonl_path.read_text().splitlines()]
        assert full == list(store.iter_results(run))
        assert full[1]["result"]["metrics"]["peak_gpu_allocated_bytes"] is None
        assert full[1]["run_status"] == "completed"
        assert not list(csv_path.parent.glob("*.tmp"))
        with pytest.raises(ValueError, match="overwrite"):
            store.export(path)
        lock_path = path.with_name(path.name + ".lock")
        lock_path.write_text("existing controller inode")
        with pytest.raises(ValueError, match="controller lock"):
            store.export(lock_path)
        assert lock_path.read_text() == "existing controller inode"
        alias = tmp_path / "database-hardlink.sqlite"
        alias.hardlink_to(path)
        with pytest.raises(ValueError, match="overwrite"):
            store.export(alias)
        assert store.get_run(run)["status"] == "completed"


def test_store_rejects_unknown_schemas_and_unrelated_databases(tmp_path):
    future = tmp_path / "future.sqlite"
    with sqlite3.connect(future) as connection:
        connection.execute("PRAGMA user_version=999")
    with pytest.raises(ValueError, match="schema 999"):
        ResultsStore(future)
    unrelated = tmp_path / "other.sqlite"
    with sqlite3.connect(unrelated) as connection:
        connection.execute("CREATE TABLE valuable_data (value TEXT)")
        connection.execute("INSERT INTO valuable_data VALUES ('preserve me')")
    with pytest.raises(ValueError, match="non-benchmark"):
        ResultsStore(unrelated)
    with sqlite3.connect(unrelated) as connection:
        assert connection.execute("SELECT value FROM valuable_data").fetchone()[0] == "preserve me"


def test_empty_exports_and_run_listing_are_well_formed(tmp_path):
    with ResultsStore(tmp_path / "empty.sqlite") as store:
        with pytest.raises(KeyError):
            store.get_run()
        with pytest.raises(ValueError, match="at least one"):
            store.create_run([], {}, {})
        run = store.create_run([_case()], {}, {})
        assert store.list_runs()[0]["run_id"] == run
        assert store.export(tmp_path / "empty.csv") == 0
        assert (tmp_path / "empty.csv").read_text().strip() == "run_id,case_id,attempt_id,status"
        assert store.export(tmp_path / "empty.jsonl", "jsonl") == 0
        assert (tmp_path / "empty.jsonl").read_text() == ""


def test_csv_export_uses_one_snapshot_while_another_controller_commits(tmp_path, monkeypatch):
    database = tmp_path / "snapshot.sqlite"
    cases = [_case(), _case("pennylane")]
    with ResultsStore(database) as reader, ResultsStore(database) as writer:
        run = writer.create_run(cases, {}, {})
        first = writer.start_attempt(run, case_id(cases[0]))
        writer.finish_attempt(first, _ok())
        second = writer.start_attempt(run, case_id(cases[1]))
        original_flatten = storage_module._csv_record
        committed = False

        def finish_during_header_scan(record):
            nonlocal committed
            if not committed:
                writer.finish_attempt(second, _ok(new_metric="arrived during export"))
                committed = True
            return original_flatten(record)

        monkeypatch.setattr(storage_module, "_csv_record", finish_during_header_scan)
        output = tmp_path / "snapshot.csv"
        assert reader.export(output, "csv", run) == 2
        with output.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [row["status"] for row in rows] == ["ok", "running"]
        assert [record["status"] for record in writer.iter_results(run)] == ["ok", "ok"]
