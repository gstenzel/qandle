"""Transactional benchmark history, resumable attempts, and portable exports.

This module deliberately imports no numerical framework. A small controller can
commit results while a separate process allocates a large quantum state. SQLite
is the canonical store: each attempt is committed before the worker starts, and
each terminal result is committed independently. Retrying creates a new attempt
instead of erasing an earlier OOM, timeout, or interrupted run.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sqlite3
import tempfile
import uuid
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
APPLICATION_ID = 0x51424D31  # QBM1: Qandle benchmark schema 1.


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def case_id(config: dict) -> str:
    """Stable identity including framework, workload, precision, and timing policy."""
    return hashlib.sha256(_json(config).encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def _flatten(value: dict, prefix: str) -> dict:
    """Flatten dictionaries while preserving arrays/structured leaves as JSON."""
    output = {}
    for key, child in sorted(value.items()):
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(child, dict):
            output.update(_flatten(child, name))
        elif isinstance(child, (list, tuple)):
            output[name] = _json(child)
        else:
            output[name] = child
    return output


def _csv_record(record: dict) -> dict:
    result = record["result"]
    flattened = {
        key: record[key]
        for key in (
            "run_id",
            "case_id",
            "attempt_id",
            "attempt_number",
            "ordinal",
            "status",
            "started_at",
            "finished_at",
            "latest",
            "run_status",
        )
    }
    flattened.update(_flatten(record["config"], "config"))
    flattened.update(_flatten(result.get("metrics", {}) or {}, "metrics"))
    flattened.update(_flatten(result.get("environment", {}) or {}, "environment"))
    flattened.update(
        _flatten(
            {key: value for key, value in result.items() if key not in ("metrics", "environment")},
            "result",
        )
    )
    # These three columns keep exact JSON types, missing values, raw samples,
    # and future result fields recoverable even from a CSV export.
    flattened["result_json"] = _json(result)
    flattened["settings_json"] = _json(record["settings"])
    flattened["metadata_json"] = _json(record["metadata"])
    return flattened


class ResultsStore:
    """A durable SQLite store with framework-independent case/attempt records.

    Only the controller writes this database; workers write their own temporary
    result files. The runner must hold its controller lock before recovering
    interrupted attempts or resuming a run. Every write method commits before
    returning. Foreign keys and unique case/attempt identities protect history.
    """

    def __init__(self, database: str | Path):
        self.database = str(database)
        if self.database != ":memory:":
            Path(database).parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(self.database, timeout=10, isolation_level=None)
        self._connection.row_factory = sqlite3.Row
        try:
            version = self._connection.execute("PRAGMA user_version").fetchone()[0]
            application_id = self._connection.execute("PRAGMA application_id").fetchone()[0]
            existing_tables = self._connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
            if version not in (0, SCHEMA_VERSION):
                raise ValueError(
                    f"Unsupported benchmark database schema {version}; expected {SCHEMA_VERSION}."
                )
            if version == 0 and (existing_tables or application_id not in (0, APPLICATION_ID)):
                raise ValueError("Refusing to overwrite an existing non-benchmark SQLite database.")
            if version == SCHEMA_VERSION and application_id != APPLICATION_ID:
                raise ValueError("This SQLite file is not a Qandle benchmark database.")
            self._connection.execute("PRAGMA foreign_keys=ON")
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA synchronous=FULL")
            if version == 0:
                self._create_schema()
        except BaseException:
            self._connection.close()
            raise

    @contextmanager
    def _transaction(self):
        self._connection.execute("BEGIN IMMEDIATE")
        try:
            yield
        except BaseException:
            self._connection.rollback()
            raise
        else:
            self._connection.commit()

    def _create_schema(self):
        statements = (
            """CREATE TABLE runs (
                run_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                status TEXT NOT NULL,
                settings_json TEXT NOT NULL,
                metadata_json TEXT NOT NULL
            )""",
            """CREATE TABLE cases (
                run_id TEXT NOT NULL REFERENCES runs(run_id),
                case_id TEXT NOT NULL,
                ordinal INTEGER NOT NULL,
                framework TEXT NOT NULL,
                config_json TEXT NOT NULL,
                PRIMARY KEY (run_id, case_id),
                UNIQUE (run_id, ordinal)
            )""",
            """CREATE TABLE attempts (
                attempt_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                case_id TEXT NOT NULL,
                attempt_number INTEGER NOT NULL,
                status TEXT NOT NULL,
                started_at TEXT NOT NULL,
                finished_at TEXT,
                result_json TEXT NOT NULL,
                FOREIGN KEY (run_id, case_id) REFERENCES cases(run_id, case_id),
                UNIQUE (run_id, case_id, attempt_number)
            )""",
            "CREATE INDEX cases_framework ON cases(framework, run_id)",
            "CREATE INDEX attempts_status ON attempts(run_id, status)",
            "CREATE INDEX attempts_case ON attempts(run_id, case_id, attempt_number)",
        )
        with self._transaction():
            for statement in statements:
                self._connection.execute(statement)
            self._connection.execute(f"PRAGMA application_id={APPLICATION_ID}")
            self._connection.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def close(self):
        self._connection.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def create_run(
        self,
        cases: Iterable[dict],
        settings: dict,
        metadata: dict,
        *,
        run_id: str | None = None,
    ) -> str:
        """Commit a complete run manifest before starting any worker process."""
        run_id = run_id or uuid.uuid4().hex
        if run_id == "latest":
            raise ValueError("'latest' is reserved for selecting the newest run.")
        now = _now()
        with self._transaction():
            self._connection.execute(
                "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?)",
                (run_id, now, now, "running", _json(settings), _json(metadata)),
            )
            count = 0
            for ordinal, config in enumerate(cases):
                identifier = case_id(config)
                try:
                    self._connection.execute(
                        "INSERT INTO cases VALUES (?, ?, ?, ?, ?)",
                        (run_id, identifier, ordinal, config["framework"], _json(config)),
                    )
                except sqlite3.IntegrityError as exc:
                    raise ValueError("A run manifest contains duplicate benchmark cases.") from exc
                count += 1
            if count == 0:
                raise ValueError("A benchmark run must contain at least one case.")
        return run_id

    @staticmethod
    def _run_record(row: sqlite3.Row) -> dict:
        record = dict(row)
        record["settings"] = json.loads(record.pop("settings_json"))
        record["metadata"] = json.loads(record.pop("metadata_json"))
        return record

    def get_run(self, run_id: str = "latest") -> dict:
        """Read a saved run and its original resource/timing policy."""
        query = """SELECT r.*, (SELECT count(*) FROM cases c WHERE c.run_id=r.run_id) AS case_count
                   FROM runs r"""
        if run_id == "latest":
            row = self._connection.execute(
                query + " ORDER BY r.created_at DESC, r.rowid DESC LIMIT 1"
            ).fetchone()
        else:
            row = self._connection.execute(query + " WHERE r.run_id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"Benchmark run {run_id!r} does not exist.")
        return self._run_record(row)

    def list_runs(self) -> list[dict]:
        rows = self._connection.execute(
            """SELECT r.*, (SELECT count(*) FROM cases c WHERE c.run_id=r.run_id) AS case_count
               FROM runs r ORDER BY r.created_at DESC, r.rowid DESC"""
        )
        return [self._run_record(row) for row in rows]

    def pending_cases(self, run_id: str, retry_failed: bool = False) -> list[dict]:
        """Return missing/interrupted cases, optionally including terminal failures."""
        run_id = self.get_run(run_id)["run_id"]
        rows = self._connection.execute(
            """SELECT c.case_id, c.ordinal, c.config_json, a.status AS last_status
               FROM cases c
               LEFT JOIN attempts a ON a.run_id=c.run_id AND a.case_id=c.case_id
                 AND a.attempt_number=(SELECT MAX(a2.attempt_number) FROM attempts a2
                                      WHERE a2.run_id=c.run_id AND a2.case_id=c.case_id)
               WHERE c.run_id=? ORDER BY c.ordinal""",
            (run_id,),
        )
        output = []
        for row in rows:
            status = row["last_status"]
            if (
                status is None
                or status in ("running", "interrupted")
                or (retry_failed and status != "ok")
            ):
                output.append(
                    {
                        "case_id": row["case_id"],
                        "ordinal": row["ordinal"],
                        "config": json.loads(row["config_json"]),
                        "last_status": status,
                    }
                )
        return output

    def start_attempt(self, run_id: str, case_id: str) -> str:
        """Durably record a running attempt before the caller starts its worker."""
        run_id = self.get_run(run_id)["run_id"]
        attempt_id = uuid.uuid4().hex
        now = _now()
        with self._transaction():
            if not self._connection.execute(
                "SELECT 1 FROM cases WHERE run_id=? AND case_id=?", (run_id, case_id)
            ).fetchone():
                raise KeyError(f"Case {case_id!r} is not in run {run_id!r}.")
            previous = self._connection.execute(
                """SELECT attempt_number, status FROM attempts WHERE run_id=? AND case_id=?
                   ORDER BY attempt_number DESC LIMIT 1""",
                (run_id, case_id),
            ).fetchone()
            if previous is not None and previous["status"] == "running":
                raise ValueError("Recover or finish the running attempt before retrying this case.")
            number = 1 if previous is None else previous["attempt_number"] + 1
            self._connection.execute(
                "INSERT INTO attempts VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    attempt_id,
                    run_id,
                    case_id,
                    number,
                    "running",
                    now,
                    None,
                    _json({"status": "running"}),
                ),
            )
            self._connection.execute("UPDATE runs SET updated_at=? WHERE run_id=?", (now, run_id))
        return attempt_id

    def finish_attempt(self, attempt_id: str, result: dict):
        """Commit one terminal result; previously finished attempts cannot be changed."""
        status = result.get("status")
        if not isinstance(status, str) or not status or status == "running":
            raise ValueError("An attempt must finish with a non-running string status.")
        encoded = _json(result)
        now = _now()
        with self._transaction():
            row = self._connection.execute(
                "SELECT run_id, status FROM attempts WHERE attempt_id=?", (attempt_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Benchmark attempt {attempt_id!r} does not exist.")
            if row["status"] != "running":
                raise ValueError("A terminal benchmark attempt is immutable; start a new retry.")
            self._connection.execute(
                "UPDATE attempts SET status=?, finished_at=?, result_json=? WHERE attempt_id=?",
                (status, now, encoded, attempt_id),
            )
            self._connection.execute(
                "UPDATE runs SET updated_at=? WHERE run_id=?", (now, row["run_id"])
            )

    def recover_interrupted(self, run_id: str) -> int:
        """Mark stale workers interrupted after the caller acquires the controller lock."""
        run_id = self.get_run(run_id)["run_id"]
        now = _now()
        result = {
            "status": "interrupted",
            "reason": "Controller stopped before a terminal worker result was committed.",
        }
        with self._transaction():
            cursor = self._connection.execute(
                """UPDATE attempts SET status='interrupted', finished_at=?, result_json=?
                   WHERE run_id=? AND status='running'""",
                (now, _json(result), run_id),
            )
            count = cursor.rowcount
            if count:
                self._connection.execute(
                    "UPDATE runs SET updated_at=? WHERE run_id=?", (now, run_id)
                )
        return count

    def set_run_status(self, run_id: str, status: str):
        if status not in ("running", "completed", "interrupted"):
            raise ValueError("Run status must be running, completed, or interrupted.")
        run_id = self.get_run(run_id)["run_id"]
        with self._transaction():
            self._connection.execute(
                "UPDATE runs SET status=?, updated_at=? WHERE run_id=?", (status, _now(), run_id)
            )

    def iter_results(self, run_id: str | None = None, latest_only: bool = False) -> Iterator[dict]:
        """Stream full attempt records with enough context to reproduce each measurement."""
        conditions = []
        parameters = []
        if run_id is not None:
            conditions.append("a.run_id=?")
            parameters.append(self.get_run(run_id)["run_id"])
        latest = """a.attempt_number=(SELECT MAX(a2.attempt_number) FROM attempts a2
                     WHERE a2.run_id=a.run_id AND a2.case_id=a.case_id)"""
        if latest_only:
            conditions.append(latest)
        query = f"""SELECT a.*, c.ordinal, c.config_json, r.status AS run_status,
                       r.settings_json, r.metadata_json, ({latest}) AS latest
                    FROM attempts a
                    JOIN cases c ON a.run_id=c.run_id AND a.case_id=c.case_id
                    JOIN runs r ON a.run_id=r.run_id"""
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY r.created_at, r.rowid, c.ordinal, a.attempt_number"
        for row in self._connection.execute(query, parameters):
            record = dict(row)
            for source, target in (
                ("config_json", "config"),
                ("settings_json", "settings"),
                ("metadata_json", "metadata"),
                ("result_json", "result"),
            ):
                record[target] = json.loads(record.pop(source))
            record["latest"] = bool(record["latest"])
            yield record

    def export(
        self,
        destination: str | Path,
        format: str = "csv",
        run_id: str | None = None,
        latest_only: bool = False,
    ) -> int:
        """Atomically export all attempts (or only the latest) without loading all rows.

        JSONL preserves nested objects. CSV flattens config, metrics, and worker
        environment fields and includes full JSON columns for lossless recovery.
        Missing memory measurements remain null/empty, never a misleading zero.
        """
        # Both CSV passes share one WAL snapshot: a concurrently finishing worker
        # cannot introduce new columns between header discovery and row export.
        self._connection.execute("BEGIN")
        try:
            return self._export_snapshot(destination, format, run_id, latest_only)
        finally:
            self._connection.rollback()

    def _export_snapshot(self, destination, format, run_id, latest_only):
        if format not in ("csv", "jsonl"):
            raise ValueError("Export format must be csv or jsonl.")
        destination = Path(destination)
        if self.database != ":memory:":
            suffixes = ("", "-wal", "-shm", "-journal", ".lock")
            canonical = str(Path(self.database).resolve())
            protected = {
                Path(base + suffix).resolve()
                for base in (self.database, canonical)
                for suffix in suffixes
            }
            same_file = destination.exists() and any(
                path.exists() and os.path.samefile(destination, path) for path in protected
            )
            if destination.resolve() in protected or same_file:
                raise ValueError(
                    "An export must not overwrite the database, journals, or controller lock."
                )
        destination.parent.mkdir(parents=True, exist_ok=True)
        # A first streaming pass finds heterogeneous CSV fields. This uses memory
        # proportional to the number of columns, not the number of benchmarks.
        columns = {}
        if format == "csv":
            for record in self.iter_results(run_id, latest_only):
                columns.update(dict.fromkeys(_csv_record(record)))
            if not columns:
                columns = dict.fromkeys(("run_id", "case_id", "attempt_id", "status"))
        temporary = None
        count = 0
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=destination.parent,
                prefix=f".{destination.name}.",
                suffix=".tmp",
                delete=False,
            ) as output:
                temporary = Path(output.name)
                writer = None
                if format == "csv":
                    writer = csv.DictWriter(output, fieldnames=list(columns))
                    writer.writeheader()
                for record in self.iter_results(run_id, latest_only):
                    if writer is not None:
                        writer.writerow(_csv_record(record))
                    else:
                        output.write(_json(record) + "\n")
                    count += 1
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, destination)
            temporary = None
            if hasattr(os, "O_DIRECTORY"):
                descriptor = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return count
