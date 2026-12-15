"""Local SQLite storage for fleet assessment snapshots."""

from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from typing import Mapping, Sequence


DATABASE_ENV_VAR = "MACHINEGUARD_HISTORY_DB"
SCHEMA_VERSION = 1
PRIORITIES = {"Critical", "High", "Monitor"}
FINGERPRINT_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def resolve_database_path(database_path=None):
    """Return a configured path or a predictable per-user application-data path."""
    if database_path is not None:
        return Path(database_path).expanduser()

    configured_path = os.environ.get(DATABASE_ENV_VAR)
    if configured_path:
        return Path(configured_path).expanduser()

    if os.name == "nt":
        data_root = Path(
            os.environ.get(
                "LOCALAPPDATA",
                "",
            )
            or str(Path.home() / "AppData" / "Local")
        )
    else:
        data_root = Path(
            os.environ.get(
                "XDG_DATA_HOME",
                "",
            )
            or str(Path.home() / ".local" / "share")
        )
    return data_root / "MachineGuard" / "fleet_history.sqlite3"


def _connect(database_path):
    path = resolve_database_path(database_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=5.0)
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
    except BaseException:
        connection.close()
        raise
    return connection


def initialize_database(database_path=None):
    """Create the current schema without dropping or overwriting saved history."""
    path = resolve_database_path(database_path)
    with closing(_connect(path)) as connection:
        version = int(connection.execute("PRAGMA user_version").fetchone()[0])
        if version > SCHEMA_VERSION:
            raise sqlite3.DatabaseError(
                f"Fleet history schema version {version} is newer than supported "
                f"version {SCHEMA_VERSION}."
            )

        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS fleet_snapshots (
                    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    fleet_name TEXT NOT NULL,
                    engine_count INTEGER NOT NULL CHECK (engine_count > 0),
                    summary_json TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    model_fingerprint TEXT NOT NULL,
                    config_fingerprint TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS fleet_snapshot_engines (
                    snapshot_id INTEGER NOT NULL,
                    engine_id INTEGER NOT NULL CHECK (engine_id > 0),
                    latest_cycle INTEGER NOT NULL CHECK (latest_cycle > 0),
                    predicted_rul_cycles REAL NOT NULL,
                    priority TEXT NOT NULL
                        CHECK (priority IN ('Critical', 'High', 'Monitor')),
                    PRIMARY KEY (snapshot_id, engine_id),
                    FOREIGN KEY (snapshot_id)
                        REFERENCES fleet_snapshots(snapshot_id)
                        ON DELETE CASCADE
                )
                """
            )
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_fleet_snapshots_created_at
                ON fleet_snapshots(created_at DESC, snapshot_id DESC)
                """
            )
            if version == 0:
                connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
    return path


def fingerprint_file(file_path):
    """Return a SHA-256 fingerprint without loading the complete artifact at once."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint_configuration(config_path, operational_settings):
    """Fingerprint a config file together with the operational settings in use."""
    digest = hashlib.sha256()
    with Path(config_path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    digest.update(b"\0")
    digest.update(
        json.dumps(
            operational_settings,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    )
    return digest.hexdigest()


def _validate_snapshot_id(snapshot_id):
    if isinstance(snapshot_id, bool) or not isinstance(snapshot_id, int):
        raise ValueError("Snapshot ID must be a positive integer.")
    if snapshot_id <= 0:
        raise ValueError("Snapshot ID must be a positive integer.")


def _validate_positive_integer(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a positive whole number.")
    try:
        integer = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label} must be a positive whole number.") from error
    try:
        if float(value) != integer:
            raise ValueError(f"{label} must be a positive whole number.")
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{label} must be a positive whole number.") from error
    if integer <= 0:
        raise ValueError(f"{label} must be a positive whole number.")
    return integer


def _validate_fingerprint(value, label):
    if not isinstance(value, str) or not FINGERPRINT_PATTERN.fullmatch(value):
        raise ValueError(f"{label} must be a 64-character lowercase SHA-256 fingerprint.")
    return value


def _decode_summary(summary_json):
    try:
        value = json.loads(summary_json)
    except (TypeError, json.JSONDecodeError) as error:
        raise ValueError("Snapshot summary data is corrupted.") from error
    if not isinstance(value, dict):
        raise ValueError("Snapshot summary data is corrupted.")
    return value


def _load_snapshot(connection, snapshot_id):
    snapshot = connection.execute(
        """
        SELECT snapshot_id, created_at, fleet_name, engine_count, summary_json,
               model_name, model_fingerprint, config_fingerprint
        FROM fleet_snapshots
        WHERE snapshot_id = ?
        """,
        (snapshot_id,),
    ).fetchone()
    if snapshot is None:
        return None

    engine_rows = connection.execute(
        """
        SELECT engine_id, latest_cycle, predicted_rul_cycles, priority
        FROM fleet_snapshot_engines
        WHERE snapshot_id = ?
        ORDER BY engine_id
        """,
        (snapshot_id,),
    ).fetchall()
    return {
        "snapshot_id": int(snapshot["snapshot_id"]),
        "created_at": snapshot["created_at"],
        "fleet_name": snapshot["fleet_name"],
        "engine_count": int(snapshot["engine_count"]),
        "summary_metrics": _decode_summary(snapshot["summary_json"]),
        "model_name": snapshot["model_name"],
        "model_fingerprint": snapshot["model_fingerprint"],
        "config_fingerprint": snapshot["config_fingerprint"],
        "engines": [
            {
                "engine_id": int(row["engine_id"]),
                "latest_cycle": int(row["latest_cycle"]),
                "predicted_rul_cycles": float(row["predicted_rul_cycles"]),
                "priority": row["priority"],
            }
            for row in engine_rows
        ],
    }


def save_snapshot(
    fleet_name,
    engine_records,
    summary_metrics,
    model_name,
    model_fingerprint,
    config_fingerprint,
    database_path=None,
):
    """Persist validated summary and per-engine results, never telemetry readings."""
    if not isinstance(fleet_name, str):
        raise ValueError("Fleet name must be text.")
    fleet_name = fleet_name.strip()
    if not fleet_name:
        raise ValueError("Enter a fleet name before saving a snapshot.")
    if len(fleet_name) > 100 or any(ord(character) < 32 for character in fleet_name):
        raise ValueError("Fleet name must be 1-100 printable characters.")
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("Model name is required.")
    model_name = model_name.strip()
    if len(model_name) > 200:
        raise ValueError("Model name is too long.")

    model_fingerprint = _validate_fingerprint(
        model_fingerprint,
        "Model fingerprint",
    )
    config_fingerprint = _validate_fingerprint(
        config_fingerprint,
        "Configuration fingerprint",
    )
    if not isinstance(summary_metrics, Mapping):
        raise ValueError("Snapshot summary metrics must be a mapping.")
    summary = dict(summary_metrics)
    try:
        summary_json = json.dumps(
            summary,
            sort_keys=True,
            allow_nan=False,
        )
    except (TypeError, ValueError) as error:
        raise ValueError("Snapshot summary metrics must contain finite JSON values.") from error

    if not isinstance(engine_records, Sequence) or isinstance(
        engine_records, (str, bytes)
    ):
        raise ValueError("Engine assessment records must be a sequence.")
    if not engine_records:
        raise ValueError("Cannot save an empty fleet assessment.")

    validated_records = []
    seen_engine_ids = set()
    for record in engine_records:
        if not isinstance(record, Mapping):
            raise ValueError("Each engine assessment must be a mapping.")
        engine_id = _validate_positive_integer(
            record.get("engine_id"),
            "Engine ID",
        )
        latest_cycle = _validate_positive_integer(
            record.get("latest_cycle"),
            "Latest cycle",
        )
        try:
            predicted_rul = float(record.get("predicted_rul_cycles"))
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("Predicted RUL must be a finite non-negative number.") from error
        if not math.isfinite(predicted_rul) or predicted_rul < 0:
            raise ValueError("Predicted RUL must be a finite non-negative number.")
        priority = record.get("priority")
        if not isinstance(priority, str) or priority not in PRIORITIES:
            raise ValueError("Maintenance priority is invalid.")
        if engine_id in seen_engine_ids:
            raise ValueError(f"Duplicate engine ID in snapshot: {engine_id}.")
        seen_engine_ids.add(engine_id)
        validated_records.append(
            (engine_id, latest_cycle, predicted_rul, priority)
        )

    summary_engine_count = _validate_positive_integer(
        summary.get("engine_count"),
        "Snapshot engine count",
    )
    if summary_engine_count != len(validated_records):
        raise ValueError("Snapshot engine count does not match the engine records.")

    path = initialize_database(database_path)
    created_at = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    with closing(_connect(path)) as connection:
        with connection:
            cursor = connection.execute(
                """
                INSERT INTO fleet_snapshots (
                    created_at, fleet_name, engine_count, summary_json, model_name,
                    model_fingerprint, config_fingerprint
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    fleet_name,
                    len(validated_records),
                    summary_json,
                    model_name,
                    model_fingerprint,
                    config_fingerprint,
                ),
            )
            snapshot_id = int(cursor.lastrowid)
            connection.executemany(
                """
                INSERT INTO fleet_snapshot_engines (
                    snapshot_id, engine_id, latest_cycle,
                    predicted_rul_cycles, priority
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (snapshot_id, *record)
                    for record in validated_records
                ],
            )
    return snapshot_id


def list_snapshots(database_path=None):
    """Return saved snapshot summaries, newest first."""
    path = initialize_database(database_path)
    with closing(_connect(path)) as connection:
        rows = connection.execute(
            """
            SELECT snapshot_id, created_at, fleet_name, engine_count,
                   summary_json, model_name, model_fingerprint, config_fingerprint
            FROM fleet_snapshots
            ORDER BY created_at DESC, snapshot_id DESC
            """
        ).fetchall()
    return [
        {
            "snapshot_id": int(row["snapshot_id"]),
            "created_at": row["created_at"],
            "fleet_name": row["fleet_name"],
            "engine_count": int(row["engine_count"]),
            "summary_metrics": _decode_summary(row["summary_json"]),
            "model_name": row["model_name"],
            "model_fingerprint": row["model_fingerprint"],
            "config_fingerprint": row["config_fingerprint"],
        }
        for row in rows
    ]


def get_snapshot(snapshot_id, database_path=None):
    """Fetch one snapshot and all associated per-engine assessment records."""
    _validate_snapshot_id(snapshot_id)
    path = initialize_database(database_path)
    with closing(_connect(path)) as connection:
        return _load_snapshot(connection, snapshot_id)


def delete_snapshot(snapshot_id, database_path=None):
    """Delete one snapshot; its engine rows are removed by the foreign key."""
    _validate_snapshot_id(snapshot_id)
    path = initialize_database(database_path)
    with closing(_connect(path)) as connection:
        with connection:
            cursor = connection.execute(
                "DELETE FROM fleet_snapshots WHERE snapshot_id = ?",
                (snapshot_id,),
            )
            return cursor.rowcount == 1


def compare_snapshots(older_snapshot_id, newer_snapshot_id, database_path=None):
    """Compare two saved snapshots without implying physical condition changes."""
    _validate_snapshot_id(older_snapshot_id)
    _validate_snapshot_id(newer_snapshot_id)
    if older_snapshot_id == newer_snapshot_id:
        raise ValueError("Choose two different snapshots for comparison.")

    older = get_snapshot(older_snapshot_id, database_path)
    newer = get_snapshot(newer_snapshot_id, database_path)
    if older is None or newer is None:
        raise LookupError("One or both selected fleet snapshots no longer exist.")

    comparable = (
        older["model_fingerprint"] == newer["model_fingerprint"]
        and older["config_fingerprint"] == newer["config_fingerprint"]
    )
    older_by_id = {record["engine_id"]: record for record in older["engines"]}
    newer_by_id = {record["engine_id"]: record for record in newer["engines"]}
    comparisons = []
    for engine_id in sorted(set(older_by_id) | set(newer_by_id)):
        older_record = older_by_id.get(engine_id)
        newer_record = newer_by_id.get(engine_id)
        if older_record is None:
            status = "Newly observed"
            rul_change = None
        elif newer_record is None:
            status = "Missing from newer snapshot"
            rul_change = None
        elif not comparable:
            status = "Not directly comparable (model/config changed)"
            rul_change = (
                newer_record["predicted_rul_cycles"]
                - older_record["predicted_rul_cycles"]
            )
        else:
            rul_change = (
                newer_record["predicted_rul_cycles"]
                - older_record["predicted_rul_cycles"]
            )
            if math.isclose(rul_change, 0.0, rel_tol=0.0, abs_tol=1e-9):
                status = "Unchanged"
            elif rul_change > 0:
                status = "Improved"
            else:
                status = "Worsened"
        comparisons.append(
            {
                "engine_id": engine_id,
                "status": status,
                "older_predicted_rul_cycles": (
                    older_record["predicted_rul_cycles"]
                    if older_record is not None
                    else None
                ),
                "newer_predicted_rul_cycles": (
                    newer_record["predicted_rul_cycles"]
                    if newer_record is not None
                    else None
                ),
                "predicted_rul_change_cycles": rul_change,
                "older_priority": (
                    older_record["priority"] if older_record is not None else None
                ),
                "newer_priority": (
                    newer_record["priority"] if newer_record is not None else None
                ),
                "priority_changed": (
                    older_record["priority"] != newer_record["priority"]
                    if older_record is not None and newer_record is not None
                    else None
                ),
            }
        )

    return {
        "older_snapshot": older,
        "newer_snapshot": newer,
        "model_comparable": comparable,
        "engine_comparisons": comparisons,
    }
