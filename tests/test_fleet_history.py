"""Unit tests for local fleet snapshot persistence."""

from contextlib import closing
import hashlib
from pathlib import Path
import sqlite3
import tempfile
import unittest

import fleet_history


MODEL_FINGERPRINT = hashlib.sha256(b"test model").hexdigest()
CONFIG_FINGERPRINT = hashlib.sha256(b"test config").hexdigest()


def engine(engine_id, rul, priority="Monitor", cycle=100):
    return {
        "engine_id": engine_id,
        "latest_cycle": cycle,
        "predicted_rul_cycles": rul,
        "priority": priority,
    }


def summary(engine_count):
    return {
        "engine_count": engine_count,
        "critical_count": 0,
        "high_count": 0,
        "monitor_count": engine_count,
        "mean_predicted_rul_cycles": 40.0,
    }


class FleetHistoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temporary_directory.name) / "nested" / "history.sqlite3"

    def tearDown(self):
        self.temporary_directory.cleanup()

    def save(
        self,
        fleet_name,
        records,
        model_fingerprint=MODEL_FINGERPRINT,
        config_fingerprint=CONFIG_FINGERPRINT,
    ):
        return fleet_history.save_snapshot(
            fleet_name=fleet_name,
            engine_records=records,
            summary_metrics=summary(len(records)),
            model_name="RandomForestRegressor",
            model_fingerprint=model_fingerprint,
            config_fingerprint=config_fingerprint,
            database_path=self.database_path,
        )

    def test_initialization_is_idempotent_and_creates_schema(self):
        path = fleet_history.initialize_database(self.database_path)
        self.assertEqual(path, self.database_path)
        self.assertTrue(path.exists())

        fleet_history.initialize_database(self.database_path)
        with closing(sqlite3.connect(path)) as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            tables = {
                row[0]
                for row in connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }

        self.assertEqual(version, fleet_history.SCHEMA_VERSION)
        self.assertIn("fleet_snapshots", tables)
        self.assertIn("fleet_snapshot_engines", tables)

    def test_saves_and_retrieves_summary_and_engine_records(self):
        snapshot_id = self.save(
            "North workshop",
            [engine(1, 18.5, "Critical"), engine(2, 70.0)],
        )

        snapshot = fleet_history.get_snapshot(
            snapshot_id,
            self.database_path,
        )
        self.assertEqual(snapshot["fleet_name"], "North workshop")
        self.assertEqual(snapshot["engine_count"], 2)
        self.assertEqual(snapshot["engines"][0]["engine_id"], 1)
        self.assertEqual(snapshot["engines"][0]["predicted_rul_cycles"], 18.5)
        self.assertEqual(snapshot["engines"][0]["priority"], "Critical")
        self.assertEqual(snapshot["model_fingerprint"], MODEL_FINGERPRINT)

    def test_multiple_snapshots_are_listed_newest_first(self):
        older_id = self.save("Day one", [engine(1, 45.0)])
        newer_id = self.save("Day two", [engine(1, 40.0)])

        snapshots = fleet_history.list_snapshots(self.database_path)
        self.assertEqual(
            [item["snapshot_id"] for item in snapshots],
            [newer_id, older_id],
        )

    def test_deleting_snapshot_removes_its_engine_records(self):
        snapshot_id = self.save("Temporary fleet", [engine(1, 45.0)])

        self.assertTrue(fleet_history.delete_snapshot(snapshot_id, self.database_path))
        self.assertIsNone(fleet_history.get_snapshot(snapshot_id, self.database_path))
        self.assertFalse(fleet_history.delete_snapshot(snapshot_id, self.database_path))

        with closing(sqlite3.connect(self.database_path)) as connection:
            remaining_engines = connection.execute(
                "SELECT COUNT(*) FROM fleet_snapshot_engines"
            ).fetchone()[0]
        self.assertEqual(remaining_engines, 0)

    def test_comparison_identifies_changes_and_added_or_missing_engines(self):
        older_id = self.save(
            "Older",
            [engine(1, 25.0, "High"), engine(2, 60.0)],
        )
        newer_id = self.save(
            "Newer",
            [engine(2, 50.0, "High"), engine(3, 35.0)],
        )

        comparison = fleet_history.compare_snapshots(
            older_id,
            newer_id,
            self.database_path,
        )
        records = {
            record["engine_id"]: record
            for record in comparison["engine_comparisons"]
        }
        self.assertTrue(comparison["model_comparable"])
        self.assertEqual(records[1]["status"], "Missing from newer snapshot")
        self.assertEqual(records[2]["status"], "Worsened")
        self.assertEqual(records[2]["predicted_rul_change_cycles"], -10.0)
        self.assertEqual(records[3]["status"], "Newly observed")
        self.assertTrue(records[2]["priority_changed"])

    def test_different_model_fingerprints_are_not_compared_as_trends(self):
        older_id = self.save("Older", [engine(1, 30.0)])
        newer_id = self.save(
            "Newer",
            [engine(1, 35.0)],
            model_fingerprint=hashlib.sha256(b"updated model").hexdigest(),
        )

        comparison = fleet_history.compare_snapshots(
            older_id,
            newer_id,
            self.database_path,
        )
        self.assertFalse(comparison["model_comparable"])
        self.assertEqual(
            comparison["engine_comparisons"][0]["status"],
            "Not directly comparable (model/config changed)",
        )

    def test_different_configuration_fingerprints_are_not_comparable(self):
        older_id = self.save("Older", [engine(1, 30.0)])
        newer_id = self.save(
            "Newer",
            [engine(1, 35.0)],
            config_fingerprint=hashlib.sha256(b"changed thresholds").hexdigest(),
        )

        comparison = fleet_history.compare_snapshots(
            older_id,
            newer_id,
            self.database_path,
        )
        self.assertFalse(comparison["model_comparable"])

    def test_operational_thresholds_are_included_in_config_fingerprint(self):
        config_path = Path(self.temporary_directory.name) / "rul_config.json"
        config_path.write_text('{"selected_model":"RandomForestRegressor"}')
        first = fleet_history.fingerprint_configuration(
            config_path,
            {"critical": 20, "high": 50},
        )
        second = fleet_history.fingerprint_configuration(
            config_path,
            {"critical": 25, "high": 50},
        )

        self.assertNotEqual(first, second)

    def test_empty_fleet_and_invalid_inputs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty fleet"):
            self.save("Empty", [])
        with self.assertRaisesRegex(ValueError, "fleet name"):
            self.save("   ", [engine(1, 25.0)])
        with self.assertRaisesRegex(ValueError, "Duplicate engine ID"):
            self.save("Duplicate", [engine(1, 25.0), engine(1, 30.0)])
        with self.assertRaisesRegex(ValueError, "engine count"):
            fleet_history.save_snapshot(
                "Mismatch",
                [engine(1, 25.0)],
                summary(2),
                "RandomForestRegressor",
                MODEL_FINGERPRINT,
                CONFIG_FINGERPRINT,
                self.database_path,
            )
        with self.assertRaisesRegex(ValueError, "non-negative"):
            self.save("Invalid RUL", [engine(1, -2.0)])
        with self.assertRaisesRegex(ValueError, "different snapshots"):
            fleet_history.compare_snapshots(1, 1, self.database_path)

    def test_database_errors_are_reported_for_corrupted_database(self):
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.database_path.write_bytes(b"not a sqlite database")

        with self.assertRaises(sqlite3.DatabaseError):
            fleet_history.list_snapshots(self.database_path)


if __name__ == "__main__":
    unittest.main()
