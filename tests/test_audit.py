"""Synthetic edge cases: verify audit safeguards without fitting any model."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tailrisk.audit import compare_prices, read_source, sha256, verify_inputs


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name) / "fixture.csv"
        self.spec = {"id": "fixture", "encoding": "utf-8-sig", "skiprows": 1,
                     "preamble": "description", "columns": ["id", "date", "price"],
                     "date_column": "date", "identifier_columns": ["id"],
                     "numeric_columns": ["price"], "key_columns": ["id", "date"]}

    def read(self, text):
        self.path.write_text(text, encoding="utf-8")
        return read_source(self.path, self.spec, ["", "NA"])

    def test_missing_not_zero_and_identifiers_preserved(self):
        raw, frame, profile, meta, lines = self.read(
            "description\nid,date,price\n000003,2020-01-02,0\n000010,2020-01-03,\n")
        self.assertEqual(frame.id.iloc[0], "000003")
        self.assertEqual(frame.price.iloc[0], 0)
        self.assertTrue(pd.isna(frame.price.iloc[1]))
        self.assertEqual(lines.tolist(), [3, 4])
        self.assertEqual(meta["rows"], 2)

    def test_bad_date_and_numeric_tokens_are_exposed(self):
        _, _, p, _, _ = self.read("description\nid,date,price\na,2020-02-30,BAD\nb,2020-1-2,inf\n")
        p = p.set_index("column")
        self.assertEqual(p.loc["date", "invalid_nonmissing_tokens"], 2)
        self.assertEqual(p.loc["price", "invalid_nonmissing_tokens"], 1)
        self.assertEqual(p.loc["price", "infinite"], 1)

    def test_ragged_record_rejected(self):
        with self.assertRaisesRegex(ValueError, "Malformed"):
            self.read("description\nid,date,price\na,2020-01-01,3,EXTRA\n")

    def test_header_and_preamble_are_not_guessed(self):
        with self.assertRaisesRegex(ValueError, "preamble"):
            self.read("wrong\nid,date,price\na,2020-01-01,3\n")
        with self.assertRaisesRegex(ValueError, "columns"):
            self.read("description\nid,date,CLOSE\na,2020-01-01,3\n")

    def test_duplicate_keys_differ_from_duplicate_rows(self):
        _, _, _, meta, _ = self.read("description\nid,date,price\na,2020-01-01,3\na,2020-01-01,4\n")
        self.assertEqual(meta["duplicate_parsed_keys_extra"], 1)
        self.assertEqual(meta["duplicate_raw_rows_extra"], 0)

    def test_comparison_does_not_count_missing_as_agreement(self):
        dates = pd.date_range("2020-01-01", periods=3)
        a = pd.DataFrame({"date": dates, "price": [100., float("nan"), 30.]})
        b = pd.DataFrame({"date": dates, "price": [100., 4., 30.02]})
        stats, _ = compare_prices(a, b, 0.005)
        self.assertEqual(stats["shared_dates"], 3)
        self.assertEqual(stats["comparable_price_pairs"], 2)
        self.assertEqual(stats["above_tolerance"], 1)
        self.assertEqual(stats["shared_dates_with_unavailable_price"], 1)

    def test_source_change_detected(self):
        self.path.write_text("original", encoding="utf-8")
        record = {"original_path": self.path.name, "raw_path": self.path.name, "sha256": sha256(self.path)}
        config = {"sources": [], "proposal": record}
        verify_inputs(self.path.parent, config)
        self.path.write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            verify_inputs(self.path.parent, config)


if __name__ == "__main__":
    unittest.main()
