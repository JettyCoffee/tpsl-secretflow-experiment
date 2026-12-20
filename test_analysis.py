import copy
import json
import unittest

from analyze_results import ROOT, analyze, paired_rows
from validate_results import validate


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.doc = json.loads((ROOT / "results/robustness/2026.json").read_text(encoding="utf-8"))

    def test_archive(self):
        rows = analyze(ROOT / "results", ROOT / "data")
        self.assertEqual(len(rows), 27 + 12)
        subset = [r for r in rows if r["series"] == "robustness" and r["epsilon"] == .1]
        self.assertEqual(sum(r["test_auc_delta"] > 0 for r in subset), 4)
        self.assertTrue(all(r["test_bce_delta"] > 0 for r in subset))

    def test_pair_by_seed_not_order(self):
        rows = self.doc["runs"]
        rows[1], rows[7] = rows[7], rows[1]
        result = list(paired_rows(validate(self.doc), 2026, "robustness"))
        row = next(r for r in result if r["epsilon"] == .1)
        self.assertAlmostEqual(row["test_auc_delta"], .0564, places=4)
        self.assertAlmostEqual(row["test_auc_delta_sd"], .0320, places=4)
        self.assertAlmostEqual(row["test_bce_delta"], .1438, places=4)

    def test_duplicate_seed(self):
        self.doc["runs"][0] = self.doc["runs"][3]
        with self.assertRaisesRegex(ValueError, "run matrix"):
            validate(self.doc)

    def test_missing_control(self):
        grouped = validate(self.doc)
        del grouped[("bank_marketing", "plain", None, None)]
        with self.assertRaisesRegex(ValueError, "matched plain"):
            list(paired_rows(grouped, 2026, "robustness"))

    def test_invalid_metrics(self):
        for key, invalid in (("test_bce", -1), ("expected_sda_auc", float("nan"))):
            with self.subTest(metric=key), self.assertRaisesRegex(ValueError, "Invalid metrics"):
                doc = copy.deepcopy(self.doc)
                doc["runs"][0][key] = invalid
                validate(doc)


if __name__ == "__main__":
    unittest.main()
