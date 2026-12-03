"""Checks posterior comparisons, paired allocations and the fixed chronology simulation."""

import csv
import json
import math
from pathlib import Path
from statistics import NormalDist
import unittest

from analysis.collect_supplementary import CONDITIONS, PERIOD_CONDITIONS
from analysis.supplementary import CONTRASTS, MODELS, PERIODS
from analysis.supplementary_figures import component_overview


ROOT = Path(__file__).resolve().parents[1]


class SupplementaryEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.comparisons = ROOT / "results/supporting_data/common_period_comparisons.tsv"
        with cls.comparisons.open(encoding="utf-8", newline="") as stream:
            cls.rows = list(csv.DictReader(stream, delimiter="\t"))
        cls.benchmarks = json.loads(
            (ROOT / "results/article/Chronology_benchmarks.json").read_text(encoding="utf-8")
        )

    def test_complete_family_and_overview(self):
        self.assertEqual(len(self.rows), 840)
        overview = component_overview(self.comparisons)
        self.assertEqual(len(overview), 48)
        for row in overview:
            self.assertTrue(row["target"].endswith("__I1_vs_R1a_Z284"))

    def test_direct_period_means_use_the_same_joint_fit(self):
        values = {(r["model"], r["target"]): float(r["posterior_mean"]) for r in self.rows}
        checked = 0
        for model in MODELS:
            for component in ("PC1", "PC2", "PC3"):
                for contrast in CONTRASTS:
                    for i, earlier in enumerate(PERIODS):
                        for later in PERIODS[i + 1:]:
                            first = values[model, f"{earlier}__{component}__{contrast}"]
                            second = values[model, f"{later}__{component}__{contrast}"]
                            difference = values[model, f"{earlier}_minus_{later}__{component}__{contrast}"]
                            self.assertAlmostEqual(difference, first - second, places=12)
                            checked += 1
        self.assertEqual(checked, 504)

    def test_nomination_counts_and_wilson_intervals(self):
        rows = self.benchmarks["period_identification"]
        self.assertEqual(len(rows), 5)
        self.assertEqual({r["condition"] for r in rows}, {k for k, _ in PERIOD_CONDITIONS})
        for row in rows:
            n, count = row["datasets"], row["correct_count"]
            self.assertEqual(n, 400)
            p, z = count / n, 1.96
            center = (p + z * z / (2 * n)) / (1 + z * z / n)
            half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
            self.assertEqual(row["estimate"], p)
            self.assertAlmostEqual(row["lower_95"], center - half, places=14)
            self.assertAlmostEqual(row["upper_95"], center + half, places=14)
            self.assertGreaterEqual(row["wrong_count"], 0)
            self.assertLessEqual(count + row["wrong_count"], n)

    def test_paired_prediction_conditions_and_precision(self):
        rows = self.benchmarks["predictive_comparison"]
        self.assertEqual(len(rows), 26)
        self.assertEqual({(r["condition"], r["reference_model"]) for r in rows},
                         {(c, m) for c, _ in CONDITIONS for m in ("geography", "pooled")})
        for row in rows:
            self.assertEqual(row["datasets"], 1000 if row["condition"] == "null" else 400)
            self.assertTrue(math.isfinite(row["mean_difference"]))
            self.assertTrue(math.isfinite(row["monte_carlo_se"]))
            self.assertGreaterEqual(row["monte_carlo_se"], 0)


    def test_allocation_estimates_and_table_s24_summaries(self):
        directory = ROOT / "results/supporting_data"
        with (directory / "common_period_allocation_fits.tsv").open(
            encoding="utf-8", newline=""
        ) as stream:
            fits = list(csv.DictReader(stream, delimiter="\t"))
        with (directory / "common_period_allocation_summary.tsv").open(
            encoding="utf-8", newline=""
        ) as stream:
            summaries = list(csv.DictReader(stream, delimiter="\t"))
        targets = {
            "Late_Neolithic__PC3__I1_vs_R1a_Z284",
            "Late_Neolithic_minus_Roman_Iron_Age__PC3__I1_vs_R1a_Z284",
            "Late_Neolithic__PC3__R1a_Z284_vs_R1b_U106",
        }
        expected = {(model, replicate, target) for model in MODELS[:2]
                    for replicate in range(64) for target in targets}
        self.assertEqual(len(fits), 384)
        self.assertEqual({(r["job"], int(r["replicate"]), r["target"]) for r in fits}, expected)
        self.assertEqual(len(summaries), 6)
        self.assertEqual({(r["job"], r["target"]) for r in summaries},
                         {(model, target) for model in MODELS[:2] for target in targets})
        z = NormalDist().inv_cdf(0.975)
        groups = {}
        for row in fits:
            mode, error, lower, upper = (float(row[k]) for k in ("mode", "sd", "lower", "upper"))
            self.assertTrue(all(math.isfinite(x) for x in (mode, error, lower, upper)))
            self.assertGreaterEqual(error, 0)
            self.assertAlmostEqual(lower, mode - z * error, places=13)
            self.assertAlmostEqual(upper, mode + z * error, places=13)
            groups.setdefault((row["job"], row["target"]), []).append((mode, lower, upper))
        for summary in summaries:
            values = groups[summary["job"], summary["target"]]
            self.assertEqual(int(summary["n"]), len(values))
            self.assertEqual(len(values), 64)
            modes = sorted(value[0] for value in values)
            for field, fraction in (("minimum", 0), ("q025", 0.025), ("median", 0.5),
                                    ("q975", 0.975), ("maximum", 1)):
                position = (len(modes) - 1) * fraction
                lo, hi = math.floor(position), math.ceil(position)
                quantile = modes[lo] + (position - lo) * (modes[hi] - modes[lo])
                self.assertAlmostEqual(float(summary[field]), quantile, places=13)
            for field, count in (
                ("positive_modes", sum(v[0] > 0 for v in values)),
                ("negative_modes", sum(v[0] < 0 for v in values)),
                ("lower_above_zero", sum(v[1] > 0 for v in values)),
                ("upper_below_zero", sum(v[2] < 0 for v in values)),
            ):
                self.assertEqual(int(summary[field]), count)
            for field, column, function in (
                ("minimum_conditional_lower", 1, min), ("maximum_conditional_lower", 1, max),
                ("minimum_conditional_upper", 2, min), ("maximum_conditional_upper", 2, max),
            ):
                self.assertEqual(float(summary[field]), function(v[column] for v in values))


if __name__ == "__main__":
    unittest.main()
