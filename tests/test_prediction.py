"""Checks defined-pair prediction scores against analytical examples."""

import unittest
import numpy as np
from analysis.prediction import conditional_pair_scores


class ConditionalPairPrediction(unittest.TestCase):
    def test_focal_conditioning_and_known_scores(self):
        categories = np.array([2, 1, 2, 1, 0, 0])
        blocks = np.array([10, 10, 20, 30, 40, 50])
        baseline = np.array([[.2, .4, .4]] * 6)
        fitted = np.array([[.5, .1, .4], [.5, .4, .1], [.75, .05, .2],
                           [.75, .2, .05], [.8, .1, .1], [.6, .2, .2]])
        result = conditional_pair_scores({"baseline": baseline, "fitted": fitted},
                                         categories, blocks, [2, 1])
        self.assertEqual((result["units"], result["proxy_blocks"]), (4, 3))
        self.assertAlmostEqual(result["models"]["baseline"]["auc"], .5)
        self.assertAlmostEqual(result["models"]["fitted"]["auc"], 1)
        self.assertAlmostEqual(result["models"]["fitted"]["mean_unit_log_loss"], -np.log(.8))
        self.assertAlmostEqual(result["models"]["fitted"]["mean_unit_brier_score"], .04)
        self.assertAlmostEqual(result["models"]["fitted"]["equal_block_log_loss_change_from_baseline"], -np.log(.8) - np.log(2))
        self.assertEqual(result["models"]["fitted"]["blocks_with_lower_loss"], 3)

    def test_both_categories_are_required(self):
        with self.assertRaisesRegex(ValueError, "Both focal categories"):
            conditional_pair_scores({"baseline": np.array([[.2, .4, .4]])}, [2], [10], [2, 1])

    def test_invalid_probability_rows_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid unit-level"):
            conditional_pair_scores({"baseline": np.array([[.5, .6], [.5, .5]])},
                                    [0, 1], [10, 20], [0, 1])


class PairPredictionVerification(unittest.TestCase):
    def test_current_reference_matches_itself(self):
        from pathlib import Path
        from reproduce import verify_medieval_estimates
        reference = Path(__file__).resolve().parents[1] / "results/article/Medieval_comparison_modes.json"
        verify_medieval_estimates(reference, reference)

    def test_changed_pair_score_is_rejected(self):
        import json
        from pathlib import Path
        import tempfile
        from reproduce import verify_medieval_estimates
        reference = Path(__file__).resolve().parents[1] / "results/article/Medieval_comparison_modes.json"
        altered = json.loads(reference.read_text(encoding="utf-8"))
        altered["grids"][0]["grouped_predictions"]["conditional_pair"]["models"]["direct"]["auc"] += .01
        with tempfile.TemporaryDirectory() as directory:
            candidate = Path(directory) / "comparison.json"
            candidate.write_text(json.dumps(altered), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Conditional-pair"):
                verify_medieval_estimates(reference, candidate)
