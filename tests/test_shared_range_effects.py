import importlib.util
from pathlib import Path
import unittest

import numpy as np


class SharedRangeEffectsTests(unittest.TestCase):
    def test_known_range_with_package_imports(self):
        path = Path(__file__).resolve().parents[1] / "supporting/medieval/reproduce_shared_range_effects.py"
        spec = importlib.util.spec_from_file_location("shared_range_effects", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        score = np.array([0.0, 2.0, 0.3, 1.8])
        data = {
            "counts": np.ones(4, dtype=int),
            "categories": np.array([0, 0, 1, 1]),
            "blocks": np.arange(4),
            "focal_categories": [0, 1],
            "levels": ["A", "B"],
            "xy": np.zeros((4, 2)),
            "weights": np.ones(4),
            "target": np.ones((4, 4)),
            "recipe_scores": np.column_stack([score, score[::-1]]),
            "direct": score,
            "consensus": score,
        }
        overlap = {
            "eligible_cells": 1,
            "middle_80_percent": {
                "positive_overlap": 1,
                "at_least_one_reference_sd": 1,
            },
        }
        np.testing.assert_allclose(module.direct_score_widths(data, 0, overlap), [1.2])


if __name__ == "__main__":
    unittest.main()
