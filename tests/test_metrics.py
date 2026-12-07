"""Check that a review budget fixes list length and that misses are counted correctly."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

source = Path(__file__).resolve().parents[1] / "src/run_analysis.py"
spec = importlib.util.spec_from_file_location("run_analysis", source)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class ReviewTests(unittest.TestCase):
    def test_budget_can_differ_from_cutoff(self):
        labels = np.array([1, 1, 0, 0])
        scores = np.array([0.7, 0.4, 0.8, 0.2])
        result = analysis.evaluate(labels, scores, 3)
        self.assertEqual(result["fixed_budget"],
                         dict(reviewed=3, positives=2, found=2, missed=0, other_flags=1))
        self.assertEqual(result["fixed_cutoff"]["missed"], 1)

    def test_ties_keep_requested_count_and_are_reproducible(self):
        scores = np.ones(12)
        first = analysis.top_for_review(scores, 3)
        self.assertEqual(len(set(first)), 3)
        np.testing.assert_array_equal(first, analysis.top_for_review(scores, 3))


if __name__ == "__main__":
    unittest.main()
