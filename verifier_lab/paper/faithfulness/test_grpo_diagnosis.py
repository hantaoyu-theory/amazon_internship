"""Protect pairing, bootstrap units and separation from the training rewards."""

import unittest

import numpy as np

from . import grpo_diagnosis as d


class Sampled(unittest.TestCase):
    def test_question_resampling(self):
        # Two questions, one always improved and the other always regressed.
        rows = [
            {
                "id": k,
                "dataset": "proverqa",
                "before_pass": b,
                "after_pass": 1 - b,
                "text_change": 1,
            }
            for k, b in [("a", 1), ("b", 0)]
            for _ in range(d.f.DRAWS)
        ]
        summary, boot = d.metrics(
            rows, "pass", "train", "all", np.random.default_rng(8)
        )
        self.assertEqual(set(boot), {-100.0, 0.0, 100.0})
        self.assertEqual(summary["draw_gains"], d.f.DRAWS)
        self.assertEqual(summary["question_losses"], 1)
        self.assertEqual(summary["delta_pp"], 0)
        with self.assertRaises(AssertionError):
            d.metrics(rows[1:], "pass", "train", "all", np.random.default_rng(8))

    def test_strata_keep_their_sizes(self):
        strat = {"A": [0, 0, 0], "B": [1]}
        vals = d.stratum_bootstrap(strat, np.random.default_rng(2), 60)
        self.assertEqual(set(vals), {0.25})

    def test_original_mixed_questions(self):
        groups = d.training_groups()
        self.assertEqual(len(groups), 189)
        self.assertEqual(sum(v == "mixed" for v in groups.values()), 77)
