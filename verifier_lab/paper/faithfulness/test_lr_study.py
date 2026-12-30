"""Preserve the question and sample pairing across learning rates."""

import unittest

import numpy as np

from . import lr_study as study


class PairedRates(unittest.TestCase):
    def test_greedy_contrast_retains_strata(self):
        before = {
            k: {"id": k, "dataset": ds, "faithful": k == "c"}
            for k, ds in zip("abc", study.SETS, strict=True)
        }
        after = {k: dict(v, faithful=k != "c") for k, v in before.items()}
        rng = np.random.default_rng(10)
        summary = study.greedy_contrast(before, after, "faithful", rng)
        self.assertEqual((summary["gains"], summary["losses"]), (2, 1))
        for key in ["delta_pp", "low_pp", "high_pp"]:
            self.assertAlmostEqual(summary[key], 100 / 3)
        del after["c"]
        with self.assertRaises(AssertionError):
            study.greedy_contrast(before, after, "faithful", rng)

    def test_contrast_uses_two_endpoints(self):
        a = {
            "id": "q",
            "dataset": "proverqa",
            "split": "dev",
            "draw": "2",
            "seed": "7",
            "group": "dev",
            "gold_verdict": "False",
            "before_pass": "1",
            "before_correct": "1",
            "before_length": "80",
            "after_pass": "0",
            "after_correct": "1",
        }
        b = dict(a, after_pass="1")
        pair = study.matched_pair(a, b)
        self.assertEqual([pair["before_pass"], pair["after_pass"]], [0, 1])
        for key in (
            "seed",
            "draw",
            "split",
            "group",
            "id",
            "before_length",
            "before_pass",
        ):
            with self.subTest(key=key), self.assertRaises(AssertionError):
                study.matched_pair(a, {**b, key: "mismatch"})
