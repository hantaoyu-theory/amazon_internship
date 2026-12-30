"""Verify inverse update counts and the exact cost stopping rule independently."""

import random
import unittest

from . import fixed_sft as fixed


class FixedTraining(unittest.TestCase):
    def test_groups(self):
        for n in range(1, 129):
            for steps in range(1, n + 1):
                sizes = fixed.split_batches(n, steps)
                self.assertEqual(len(sizes), steps)
                self.assertEqual(sum(sizes), n)
                self.assertGreaterEqual(min(sizes), 1)
                self.assertLessEqual(max(sizes) - min(sizes), 1)
        for n, steps in [(4, 5), (4, 0)]:
            with self.assertRaises(AssertionError):
                fixed.split_batches(n, steps)

    def test_nested_schedules(self):
        original = fixed.read(fixed.base.ROOT / "design.json")
        for ds, pools in original["training"].items():
            baseline = fixed.read(fixed.path(ds, 128) / "audit.json")
            for n in (32, 64):
                spec = pools[str(n)]
                batches, expected = fixed.plan(spec, baseline)
                for k in fixed.STAGES:
                    self.assertEqual(len(batches[k]) * n, 128 * baseline[k]["steps"])
                    self.assertTrue(all(b > 0 for b in batches[k]))
                    offset = 0
                    for b in batches[k]:
                        self.assertLessEqual(offset + b, n)
                        offset = (offset + b) % n
                self.assertEqual(sum(batches["initial"]), 384)
                cost = sum(spec["costs"].values()) * (384 // n)
                choices = [cost]
                i = 0
                while choices[-1] < fixed.TARGET:
                    ids = spec["ids"].copy()
                    random.Random(f"timed:{fixed.SEED}:{i}").shuffle(ids)
                    for k in ids:
                        choices.append(choices[-1] + spec["costs"][k])
                    i += 1
                self.assertEqual(choices[sum(batches["continued_sft"])], expected)
                self.assertEqual(
                    abs(expected - fixed.TARGET),
                    min(abs(c - fixed.TARGET) for c in choices),
                )
                self.assertLess(abs(expected / fixed.TARGET - 1), 0.001)

    def test_no_anchor_overwrite(self):
        for dataset, n in fixed.JOBS:
            self.assertEqual(
                fixed.path(dataset, n) == fixed.base.path(dataset, n), n == 128
            )
