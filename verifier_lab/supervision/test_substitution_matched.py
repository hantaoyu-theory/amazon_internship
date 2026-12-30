"""Compute and replacement schedules without loading model weights."""

import itertools
import random
import unittest
from collections import Counter

from . import substitution as pilot
from . import substitution_fixed_sft as sft
from . import substitution_matched as rl


class Matched(unittest.TestCase):
    def test_checkpoint_thresholds(self):
        self.assertEqual(sft.checkpoints_crossed(0, 24, 100), [])
        self.assertEqual(sft.checkpoints_crossed(24, 25, 100), ["quarter"])
        self.assertEqual(sft.checkpoints_crossed(25, 51, 100), ["half"])
        self.assertEqual(sft.checkpoints_crossed(51, 100, 100), ["three_quarters"])
        self.assertEqual(sft.checkpoints_crossed(0, 100, 100), list(sft.PARTS))

    def test_constant_cost_changes_passes(self):
        pool = [{"id": i} for i in range(512)]
        costs = {i: sft.C // 1024 for i in range(512)}
        for m in pilot.GOLD:
            visits, batches, cost = sft.schedule(pool[:m], costs, 73)
            self.assertEqual(len(batches), 172)
            self.assertEqual(sum(batches), 1024)
            self.assertLessEqual(abs(cost / sft.C - 1), sft.SFT_TOLERANCE)
            self.assertEqual(
                Counter(pilot.ids(visits)), {i: 1024 // m for i in range(m)}
            )
            self.assertTrue(set(batches) <= {5, 6})

    def test_repeated_label_pool(self):
        for n in (*rl.GRID, *rl.MIDPOINTS):
            pool = list(range(n))
            visits = rl.visits(pool, 73)
            self.assertEqual(list(itertools.islice(visits, n)), pool)
            second = list(itertools.islice(visits, n))
            self.assertNotEqual(second, pool)
            self.assertEqual(sorted(second), pool)
            self.assertEqual(sorted(itertools.islice(visits, n)), pool)

    def test_meter(self):
        for n in rl.GRID:
            for seed in range(30):
                rng = random.Random(seed)
                spent = count = 0
                lr = 1.0
                while batch := rl.next_batch(spent, count, n):
                    self.assertTrue(1 <= batch <= 24)
                    if spent < 0.98 * rl.R:
                        self.assertEqual(batch, 24)
                    self.assertLess(rl.rate_at(spent), lr)
                    lr = rl.rate_at(spent)
                    # Rollouts always cost compute. Only mixed groups incur update FLOPs.
                    spent += sum(
                        (rng.randint(5, 9) + rng.choice([0, 0, 0, 25])) * 10**12
                        for _ in range(batch)
                    )
                    count += batch
                self.assertGreaterEqual(count, n)
                self.assertLessEqual(abs(spent / rl.R - 1), rl.RL_TOLERANCE)

    def test_undercoverage_cannot_pass(self):
        with self.assertRaises(ValueError):
            rl.next_batch(rl.R, 1800, 2048)

    def test_isolate_old_pilot(self):
        for m in pilot.GOLD:
            self.assertNotEqual(
                pilot.folder(73, m).resolve(), sft.folder(73, m).resolve()
            )


if __name__ == "__main__":
    unittest.main()
