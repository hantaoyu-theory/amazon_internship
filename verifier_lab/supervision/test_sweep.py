"""Checks for the fixed training path, partial passes and group accounting."""

import unittest

from . import clean_run, flops
from . import clean_sweep as sweep
from . import sweep_audit as audit


class Sweep(unittest.TestCase):
    def test_saved_switches(self):
        sweep.preflight()
        self.assertEqual(sweep.start(3), clean_run.INITIAL)
        self.assertEqual(sweep.end(3), clean_run.MODEL)
        self.assertEqual(len({sweep.start(i) for i in sweep.EPOCHS}), 6)
        first = sweep.cost(1)
        self.assertEqual(sweep.cost(3), clean_run.prefix()[0])
        for e in sweep.EPOCHS:
            self.assertEqual(e * first, sweep.cost(e))
            self.assertGreater(sweep.BUDGET, sweep.cost(e))
        for i in (0, 7):
            with self.assertRaises(ValueError):
                sweep.start(i)

    def test_group_counts(self):
        groups = [
            ("proverqa:p", 0),
            ("prontoqa:q", 4),
            ("proverqa:p", 1),
            ("proverqa:p", 2),
            ("proofwriter:r", 3),
        ]
        s = audit.summarize(groups)
        self.assertEqual(
            s["all"],
            {
                "visits": 5,
                "unique": 3,
                "samples": 20,
                "passes": 10,
                "all_pass": 1,
                "all_fail": 1,
                "mixed": 3,
                "unique_mixed": 2,
            },
        )
        self.assertEqual(s["proverqa"]["unique_mixed"], 1)
        self.assertEqual(s["prontoqa"]["mixed"], 0)

    def test_late_switch_can_stop(self):
        # Every branch saw all 192 prompts in SFT, so the GRPO phase can end mid-pass.
        self.assertEqual(flops.batch_count(-10, 10000, 48, 1, 144, 24), 0)
        self.assertEqual(flops.batch_count(1200, 10000, 48, 1, 144, 24), 6)
        self.assertEqual(flops.batch_count(1, 0, 0, 1, 192, 24), 24)

    def test_control_accounting(self):
        recipe = sweep.read(clean_run.MODEL / "recipe.json")
        log = sweep.lines(clean_run.MODEL / "train.jsonl")
        r = audit.budget(3, log, recipe)
        self.assertTrue(r["matched"])
        saved = sweep.read(clean_run.MODEL / "audit.json")
        self.assertEqual(r["total_flops"], saved["flops"])
        self.assertEqual(r["grpo_flops"], saved["stage_flops"])
        log[1]["tokens"] += 1
        with self.assertRaises(AssertionError):
            audit.budget(3, log, recipe)
