"""CPU-only checks for continuing each original budget with a single changed rate."""

import unittest
from unittest.mock import patch

from . import alloc_lr as run
from . import clean_sweep as sw


class BudgetAllocation(unittest.TestCase):
    def test_equal_prompts_and_cost_across_rates(self):
        self.assertEqual(run.NEW, (2, 3, 4, 5, 6))
        self.assertEqual(run.directory(1), run.lr_sweep.directory("1e-4"))
        ids = sw.read(sw.end(1) / "recipe.json")["ids"]
        for e in sw.EPOCHS:
            with self.subTest(epoch=e):
                data, meta, observer = run.config(e)
                self.assertEqual([r["id"] for r in data], ids)
                self.assertEqual(list(observer.refs), ids)
                self.assertEqual(meta["verdicts_used"], 0)
                self.assertEqual(meta["prefix_flops"], sw.cost(e))
                self.assertEqual(observer.root, run.model(e))
                self.assertNotEqual(observer.root, sw.end(e))
        with self.assertRaises(ValueError):
            run.directory(7)

    def test_no_implicit_recipe_changes(self):
        for e in [2, 3, 6]:
            old = sw.read(sw.end(e) / "recipe.json")
            custom = dict(old, lr=1e-4, steps=1, epochs=0.1, stage_flops=12345)
            with patch.object(sw, "read", side_effect=[old, custom]):
                self.assertEqual(run.validate(e), custom)
            for key, value in [
                ("batch", 1),
                ("temperature", 1.4),
                ("ad", "other"),
                ("stage_target_flops", 0),
            ]:
                with (
                    self.subTest(epoch=e, key=key),
                    patch.object(sw, "read", side_effect=[old, {**custom, key: value}]),
                    self.assertRaises(AssertionError),
                ):
                    run.validate(e)
