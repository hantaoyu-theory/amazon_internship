"""CPU-only checks for verdict GRPO data isolation and solver semantics."""

import unittest
from unittest.mock import patch

from . import benchmark, train
from . import verdict_alloc as run


class VerdictTraining(unittest.TestCase):
    def test_verdict_stage_never_reads_gold_translations(self):
        native = benchmark.rows
        sources = set()

        def reader(ds, split, key):
            self.assertEqual(split, "train")
            self.assertIn(key, ("prompts", "verdicts"))
            sources.add(key)
            return native(ds, split, key)

        with patch.object(benchmark, "rows", reader):
            data, meta, rec = run.config(1)
        self.assertEqual(sources, {"prompts", "verdicts"})
        self.assertEqual(len(data), 192)
        self.assertEqual((meta["fol_used"], meta["verdicts_used"]), (0, 192))
        self.assertEqual(rec.refs, {})
        self.assertIsNone(rec.binary_fol)
        self.assertFalse(hasattr(rec, "grade"))
        for row in data:
            self.assertNotIn("reference", row)
            hidden = {k: v for k, v in row.items() if k != "y"}
            self.assertEqual(
                benchmark.format_prompt(row["dataset"], row),
                benchmark.format_prompt(row["dataset"], hidden),
            )

    def test_same_switches_and_cost_targets(self):
        prior = run.sw.read(run.gold.ROOT / "design.json")
        self.assertEqual(run.EPOCHS, (1, 2, 3, 4, 5, 6))
        for e in run.EPOCHS:
            row = prior["epochs"][str(e)]
            self.assertNotEqual(run.model(e), run.gold.model(e))
            self.assertEqual(str(run.sw.start(e)), row["sft"])
            self.assertEqual(run.sw.cost(e) + row["grpo_flops_target"], run.sw.BUDGET)
        self.assertEqual(float(run.RATE), prior["rate"])
        with self.assertRaises(ValueError):
            run.model(7)

    def test_raw_verdict_path(self):
        self.assertIs(train.outcome, benchmark.outcome)
        for text, label in [
            ("green(Fiona)\n⊢ green(Fiona)", "True"),
            ("green(Fiona)\n⊢ ¬green(Fiona)", "False"),
            ("green(Fiona)\n⊢ blue(Fiona)", "Unknown"),
            ("True", "Invalid"),
            ("green(Fiona)\n¬green(Fiona)\n⊢ green(Fiona)", "Inconsistent"),
        ]:
            self.assertEqual(train.outcome("proverqa", text), label)
