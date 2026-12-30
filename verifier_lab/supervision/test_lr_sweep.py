"""Check controls without creating or updating a policy."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import compute, train
from . import frozen_grpo as frozen
from . import lr_sample as sample
from . import lr_sweep as lr


class LearningRates(unittest.TestCase):
    def test_same_start_and_reward(self):
        reference = lr.validate(lr.BASE)
        self.assertEqual(reference["lr"], compute.LRS["grpo"])
        self.assertEqual(reference["stage_target_flops"], lr.sw.BUDGET - lr.sw.cost(1))
        self.assertEqual(lr.model(lr.BASE), lr.sw.end(1))
        self.assertEqual(len({lr.model(t) for t in lr.RATES}), 4)
        with self.assertRaises(ValueError):
            lr.model("1e-3")
        self.assertEqual(sample.sample_dir(lr.BASE), frozen.ROOT)
        for t in lr.NEW:
            with self.subTest(rate=t):
                self.assertEqual(lr.model(t).parent, sample.sample_dir(t))
                self.assertTrue(lr.model(t).is_relative_to(lr.ROOT))
                self.assertGreater(float(t), reference["lr"])
        data, meta, observer = lr.config(lr.NEW[0])
        self.assertEqual(meta, reference["experiment"])
        self.assertEqual(meta["verdicts_used"], 0)
        self.assertEqual([x["id"] for x in data], reference["ids"])
        self.assertEqual(set(observer.refs), set(reference["ids"]))
        self.assertFalse(any(set(x) & {"reference", "verdict", "y"} for x in data))

    def test_reject_mismatched_controls(self):
        baseline = lr.validate(lr.BASE)
        tag = lr.NEW[-1]
        adjusted = dict(baseline, lr=float(tag))
        for k, v in [
            ("seed", 777),
            ("lr", 5e-6),
            ("ids", []),
            ("group", 8),
            ("ad", "step0064"),
            ("stage_target_flops", 1),
        ]:
            with (
                self.subTest(key=k),
                patch.object(lr.sw, "read", side_effect=[{**adjusted, k: v}, baseline]),
                self.assertRaises(AssertionError),
            ):
                lr.validate(tag)

    def test_batch_resume_requires_matching_seed(self):
        job = {"ids": ["q"], "split": "dev", "seed": 12}
        tok = SimpleNamespace(batch_decode=lambda x, **kw: ["a"] * len(x))
        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(train, "generate", return_value=[[1]] * frozen.DRAWS) as gen,
            patch.object(frozen, "grade", return_value=(1, "equivalent")),
        ):
            dest = Path(d) / "draws.jsonl"

            def run_batch():
                return frozen.sample_batch(
                    None, tok, {"q": [3]}, {}, job, "after", dest
                )

            records = run_batch()
            self.assertEqual(records, run_batch())
            self.assertEqual([r["draw"] for r in records], list(range(frozen.DRAWS)))
            job["seed"] += 1
            with self.assertRaises(AssertionError):
                run_batch()
            gen.assert_called_once()
