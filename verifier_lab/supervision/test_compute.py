"""Exercise the timed training loop without loading a GPU model."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

from . import compute, regimes, train


class Compute(unittest.TestCase):
    def test_finish_full_pass_and_round_to_batch(self):
        self.assertFalse(train.stop_timed(100, 105, [10], 24, 48))
        self.assertFalse(train.stop_timed(100, 94, [10], 48, 48))
        self.assertTrue(train.stop_timed(100, 95, [10], 48, 48))
        self.assertTrue(compute.matched(504, 64, "seconds"))
        self.assertFalse(compute.matched(455, 64, "seconds"))
        self.assertEqual(compute.target(256, "seconds"), 1920)

    def test_paired_references(self):
        correct = {
            (64, "sft"): {1, 2},
            (64, "sft_grpo"): {2, 3, 4},
            (64, "grpo"): {2},
            (64, "opd_verdict"): set(),
        }
        contrasts = compute.contrasts([64, 256], correct, 4)
        self.assertEqual(len(contrasts), 2)
        a, b = contrasts
        self.assertEqual(
            (a["reference"], a["wins"], a["losses"], a["delta_pp"]),
            ("Continued SFT", 2, 1, 25),
        )
        self.assertEqual((b["reference"], b["delta_pp"]), ("RL", -25))
        self.assertIn("Continued SFT", compute.table(73, [64], [], contrasts))

    def test_equal_time_and_inputs(self):
        now = 0.0

        def update(*args):
            nonlocal now
            now += 12
            return {"updates": 1, "prompts": len(args[4])}

        teacher, student, tok = MagicMock(), MagicMock(), MagicMock()
        teacher.config = student.config
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(compute, "work", return_value=Path(tmp) / "matched"),
            patch.object(regimes, "work", return_value=Path(tmp) / "prefix"),
            patch.object(
                train,
                "load",
                side_effect=lambda *a: (
                    student if a[0] == train.STUDENT else teacher,
                    tok,
                ),
            ),
            patch.object(train, "get_peft_model"),
            patch.object(train.torch.optim, "AdamW"),
            patch.object(train.torch.cuda, "synchronize"),
            patch.object(train.torch.cuda, "max_memory_allocated", return_value=0),
            patch.object(train, "update", side_effect=update),
            patch.object(train, "time") as timer,
            redirect_stdout(StringIO()),
        ):
            timer.perf_counter.side_effect = lambda: now
            parent = regimes.path(73, 64, "sft")
            parent.mkdir(parents=True)
            _, _, _, meta = regimes.prepare("sft", 64, 73)
            ids = meta["ids"]
            compute.save(
                parent / "recipe.json",
                {
                    "mode": "warm",
                    "ad": "",
                    "base": train.STUDENT,
                    "ids": ids,
                    "experiment": meta,
                    "seed": 73,
                    "batch": 6,
                    "epochs": 3,
                    "steps": 96,
                    "lr": 0.00016,
                },
            )
            (parent / "train.jsonl").write_text('{"seconds":72,"updates":1}\n' * 96)
            weights = parent / "adapter_model.safetensors"
            weights.write_bytes(b"shared")
            for arm in regimes.METHODS:
                compute.train(arm, 64, 73, "seconds")
            results = compute.report(73, [64], "seconds")
            self.assertEqual(len(results), 5)
            for r in results:
                self.assertTrue(r["matched"])
                self.assertEqual(r["seconds"], 480)
                has_prefix = r["arm"] in regimes.FOL
                self.assertEqual(r["prefix_seconds"], 72 if has_prefix else 0)
                self.assertEqual(r["stage_visits"], 24 * (34 if has_prefix else 40))
                self.assertEqual(r["unique_questions"], 192)
                self.assertEqual(r["updates"], 130 if has_prefix else 40)
            # A partial final pass must be balanced, and an altered ID must fail audit.
            log = compute.path(73, 64, "sft", "seconds") / "train.jsonl"
            rows = [json.loads(x) for x in log.read_text().splitlines()]
            self.assertEqual(
                {
                    ds: sum(key.startswith(ds + ":") for key in rows[-1]["ids"])
                    for ds in train.SETS
                },
                dict.fromkeys(train.SETS, 8),
            )
            log.write_text(log.read_text().replace(ids[0], "foreign", 1))
            with self.assertRaises(AssertionError):
                compute.audit(73, 64, "sft", ids, "seconds")
            weights.write_bytes(b"changed")
            with self.assertRaises(AssertionError):
                compute.audit(73, 64, "sft_grpo", ids, "seconds")
            compute.audit(73, 64, "grpo", ids, "seconds")
            results[0].update(
                matched=False, dev={"macro_accuracy": 0.813, "macro_structure": 0.654}
            )
            table = compute.table(73, [64], results, unit="seconds")
            self.assertIn("Outside budget", table)
            self.assertNotIn("81.3", table)


if __name__ == "__main__":
    unittest.main()
