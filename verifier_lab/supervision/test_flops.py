"""Numerical accounting and end-to-end budget tests without GPU access."""

import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
from torch.utils.flop_counter import FlopCounterMode

from . import compute, flops, regimes, train


def fake_step(count, mode):
    samples = count * (4 if mode == "grpo" else 1)
    generated = mode in ("opd_verdict", "grpo")
    row = {
        "prompts": samples,
        "input_tokens": 380 * samples,
        "tokens": 211 * samples,
        "rollout_tokens": 211 * samples if generated else 0,
        "teacher_tokens": 615 * samples if mode == "opd_verdict" else 0,
        "updates": 1,
    }
    if mode == "grpo":
        active = 4 * (count // 12)
        row.update(
            mixed_positions=590 * active,
            mixed_responses=211 * active,
            variable_groups=active // 4,
            updates=2 if active else 0,
        )
    return row


class Flops(unittest.TestCase):
    def test_dense_and_lora(self):
        model = flops.Linear(10, 3, 2)
        self.assertEqual(model.forward(8, 4), 216)
        self.assertEqual(model.train(8, 4), 464)
        row = fake_step(1, "opd_verdict")
        amounts = flops.estimate("opd_verdict", row)
        self.assertEqual(amounts["teacher"], flops.TEACHER.forward(615, 211))
        self.assertEqual(amounts["student_update"], flops.STUDENT.train(590, 211))
        self.assertEqual(amounts["rollout"], flops.STUDENT.forward(590, 211))
        self.assertEqual(amounts["old_policy"], 0)
        self.assertEqual(
            sum(flops.estimate("warm", fake_step(1, "sft")).values()),
            amounts["student_update"],
        )

    def test_lora_projection_against_pytorch(self):
        # One frozen linear layer with a trainable rank-3 update and a
        # frozen output head. Only five of nine positions need logits.
        base = torch.nn.Linear(11, 13, bias=False).requires_grad_(False)
        left = torch.nn.Linear(11, 3, bias=False)
        right = torch.nn.Linear(3, 13, bias=False)
        head = torch.nn.Linear(13, 23, bias=False).requires_grad_(False)
        x = torch.rand((9, 11), requires_grad=True)
        weights = flops.Linear(11 * 13, 13 * 23, (11 + 13) * 3)
        with FlopCounterMode(display=False) as counter:
            z = head((base(x) + right(left(x)))[-5:])
            self.assertEqual(counter.get_total_flops(), weights.forward(9, 5))
            z.sum().backward()
            self.assertEqual(counter.get_total_flops(), weights.train(9, 5))

    def test_mixed_and_uniform_rewards(self):
        mixed = fake_step(12, "grpo")
        mixed.update(mixed_positions=2499, mixed_responses=1022)
        cost = flops.estimate("grpo", mixed)
        self.assertEqual(cost["old_policy"], flops.STUDENT.forward(2499, 1022))
        self.assertEqual(cost["student_update"], 2 * flops.STUDENT.train(2499, 1022))
        self.assertEqual(cost["rollout"], flops.STUDENT.forward(590 * 48, 211 * 48))
        skip = flops.estimate("grpo", fake_step(3, "grpo"))
        self.assertEqual(sum(skip.values()), flops.STUDENT.forward(590 * 12, 211 * 12))
        # Old logs do not have enough information to infer this exactly.
        del mixed["mixed_positions"]
        with self.assertRaises(KeyError):
            flops.estimate("grpo", mixed)

    def test_full_coverage_and_tail(self):
        self.assertEqual(flops.batch_count(-2, 500, 168, 192, 24, 24), 24)
        self.assertEqual(flops.batch_count(8, 192, 192, 192, 192, 24), 9)
        self.assertEqual(flops.batch_count(1, 192, 192, 192, 192, 24), 0)
        self.assertTrue(compute.matched(5.04e15, 64, "flops"))
        self.assertFalse(compute.matched(5.05e15, 64, "flops"))
        self.assertNotEqual(compute.work(73, "flops"), compute.work(73, "seconds"))

    def test_all_budgets(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(compute, "work", return_value=Path(tmp) / "matched"),
            patch.object(regimes, "work", return_value=Path(tmp) / "prefix"),
            patch.object(train, "load", return_value=(MagicMock(), MagicMock())),
            patch.object(train, "get_peft_model"),
            patch.object(train.torch.optim, "AdamW"),
            patch.object(train.torch.cuda, "synchronize"),
            patch.object(train.torch.cuda, "max_memory_allocated", return_value=0),
            patch.object(flops, "validate_model"),
            patch.object(
                train, "update", side_effect=lambda *a: fake_step(len(a[4]), a[5])
            ),
            redirect_stdout(StringIO()),
        ):
            for n in (64, 256):
                regimes.train("sft", n, 73)
                parent = regimes.path(73, n, "sft")
                (parent / "adapter_model.safetensors").write_bytes(b"same")
                # The real prefix has nonzero loading and optimization time.
                logfile = parent / "train.jsonl"
                logfile.write_text(
                    logfile.read_text().replace('"seconds": 0.0,', '"seconds": 1.0,')
                )
                for arm in regimes.METHODS:
                    compute.train(arm, n, 73, "flops")
            rows = compute.report(73, [64, 256], "flops")
            self.assertEqual(len(rows), 10)
            for row in rows:
                self.assertTrue(row["matched"])
                self.assertGreaterEqual(row["stage_passes"], 1)
                self.assertEqual(row["stage_visits"] % 3, 0)
                self.assertEqual(row["prefix_flops"] > 0, row["arm"] in regimes.FOL)
                self.assertEqual(
                    row["flops"],
                    row["prefix_flops"] + sum(row["stage_breakdown"].values()),
                )
                self.assertEqual(row["target_flops"], row["n"] * 3 * 25 * 10**12)
            root = compute.path(73, 64, "sft_grpo", "flops")
            recipe = json.loads((root / "recipe.json").read_text())
            log = [
                json.loads(x) for x in (root / "train.jsonl").read_text().splitlines()
            ]
            log[0]["mixed_responses"] += 1
            with self.assertRaises(AssertionError):
                compute.audit_flops(64, recipe, log, recipe["ad"])
