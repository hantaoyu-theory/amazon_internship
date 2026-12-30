"""Unit checks for the FOL reward, including a real CPU GRPO update."""

import json
import unittest
from io import StringIO
from unittest.mock import patch

import torch
import z3
from transformers import Qwen3Config, Qwen3ForCausalLM

from . import benchmark, train
from .binary_grpo import Recorder, inputs
from .binary_reward import check
from .test_study import Tokenizer


class Binary(unittest.TestCase):
    def test_rewrites(self):
        r = "∀x (tall(x) → (nice(x) ∧ smart(x)))\n⊢ ¬nice(Bob) ∨ smart(Bob)"
        g = "∀y (¬tall(y) ∨ (smart(y) ∧ nice(y)))\n⊢ nice(Bob) → smart(Bob)"
        self.assertEqual(check("proverqa", r, g)[0], 1)
        self.assertEqual(check("proverqa", r, g.replace("smart", "bright"))[0], 0)
        self.assertEqual(check("prontoqa", r, g.replace("Bob", "Ted"))[0], 0)

    def test_no_verdict_shortcut(self):
        r = "chases(Cow, Mouse)\nsees(Cow, Mouse)\n⊢ ¬young(Mouse)"
        self.assertEqual(
            check("proofwriter", r, r.replace("Cow, Mouse", "Mouse, Cow"))[0], 0
        )
        r = "p(A)\nq(A)\n⊢ p(A)"
        for g in (
            "p(A)\nq(A)\n⊢ q(A)",
            "p(A)\n⊢ p(A)",
            "q(A)\np(A)\n⊢ p(A)",
            "p(A)\np(A) ∧ q(A)\n⊢ p(A)",
            "p(A)\np(A)\nq(A)\n⊢ p(A)",
        ):
            self.assertEqual(check("proverqa", r, g)[0], 0)

    def test_direction(self):
        r = "∀x (p(x) → q(x))\n⊢ q(A)"
        g = "∀x (¬q(x) → ¬p(x))\n⊢ q(A)"
        self.assertEqual(check("proverqa", r, g)[0], 1)
        self.assertEqual(check("proofwriter", r, g)[0], 0)
        a = "∀x ((p(x) ∧ ¬r(x)) → q(x))\n⊢ ¬q(A)"
        b = "∀z ((¬r(z) ∧ p(z)) → q(z))\n⊢ ¬q(A)"
        self.assertEqual(check("proofwriter", a, b)[0], 1)

    def test_malformed(self):
        for g in (
            "broken",
            "p(x)\n⊢ p(A)",
            "p(A)\n⊢ p(A,B)",
            "p(A)\n⊢ ∀x (p(x))",
            "∀x (p(A) → q(x))\n⊢ q(A)",
        ):
            self.assertEqual(check("proofwriter", "p(A)\n⊢ p(A)", g), (0, "invalid"))
        with (
            patch.object(z3.Solver, "check", return_value=z3.unknown),
            self.assertRaises(RuntimeError),
        ):
            check("proverqa", "a(P)\n⊢ a(P)", "b(P)\n⊢ b(P)")

    def test_input_split(self):
        with patch("supervision.benchmark.rows", wraps=benchmark.rows) as rows:
            data, refs, meta = inputs()
            self.assertFalse(any(c.args[2] == "verdicts" for c in rows.call_args_list))
        self.assertEqual(meta["verdicts_used"], 0)
        self.assertEqual(len(data), 192)
        self.assertEqual({x["id"] for x in data}, set(refs))
        self.assertTrue(all("y" not in r and "reference" not in r for r in data))

    def test_real_update_no_verdict(self):
        torch.manual_seed(73)
        m = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=32,
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=8,
            )
        )
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
        rec = Recorder({"a": "p(A)\n⊢ p(A)"})
        r = {
            "id": "a",
            "dataset": "proverqa",
            "context": "A is p.",
            "statement": "A is p.",
        }
        rec.rollout = lambda *args: [[9, 2], [9, 2], [9, 2], [7, 2]]
        log = StringIO()
        with patch.object(train, "outcome", side_effect=AssertionError("used verdict")):
            stats = train.update(
                m, Tokenizer(), None, opt, [r], "grpo", 1e-4, log, 0, rec
            )
        self.assertEqual(
            [json.loads(line)["reward"] for line in log.getvalue().splitlines()],
            [1, 1, 1, 0],
        )
        self.assertEqual(stats["updates"], 2)
        self.assertEqual(stats["variable_groups"], 1)
        self.assertGreater(stats["grad"], 0)
        self.assertEqual(stats["reward_sum"], 3)
        self.assertNotIn("successes", stats)
