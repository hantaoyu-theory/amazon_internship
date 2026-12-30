"""Local checks with a tiny randomly initialized Qwen. No GPU or pretrained weights required."""

import unittest
from io import StringIO
from unittest.mock import patch

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from . import train
from .benchmark import SETS, metrics, outcome
from .fidelity import matches


class Logic(unittest.TestCase):
    def test_forward_only(self):
        f = "∀x (p(x) → q(x))\n¬q(A)\n⊢ p(A)"
        self.assertEqual(outcome("proofwriter", f), "Unknown")
        self.assertEqual(outcome("proverqa", f), "False")

    def test_bad(self):
        for ds in SETS:
            self.assertEqual(outcome(ds, "p(A)\n¬p(A)\n⊢ q(B)"), "Inconsistent")
            self.assertEqual(outcome(ds, "opaque"), "Invalid")
            self.assertEqual(outcome(ds, "p(A)\n⊢ p(x)"), "Invalid")

    def test_macro(self):
        rows = [
            {
                "dataset": ds,
                "id": str(i),
                "prediction": "True" if not i else "Invalid",
                "y": "True",
            }
            for ds, n in zip(SETS, [1, 2, 4])
            for i in range(n)
        ]
        self.assertAlmostEqual(metrics(rows)["macro_accuracy"], (1 + 0.5 + 0.25) / 3)

    def test_fidelity(self):
        gold = {"premises": ["p(A)", "∀x (p(x) → q(x))"], "conclusion": "q(A)"}
        self.assertTrue(matches("a(X)\n∀z (a(z) → b(z))\n⊢ b(X)", gold))
        self.assertFalse(matches("a(X)\n∀z (b(z) → a(z))\n⊢ b(X)", gold))
        self.assertFalse(matches("q(A)\n⊢ q(A)", gold))


class Tokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def apply_chat_template(self, chat, **kwargs):
        if "Reference formulas" in chat[1]["content"]:
            return [1, 6, 4]
        if "correct solver verdict" in chat[1]["content"]:
            return [1, 7, 4]
        return [1, 4]

    def encode(self, *args, **kwargs):
        return [9, 10, 11]

    def batch_decode(self, seqs, **kwargs):
        return ["p(A)\n⊢ p(A)" if s[0] == 9 else "invalid" for s in seqs]


class Pilot(unittest.TestCase):
    def test_kl_and_policy(self):
        z = torch.zeros((1, 2), requires_grad=True)
        train.forward_kl(z, torch.tensor([[3.0, 1.0]]), 1.0).backward()
        self.assertLess(z.grad[0, 0].item(), 0.0)
        z.grad = None
        train.grpo_loss(z, [0], 1.0, train.logp(z, [0], 1.0), 1.0).backward()
        self.assertLess(z.grad[0, 0].item(), 0.0)
        self.assertEqual(train.advantages([0, 0, 0, 0, 1, 1, 1, 1]), [0.0] * 8)

    def test_steps(self):
        torch.manual_seed(73)
        cfg = Qwen3Config(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
        teacher = Qwen3ForCausalLM(cfg).eval()
        model = get_peft_model(
            Qwen3ForCausalLM(cfg),
            LoraConfig(
                r=2,
                lora_alpha=4,
                target_modules=["q_proj", "v_proj"],
                task_type="CAUSAL_LM",
            ),
        )
        opt = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad], lr=1e-3
        )
        tok = Tokenizer()
        with patch.object(train, "LIMIT", 4):
            self.assertEqual(
                len(train.generate(model, tok, [[1, 4], [1, 5, 4]], greedy=True)), 2
            )
        for arm in ["warm", "sft", "opd", "opd_gold", "opd_verdict", "grpo"]:
            row = {
                "id": "test",
                "dataset": "proverqa",
                "statement": "A is p",
                "context": "A is p",
            }
            if arm in ("warm", "sft", "opd_gold"):
                row["reference"] = "p(A)\n⊢ p(A)"
            if arm in ("opd_verdict", "grpo"):
                row["y"] = "True"
            self.assertEqual(train.tokens(tok, row), [1, 4])
            if arm.startswith("opd"):
                self.assertEqual(
                    train.tokens(tok, row, True),
                    {"opd": [1, 4], "opd_gold": [1, 6, 4], "opd_verdict": [1, 7, 4]}[
                        arm
                    ],
                )
            tails = (
                [[9, 10, 2], [11, 10, 2], [9, 10, 2], [12, 10, 2]]
                if arm == "grpo"
                else [[9, 10, 2]]
            )
            with patch.object(train, "generate", return_value=tails):
                stats = train.update(
                    model, tok, teacher, opt, [row], arm, 0.001, StringIO(), 0
                )
            self.assertEqual(stats["updates"], 2 if arm == "grpo" else 1)
            self.assertGreater(stats["grad"], 0)
            self.assertEqual(stats["teacher_tokens"] > 0, arm.startswith("opd"))
            if arm == "grpo":
                self.assertEqual(stats["successes"], 2)
                self.assertEqual(stats["mixed_positions"], 16)
                self.assertEqual(stats["mixed_responses"], 12)
                with patch.object(train, "generate", return_value=[[9, 10, 2]] * 4):
                    skip = train.update(
                        model, tok, None, opt, [row], arm, 0.001, StringIO(), 1
                    )
                self.assertEqual(skip["updates"], 0)
                self.assertEqual(skip["mixed_positions"], 0)
                self.assertGreater(skip["rollout_tokens"], 0)
        self.assertTrue(all(w.grad is None for w in teacher.parameters()))


if __name__ == "__main__":
    unittest.main()
