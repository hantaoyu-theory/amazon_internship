"""CPU checks for scoring, GRPO activity and normalization by each stage."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from . import curve_data, curve_eval, train
from .test_study import Tokenizer


class CurveTests(unittest.TestCase):
    def test_response_only_with_eos_and_right_padding(self):
        torch.manual_seed(73)
        model = Qwen3ForCausalLM(
            Qwen3Config(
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
        ).eval()
        tokenizer = Tokenizer()
        tokenizer.encode = lambda text, **kw: [int(c) for c in text]
        cases = [{"reference": v} for v in ["35", "46781", "2"]]
        prompts = [[1, 3, 9, 5], [1, 2, 13, 7, 9], [1, 3]]
        rows = curve_eval.reference_losses(model, tokenizer, cases, prompts, batch=2)
        for x, p, (score, n) in zip(cases, prompts, rows, strict=True):
            response = tokenizer.encode(x["reference"]) + [tokenizer.eos_token_id]
            z = train.logits(model, p, response)
            self.assertEqual(len(response), n)
            self.assertAlmostEqual(
                score, -train.logp(z, response, 1.0).sum().item(), places=5
            )

    def test_different_denominators(self):
        a = curve_data.coordinates(3, 10, 4, 16, 1400, 4000)
        b = curve_data.coordinates(9, 30, 9, 30, 3400, 10000)
        self.assertEqual(a["step_pct"], b["step_pct"])
        self.assertEqual(a["step_pct"], 30)
        self.assertEqual(a["update_pct"], 25)
        self.assertEqual(a["flop_pct"], 35)
        self.assertEqual(curve_data.coordinates(1, 2, 0, 0, 1, 2)["update_pct"], 0)

    def test_nearest_checkpoints(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(curve_eval, "folder", return_value=Path(tmp)),
        ):
            root = Path(tmp)
            for filename in ("observations", "train"):
                (root / f"{filename}.jsonl").write_text("{}\n" * 31)
            (root / "complete.json").write_text("{}")
            for i in range(1, 31):
                path = root / f"step{i:04d}"
                path.mkdir()
                (path / "recipe.json").write_text("{}")
            found = curve_eval.paths(64, "sft")
            self.assertEqual(len(found), 10)
            self.assertEqual(found[-1], (31, root))
            self.assertEqual(found[1][0], 6)
            self.assertEqual(found[7][0], 25)

    def test_zero_signal_is_missing_loss(self):
        ids = ["proofwriter:0", "proverqa:1", "prontoqa:2"]
        truth = {k: "True" for k in ids}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(curve_data, "folder", return_value=Path(tmp)),
        ):
            root = Path(tmp)

            def save(name, values):
                (root / f"{name}.jsonl").write_text(
                    "".join(json.dumps(v) + "\n" for v in values)
                )

            save(
                "train",
                [
                    {
                        "step": 1,
                        "flops": {"rollout": 12},
                        "updates": 2,
                        "ids": ids,
                        "variable_groups": 1,
                        "prompts": 12,
                        "loss": -1 / 3,
                    }
                ],
            )
            save(
                "samples",
                [
                    {"step": 0, "id": k, "prediction": "True" if i < j else "Invalid"}
                    for k, j in zip(ids, [4, 2, 0], strict=True)
                    for i in range(4)
                ],
            )
            save(
                "observations",
                [
                    {
                        "step": 1,
                        "stage_flops": 12,
                        "updates": 2,
                        "ids": ids,
                        "samples": [
                            [ids[1], inner, -inner, 5]
                            for inner in [0, 1]
                            for _ in range(4)
                        ],
                    }
                ],
            )
            out = {q["dataset"]: q for q in curve_data.training(64, "sft_grpo", truth)}
            self.assertIsNone(out["proofwriter"]["loss"])
            self.assertIsNone(out["prontoqa"]["loss"])
            self.assertEqual(out["proverqa"]["loss"], -1.0)
            self.assertEqual(out["proverqa"]["active_groups"], 1)
            self.assertEqual(out["proverqa"]["reward"], 0.5)
            self.assertEqual(out["proofwriter"]["reward"], 1.0)
            self.assertEqual(out["prontoqa"]["reward"], 0.0)
