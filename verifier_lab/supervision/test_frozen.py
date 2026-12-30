"""Small CPU checks for paired inference and fixed-checkpoint scoring."""

import math
import unittest
from types import SimpleNamespace

import torch

from . import frozen_grpo as f
from . import frozen_measures as m
from . import frozen_replay as replay
from . import train


class TeacherStub(torch.nn.Module):
    device = "cpu"

    def model(self, input_ids, use_cache=False):
        return SimpleNamespace(
            last_hidden_state=torch.nn.functional.one_hot(input_ids, 6).float()
        )

    def lm_head(self, h):
        return 2 * h


class Frozen(unittest.TestCase):
    def test_saved_design(self):
        prompts, refs = f.inputs()
        self.assertEqual(len(prompts), 288)
        self.assertEqual(set(prompts), set(refs))
        self.assertFalse(
            any(set(r) & {"y", "reference", "verdict"} for r in prompts.values())
        )
        batches = f.batches(prompts, {k: [k] for k in prompts})
        self.assertEqual(len(batches), 12)
        self.assertEqual(len({b["seed"] for b in batches}), 12)
        self.assertNotIn(f.sweep.SEED, {b["seed"] for b in batches})
        pairs = [v for b in batches for v in f.pairs(b)]
        self.assertEqual(len(pairs), len(set(pairs)))
        self.assertEqual(len(pairs), 288 * f.DRAWS)

    def test_frobenius(self):
        a = torch.arange(6, dtype=torch.float64).view(2, 3)
        b = torch.tensor([[0.5, 1], [1.0, -2]], dtype=torch.float64)
        c = a - 1
        d = b + 3
        self.assertAlmostEqual(
            m.weight_norm({"k": (a, b)}), torch.linalg.norm(b @ a).item()
        )
        self.assertAlmostEqual(
            m.weight_norm({"k": (a, b)}, {"k": (c, d)}),
            torch.linalg.norm(b @ a - d @ c).item(),
        )

    def test_clipped_surrogate(self):
        old = torch.tensor([-0.9, -1.1, -0.8])
        new = old + torch.tensor([math.log(1.5), 0.0, math.log(0.65)])
        for adv in (1.0, -1.0):
            r = replay.objective(old, new, adv)
            self.assertEqual(r["outside_clip"], 2)
            logits = torch.stack([new, (1 - new.exp()).log()], dim=1)
            expected = -train.grpo_loss(logits, [0] * 3, adv, old, 1).item() - adv
            self.assertAlmostEqual(r["clipped_gain"], expected, places=6)
            self.assertEqual(replay.objective(old, old, adv)["clipped_gain"], 0.0)

    def test_prompt_mask_and_padding(self):
        tok = SimpleNamespace(pad_token_id=0)
        # First sequence repeats the last prompt token twice, then changes.
        enc = {"q": [5, 4, 1], "p": [2]}
        examples = [{"id": "q", "y": [1, 1, 3]}, {"id": "p", "y": [1]}]
        net = TeacherStub()
        scores = {r["id"]: r for r in m.teacher_scores(net, tok, enc, examples, 1.0)}
        c = math.log(math.exp(2) + 5)
        self.assertAlmostEqual(scores["q"]["logp"], 4 - 3 * c, places=6)
        self.assertAlmostEqual(scores["p"]["logp"], -c, places=6)
        self.assertEqual(scores["q"]["tokens"], 3)
