"""Paired analysis keeps reward changes separate from changes in generated text."""

import unittest

from . import verdict_alloc as study
from . import verdict_audit as audit


class Review(unittest.TestCase):
    def test_disagreement_and_advantage_are_different(self):
        unanimous = [1, 1, 1, 1]
        split = [1, 0, 1, 0]
        self.assertEqual(study.signal(unanimous, split), "fol")
        self.assertEqual(study.signal(split, [0] * 4), "verdict")
        self.assertEqual(study.signal(unanimous, [0] * 4), "neither")
        self.assertEqual(study.signal(split, [1, 0, 0, 0]), "both")

    def test_reward_replay(self):
        outputs = ("True", "False", "Unknown", "Invalid")
        records = [{"id": "q", "step": 2, "text": t, "prediction": t} for t in outputs]

        def score(k, text):
            return text, 0, "counterexample"

        hits = audit.four(records, "q", 2, "Unknown", score)
        self.assertEqual([h[0] for h in hits], [0, 0, 1, 0])
        records[1]["prediction"] = "Unknown"
        with self.assertRaises(AssertionError):
            audit.four(records, "q", 2, "Unknown", score)

    def test_matched_initial_rollouts(self):
        base = [
            {
                "id": i // 4,
                "step": 0,
                "prompt_tokens": 4,
                "response_tokens": 2,
                "text": str(i),
            }
            for i in range(100)
        ]
        new = [{**v, "prediction": "True"} for v in base]
        new[96]["text"] = "subsequent policy"
        audit.compare_initial(new, base)
        new[95]["text"] = "mismatch"
        with self.assertRaises(AssertionError):
            audit.compare_initial(new, base)

    def test_faithfulness_with_fixed_correct_verdict(self):
        def examples(vals):
            return {
                i: {"correct": ok, "faithful": faith, "text": str(i)}
                for i, (ok, faith) in enumerate(vals)
            }

        a = examples([(1, 0), (1, 1), (1, 0), (0, 0), (0, 1)])
        b = examples([(1, 1), (1, 0), (1, 1), (1, 1), (0, 0)])
        out = study.transitions(a, b)
        self.assertEqual(out["same_correct"], 3)
        self.assertEqual(out["same_correct_faithful_gains"], 2)
        self.assertEqual(out["same_correct_faithful_losses"], 1)
