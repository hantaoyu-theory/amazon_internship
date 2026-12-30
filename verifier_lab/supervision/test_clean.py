"""Exercise the naming policy, reversibility and the binary GRPO boundary."""

import unittest
from unittest.mock import patch

from . import benchmark, binary_reward, clean_names, clean_run, naming


class Naming(unittest.TestCase):
    def test_action_and_attribute(self):
        for ds, source, expected in [
            ("proverqa", "appreciates_tradition", "appreciate_tradition"),
            ("proverqa", "appreciate_tradition", "appreciate_tradition"),
            ("proverqa", "is_a_scientist", "scientist"),
            ("proverqa", "has_experience", "have_experience"),
            ("proverqa", "studies_biology", "study_biology"),
            ("proverqa", "is_curious", "curious"),
            ("proofwriter", "visits", "visit"),
            ("proofwriter", "chases", "chase"),
            ("proofwriter", "is_blue", "blue"),
            ("prontoqa", "wumpuses", "wumpus"),
            ("prontoqa", "is_a_lempus", "lempus"),
        ]:
            self.assertEqual(naming.canonical(ds, source), expected)
            self.assertEqual(naming.canonical(ds, expected), expected)

    def test_collisions(self):
        table, blocked = naming.mapping(
            "proverqa", {"study", "studies", "helps", "is_young"}
        )
        self.assertEqual(table, {"helps": "help", "is_young": "young"})
        self.assertEqual(blocked, {"study"})
        t = "visits(Dog,Cat)\n⊢ visit(Dog,Cat)"
        self.assertEqual(naming.clean_text("proofwriter", t), t)
        self.assertEqual(
            naming.clean_text("proofwriter", "this is malformed"), "this is malformed"
        )

    def test_binary(self):
        gold = "visit(Dog, Cat)\n⊢ ¬young(Cat)"
        good = "visits(Dog,Cat)\n⊢ ¬is_young(Cat)"
        row = {"id": "one", "dataset": "proofwriter"}
        evaluate = clean_run.CleanRecorder({"one": gold}, clean_run.MODEL).binary_fol
        self.assertEqual(evaluate(row, good)[0], 1)
        self.assertEqual(binary_reward.check("proofwriter", gold, good)[0], 0)
        for other in (
            good.replace("Dog,Cat", "Cat,Dog"),
            good.replace("¬", ""),
            good.replace("young", "old"),
            good.replace("visits", "likes"),
            "visits(Dog,Cat)\nvisit(Cat,Dog)\n⊢ ¬young(Cat)",
        ):
            self.assertEqual(evaluate(row, other)[0], 0)

    def test_integrity(self):
        manifest = clean_names.verify()
        self.assertEqual(manifest["questions"], 78622)
        for key, stats in manifest["stats"].items():
            self.assertEqual(stats["blocked"], 0)
            self.assertEqual(stats["questions"], stats["verdicts_checked"])
            self.assertEqual(stats["plus_s_after"], 0)
            for field in ("prompts", "verdicts", "audit"):
                path = key + "/" + field + ".jsonl"
                self.assertEqual(
                    clean_names.digest(clean_names.SOURCE / path),
                    manifest["sha256"][path],
                )
        old = benchmark.ROOT
        with patch.object(benchmark, "rows", wraps=benchmark.rows) as reader:
            data, refs, meta = clean_run.inputs()
            self.assertFalse(
                any(call.args[2] == "verdicts" for call in reader.call_args_list)
            )
        self.assertEqual(benchmark.ROOT, old)
        self.assertEqual(len(refs), 192)
        self.assertEqual(meta["verdicts_used"], 0)
        self.assertTrue(all("y" not in r for r in data))
