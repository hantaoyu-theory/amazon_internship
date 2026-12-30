import unittest

import numpy as np

from . import solo, solo_report
from . import solo_templates as templates


class TemplateReading(unittest.TestCase):
    def test_subjects_and_signed_query(self):
        args = (
            "proofwriter",
            "The dog chases the bald eagle. If something chases the bald eagle then it is round.",
            "The dog is not round.",
        )
        good = (
            "chase(Dog, BaldEagle)\n∀x (chase(x, BaldEagle) → round(x))\n⊢ ¬round(Dog)"
        )
        self.assertTrue(templates.agrees(*args, good))
        for bad in (
            good.replace("Dog, BaldEagle", "BaldEagle, Dog"),
            good.replace("¬", ""),
            good.replace("round(x)", "round(Dog)"),
            good.replace("∀x ", ""),
        ):
            self.assertFalse(templates.agrees(*args, bad))

    def test_explicit_negation_and_conjunction(self):
        x = templates.proof(
            "If something sees the tiger and the tiger is not red then it is not nice"
        )
        self.assertEqual(x, "∀x ((see(x, Tiger) ∧ ¬red(Tiger)) → ¬nice(x))")
        self.assertEqual(
            templates.proof("All furry, kind people are smart"),
            "∀x ((furry(x) ∧ kind(x)) → smart(x))",
        )

    def test_pronto_singular_kind(self):
        args = (
            "prontoqa",
            "Wumpuses are not dull. Max is a wumpus.",
            "Max is not dull.",
        )
        good = "∀x (wumpus(x) → ¬dull(x))\nwumpus(Max)\n⊢ ¬dull(Max)"
        self.assertTrue(templates.agrees(*args, good))
        self.assertFalse(
            templates.agrees(*args, good.replace("wumpus(x)", "vumpus(x)"))
        )
        self.assertFalse(
            templates.agrees(*args, good.replace("wumpus(x)", "wumpuses(x)"))
        )
        self.assertFalse(templates.agrees(*args, good.split("\n", 1)[1]))

    def test_no_partial_faithfulness(self):
        r = {
            "id": "x",
            "reading": "pending",
            "valid": 1,
            "equivalent": 1,
            "correct": 1,
            "prediction": "True",
        }
        self.assertEqual(solo.count([r])["faithful"], "")
        self.assertEqual(solo.count([{**r, "reading": "qualified"}])["faithful"], 0)
        self.assertEqual(solo.count([r])["correct_and_error"], "")
        self.assertEqual(
            solo.count([{**r, "reading": "error"}])["correct_and_error"], 1
        )

    def test_reuse_requires_same_translation_and_source(self):
        row = {
            "dataset": "proverqa",
            "position": 10,
            "train_n": 32,
            "id": "p",
            "statement": "Sam is green.",
            "context": "Sam is red.",
            "text": "red(Sam)\n⊢ green(Sam)",
            "text_sha256": "abc",
        }
        k = solo.key(row)
        before = {k: dict(row, reading="faithful", reading_note="Both colors agree.")}
        after = dict(row, train_n=64)
        pending = dict(row, text="red(Sam)\n⊢ red(Sam)", text_sha256="xyz")
        self.assertEqual(len(solo.annotate([after, pending], before, {})), 1)
        self.assertEqual(after["method"], "previous")
        self.assertEqual(pending["reading"], "pending")
        with self.assertRaises(AssertionError):
            solo.annotate([dict(row, context="Kate is red.")], before, {})


class PairedDifferences(unittest.TestCase):
    def test_no_switches(self):
        r = solo_report.paired([0] * 5, ["a"] * 5, np.random.default_rng(73))
        self.assertEqual(list(r.values()), [0, 0, 0, 0, 0])

    def test_resample_within_difficulty_only(self):
        # Every component is constant, so stratified draws have zero variance.
        r = solo_report.paired(
            [1, 1, -1, 0], ["a", "a", "b", "c"], np.random.default_rng(73)
        )
        self.assertEqual((r["gains"], r["losses"]), (2, 1))
        self.assertEqual((r["delta_pp"], r["low_pp"], r["high_pp"]), (25, 25, 25))
