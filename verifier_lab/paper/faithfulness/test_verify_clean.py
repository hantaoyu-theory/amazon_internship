"""Regression checks for per-question comparisons and independent equivalence."""

import unittest

from .verify_clean import diff, line_equal, z3_verify


class Verification(unittest.TestCase):
    def test_iff_is_two_way(self):
        self.assertTrue(line_equal("∀x (a(x) ↔ ¬b(x))", "∀x (a(x) ⊕ b(x))", False))
        self.assertFalse(line_equal("a(Bob) ↔ b(Bob)", "a(Bob) → b(Bob)", False))
        item = (
            "proverqa",
            "case",
            ["∀y (a(y) ↔ b(y))", "b(Bob)"],
            ["a(Bob)"],
            ["True"],
        )
        self.assertEqual(z3_verify(item), ("proverqa", 1))

    def test_bound_variable_spelling(self):
        self.assertTrue(
            line_equal(
                "∀y (yumpus(y) → brimpus(y))",
                "∀x (yumpus(x) → brimpus(x))",
                False,
            )
        )
        self.assertTrue(line_equal("∀z (¬red(z))", "∀x (¬red(x))", True))
        self.assertFalse(line_equal("∀y (likes(y, Bob))", "∀x (likes(Bob, x))", True))

    def test_grounded_witness(self):
        self.assertFalse(line_equal("∀x (red(x))", "red(Anne)", False))
        self.assertTrue(
            line_equal("∀x (red(x) → blue(x))", "∀x (¬red(x) ∨ blue(x))", False)
        )

    def test_signed_negation(self):
        self.assertTrue(line_equal("∀x (a(x) → b(x))", "∀x (¬b(x) → ¬a(x))", False))
        self.assertFalse(line_equal("∀x (a(x) → b(x))", "∀x (¬b(x) → ¬a(x))", True))

    def test_totals_can_tie(self):
        rows = {
            "one": {
                "text": "a",
                "prediction": "True",
                "correct": False,
                "faithful": False,
                "equivalent": False,
                "structural": False,
                "reading": "error",
            },
            "two": {
                "text": "b",
                "prediction": "True",
                "correct": True,
                "faithful": True,
                "equivalent": True,
                "structural": True,
                "reading": "faithful",
            },
        }
        other = {
            "one": dict(rows["two"], prediction="Unknown", correct=False),
            "two": dict(rows["one"], correct=True),
        }
        changes = diff(rows, other)
        self.assertEqual(changes["prediction"], ["one"])
        self.assertEqual(changes["correct"], {"gained": [], "lost": []})
        self.assertEqual(changes["faithful"], {"gained": ["one"], "lost": ["two"]})
