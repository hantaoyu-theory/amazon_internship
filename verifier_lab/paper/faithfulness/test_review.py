"""Regression checks for structural matches, clause equivalence and replay."""

import unittest
from collections import Counter

from supervision.benchmark import outcome
from supervision.fidelity import matches

from .check import compare, readings, reuse_pw, review, source_views


class Faithfulness(unittest.TestCase):
    def test_readings_bound_to_source_text(self):
        sources = source_views()
        self.assertEqual(len(readings(sources)), 192)
        next(iter(sources.values()))["statement"] += " changed"
        with self.assertRaisesRegex(ValueError, "English prompts changed"):
            readings(sources)

    def test_direct_reading(self):
        sources = source_views()
        by_size = {}
        for n, totals, correct, matched in [
            (768, (75, 10, 11), (75, 10, 6), (71, 4, 0)),
            (192, (72, 6, 18), (72, 5, 12), (69, 1, 1)),
        ]:
            records = review(n, sources)
            by_size[n] = {r["id"]: r for r in records}
            for condition, expected in [
                (None, totals),
                ("correct", correct),
                ("structure", matched),
            ]:
                counts = Counter(
                    r["reading"] for r in records if not condition or r[condition]
                )
                self.assertEqual(
                    tuple(counts[k] for k in ("faithful", "qualified", "error")),
                    expected,
                )
            self.assertEqual(
                [r["id"] for r in records if r["query_reading"] == "error"],
                ["proverqa:hard:478:q"] if n == 192 else [],
            )
        shared = [
            k for k in sources if by_size[192][k]["text"] == by_size[768][k]["text"]
        ]
        self.assertEqual(len(shared), 64)
        for k in shared:
            for field in ("reading", "query_reading", "reading_note"):
                self.assertEqual(by_size[192][k][field], by_size[768][k][field])

        # Sensitivity of the verdict to one connective, holding all other lines fixed.
        case = by_size[192]["proverqa:hard:194:q"]
        self.assertTrue(case["structure"] and case["line_equivalent"])
        self.assertEqual(case["reading"], "error")
        self.assertEqual(case["prediction"], "False")
        lines = case["text"].splitlines()
        lines[2] = lines[2].replace("⊕", "∨")
        self.assertEqual(outcome("proverqa", "\n".join(lines)), "Unknown")

    def test_ordered_match_rejects_currying(self):
        ref = {"premises": ["∀x ((a(x) ∧ b(x)) → c(x))"], "conclusion": "a(Sam)"}
        pred = "∀x (a(x) → (b(x) → c(x)))"
        self.assertFalse(matches(pred + "\n⊢ a(Sam)", ref))
        self.assertTrue(
            compare(
                "proverqa", [*ref["premises"], ref["conclusion"]], [pred, "a(Sam)"], {}
            )["line_equivalent"]
        )

    def test_no_silent_predicate_merge(self):
        with self.assertRaises(AssertionError):
            compare(
                "proverqa", ["a(X)", "a(X)"], ["b(X)", "c(X)"], {"b": "a", "c": "a"}
            )

    def test_same_structure_wrong_word(self):
        ref = {"premises": ["red(Sam)"], "conclusion": "big(Sam)"}
        self.assertTrue(matches("blue(Sam)\n⊢ big(Sam)", ref))
        self.assertFalse(
            compare(
                "proverqa", ["red(Sam)", "big(Sam)"], ["blue(Sam)", "big(Sam)"], {}
            )["line_equivalent"]
        )

    def test_replay(self):
        sources = source_views()
        for n, expected in [(768, (91, 75, 82, 96, 1)), (192, (89, 71, 73, 95, 2))]:
            records = review(n, sources)
            probes = reuse_pw(records, sources)
            self.assertEqual(len(probes), 635)
            counts = tuple(
                sum(r[k] for r in records)
                for k in ("correct", "structure", "line_equivalent", "query_ok")
            )
            self.assertEqual(
                counts + (sum(x["prediction"] != x["gold"] for x in probes),), expected
            )
            if n == 768:
                self.assertEqual(
                    Counter(
                        r["category"]
                        for r in records
                        if r["correct"] and not r["structure"]
                    ),
                    {"rewrite": 7, "error": 6, "ambiguous": 2, "reference": 1},
                )
                self.assertEqual(
                    [
                        (p["english"], p["gold"], p["prediction"])
                        for p in probes
                        if p["gold"] != p["prediction"]
                    ],
                    [("The mouse is not red.", "Unknown", "False")],
                )
