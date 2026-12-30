"""Regression checks for the saved reviews and the paired comparisons."""

import unittest

from .paired import align, audit, summarize


class PairedReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.items = audit()

    def test_coverage(self):
        self.assertEqual(len(self.items), 192)
        extra = []
        seen = {}
        for item in self.items:
            self.assertEqual(len(item["outputs"]), 3)
            for x in item["outputs"]:
                key = (item["id"], x["text"])
                note = (x["reading"], x["query_reading"], x["reading_note"])
                self.assertEqual(seen.setdefault(key, note), note)
                if x["review_source"] == "hybrid":
                    self.assertNotEqual(x["method"], "SFT")
                    extra.append(key)
                lines = align(item["id"], x["text"], len(item["english"]))
                self.assertEqual(len(lines), len(item["english"]))
                self.assertEqual(lines[-1], x["text"].splitlines()[-1])
                if x["prediction"] == "Invalid":
                    self.assertEqual(x["reading"], "error")
        self.assertEqual((len(seen), len(extra), len(set(extra))), (196, 83, 68))

    def test_counts(self):
        fields = (
            "correct",
            "faithful",
            "qualified",
            "error",
            "correct_with_error",
            "faithful_gains_vs_sft",
            "faithful_losses_vs_sft",
        )
        totals = [
            tuple(row[k] for k in fields)
            for row in summarize(self.items)
            if row["dataset"] == "all"
        ]
        self.assertEqual(
            totals,
            [
                (89, 72, 6, 18, 12, 0, 0),
                (87, 71, 5, 20, 12, 2, 3),
                (88, 70, 4, 22, 15, 1, 3),
                (91, 75, 10, 11, 6, 0, 0),
                (89, 75, 9, 12, 6, 2, 2),
                (88, 74, 6, 16, 9, 1, 2),
            ],
        )

    def test_rl_changes_at_768(self):
        changed = set()
        for item in self.items:
            if item["training"] != 768:
                continue
            a, b, _ = item["outputs"]
            if (a["reading"] == "faithful") != (b["reading"] == "faithful"):
                changed.add(item["id"])
                self.assertTrue(a["correct"] and b["correct"])
        self.assertEqual(
            changed,
            {
                "proverqa:easy:437:q",
                "proverqa:medium:303:q",
                "proverqa:hard:287:q",
                "proofwriter:dev:AttNeg-OWA-D5-56:Q1",
            },
        )
