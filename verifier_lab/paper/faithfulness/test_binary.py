"""Checks for the post-training comparison, independent of any GPU."""

import unittest

from . import binary, binary_diagnostics


class BinaryReview(unittest.TestCase):
    def test_single_consistent_predicate_map(self):
        rename = binary_diagnostics.renaming
        gold = "visits(A,B)\nvisits(B,A)\n⊢ ¬smart(A)"
        self.assertEqual(
            rename(gold, gold.replace("visits", "visit")), {"visits": "visit"}
        )
        self.assertIsNone(rename(gold, gold.replace("visits", "visit", 1)))
        self.assertIsNone(rename(gold, gold.replace("A,B", "B,A")))
        self.assertIsNone(rename(gold, gold.replace("¬", "")))
        self.assertIsNone(rename(gold, gold.replace("smart", "visits")))
        self.assertIsNone(rename("a(A)\nb(A)\n⊢ q(A)", "b(A)\na(A)\n⊢ q(A)"))
        self.assertIsNone(rename(gold, "bad"))

    def test_groups_count_once(self):
        gold = "p(A)\n⊢ p(A)"
        variant = "q(A)\n⊢ q(A)"
        rows = [
            {
                "id": "x",
                "step": 0,
                "reward": int(i == 0),
                "text": gold if i == 0 else variant,
            }
            for i in range(4)
        ]
        summary = binary_diagnostics.diagnose(rows, {"x": gold})["summary"]
        self.assertEqual(summary["mixed"], 1)
        self.assertEqual(summary["mixed_all_failures_renamed"], 1)
        self.assertEqual(summary["renamed_rejections"], 3)
        rows[1]["text"] = "q(A)\n⊢ p(A)"
        summary = binary_diagnostics.diagnose(rows, {"x": gold})["summary"]
        self.assertEqual(summary["mixed_all_failures_renamed"], 0)
        self.assertEqual(summary["renamed_rejections"], 2)

    def test_pairing(self):
        before = {
            "a": {"correct": False},
            "b": {"correct": True},
            "c": {"correct": True},
        }
        after = {
            "c": {"correct": True},
            "a": {"correct": True},
            "b": {"correct": False},
        }
        self.assertEqual(
            binary.paired_counts(before, after, "correct"),
            {"wins": ["a"], "losses": ["b"]},
        )
        del after["c"]
        with self.assertRaises(AssertionError):
            binary.paired_counts(before, after, "correct")
