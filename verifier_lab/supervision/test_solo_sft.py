"""Single-dataset SFT bookkeeping, including partial and small batches."""

import json
import unittest
from pathlib import Path

from . import benchmark, clean_run, solo_sft, train


class SoloSft(unittest.TestCase):
    def test_nested_disjoint_data(self):
        self.assertEqual(len(set(solo_sft.JOBS)), 9)
        design = json.loads((clean_run.ROOT / "design.json").read_text())
        reserved = set(json.loads(Path("supervision/test_ids.json").read_text()))
        for ds in benchmark.SETS:
            largest = solo_sft.source(ds, 128, "train")
            evaluation = solo_sft.source(ds, 150, "dev")
            for r in largest:
                self.assertEqual(r["dataset"], ds)
                self.assertIn("reference", r)
                self.assertNotIn("y", r)
            for n in (32, 64):
                self.assertEqual(largest[:n], solo_sft.source(ds, n, "train"))
            for field in ("id", "world", "context"):
                self.assertTrue(
                    {x[field] for x in largest}.isdisjoint(x[field] for x in evaluation)
                )
            self.assertTrue(reserved.isdisjoint(solo_sft.ids(largest + evaluation)))
            self.assertEqual(
                solo_sft.ids(largest[:64]),
                [k for k in design["training"]["ids"] if k.startswith(ds + ":")],
            )
            self.assertEqual(
                solo_sft.ids(evaluation[:32]),
                [k for k in design["dev_ids"] if k.startswith(ds + ":")],
            )
            self.assertFalse(
                any(r.keys() & {"reference", "y", "verdict"} for r in evaluation)
            )

    def test_round_at_closest_example_in_order(self):
        pack = [{"id": k} for k in ("A", "B", "C", "D")]
        costs = {"A": 4, "B": 11, "C": 6, "D": 2}
        for b, expected in [
            (-1, 0),
            (1, 0),
            (2, 1),
            (9, 1),
            (10, 2),
            (17, 2),
            (18, 3),
            (21, 3),
            (22, 4),
            (100, 4),
        ]:
            self.assertEqual(train.solo_batch_size(pack, costs, b), expected)

    def test_round_matches_brute_force(self):
        row = [{"id": str(i)} for i in range(32)]
        costs = {x["id"]: i % 7 + 1 for i, x in enumerate(row)}
        totals = [sum(costs[t["id"]] for t in row[:i]) for i in range(33)]
        for remaining in range(150):
            index = train.solo_batch_size(row, costs, remaining)
            self.assertEqual(
                abs(totals[index] - remaining), min(abs(s - remaining) for s in totals)
            )
