"""CPU checks for the checkpoint progress axis, endpoint join and paired changes."""

import unittest

from . import prover_curve as scores
from . import prover_curve_report as report


class ProverCheckpoints(unittest.TestCase):
    def test_frozen_design(self):
        for n, steps in scores.STEPS.items():
            self.assertEqual(len(steps), 8)
            self.assertEqual(sorted(set(steps)), list(steps))
            self.assertEqual(steps[-1] * n, 93 * 128)
            self.assertEqual(steps[2] * n, 66 * 128)
            self.assertEqual(steps[2] / steps[-1], 66 / 93)
            self.assertLess(steps[5] / steps[-1], 0.92)
            self.assertGreater(steps[6] / steps[-1], 0.95)

    @unittest.skipUnless(
        (scores.ROOT / "finished.json").is_file()
        and (scores.ROOT / "pending.json").is_file()
        and not scores.curve.read(scores.ROOT / "pending.json"),
        "requires completed generations and review",
    )
    def test_report(self):
        groups, rows = scores.report(final=True)
        endpoints = {32: (107, 54), 64: (105, 60), 128: (115, 58)}
        self.assertEqual(len(rows), 24)
        self.assertEqual(len(groups), 24)
        self.assertEqual(len({x["gold_tokens"] for x in rows}), 1)
        for n, steps in scores.STEPS.items():
            series = [x for x in rows if x["train_n"] == n]
            self.assertEqual([x["step"] for x in series], list(steps))
            self.assertEqual(
                (series[-1]["correct"], series[-1]["faithful"]), endpoints[n]
            )
            self.assertEqual(series[-1]["flops_pct"], 100)
            self.assertEqual(series[-1]["steps_pct"], 100)
            self.assertTrue(38 < series[2]["flops_pct"] < 41)
            for x in series:
                self.assertEqual(x["faithful"] + x["error"] + x["qualified"], 150)
                self.assertEqual(x["valid"] + x["invalid"] + x["inconsistent"], 150)
                self.assertTrue(0 < x["nll"] < 1)
                self.assertEqual(x["unread"], 0)
        pairs = list(report.contrasts(groups))
        self.assertEqual(len(pairs), 3 * 28 * 4)
        for p in pairs:
            a, b = (groups[p["train_n"], p[k]] for k in ["from", "to"])
            change = sum(x[p["metric"]] for x in b) - sum(x[p["metric"]] for x in a)
            self.assertEqual(p["gains"] - p["losses"], change)
            self.assertLessEqual(p["gains"] + p["losses"], p["changed_texts"])
            self.assertAlmostEqual(change / 1.5, p["delta_pp"])
            self.assertLessEqual(p["low_pp"], p["delta_pp"] + 1e-8)
            self.assertGreaterEqual(p["high_pp"], p["delta_pp"] - 1e-8)
