"""Guard against accidental reuse, pooled label budgets, and mixing metrics across runs."""

import json
import unittest

from . import verdict_curve as score
from . import verdict_curve_audit as audit
from . import verdict_curve_report as report
from . import verdict_curve_scope as scope

exp = score.exp


class OutcomeCurve(unittest.TestCase):
    def test_grid(self):
        self.assertEqual(exp.BUDGETS, (16, 64, 256, 1024))
        self.assertEqual([len(exp.batches(k)) for k in exp.BUDGETS], [1, 3, 11, 43])
        self.assertEqual([sum(exp.batches(k)) for k in exp.BUDGETS], list(exp.BUDGETS))
        for k in exp.BUDGETS:
            self.assertEqual(exp.batches(k)[0], 16)
            self.assertTrue(all(0 < b <= 24 for b in exp.batches(k)))

    def test_separate_and_joint(self):
        def make(n, k, c, f):
            return {
                "train_n": n,
                "verdicts": k,
                "correct": c,
                "faithful": f,
                "unread": 0,
            }

        rows = [
            make(128, 0, 118, 59),
            make(32, 0, 111, 58),
            make(64, 0, 112, 55),
            make(32, 16, 118, 58),
            make(32, 64, 116, 60),
            make(32, 256, 119, 60),
        ]
        out = {
            (x["train_n"], x["metric"]): x["first_observed"]
            for x in report.compare(rows)
        }
        self.assertEqual(
            [out[32, k] for k in ("correct", "faithful", "both")], [16, 64, 256]
        )
        self.assertEqual(out[64, "both"], "")

    def test_binary_groups(self):
        def row(text, pred):
            return {
                "text": text,
                "prediction": pred,
                "step": 0,
                "id": "item",
                "prompt_tokens": 4,
            }

        a = row("blue(Tom)\n⊢ blue(Tom)", "True")
        b = row("¬blue(Tom)\n⊢ blue(Tom)", "False")
        c = row("nonsense", "Invalid")
        self.assertEqual(audit.group([a] * 4, "item", 0, "True"), (4, False))
        self.assertEqual(audit.group([a] * 4, "item", 0, "Unknown"), (0, False))
        self.assertEqual(audit.group([b, a, c, a], "item", 0, "True"), (2, True))
        self.assertEqual(audit.competition([a] * 4, "True"), "all_correct")
        self.assertEqual(audit.competition([b, c, b, c], "True"), "all_wrong")
        self.assertEqual(audit.competition([a, c, c, a], "True"), "failures_only")
        self.assertEqual(audit.competition([b, a, c, a], "True"), "different_verdicts")

    def test_scope(self):
        rules, _ = scope.index(["∀x ((blue(x) ∨ green(x)) → bright(x))"])
        _, match = scope.index(["(green(A) ∨ blue(A)) → bright(A)"])
        self.assertEqual(rules.keys(), match.keys())
        for wrong in (
            "(blue(A) ∨ green(A)) → bright(B)",
            "(blue(A) ∧ green(A)) → bright(A)",
            "bright(A) → (green(A) ∨ blue(A))",
            "(blue(A) ∨ green(A)) → ¬bright(A)",
            "(blue(x) ∨ green(x)) → bright(x)",
        ):
            self.assertFalse(rules.keys() & scope.index([wrong])[1].keys())

    @unittest.skipUnless(
        (exp.ROOT / "design.json").exists(), "requires SFT and clean prompts"
    )
    def test_disjoint(self):
        plan = exp.preflight()
        self.assertEqual(plan["jobs"], [[n, k] for k in exp.BUDGETS for n in exp.GOLD])
        self.assertEqual(len(plan["dev_ids"]), 150)
        self.assertTrue(set(plan["training_ids"]).isdisjoint(plan["dev_ids"]))
        for n in exp.GOLD:
            data, spec = exp.inputs(n, 1024)
            self.assertTrue(set(spec["ids"]).isdisjoint(exp.sft_ids(64)))
            self.assertTrue(all("reference" not in row and "y" in row for row in data))
            self.assertEqual(spec["ids"], plan["training_ids"][:1024])
            self.assertEqual(spec["grpo_fol_used"], 0)
            self.assertFalse(spec["teacher"])

    @unittest.skipUnless(
        (exp.ROOT / "finished.json").exists()
        and (exp.ROOT / "pending.json").exists()
        and not json.loads((exp.ROOT / "pending.json").read_text()),
        "requires final ratings",
    )
    def test_complete(self):
        groups, rows = score.report(final=True)
        self.assertEqual(len(groups), 11)
        self.assertEqual(
            [(x["correct"], x["faithful"]) for x in rows if not x["verdicts"]],
            [(111, 58), (112, 55), (118, 59)],
        )
        self.assertTrue(
            all(r["faithful"] + r["qualified"] + r["error"] == 150 for r in rows)
        )
        self.assertEqual(len(list(report.contrasts(groups))), 18 * 4)
        classes = list(report.outcomes(groups))
        self.assertEqual(len(classes), 11 * 3)
        self.assertEqual(sum(r["dev_n"] for r in classes), 11 * 150)
        self.assertEqual(
            sum(r["correct"] for r in classes), sum(r["correct"] for r in rows)
        )


if __name__ == "__main__":
    unittest.main()
