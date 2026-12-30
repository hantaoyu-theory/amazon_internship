"""CPU checks for original, reconstructed and training-only views."""

import json
import unittest
from collections import Counter

from . import provergen, solver
from . import proverqa_expanded as b
from .provergen_terms import atom, compound


class Expansion(unittest.TestCase):
    def test_titles(self):
        s = "Dr. Shawn holds a Ph.D. and teaches. Mrs. Jordan is creative."
        self.assertEqual(
            provergen.sentences(s),
            ["Dr. Shawn holds a Ph.D. and teaches.", "Mrs. Jordan is creative."],
        )
        self.assertEqual(provergen.sentences(""), [])
        self.assertEqual(
            provergen.signature(s),
            provergen.signature(
                "Mrs. Jordan is creative. Dr. Shawn holds a Ph.D. and teaches."
            ),
        )

    def test_logic(self):
        self.assertEqual(
            atom("does not break down toxins", "Ada"), "¬break_down_toxins(Ada)"
        )
        self.assertEqual(atom("is not a scientist", "Ada"), "¬scientist(Ada)")
        self.assertIn("⊕", compound("either plays or sings, but not both", "Ada")[0])
        self.assertIn(
            "∨", compound("either plays or sings, but not necessarily both", "Ada")[0]
        )
        self.assertIn("ambiguous_either", compound("either plays or sings", "Ada")[1])
        f, _, _ = b.translate(
            "Magnus teaches undergraduates and studies genetics are mutually exclusive."
        )
        self.assertEqual(
            solver.solve(
                [f], ["teach_undergraduates(Magnus) ∨ study_genetics(Magnus)"]
            ),
            ["Unknown"],
        )
        self.assertEqual(b.native([], "blue(A)"), "Unknown")

    def test_universal_queries(self):
        for p, y in (
            (["∀x (blue(x))"], "True"),
            (["blue(Jay)"], "Unknown"),
            (["¬blue(Jay)"], "False"),
        ):
            q = "∀x (blue(x))"
            self.assertEqual(b.native(p, q), y)
            self.assertEqual(b.direct(p, q), y)

    @unittest.skipUnless(
        (b.ROOT / "manifest.json").exists(), "requires the expanded bank"
    )
    def test_frozen(self):
        m = json.loads((b.ROOT / "manifest.json").read_text())
        self.assertTrue(m["z3"])
        for file, digest in m["files"].items():
            self.assertEqual(b.sha(b.ROOT / file), digest)
        keep = set(json.loads((b.ROOT / "eligible_train_ids.json").read_text()))
        self.assertEqual(len(keep), m["groups"]["train"]["eligible"])
        seen = set()
        for sp, n in (("train", 6050), ("dev", 150), ("test", 300)):
            data = {
                k: b.lines(b.ROOT / sp / (k + ".jsonl"))
                for k in ("prompts", "fol", "audit", "verdicts", "alignment")
            }
            ids = [x["id"] for x in data["prompts"]]
            self.assertEqual(len(ids), n)
            self.assertEqual(len(set(ids)), n)
            self.assertTrue(not seen.intersection(ids))
            seen.update(ids)
            for values in data.values():
                self.assertEqual(ids, [x["id"] for x in values])
            for x, y, a, al in zip(
                data["fol"],
                data["verdicts"],
                data["audit"],
                data["alignment"],
                strict=True,
            ):
                self.assertEqual(len(x["premises"]) + 1, len(al["claims"]))
                self.assertEqual(x["id"] in keep, sp == "train" and a["eligible"])
                if x["id"] in keep:
                    self.assertTrue(x["premises"])
                    self.assertEqual(y["verdict"], a["prediction"])
                    self.assertTrue(set(a["flags"]).isdisjoint(b.HOLD))
            if sp == "train":
                self.assertEqual(
                    Counter(a["source"] for a in data["audit"]),
                    {"proverqa": 1050, "provergen": 5000},
                )
        self.assertEqual(len(seen), 6500)


if __name__ == "__main__":
    unittest.main()
