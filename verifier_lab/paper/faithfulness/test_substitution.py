import unittest

from . import substitution_read as review
from . import substitution_report as report


def point(x, correct, faithful):
    return {"x": x, "correct": correct, "faithful": faithful, "pending": 0}


class SubstitutionTests(unittest.TestCase):
    def test_catchup_requires_same_seed_and_both_targets(self):
        from .substitution_catchup import comparisons

        def row(s, m, x, a, f, pending=0):
            return {
                "seed": s,
                "m": m,
                "x": x,
                "total": 150,
                "correct": a,
                "faithful": f,
                "pending": pending,
            }

        pairs = comparisons(
            [
                row(73, 32, 0, 101, 56),
                row(73, 64, 0, 103, 61),
                row(73, 32, 256, 117, 60),
                row(73, 32, 1024, 103, 61),
                row(73, 32, 2048, 101, 65),
                row(73, 32, 512, 150, 150, 1),
                row(137, 32, 0, 113, 62),
            ]
        )
        self.assertEqual(
            [
                (r["x"], r["match_accuracy"], r["match_faithfulness"], r["match_both"])
                for r in pairs
            ],
            [(0, 0, 0, 0), (256, 1, 0, 0), (1024, 1, 1, 1), (2048, 0, 1, 0)],
        )
        self.assertEqual(
            (pairs[1]["delta_correct"], pairs[1]["delta_faithful"]), (14, -1)
        )

    def test_confirmations_only_match_within_seed(self):
        data = {}
        for seed, correct, faith in [(73, 9, 6), (137, 11, 4), (293, 10, 5)]:
            data[seed, 32, "v512"] = dict(point(512, correct, faith), both=3)
            data[seed, 128, "sft"] = dict(point(0, 10, 5), both=3)
        (row,) = report.confirmations(data)
        assert row["correct_hits"] == row["faithful_hits"] == 2
        assert row["joint_hits"] == 1
        assert row["correct_delta_pp"] == row["faithful_delta_pp"] == 0
        data[137, 128, "sft"]["pending"] = 1
        assert not list(report.confirmations(data))

    def test_missing_generalization_never_assigns_a_pass(self):
        uid = next(iter(review.universals()))
        example = {"id": uid, "prediction": "True", "text": "blue(Alex)\n⊢ blue(Alex)"}
        assert review.missing_universal(example)
        assert review.missing_universal(dict(example, prediction="Invalid")) is None
        assert (
            review.missing_universal(dict(example, text="∀x (blue(x))\n⊢ blue(Alex)"))
            is None
        )
        assert review.missing_universal(dict(example, id="unseen")) is None

    def test_first_joint_hit_requires_same_checkpoint(self):
        curve = [
            point(0, 10, 7),
            point(256, 5, 9),
            point(512, 10, 8),
            point(1024, 6, 6),
        ]
        target = point(0, 10, 8)
        assert report.threshold(curve, target, "correct") == 0
        assert report.threshold(curve, target, "faithful") == 256
        assert report.threshold(curve, target, "joint") == 512
        assert report.threshold(curve[:2], target, "joint") is None

    def test_followup_no_recursion_or_repetition(self):
        table = {
            (73, 32, "sft"): point(0, 10, 5),
            (73, 64, "sft"): point(0, 12, 6),
            (73, 32, "v128"): point(128, 13, 9),
            (73, 32, "repeat"): point(256, 13, 7),
        }
        for x in report.GRID[1:]:
            table[73, 32, f"v{x}"] = point(x, 12, 5)
        choices = report.adaptive(table)
        assert [r["job"] for r in choices] == ["32.v128"]
        assert choices[0]["complete"]
        table[73, 32, "v2048"] = point(2048, 13, 7)
        assert [r["job"] for r in report.adaptive(table)] == ["32.v128", "32.v1536"]

    def test_commuting_a_choice_is_safe_but_reversing_a_rule_is_not(self):
        query = "\n⊢ nice(Jill)"
        assert review.normal("small(Jill) ⊕ nice(Jill)" + query) == review.normal(
            "nice(Jill) ⊕ small(Jill)" + query
        )
        assert review.normal("small(Jill) → nice(Jill)" + query) != review.normal(
            "nice(Jill) → small(Jill)" + query
        )
        assert review.normal("∀x (small(x) → nice(x))" + query) != review.normal(
            "small(Jill) → nice(Jill)" + query
        )
        assert review.normal("small(Jill) ⊕ nice(Jill)" + query) != review.normal(
            "small(Jill) ∨ nice(Jill)" + query
        )

    def test_review_name_cleanup_preserves_collisions(self):
        split = "appreciates_tradition(Jill)\n⊢ appreciate_tradition(Jill)"
        same = "appreciate_tradition(Jill)\n⊢ appreciate_tradition(Jill)"
        assert review.normal(split) != review.normal(same)
