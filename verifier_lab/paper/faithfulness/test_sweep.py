import unittest

from . import sweep


class Paired(unittest.TestCase):
    def test_reused_evaluations(self):
        bank = sweep.verify.source("dev")
        labels, _ = sweep.labels(bank)
        self.assertEqual(len(sweep.paths()), 13)
        items = sweep.collect(bank, True)
        for key in ("sft", "before3", "after3"):
            self.assertEqual(set(items[key]), set(bank))
            self.assertTrue(
                all(
                    sweep.verify.identity(k, r["text"]) in labels
                    for k, r in items[key].items()
                )
            )

    def test_no_silent_partial_comparisons(self):
        with self.assertRaises(AssertionError):
            sweep.counts({}, "all")
        with self.assertRaises(AssertionError):
            sweep.verify.index([{"id": "a"}, {"id": "a"}], ["a", "b"])
