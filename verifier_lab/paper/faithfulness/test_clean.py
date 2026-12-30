"""Guard review transfers and the participant-level pairing."""

import unittest
from collections import defaultdict

from . import clean, paired


class CleanReview(unittest.TestCase):
    def test_consistent_renaming_only(self):
        k = "proofwriter:dev:test:Q1"
        old = "visits(Cow, Mouse)\n⊢ ¬visits(Dog, Mouse)"
        new = old.replace("visits", "visit")
        known = defaultdict(list)
        _, digest = paired.identity(k, {"text": old})
        known[k, new] = [(digest, old)]
        note = {
            "reading": "faithful",
            "query_reading": "faithful",
            "reading_note": "Signed facts.",
        }
        notes = {(k, digest): note}
        self.assertEqual(
            clean.lookup(k, {"text": new}, notes, known),
            (note, digest, {"visits": "visit"}),
        )
        for text in (
            old.replace("visits", "visit", 1),
            new.replace("Cow, Mouse", "Mouse, Cow"),
            new.replace("visit", "like"),
            new.replace("¬", ""),
        ):
            self.assertEqual(
                clean.lookup(k, {"text": text}, notes, known), (None, None, None)
            )
        self.assertEqual(
            clean.lookup(k + "2", {"text": new}, notes, known), (None, None, None)
        )

    def test_signed_prompt_alignment(self):
        sources = paired.source_views()
        notes, known = clean.index(sources)
        self.assertGreater(len(notes), 96)
        self.assertEqual({k for k, _ in known}, set(sources))
