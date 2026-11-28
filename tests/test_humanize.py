from pathlib import Path
import sqlite3
import tempfile
import unittest

from humanize import add_documents, build_profile, document_evidence, read_document, save_annotations, segment


class SegmentationTests(unittest.TestCase):
    def test_prose_offsets_and_hierarchy(self):
        text = "  Dr. Lee said, ‘We’ll start.’ Then we left.\n\nI took notes."
        units = segment(text, "prose")
        by_id = {unit["id"]: unit for unit in units}
        sentences = [text[unit["start"]:unit["end"]] for unit in units if unit["kind"] == "sentence"]
        self.assertEqual(sentences, ["Dr. Lee said, ‘We’ll start.’", "Then we left.", "I took notes."])
        word = next(unit for unit in units if text[unit["start"]:unit["end"]] == "We’ll")
        sentence = by_id[word["parent"]]
        self.assertEqual(sentence["kind"], "sentence")
        self.assertEqual(by_id[sentence["parent"]]["kind"], "paragraph")

    def test_verse_preserves_lines_and_stanzas(self):
        text = "Rain comes.\nThen goes.\n \n Only the windows know."
        units = segment(text, "verse")
        lines = [text[unit["start"]:unit["end"]] for unit in units if unit["kind"] == "line"]
        self.assertEqual(lines, ["Rain comes.", "Then goes.", "Only the windows know."])
        self.assertEqual([unit["parent"] for unit in units if unit["kind"] == "line"], [1, 1, 8])
        self.assertFalse(any(unit["kind"] == "sentence" for unit in units))


class ProfileTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.db = sqlite3.connect(self.folder / "voice.sqlite3")
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row

    def write(self, name, text):
        path = self.folder / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_profile_filters_by_purpose_and_form(self):
        first = self.write("first.txt", "We shipped today. Next up is review.")
        second = self.write("second.md", "Next up is review. We shipped yesterday.")
        poem = self.write("third.txt", "Next up\nis review")
        add_documents(self.db, [first, second], "status", "prose")
        add_documents(self.db, [poem], "status", "verse")
        add_documents(self.db, [self.write("essay.txt", "I watched the rain.")], "essay", "prose")

        profile = build_profile(self.db, "status", "prose")
        self.assertEqual(profile["available_purposes"], {"essay": 1, "status": 3})
        self.assertEqual(profile["document_count"], 2)
        self.assertEqual(profile["unit_counts"], {"paragraph": 2, "sentence": 4, "word": 14})
        self.assertEqual(profile["words_per_unit"]["sentence"], {3: 2, 4: 2})
        self.assertEqual(profile["units_per_block"]["paragraph"], {2: 2})
        self.assertIn(("next up is", 2), profile["repeated_phrases"])
        self.assertNotIn(("today next", 1), profile["repeated_phrases"])
        self.assertEqual(build_profile(self.db, "missing")["document_count"], 0)

    def test_retry_reuses_document_and_conflicting_batch_rolls_back(self):
        first = self.write("a.txt", "We shipped today.")
        duplicate = self.write("b.txt", "We shipped today.")
        new = self.write("c.txt", "A different document.")
        added, = add_documents(self.db, [first], "status", "prose")
        again, = add_documents(self.db, [duplicate], "status", "prose")
        self.assertTrue(added["added"])
        self.assertFalse(again["added"])
        self.assertEqual(added["id"], again["id"])
        with self.assertRaisesRegex(ValueError, "already recorded"):
            add_documents(self.db, [new, duplicate], "essay", "prose")
        self.assertEqual(build_profile(self.db)["document_count"], 1)

    def test_annotations_are_traceable_and_validate_before_replacement(self):
        source = self.write("sample.md", "We shipped today.")
        added, = add_documents(self.db, [source], "status", "prose")
        document_id = added["id"]
        annotation = {
            "unit_id": 2, "dimension": "discourse_role", "label": "Lead With Outcome",
            "observation": "The first sentence gives the outcome directly.", "confidence": "high",
        }
        save_annotations(self.db, document_id, [annotation])
        with self.assertRaisesRegex(ValueError, "reference a unit"):
            save_annotations(self.db, document_id, [{**annotation, "unit_id": 99}])
        evidence = document_evidence(read_document(self.db, document_id))
        self.assertEqual(evidence["annotations"][0]["label"], "lead with outcome")
        profile = build_profile(self.db, "status")
        self.assertEqual(profile["annotation_evidence"][0]["document_id"], document_id)
        self.assertEqual(profile["annotation_counts"][0]["count"], 1)


if __name__ == "__main__":
    unittest.main()
