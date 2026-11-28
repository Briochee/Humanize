import asyncio
from contextlib import closing
from importlib.util import find_spec
from io import BytesIO
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

from humanize import add_documents, read_document, save_annotations
from humanize_engine.corpus import Corpus
from humanize_engine.director import Director, literal_values
from humanize_engine.documents import analyze_structure, extract
from humanize_engine.local import LocalOperations, call, service
from humanize_engine.revision import Revision

CHATGPT_INSTALLED = all(find_spec(module) for module in ("mcp", "openai", "jwt"))


def add(corpus, text, name, *, purpose="status", audience="", form="prose"):
    review = corpus.stage(name, text.encode(), form, purpose, audience)
    corpus.confirm(review["id"], purpose, audience)
    return review["id"]


def verdicts(plan, rejected=None):
    rejected = rejected or {}
    return [{"id": section["id"], "verdict": "changed" if section["id"] in rejected else "preserved",
             "reason": rejected.get(section["id"], "The claims and their relationships are equivalent.")}
            for section in plan["sections"]]


class DocumentTests(unittest.TestCase):
    def test_literal_anchors_distinguish_quotes_and_math_from_prose(self):
        cases = {
            'The basic plan costs $5 a month, and the premium tier costs $10 a month for teams.': [],
            "Revenue rose from $1.2M to $3.4M, a gain that analysts called 'significant' by any measure.": ["'significant'"],
            'Back in the ‘90s the team shipped fast, and it’s still the benchmark we’re measured against.': [],
            'The panel is 24" wide and the other is 30" wide, so they do not fit.': [],
            '$ x$ and $y $': [],
            '$x$2': [],
            '$x^2$ and $$\nx + 2\n$$': ['$x^2$', '$$\nx + 2\n$$'],
            'She called it “new,” ‘it’s ready,’ and "seamless".': ['“new,”', '‘it’s ready,’', '"seamless"'],
            'Try `cmd`, https://example.org, hi@example.org, and [2].': ['`cmd`', 'https://example.org,', 'hi@example.org', '[2]'],
        }
        for source, expected in cases.items():
            with self.subTest(source=source):
                self.assertEqual(literal_values(source), expected)

    def test_extraction_accepts_text_above_the_old_character_limit(self):
        text = "The notes are ready.\n" * 12_000
        self.assertGreater(len(text), 200_000)
        self.assertEqual(extract("long.txt", text.encode(), "prose"), text)

    def test_chunked_verse_preserves_absolute_offsets_and_stanza(self):
        text = "We watch the river.\n" * 8 + "We’ve finished the walk."
        with patch("humanize_engine.documents.ANALYSIS_CHUNK_SIZE", 52):
            units, _ = analyze_structure(text, "verse")
        stanzas = [unit for unit in units if unit["kind"] == "stanza"]
        lines = [unit for unit in units if unit["kind"] == "line"]
        self.assertEqual(len(stanzas), 1)
        self.assertEqual(len(lines), 9)
        self.assertEqual({line["parent"] for line in lines}, {stanzas[0]["id"]})
        last = next(unit for unit in units if unit["kind"] == "word" and unit["start"] == lines[-1]["start"])
        self.assertEqual(text[last["start"]:last["end"]], "We’ve")
        self.assertEqual(last["parent"], lines[-1]["id"])

    def test_word_and_verse_spans(self):
        text = "# Evening\n\nWe’re going\nwhere the water runs.\n\n> Quoted text.\n\n- First item"
        units, _ = analyze_structure(text, "verse")
        by_id = {unit["id"]: unit for unit in units}
        excerpt = lambda unit: text[unit["start"]:unit["end"]]
        word = next(unit for unit in units if excerpt(unit) == "We’re" and unit["kind"] == "word")
        self.assertTrue(word["contraction"])
        self.assertEqual(by_id[word["parent"]]["kind"], "line")
        self.assertIn("water runs.", excerpt(by_id[word["sentence_id"]]))
        self.assertNotIn("Quoted", {excerpt(unit) for unit in units if unit["kind"] == "word"})
        self.assertTrue({"heading", "list_item"} <= {unit["kind"] for unit in units})

    def test_docx_detects_headings_lists_and_paragraphs(self):
        from docx import Document

        source = Document()
        source.add_heading("Update", level=1)
        source.add_paragraph("Opening paragraph.")
        source.add_paragraph("One", style="List Bullet")
        source.add_paragraph("Two", style="List Bullet")
        output = BytesIO()
        source.save(output)
        self.assertEqual(
            extract("test.docx", output.getvalue(), "prose"), "# Update\n\nOpening paragraph.\n\n- One\n- Two"
        )
        with self.assertRaisesRegex(ValueError, "Word extraction failed"):
            extract("bad.docx", b"not a Word file", "prose")

    def test_pdf_text_layer_and_scan_error(self):
        from pypdf import PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

        writer = PdfWriter()
        page = writer.add_blank_page(width=200, height=200)
        blank = BytesIO()
        writer.write(blank)
        with self.assertRaisesRegex(ValueError, "no text layer"):
            extract("scan.pdf", blank.getvalue(), "prose")
        with patch("pypdf.PageObject.extract_text", side_effect=KeyError("/Contents")):
            with self.assertRaisesRegex(ValueError, "no text layer"):
                extract("scan.pdf", blank.getvalue(), "prose")

        stream = DecodedStreamObject()
        stream.set_data(b"BT /F1 12 Tf 10 50 Td (We finished the audit.) Tj ET")
        font = DictionaryObject({NameObject("/Type"): NameObject("/Font"),
                                 NameObject("/Subtype"): NameObject("/Type1"),
                                 NameObject("/BaseFont"): NameObject("/Helvetica")})
        page[NameObject("/Resources")] = DictionaryObject({
            NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
        })
        page.replace_contents(stream)
        output = BytesIO()
        writer.write(output)
        self.assertEqual(extract("sample.pdf", output.getvalue(), "prose"), "We finished the audit.")


class EngineTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(prefix="humanize-")
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name)
        self.corpus = Corpus(self.home / "voice.sqlite3")

    def test_director_renders_two_prices_without_false_math_anchors(self):
        source = "The basic plan costs $5 a month, and the premium tier costs $10 a month for teams."
        candidate = "Teams pay $10 a month for premium. The basic plan costs $5 a month."
        director = Director(self.corpus, source)
        plan = director.plan()
        result, _ = director.render(plan["plan_id"], [{"id": plan["sections"][0]["id"], "text": candidate}])
        self.assertEqual(result["text"], candidate)
        self.assertEqual(result["rejected_sections"], [])

    def test_director_rejects_invented_or_dropped_numbers_before_review(self):
        source = ("Sales did not rise in 2023. The company must not ship before March, "
                  "and at most 40 units were returned.")
        director = Director(self.corpus, source)
        plan = director.plan()
        for candidate, reason in (
            ("Sales rose in 2024. The company may ship in February, and at least 14 units were returned.",
             "new numeric values: 14, 2024"),
            ("Sales did not rise in 2023. The company must not ship before March, and units were returned.",
             "numeric values are missing: 40"),
        ):
            with self.subTest(candidate=candidate):
                result = director.apply(plan["plan_id"], [{"id": plan["sections"][0]["id"], "text": candidate}])
                self.assertEqual(result["text"], source)
                self.assertEqual(result["rejected_sections"][0]["reason"], reason)

    def test_director_allows_number_formatting_and_flags_soft_fact_changes(self):
        source = "Alice must return 40 units to London. The price is $5 and the fund holds 1,000 shares."
        candidate = "The fund has 1000 shares. At five dollars, Bob may return forty units to Paris."
        director = Director(self.corpus, source)
        plan = director.plan()
        proposal = [{"id": plan["sections"][0]["id"], "text": candidate}]
        review = director.apply(plan["plan_id"], proposal)["meaning_review_plan"]
        flags = review["sections"][0]["deterministic_flags"]
        self.assertEqual(flags["protected_word_deltas"], {"may": 1, "must": -1})
        self.assertIn("paris", flags["entities_added"])
        self.assertIn("london", flags["entities_missing"])
        self.assertIn("deterministic_flags", review["instructions"])
        rendered, _ = director.render(plan["plan_id"], proposal)
        self.assertEqual(rendered["text"], candidate)

        compound = Director(self.corpus, "The library ordered 42 chairs.")
        plan = compound.plan()
        proposal = [{"id": plan["sections"][0]["id"], "text": "The library ordered forty-two chairs."}]
        self.assertIn("meaning_review_plan", compound.apply(plan["plan_id"], proposal))

    def test_rewrite_baseline_and_profile_status_follow_confirmed_samples(self):
        draft = "The notes are ready."
        empty = {"matched_words": 0, "confirmed_documents": 0, "sparse": True}
        self.corpus.stage("pending.txt", b"Still awaiting review.", "prose")
        plan = Director(self.corpus, draft).plan()
        self.assertEqual(plan["version"], 3)
        self.assertIn("baseline_target", plan)
        self.assertEqual(plan["profile_status"], empty)
        self.assertEqual(self.corpus.status()["profile_status"], empty)
        self.assertEqual(self.corpus.profile()["profile_status"], empty)
        add(self.corpus, draft, "confirmed.txt")
        plan = Director(self.corpus, draft, "status").plan()
        self.assertNotIn("baseline_target", plan)
        self.assertEqual(plan["voice_source"], "selected profile")
        populated = {"matched_words": 4, "confirmed_documents": 1, "sparse": True}
        self.assertEqual(plan["profile_status"], populated)
        self.assertEqual(self.corpus.status()["profile_status"], populated)
        self.assertEqual(self.corpus.profile("status")["profile_status"], populated)
        self.assertEqual(self.corpus.profile("other")["profile_status"], empty)

    def test_revision_without_evidence_offers_no_paragraph_breaks(self):
        draft = (Path(__file__).with_name("fixtures") / "ai_style.txt").read_text(encoding="utf-8")
        revision = Revision(self.corpus, draft)
        plan = revision.plan()
        edits = plan["allowed_edits"] + plan["automatic_edits"]
        self.assertNotIn("paragraph_break", {edit["kind"] for edit in edits})
        revised = revision.apply([edit["id"] for edit in plan["allowed_edits"]])["text"]
        self.assertEqual(revised.count("\n\n"), draft.count("\n\n"))

    def test_staged_adaptation_uses_measured_voice_and_preserves_verbatim_facts(self):
        add(self.corpus, "[Enter with a letter.]\nGUIDE:\nWhat lies beneath the stone?\n\nSENTRY:\nThe key is cold and heavy in my hand.",
            "a.txt", form="verse")
        add(self.corpus, "[They set down a cup.]\nHOST:\nWhat rises from the wood?\n\nGUEST:\nThe smoke has left its mark upon the wall.",
            "b.txt", form="verse")
        api = LocalOperations(self.corpus)
        facts = ["The next meeting is January 3, 2027."]
        scenes = [{"id": "opening", "heading": "The next sitting", "facts": facts, "contrast": "The date is firm while the outcome is open."}]
        plan = api.prepare_adaptation(scenes)
        self.assertEqual(plan["voice"]["sample_documents"], 2)
        self.assertEqual(len(plan["voice"]["evidence"]["interrogative"]), 2)
        self.assertEqual(len(plan["voice"]["turn_openers"]["what"]), 2)
        candidate = [{"id": "opening", "direction": "[A bell sounds.]", "facts": ["An invented date."], "turns": [
            {"speaker": "CLERK", "lines": ["Our books proclaim the hour that we shall meet."]},
            {"speaker": "WATCH", "lines": ["What book can tell us what that hour will bring?"]},
        ]}]
        accepted = api.apply_adaptation(scenes, plan["plan_id"], candidate)
        self.assertEqual(accepted["scenes"][0]["facts"], facts)
        with self.assertRaisesRegex(ValueError, "plan changed"):
            api.apply_adaptation([{**scenes[0], "facts": ["A different date."]}], plan["plan_id"], candidate)
        candidate[0]["turns"][0]["lines"][0] = "The key is cold and heavy in my hand."
        with self.assertRaisesRegex(ValueError, "eight consecutive"):
            api.apply_adaptation(scenes, plan["plan_id"], candidate)
        candidate[0]["turns"][0]["lines"][0] = "A meeting on the 16th."
        with self.assertRaisesRegex(ValueError, "fact record"):
            api.apply_adaptation(scenes, plan["plan_id"], candidate)

    def test_review_retry_analysis_and_removal(self):
        text = "\n\n".join(f"Sample sentence {index}." for index in range(18))
        draft_sample = self.corpus.stage("sample.md", text.encode(), "prose", "Client update")
        document_id = draft_sample["id"]
        self.assertEqual(self.corpus.contexts(), [])
        self.assertEqual(self.corpus.stage("copy.txt", text.encode(), "prose")["id"], document_id)
        with self.assertRaisesRegex(ValueError, "confirm"):
            self.corpus.next_analysis(document_id)
        self.corpus.confirm(document_id, "Client update", "Customer")
        batch = self.corpus.next_analysis(document_id)
        entry = {"unit_id": batch["units"][0]["id"], "dimension": "register", "label": "professional",
                 "observation": "The writing uses a short opening.", "confidence": "medium"}
        with self.assertRaisesRegex(ValueError, "stale"):
            self.corpus.apply_analysis(document_id, batch["cursor"], "wrong", [entry])
        self.assertEqual(self.corpus.next_analysis(document_id), batch)
        arguments = (document_id, batch["cursor"], batch["batch_id"], [entry])
        first = self.corpus.apply_analysis(*arguments)
        self.assertFalse(first["complete"])
        self.assertTrue(self.corpus.apply_analysis(*arguments)["already_applied"])
        while not (next_batch := self.corpus.next_analysis(document_id))["complete"]:
            self.corpus.apply_analysis(document_id, next_batch["cursor"], next_batch["batch_id"], [])
        profile = self.corpus.profile("Client update", "prose", "Customer")
        self.assertTrue(profile["documents"][0]["analysis_complete"])
        self.assertEqual(profile["annotation_evidence"][0]["unit_id"], entry["unit_id"])
        self.assertTrue(profile["common_lemmas"])
        self.corpus.remove(document_id)
        self.assertEqual(self.corpus.profile()["document_count"], 0)
        self.assertGreater(add(self.corpus, "Fresh evidence.", "new.txt"), document_id)

    def test_new_session_discovers_review_and_analysis_checkpoints(self):
        staged = self.corpus.stage("pending.txt", b"This sample needs review.", "prose")
        confirmed = add(self.corpus, "\n\n".join(f"Sentence {number}." for number in range(20)), "confirmed.txt")
        batch = self.corpus.next_analysis(confirmed)
        progress = self.corpus.apply_analysis(confirmed, batch["cursor"], batch["batch_id"], [])

        reopened = Corpus(self.corpus.path)
        status = reopened.status()
        self.assertEqual([(item["document_id"], item["next_step"]) for item in status["pending_samples"]],
                         [(staged["id"], "review"), (confirmed, "analysis")])
        self.assertNotIn("This sample needs review.", json.dumps(status))
        self.assertEqual(reopened.next_analysis(confirmed)["cursor"], progress["cursor"])
        while not (batch := reopened.next_analysis(confirmed))["complete"]:
            reopened.apply_analysis(confirmed, batch["cursor"], batch["batch_id"], [])
        status = reopened.status()
        self.assertEqual([item["document_id"] for item in status["pending_samples"]], [staged["id"]])
        self.assertEqual([item["document_id"] for item in status["processed_samples"]], [confirmed])

    def test_analysis_batches_are_bound_to_the_requested_size(self):
        document_id = add(self.corpus, "The library opens at dawn. The gate closes at dusk.", "library.txt")
        batch = self.corpus.next_analysis(document_id, batch_size=4)
        with self.assertRaisesRegex(ValueError, "stale"):
            self.corpus.apply_analysis(document_id, batch["cursor"], batch["batch_id"], [], batch_size=5)
        result = self.corpus.apply_analysis(document_id, batch["cursor"], batch["batch_id"], [], batch_size=4)
        self.assertEqual(result["cursor"], 4)
        self.assertEqual(self.corpus.next_analysis(document_id)["cursor"], 4)

    def test_saved_revision_is_private_and_recoverable(self):
        draft = "A local draft with private wording."
        checkpoint = self.corpus.save_revision(draft, "Client update", audience="Customer", selected=["edit-b", "edit-a"])
        self.assertEqual(
            self.corpus.save_revision(draft, "client update", audience="customer", selected=["edit-a", "edit-b", "edit-b"]),
            checkpoint,
        )
        reopened = Corpus(self.corpus.path)
        checkpoint_id = checkpoint["checkpoint_id"]
        status = reopened.status()
        self.assertEqual(len(status["saved_revisions"]), 1)
        self.assertEqual(status["saved_revisions"][0]["checkpoint_id"], checkpoint_id)
        self.assertNotIn(draft, json.dumps(status))
        self.assertEqual(reopened.load_revision(checkpoint_id), {
            "draft": draft, "purpose": "client update", "form": "prose", "audience": "customer",
            "selected": ["edit-a", "edit-b"],
        })
        self.assertEqual(Corpus(self.home / "other.sqlite3").status()["saved_revisions"], [])
        self.assertEqual(reopened.discard_revision(checkpoint_id), {"removed": True})
        with self.assertRaisesRegex(ValueError, "not found"):
            self.corpus.load_revision(checkpoint_id)

    def test_v2_migration_keeps_the_existing_profile_and_enables_checkpoints(self):
        document_id = add(self.corpus, "An existing sample.", "existing.txt")
        with self.corpus.connection() as db, db:
            db.execute("DROP TABLE revision_checkpoints")
            db.execute("PRAGMA user_version = 2")
        upgraded = Corpus(self.corpus.path)
        self.assertEqual(upgraded.profile()["documents"][0]["id"], document_id)
        checkpoint = upgraded.save_revision("Draft after migration.", "status")
        self.assertEqual(upgraded.status()["saved_revisions"][0]["checkpoint_id"], checkpoint["checkpoint_id"])
        self.assertFalse(self.corpus.path.with_suffix(".sqlite3.pre-v2").exists())

    def test_legacy_analysis_restarts_with_current_labels_and_keeps_checkpoints(self):
        document_id = add(self.corpus, "A writer had an earlier rubric.", "existing.txt")
        checkpoint = self.corpus.save_revision("An unfinished draft.", selected=["previous-plan-operation"])
        with self.corpus.connection() as db, db:
            save_annotations(db, document_id, [{"unit_id": 1, "dimension": "tone", "label": "brief",
                                               "observation": "A legacy observation.", "confidence": "high"}], commit=False)
            db.execute("UPDATE documents SET analysis_cursor = 5, analysis_version = 1 WHERE id = ?", (document_id,))
            db.execute("ALTER TABLE documents DROP COLUMN analysis_taxonomy")
            db.execute("PRAGMA user_version = 3")
        upgraded = Corpus(self.corpus.path)
        batch = upgraded.next_analysis(document_id)
        self.assertEqual(batch["cursor"], 0)
        self.assertIn("taxonomy_version", batch)
        self.assertEqual(upgraded.profile()["annotation_evidence"][0]["label"], "brief")
        recovered = upgraded.load_revision(checkpoint["checkpoint_id"])
        self.assertEqual(recovered["draft"], "An unfinished draft.")
        self.assertEqual(recovered["selected"], ["previous-plan-operation"])

    def test_migration_preserves_ids_annotations_and_backup(self):
        path = self.home / "prototype.sqlite3"
        path.touch(mode=0o600)
        first = self.home / "archive.txt"
        first.write_text("Previously recorded.", encoding="utf-8")
        with closing(sqlite3.connect(path)) as db:
            db.row_factory = sqlite3.Row
            document_id = add_documents(db, [first], "status", "prose")[0]["id"]
            note = {"unit_id": 1, "dimension": "tone", "label": "brief", "observation": "Short.", "confidence": "high"}
            save_annotations(db, document_id, [note])
        migrated = Corpus(path)
        self.assertEqual(migrated.profile()["annotation_evidence"], [{"document_id": document_id, **note}])
        with closing(sqlite3.connect(self.home / "prototype.sqlite3.pre-v2")) as original:
            original.row_factory = sqlite3.Row
            self.assertEqual(read_document(original, document_id)["text"], "Previously recorded.")
            self.assertEqual(original.execute("PRAGMA user_version").fetchone()[0], 0)

    def test_constrained_revision_and_sparse_evidence(self):
        add(self.corpus, "Also, we're ready.", "a.txt")
        draft = "Furthermore, we are ready by May 3."
        sparse = Revision(self.corpus, draft, "status", "prose").apply([])
        self.assertEqual(sparse["text"], draft)
        add(self.corpus, "Also, we're available.", "b.md")
        revision = Revision(self.corpus, draft, "status", "prose")
        selected = [edit["id"] for edit in revision.plan()["allowed_edits"]]
        result = revision.apply([*selected, "fabricated edit"])
        self.assertEqual(result["text"], "Also, we're ready by May 3.")
        self.assertEqual({edit["kind"] for edit in result["applied_operations"]}, {"connection", "grammar"})
        self.assertIn("1 unsupported", result["notes"][0])

    def test_long_draft_is_revised_without_truncation(self):
        add(self.corpus, "If the device fails, the team records an error.", "a.txt")
        add(self.corpus, "If the monitor fails, the operator inspects the cable.", "b.txt")
        introduction = "The notes are ready.\n\n"
        middle = "The files are here.\n\n" * 1_600
        end = "The controller must restart if the request fails."
        draft = introduction + middle + end
        self.assertGreater(len(draft), 30_000)
        result = Revision(self.corpus, draft, "status", "prose").apply([])
        self.assertEqual(result["text"], introduction + middle + "If the request fails, the controller must restart.")

    def test_vocabulary_is_observed_and_verified_with_a_local_sense_index(self):
        with ZipFile(self.corpus.lexicon_path, "w") as archive:
            archive.writestr("wordnet/index.noun", "attorney n 1 0 1 1 10249950\nlawyer n 1 0 1 1 10249950\n")
            for part in ("verb", "adv", "adj"):
                archive.writestr(f"wordnet/index.{part}", "")
        self.corpus.lexicon_path.chmod(0o600)
        add(self.corpus, "The attorney listened carefully.", "a.txt")
        add(self.corpus, "The attorney reviewed the closing arguments.", "b.txt")
        revision = Revision(self.corpus, "The lawyer filed the brief.")
        self.assertEqual(revision.apply([])["text"], "The attorney filed the brief.")
        change = revision.plan()["writing_plan"]["units"][0]["lexical_choices"][0]
        self.assertEqual(change["word"], "attorney")
        self.assertEqual(len(change["evidence"]), 2)
        self.assertEqual(Revision(self.corpus, "The lawyer filed the brief.", purpose="technical specification").apply([])["text"],
                         "The lawyer filed the brief.")

    def test_two_writers_plan_the_same_requirements_in_different_orders(self):
        other = Corpus(self.home / "second.sqlite3")
        add(self.corpus, "If the bell fails, the caretaker records the fault.", "a.txt")
        add(self.corpus, "If the meter fails, the operator records the fault.", "b.txt")
        add(other, "The reader closes the book if the light fails.", "c.txt")
        add(other, "The supervisor checks the panel if the alarm fails.", "d.txt")
        draft = "The app must retry after 30 seconds if the request fails.\n\nIf the check fails, the server must stop."
        first = Revision(self.corpus, draft, "technical specification")
        second = Revision(other, draft, "technical specification")
        self.assertEqual(first.plan()["writing_plan"]["units"][0]["construction"], "condition first")
        self.assertEqual(second.plan()["writing_plan"]["units"][1]["construction"], "condition last")
        self.assertEqual(first.apply([])["text"],
                         "If the request fails, the app must retry after 30 seconds.\n\nIf the check fails, the server must stop.")
        self.assertEqual(second.apply([])["text"],
                         "The app must retry after 30 seconds if the request fails.\n\nThe server must stop if the check fails.")

    def test_annotated_rhetorical_progression_guides_paragraphs(self):
        compact = Corpus(self.home / "compact.sqlite3")
        for corpus, gap in ((self.corpus, "\n\n"), (compact, " ")):
            for number, sentences in enumerate((
                ("The lab must calibrate the scale.", "Accurate readings protect the experiment."),
                ("The club must publish its minutes.", "Public records help members follow changes."),
            )):
                sample = add(corpus, gap.join(sentences), f"sample-{number}.txt")
                batch = corpus.next_analysis(sample)
                units = [unit for unit in batch["units"] if unit["kind"] == "sentence"]
                annotations = [{"unit_id": unit["id"], "dimension": "discourse_role", "label": label,
                                "observation": "The sentence serves this role in the argument.", "confidence": "high"}
                               for unit, label in zip(units, ("requirement", "implication"), strict=True)]
                annotations.extend({"unit_id": unit["id"], "dimension": "rhetorical_appeal", "label": label,
                                    "observation": "The reasoning supports the requirement.", "confidence": "medium"}
                                   for unit, label in zip(units, ("ethos", "logos"), strict=True))
                corpus.apply_analysis(sample, batch["cursor"], batch["batch_id"], annotations)
        first = "The app must record each request."
        second = "As a result, operators can trace failures."
        one_paragraph = first + " " + second
        two_paragraphs = first + "\n\n" + second
        separate = Revision(self.corpus, one_paragraph)
        combined = Revision(compact, two_paragraphs)
        self.assertEqual(separate.apply([])["text"], two_paragraphs)
        self.assertEqual(combined.apply([])["text"], one_paragraph)
        [decision] = separate.plan()["writing_plan"]["organization"]
        self.assertEqual(decision["kind"], "paragraph_break")
        self.assertEqual(len(decision["evidence"]), 2)
        self.assertEqual(set(separate.plan()["voice"]["rhetorical_appeals"]), {"ethos", "logos"})

    def test_vocabulary_and_connections_can_draw_on_another_form(self):
        add(self.corpus, "Also, the moon rises.\nThe air cools.", "a.txt", form="verse")
        add(self.corpus, "Also, the sky dims.\nThe leaves settle.", "b.txt", form="verse")
        revision = Revision(self.corpus, "Furthermore, the report is complete.", purpose="business correspondence")
        [connection] = [edit for edit in revision.plan()["allowed_edits"] if edit["kind"] == "connection"]
        self.assertEqual(revision.apply([connection["id"]])["text"], "Also, the report is complete.")

    def test_empty_profile_can_plan_a_condition_without_changing_its_scope(self):
        draft = "The app must queue 15 jobs if the service fails."
        revision = Revision(self.corpus, draft, purpose="technical specification")
        [operation] = [edit for edit in revision.plan()["allowed_edits"] if edit["kind"] == "condition_order"]
        self.assertEqual(revision.apply([operation["id"]])["text"], "If the service fails, the app must queue 15 jobs.")
        restricted = "The device only syncs when the network allows it."
        add(self.corpus, "When the bell rings, the lights go off.", "a.txt")
        add(self.corpus, "When the food arrives, the cook checks the order.", "b.txt")
        scoped = Revision(self.corpus, restricted, purpose="technical specification")
        self.assertEqual(scoped.plan()["automatic_edits"], [])
        self.assertEqual(scoped.apply([])["text"], restricted)

    def test_revision_plan_changes_when_profile_evidence_changes(self):
        draft = "The app must queue jobs if the service fails."
        initial = Revision(self.corpus, draft, "technical specification").plan()["plan_id"]
        add(self.corpus, "If the door opens, the sensor starts recording.", "a.txt")
        add(self.corpus, "If the bell fails, the caretaker records the fault.", "b.txt")
        updated = Revision(self.corpus, draft, "technical specification")
        with self.assertRaisesRegex(ValueError, "plan changed"):
            updated.apply([], plan_id=initial)
        self.assertEqual(updated.apply([], plan_id=updated.plan()["plan_id"])["text"],
                         "If the service fails, the app must queue jobs.")

    def test_quoted_or_nested_terms_do_not_count_as_author_preferences(self):
        add(self.corpus, 'They said, “Also, we came to dance.”', "a.txt")
        add(self.corpus, 'They said, “Also, we came to write.”', "b.txt")
        draft = "Furthermore, the report is ready."
        revision = Revision(self.corpus, draft, "status", "prose")
        self.assertFalse(any(edit["kind"] == "connection" for edit in revision.plan()["allowed_edits"]))
        self.assertEqual(revision.apply([])["text"], draft)

    def test_unrelated_essays_supply_style_counts_without_content_or_context(self):
        draft = "## Offline mode\n\nThe app must cache 15 tasks if the connection fails.\n\nThe quota is `Q = (N × 2) + 10`."
        baseline = Revision(self.corpus, draft).apply([])
        self.assertEqual(baseline["text"], draft)
        first = add(self.corpus, "If the motion fails, the essay describes the Continental Congress.",
                    "a.txt", purpose="us history essay", audience="history professor")
        add(self.corpus, "If the treaty fails, the essay describes the Philadelphia convention.",
            "b.txt", purpose="us history essay", audience="college class")
        batch = self.corpus.next_analysis(first)
        self.corpus.apply_analysis(first, batch["cursor"], batch["batch_id"], [{
            "unit_id": batch["units"][0]["id"], "dimension": "tone", "label": "measured",
            "observation": "Recounts the ratification debate.", "confidence": "high",
        }])
        revision = Revision(self.corpus, draft, purpose="productivity app specification")
        plan = revision.plan()
        self.assertEqual(plan["voice"]["document_count"], 2)
        self.assertTrue(plan["voice"]["words_per_unit"])
        for term in ("continental congress", "ratification debate", "us history essay", "history professor", "Philadelphia"):
            self.assertNotIn(term, json.dumps(plan))
        result = revision.apply([])
        self.assertEqual(result["text"], "## Offline mode\n\nIf the connection fails, the app must cache 15 tasks.\n\nThe quota is `Q = (N × 2) + 10`.")
        self.assertEqual(result["matched_context"]["purpose"], "productivity app specification")
        self.assertIsNone(result["matched_context"]["audience"])

    def test_spec_without_phrase_matches_gets_draft_based_sentence_edits(self):
        draft = (
            "## Sync requirements\n\n"
            "- The service must cache 15 records per workspace, and the scheduler must retry queued jobs every 30 seconds.\n"
            "- Requests must use the configured endpoint; workers must emit an audit event on failure.\n\n"
            "The quota is `Q = (N × 2) + 10`."
        )
        revision = Revision(self.corpus, draft, purpose="technical spec")
        plan = revision.plan()
        self.assertEqual(plan["automatic_edits"], [])
        splits = [edit for edit in plan["allowed_edits"] if edit["kind"] == "sentence_split"]
        self.assertEqual(len(splits), 2)
        result = revision.apply([edit["id"] for edit in splits])
        self.assertEqual(result["text"], (
            "## Sync requirements\n\n"
            "- The service must cache 15 records per workspace. The scheduler must retry queued jobs every 30 seconds.\n"
            "- Requests must use the configured endpoint. Workers must emit an audit event on failure.\n\n"
            "The quota is `Q = (N × 2) + 10`."
        ))

    def test_revision_preserves_paragraph_without_a_profile(self):
        first = "The service writes an audit event to the workspace log whenever an owner changes the active workspace."
        second = "The event payload records the previous workspace, the current workspace, and the initiating account."
        revision = Revision(self.corpus, first + " " + second)
        self.assertNotIn("paragraph_break", {edit["kind"] for edit in revision.plan()["allowed_edits"]})
        self.assertEqual(revision.apply([])["text"], first + " " + second)

    def test_draft_edits_leave_conditions_and_nested_punctuation_intact(self):
        draft = (
            "If a request times out, the service must retain the queue and the scheduler must retry the batch.\n\n"
            "The limit uses `max(A; B)`. The UI updates the roles and permissions for each member.\n\n"
            "The service records the ID or the scheduler retries the job."
        )
        revision = Revision(self.corpus, draft, purpose="technical spec")
        self.assertEqual(revision.plan()["allowed_edits"], [])
        self.assertIn("No supported edit candidates", revision.plan()["notes"][0])
        self.assertEqual(revision.apply([])["text"], draft)

    def test_paragraph_reflow_preserves_markdown_table_rows(self):
        draft = (
            "| Requirement | Description |\n| --- | --- |\n"
            "| Audit retention | The service writes an audit event each time an owner changes a workspace. "
            "The event remains visible in the workspace audit log for 30 days. |"
        )
        revision = Revision(self.corpus, draft)
        self.assertFalse(any(edit["kind"] == "paragraph_break" for edit in revision.plan()["allowed_edits"]))
        self.assertEqual(revision.apply([])["text"], draft)

    def test_sample_context_labels_are_optional_and_relabelling_keeps_analysis(self):
        sample = self.corpus.stage("untagged.txt", b"A writer can share a sample without a label.", "prose")
        confirmed = self.corpus.confirm(sample["id"])
        self.assertEqual(confirmed["purpose"], "")
        batch = self.corpus.next_analysis(sample["id"])
        self.corpus.apply_analysis(sample["id"], batch["cursor"], batch["batch_id"], [{
            "unit_id": batch["units"][0]["id"], "dimension": "grammar", "label": "declarative",
            "observation": "Uses a short subject and main verb.", "confidence": "high",
        }])
        self.corpus.confirm(sample["id"], purpose="reflection")
        self.assertTrue(self.corpus.profile()["documents"][0]["analysis_complete"])
        self.assertEqual(self.corpus.profile()["annotation_evidence"][0]["label"], "declarative")

    def test_taxonomy_labels_single_words_and_rejects_replacement_prose(self):
        document_id = add(self.corpus, "I write to make sense of change.", "sample.txt")
        batch = self.corpus.next_analysis(document_id)
        self.assertIn("enjambed", batch["dimensions"]["verse_structure"]["labels"])
        word = next(unit for unit in batch["units"] if unit["kind"] == "word" and unit["excerpt"] == "I")
        self.assertEqual(word["descriptors"]["unit_type"], ["word"])
        self.assertIn("function word", word["descriptors"]["lexical_complexity"])
        entry = {"unit_id": word["id"], "dimension": "lexical_complexity", "label": "everyday",
                 "observation": "The writer uses a familiar first-person pronoun.", "confidence": "high"}
        with self.assertRaisesRegex(ValueError, "supported label"):
            self.corpus.apply_analysis(document_id, batch["cursor"], batch["batch_id"], [{**entry, "label": "replace with we"}])
        self.corpus.apply_analysis(document_id, batch["cursor"], batch["batch_id"], [entry])
        self.assertEqual(self.corpus.profile()["annotation_evidence"][0]["label"], "everyday")

    def test_director_uses_rhetorical_roles_and_frequencies_from_sqlite(self):
        for index, sample in enumerate((
            "I saw the engine smoke. I felt afraid. I argue that the service needs a backup.",
            "I heard the bell crack. I feared another delay. I argue that a spare would help.",
        )):
            sample_id = add(self.corpus, sample, f"sample-{index}.txt")
            batch = self.corpus.next_analysis(sample_id)
            witness = next(unit for unit in batch["units"] if unit["kind"] == "sentence")
            self.corpus.apply_analysis(sample_id, batch["cursor"], batch["batch_id"], [{
                "unit_id": witness["id"], "dimension": "credibility_strategy", "label": "transparent method",
                "observation": "PRIVATE CORPUS NOTE", "confidence": "high",
            }])
        source = "I saw the lamps go dark. I felt afraid."
        api = LocalOperations(Corpus(self.corpus.path))
        plan = api.prepare_rewrite(source)
        self.assertEqual(plan["voice_source"], "selected profile")
        voice = plan["voice"]
        self.assertEqual(voice["documents"], 2)
        strategies = voice["patterns_by_role"]["personal witness"]["credibility_strategy"]
        self.assertEqual(strategies[0]["label"], "transparent method")
        self.assertEqual(strategies[0]["document_count"], 2)
        self.assertEqual(strategies[0]["evidence"][0]["source"], "annotated")
        self.assertIn("pathos", {item["label"] for item in voice["observed_patterns"]["rhetorical_appeal"]})
        self.assertGreater(voice["vocabulary"]["sample_words"], 20)
        self.assertIn("i", {entry["word"] for entry in voice["vocabulary"]["recurring_function_words"]})
        self.assertNotIn("engine smoke", json.dumps(plan))
        self.assertNotIn("PRIVATE CORPUS NOTE", json.dumps(plan))
        example = voice["abstract_sentence_examples"]["personal witness"][0]
        self.assertIn("[action]", example["structure"])
        self.assertIn(example["evidence"]["document_id"], {1, 2})
        self.assertEqual(voice["patterns_by_role"]["emotional disclosure"]["emotional_strategy"][0]["label"], "direct naming")
        neutral = LocalOperations(Corpus(self.home / "empty.sqlite3")).prepare_rewrite(source)
        self.assertEqual(neutral["voice_source"], "draft")
        self.assertEqual(neutral["voice"]["observed_patterns"], {})

    def test_director_renders_new_wording_and_rejects_changed_anchors_and_copying(self):
        add(self.corpus, "Under the brass stair the old gate rattled long after dark.", "sample.txt")
        source = "# Report\n\nMiller delivered 15 logs on October 14, 1944.\n\n> Leave it alone.\n\nThe team waited."
        api = LocalOperations(self.corpus)
        plan = api.prepare_rewrite(source)
        first, second = plan["sections"]
        original_rewrite = "It was Miller who brought the 15 logs in on October 14, 1944."
        sections = [{"id": first["id"], "text": original_rewrite}, {"id": second["id"], "text": "The team stayed where it was."}]
        result = api.apply_rewrite(source, plan["plan_id"], sections)
        review = result["meaning_review_plan"]
        self.assertNotIn("text", result)
        result = api.apply_rewrite(source, plan["plan_id"], sections, meaning_reviews={review["review_id"]: verdicts(review)})
        self.assertEqual(result["changed_sections"], [first["id"], second["id"]])
        self.assertEqual(result["text"], source.replace(first["source"], original_rewrite).replace(second["source"], sections[1]["text"]))
        with self.assertRaisesRegex(ValueError, "original order"):
            api.apply_rewrite(source, plan["plan_id"], sections[::-1])
        sections[0]["text"] = original_rewrite.replace("Miller", "Baker")
        sections[1]["text"] = "Under the brass stair the old gate rattled long after dark."
        review = api.apply_rewrite(source, plan["plan_id"], sections)["meaning_review_plan"]
        self.assertEqual([section["id"] for section in review["sections"]], [first["id"]])
        blocked = api.apply_rewrite(source, plan["plan_id"], sections, meaning_reviews={
            review["review_id"]: verdicts(review, {first["id"]: "The person who delivered the logs changed."}),
        })
        self.assertEqual(blocked["text"], source)
        self.assertEqual([item["id"] for item in blocked["rejected_sections"]], [first["id"], second["id"]])
        add(self.corpus, "I hope the sun returns soon.", "later.txt")
        with self.assertRaisesRegex(ValueError, "plan changed"):
            api.apply_rewrite(source, plan["plan_id"], sections)

    def test_director_retries_only_rejected_sections(self):
        director = Director(self.corpus, "The service keeps 15 logs.\n\nThe team waited.")
        first, second = director.plan()["sections"]
        accepted = {"id": second["id"], "text": "The team stayed where it was."}
        writer = Mock(side_effect=[
            [{"id": first["id"], "text": "The service retains 16 logs."}, accepted],
            [{"id": first["id"], "text": "There are 15 logs in service storage."}],
        ])
        reviewer = Mock(side_effect=verdicts)
        result = director.compose(writer, reviewer)
        self.assertEqual(result["text"], "There are 15 logs in service storage.\n\nThe team stayed where it was.")
        self.assertEqual(result["rejected_sections"], [])
        repair = writer.call_args.args[0]
        self.assertEqual([section["id"] for section in repair["sections"]], [first["id"]])
        self.assertEqual(repair["accepted_sections"], [accepted])
        self.assertEqual(repair["validation_feedback"], [{"id": first["id"], "reason": "new numeric values: 16"}])
        self.assertEqual([pair["id"] for pair in reviewer.call_args_list[0].args[0]["sections"]], [second["id"]])
        self.assertEqual([pair["id"] for pair in reviewer.call_args.args[0]["sections"]], [first["id"]])

    def test_director_allows_new_expression_and_binds_review_to_the_candidate(self):
        source = "Miller must ship 15 kits. Until the audit closes, Miller must retain 5 spares. The cold may have damaged the kits."
        candidate = "Until the audit closes, Miller has to keep five spares. There are fifteen kits Miller is required to ship. The cold might have damaged those kits."
        director = Director(self.corpus, source)
        plan = director.plan()
        section = plan["sections"][0]
        self.assertEqual(section["literal_anchors"], [])
        proposal = [{"id": section["id"], "text": candidate}]
        pending = director.apply(plan["plan_id"], proposal)
        meaning = pending["meaning_review_plan"]
        pair, = meaning["sections"]
        self.assertEqual((pair["id"], pair["source"], pair["candidate"]), (section["id"], source, candidate))
        self.assertEqual(pair["deterministic_flags"]["protected_word_deltas"], {"may": -1, "might": 1, "must": -2})
        self.assertNotIn("text", pending)
        reviews = {meaning["review_id"]: verdicts(meaning)}
        result = director.apply(plan["plan_id"], proposal, meaning_reviews=reviews)
        self.assertEqual(result["text"], candidate)

        weakened = [{"id": section["id"], "text": candidate.replace("is required to ship", "can ship")}]
        pending = director.apply(plan["plan_id"], weakened, meaning_reviews=reviews)
        new_review = pending["meaning_review_plan"]
        self.assertNotEqual(new_review["review_id"], meaning["review_id"])
        result = director.apply(plan["plan_id"], weakened, meaning_reviews={
            new_review["review_id"]: verdicts(new_review, {section["id"]: "Permission replaced an obligation."}),
        })
        self.assertEqual(result["text"], source)
        self.assertIn("obligation", result["rejected_sections"][0]["reason"])

    def test_director_keeps_verbatim_material_even_without_a_meaning_review(self):
        source = 'Mina said “check the lid” and shared `lidctl status`.'
        director = Director(self.corpus, source)
        plan = director.plan()
        item = {"id": plan["sections"][0]["id"], "text": 'Mina said “check the cap” and shared `lidctl status`.'}
        result = director.apply(plan["plan_id"], [item])
        self.assertEqual(result["text"], source)
        self.assertIn("verbatim", result["rejected_sections"][0]["reason"])
        self.assertNotIn("meaning_review_plan", result)

    def test_director_falls_back_if_meaning_is_uncertain_or_the_review_fails(self):
        source = "If the permit expires, the council may close the bridge."
        director = Director(self.corpus, source)
        plan = director.plan()
        proposal = [{"id": plan["sections"][0]["id"], "text": "The council can close the bridge regardless of the permit."}]
        uncertain = [{"id": proposal[0]["id"], "verdict": "uncertain", "reason": "The permit condition is unclear."}]
        for response in (uncertain, [], ValueError("Review unavailable.")):
            with self.subTest(response=response):
                reviewer = Mock(side_effect=[response, response])
                result = director.compose(Mock(return_value=proposal), reviewer)
                self.assertEqual(result["text"], source)
                self.assertIn("meaning", result["rejected_sections"][0]["reason"])

    def test_persisted_units_carry_descriptors_at_each_verse_level(self):
        sample_id = add(self.corpus, "I heard the door swing\nwhile I waited.\n\nWhat shall I say?", "verse.txt", form="verse")
        [sample] = self.corpus.matching()
        self.assertEqual(sample["id"], sample_id)
        units = json.loads(sample["units"])
        self.assertTrue(all(unit["descriptors"]["unit_type"] for unit in units))
        self.assertEqual({"stanza", "line", "sentence", "clause", "phrase", "word"} - {unit["kind"] for unit in units}, set())
        self.assertTrue(any("enjambed" in unit["descriptors"].get("verse_structure", ()) for unit in units))

    def test_contractions_cannot_strand_a_verb_or_expand_ambiguous_has(self):
        add(self.corpus, "We’re prepared. She is away.", "a.txt")
        add(self.corpus, "We're free. She is outside.", "b.txt")
        draft = "We are. She's gone."
        self.assertEqual(Revision(self.corpus, draft, "status", "prose").plan()["allowed_edits"], [])

    def test_protected_content_and_copied_windows_remain(self):
        add(self.corpus, "If the client disconnects, the service must keep queued jobs in the current workspace.", "a.txt")
        add(self.corpus, "If the request fails, the owner must read the logs.", "b.txt")
        draft = '“The source says to keep this verbatim.”\n\nThe service must keep queued jobs in the current workspace if the client disconnects.'
        revision = Revision(self.corpus, draft, "technical spec")
        self.assertIn("condition_order", {edit["kind"] for edit in revision.plan()["automatic_edits"]})
        result = revision.apply([])
        self.assertEqual(result["text"], draft)
        self.assertTrue(result["notes"])

    def test_optional_audience_does_not_block_verse_or_change_its_form(self):
        add(self.corpus, "We waited to see\nwhere the road went.", "a.txt",
            purpose="reflection", audience="public", form="verse")
        add(self.corpus, "I sat to watch\nthe water.", "b.txt",
            purpose="reflection", audience="journal", form="verse")
        draft = "We waited in order to know\nwhere the road went.\n\nThen we stayed."
        ambiguous = Revision(self.corpus, draft, "reflection", "verse").apply([])
        self.assertEqual(ambiguous["text"], draft)
        self.assertIsNone(ambiguous["matched_context"]["audience"])
        add(self.corpus, "I stayed to listen\nas the evening passed.", "c.txt",
            purpose="reflection", audience="public", form="verse")
        result = Revision(self.corpus, draft, "reflection", "verse", "public").apply([])
        self.assertEqual(result["text"], draft)
        self.assertEqual(result["matched_context"]["audience"], "public")

    def test_ordering_limits_leave_chronology_and_obligation_intact(self):
        add(self.corpus, "We finished the review.\n\nThe summary is ready.", "a.txt")
        add(self.corpus, "The audit is complete.\n\nWe will email the details.", "b.txt")
        draft = "Submit by May 3. Then we can start.\n\nIn any order:\n- Apples\n- Pears"
        revision = Revision(self.corpus, draft, "status", "prose")
        candidates = revision.plan()["allowed_edits"]
        self.assertIn("paragraph_break", {edit["kind"] for edit in revision.plan()["automatic_edits"]})
        self.assertIn("unordered_list_swap", {edit["kind"] for edit in candidates})
        result = revision.apply([edit["id"] for edit in candidates])
        self.assertEqual(result["text"], "Submit by May 3.\n\nThen we can start.\n\nIn any order:\n- Pears\n- Apples")

    @unittest.skipUnless(CHATGPT_INSTALLED and os.name == "posix", "requires ChatGPT extra and a Unix socket")
    def test_chatgpt_and_codex_share_profile_and_draft_validator(self):
        from humanize_engine.chatgpt import ChatGPT, MeaningOutput, RewriteOutput, Settings, UploadedFile

        with service(self.home) as (server, corpus):
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                settings = Settings("https://auth.example.com", "https://auth.example.com/jwks",
                                    "humanize", "https://mcp.example.com/mcp", "owner")
                model = Mock()
                app = ChatGPT(corpus, settings, model, lambda file, _: b"If the request fails, the owner must check the logs.")
                add(corpus, "If the client disconnects, the service must retain queued jobs.", "first.txt")
                imported = app.stage_sample(UploadedFile(
                    file_id="file_test", download_url="https://files.oaiusercontent.com/test", file_name="second.txt"
                ), "prose")
                call(self.home, "confirm", {"document_id": imported["id"], "purpose": "status"})
                self.assertEqual(call(self.home, "profile", {"purpose": "status"})["document_count"], 2)
                draft = "The controller must restart if the request fails."
                prepared = call(self.home, "prepare_rewrite", {"draft": draft, "purpose": "status"})
                [block] = prepared["sections"]
                sections = [{"id": block["id"], "text": "If the request fails, the controller must restart."}]
                arguments = {"draft": draft, "purpose": "status", "sections": sections, "plan_id": prepared["plan_id"]}
                review = call(self.home, "apply_rewrite", arguments)["meaning_review_plan"]
                review_verdicts = verdicts(review)
                model.parse.side_effect = [RewriteOutput(sections=sections), MeaningOutput(verdicts=review_verdicts)]
                local = call(self.home, "apply_rewrite", {**arguments, "meaning_reviews": {review["review_id"]: review_verdicts}})
                chat = app.revise(draft, purpose="status")
                self.assertEqual(local, json.loads(json.dumps(chat)))
                self.assertEqual(chat["text"], "If the request fails, the controller must restart.")
            finally:
                server.shutdown()
                thread.join()

    @unittest.skipUnless(CHATGPT_INSTALLED, "requires ChatGPT extra")
    def test_mcp_requires_authorization_and_exposes_upload_schema(self):
        import httpx
        from mcp.server.auth.provider import AccessToken
        from humanize_engine.chatgpt import BatchOutput, Settings, create_mcp

        settings = Settings("https://auth.example.com", "https://auth.example.com/jwks",
                            "humanize", "https://mcp.example.com/mcp", "owner")
        sample = self.corpus.stage("note.txt", b"We checked the gate.", "prose")
        model = Mock()
        model.parse.side_effect = lambda _, batch, __: BatchOutput(annotations=[{
            "unit_id": batch["units"][0]["id"], "dimension": "tone", "label": "direct",
            "observation": "The writer leads with the action taken.", "confidence": "high",
        }])

        class Verifier:
            async def verify_token(self, token):
                if token == "local-test":
                    return AccessToken(token=token, client_id="test", subject="owner",
                                       resource=settings.resource, scopes=["humanize"])
                return None

        async def check():
            server = create_mcp(self.corpus, settings, model, verifier=Verifier())
            app = server.streamable_http_app()
            transport = httpx.ASGITransport(app=app)
            async with app.router.lifespan_context(app):
                async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
                    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
                    headers = {"Accept": "application/json, text/event-stream"}
                    response = await client.post("/mcp", json=request, headers=headers)
                    self.assertEqual(response.status_code, 401)
                    response = await client.post("/mcp", json=request, headers={
                        **headers, "Authorization": "Bearer local-test", "MCP-Protocol-Version": "2025-06-18",
                    })
                    self.assertEqual(response.status_code, 200)
                    tools = response.json()["result"]["tools"]
                    self.assertIn("translate_draft", {tool["name"] for tool in tools})
                    upload = next(tool for tool in tools if tool["name"] == "stage_sample")
                    self.assertEqual(upload["_meta"]["openai/fileParams"], ["file"])
                    self.assertEqual(set(upload["inputSchema"]["$defs"]["UploadedFile"]["required"]),
                                     {"download_url", "file_id"})
                    tool_call = {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                 "params": {"name": "inspect_profile", "arguments": {}}}
                    response = await client.post("/mcp", json=tool_call, headers={
                        **headers, "Authorization": "Bearer local-test", "MCP-Protocol-Version": "2025-06-18",
                    })
                    content = response.json()["result"]["structuredContent"]
                    self.assertEqual(content.get("result", content)["document_count"], 0)
                    tool_call = {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                        "name": "confirm_sample", "arguments": {"document_id": sample["id"]},
                    }}
                    response = await client.post("/mcp", json=tool_call, headers={
                        **headers, "Authorization": "Bearer local-test", "MCP-Protocol-Version": "2025-06-18",
                    })
                    content = response.json()["result"]["structuredContent"]
                    self.assertTrue(content.get("result", content)["analysis_complete"])

        asyncio.run(check())
        model.parse.assert_called_once()
        self.assertEqual(self.corpus.status()["pending_samples"], [])
        self.assertEqual(self.corpus.status()["processed_samples"][0]["document_id"], sample["id"])

    @unittest.skipUnless(CHATGPT_INSTALLED, "requires ChatGPT extra")
    def test_chatgpt_revises_without_a_matching_or_labelled_context(self):
        from humanize_engine.chatgpt import ChatGPT, MeaningOutput, RewriteOutput, Settings

        add(self.corpus, "This paper discusses the reconstruction period.", "history.txt", purpose="us history")
        settings = Settings("https://auth.example.com", "https://auth.example.com/jwks",
                            "humanize", "https://mcp.example.com/mcp", "owner")
        model = Mock()
        def respond(_, data, output_type):
            if output_type is MeaningOutput:
                return MeaningOutput(verdicts=verdicts(data))
            return RewriteOutput(sections=[{
                "id": data["sections"][0]["id"],
                "text": "The client must retain 15 items. The scheduler must retry the request every 30 seconds.",
            }])

        model.parse.side_effect = respond
        result = ChatGPT(self.corpus, settings, model).revise(
            "The client must retain 15 items, and the scheduler must retry the request every 30 seconds."
        )
        self.assertEqual(result["text"], "The client must retain 15 items. The scheduler must retry the request every 30 seconds.")
        self.assertIsNone(result["matched_context"]["purpose"])
        self.assertEqual(model.parse.call_count, 2)

    @unittest.skipUnless(CHATGPT_INSTALLED, "requires ChatGPT extra")
    def test_chatgpt_keeps_a_valid_rewrite_if_the_cleanup_writer_fails(self):
        from mcp.server.fastmcp.exceptions import ToolError
        from humanize_engine.chatgpt import ChatGPT, MeaningOutput, RewriteOutput, Settings

        settings = Settings("https://auth.example.com", "https://auth.example.com/jwks",
                            "humanize", "https://mcp.example.com/mcp", "owner")
        accepted = "In today's rapidly evolving world, the library must stay open for 4 hours."
        model = Mock()

        def write(_, plan, output_type):
            if output_type is MeaningOutput:
                return MeaningOutput(verdicts=verdicts(plan))
            if plan["task"] == "residue_cleanup":
                raise ToolError("The writer is unavailable.")
            return RewriteOutput(sections=[{"id": plan["sections"][0]["id"], "text": accepted}])

        model.parse.side_effect = write
        result = ChatGPT(self.corpus, settings, model).revise("The library must remain open for 4 hours.")
        self.assertEqual(result["text"], accepted)
        self.assertEqual(result["residue"]["cleanup_status"], "retained")
        self.assertEqual(model.parse.call_count, 3)

    @unittest.skipUnless(CHATGPT_INSTALLED, "requires ChatGPT extra")
    def test_responses_adapter_uses_requested_model_and_effort(self):
        from humanize_engine.chatgpt import Luna, RewriteOutput

        client = Mock()
        client.responses.parse.return_value = Mock(output_parsed=RewriteOutput(sections=[]))
        self.assertEqual(Luna(client).parse("Rewrite.", {}, RewriteOutput).sections, [])
        request = client.responses.parse.call_args.kwargs
        self.assertEqual(request["model"], "gpt-6-luna")
        self.assertEqual(request["reasoning"], {"effort": "xhigh"})
        self.assertFalse(request["store"])
