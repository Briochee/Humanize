from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from humanize_engine.corpus import Corpus
from humanize_engine.director import Director
from humanize_engine.local import LocalOperations
from humanize_engine.residue import ResidueAudit, rule_catalog


def responses(plan, texts):
    return [{"id": section["id"], "text": text} for section, text in zip(plan["sections"], texts, strict=True)]


def review(plan):
    outcomes = []
    for section in plan["sections"]:
        if "4 hours" in section["source"] and "4 hours" not in section["candidate"]:
            outcome, reason = "changed", "The four-hour duration changed or was removed."
        else:
            outcome, reason = "preserved", "The claims are equivalent."
        outcomes.append({"id": section["id"], "verdict": outcome, "reason": reason})
    return outcomes


class RuleTests(unittest.TestCase):
    def inspect(self, text, form="prose"):
        return ResidueAudit([], {"form": form}).inspect([{"id": 1, "text": text}], set())["findings"]

    def test_catalog_examples_counterexamples_and_ranges(self):
        _, rules = rule_catalog()
        self.assertEqual(len({rule["id"] for rule in rules}), len(rules))
        for rule in rules:
            for example in rule["examples"]:
                with self.subTest(rule=rule["id"], example=example):
                    text = "\n\n" + example
                    findings = [item for item in self.inspect(text) if item["rule_id"] == rule["id"]]
                    self.assertTrue(findings)
                    for item in findings:
                        left, right = item["range"]
                        self.assertEqual(text[left:right], item["text"])
                        self.assertEqual(item["action"], rule["action"])
            for example in rule["counterexamples"]:
                with self.subTest(rule=rule["id"], counterexample=example):
                    self.assertNotIn(rule["id"], {item["rule_id"] for item in self.inspect(example)})

    def test_quoted_text_markdown_and_verse_keep_their_own_conventions(self):
        text = (
            "> Sure! Here's the revised version:\n\n"
            "```\n[Your Name]\n```\n\n"
            "`[Insert name here]` is an example. See [Your Name](https://example.org).\n\n"
            "She read “Let me know if you'd like me to shorten it further.”"
        )
        self.assertEqual(self.inspect(text), [])
        verse = "In today's rapidly evolving world,\nI watched — and waited — on the bridge — alone."
        self.assertEqual(self.inspect(verse, "verse"), [])
        self.assertEqual(self.inspect("Here's the revised version:", "verse")[0]["action"], "review")

    def test_assistant_artifact_variants_and_business_counterexamples(self):
        variants = (
            "Here's a more natural version of your text:",
            "Certainly! Below is the rewritten text:",
            "Of course! Here is a polished version:",
            "Sure! Here's the revised version:",
            "I hope this helps!",
            "Feel free to ask if you need any changes.",
            "Let me know if you want me to adjust the tone.",
            "Let me know if you'd like me to rewrite it further.",
            "I hope this helps!😊",
            "I hope this helps!\n\n---",
        )
        for text in variants:
            with self.subTest(text=text):
                self.assertIn("tool artifact", {item["category"] for item in self.inspect(text)})
        for text in ("Here is the revised schedule for Monday.", "Feel free to reach out.",
                     "Let me know if you'd like to join us.", "I hope this helps our team reach its goal."):
            with self.subTest(text=text):
                self.assertEqual(self.inspect(text), [])

    def test_closing_includes_the_last_substantive_paragraph(self):
        text = ("The library has a new desk.\n\nIn conclusion, it is clear that the desk will stay."
                "\n\nI hope this helps!\n\n---")
        self.assertEqual({item["rule_id"] for item in self.inspect(text)}, {"summary-padding", "chatbot-signoff"})

    def test_style_catalog_distinguishes_repeated_tells_from_plain_prose(self):
        fixtures = Path(__file__).with_name("fixtures")
        synthetic = self.inspect((fixtures / "ai_style.txt").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len({item["rule_id"] for item in synthetic if item["category"] == "style signal"}), 5)
        self.assertEqual({item["action"] for item in synthetic}, {"review"})
        self.assertEqual(self.inspect((fixtures / "human_library.txt").read_text(encoding="utf-8")), [])


class CleanupTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(prefix="humanize-residue-")
        self.addCleanup(directory.cleanup)
        self.corpus = Corpus(Path(directory.name) / "voice.sqlite3")
        self.source = "The library must remain open for 4 hours.\n\nBring a book."
        self.accepted = "In today's rapidly evolving world, the library must remain open for 4 hours."

    def test_only_a_paragraph_entirely_made_of_assistant_sentences_is_removable(self):
        signoff = "I hope this helps! Let me know if you'd like me to revise it further. 😊"
        for prefix in ("", "The library opens early. "):
            with self.subTest(prefix=prefix):
                plan = Director(self.corpus, prefix + signoff).plan()
                self.assertEqual(bool(plan["sections"][0].get("removable_artifact")), not prefix)

    def test_confirmed_compatible_samples_override_a_style_finding(self):
        operations = LocalOperations(self.corpus)
        audit = operations.methods()["audit_residue"]
        sample = "In today's rapidly evolving world, the train takes longer."
        first = self.corpus.stage("one.txt", sample.encode(), "prose")["id"]
        self.corpus.confirm(first, "Status", "Team")
        second_sample = "In today’s rapidly evolving world, the bell stays silent."
        second = self.corpus.stage("two.txt", second_sample.encode(), "prose")["id"]
        self.assertEqual(audit(self.accepted, "status", audience="team")["findings"][0]["action"], "targeted")
        self.corpus.confirm(second, "Status", "Team")
        result = audit(self.accepted, "status", audience="team")
        self.assertEqual(result["cleanup_status"], "not needed")
        finding, = result["findings"]
        self.assertEqual(finding["action"], "profile supported")
        self.assertEqual({ref["document_id"] for ref in finding["profile_evidence"]}, {first, second})
        self.assertEqual(audit(self.accepted, "status", audience="customers")["findings"][0]["action"], "targeted")

    def test_cleanup_is_once_and_limited_to_the_flagged_section(self):
        director = Director(self.corpus, self.source)
        plan = director.plan()
        first = responses(plan, (self.accepted, "Bring a book."))
        cleaned = {"id": first[0]["id"], "text": "The library must stay open for 4 hours."}
        writer = Mock(side_effect=[first, [cleaned]])
        result = director.compose(writer, review)
        self.assertEqual(writer.call_count, 2)
        cleanup = writer.call_args.args[0]
        self.assertEqual(cleanup["task"], "residue_cleanup")
        self.assertEqual(cleanup["voice"], plan["voice"])
        self.assertEqual([section["id"] for section in cleanup["sections"]], [cleaned["id"]])
        self.assertEqual(cleanup["sections"][0]["source"], self.accepted)
        self.assertEqual(cleanup["sections"][0]["original_source"], self.source.split("\n\n")[0])
        self.assertEqual(cleanup["accepted_sections"], first[1:])
        self.assertEqual(result["text"], cleaned["text"] + "\n\nBring a book.")
        self.assertEqual(result["residue"]["cleanup_status"], "applied")
        self.assertEqual(result["residue"]["findings"], [])
        self.assertEqual(result["residue"]["initial_findings"], cleanup["residue_feedback"])

    def test_cleanup_retains_first_validated_text_when_unsafe_or_unhelpful(self):
        director = Director(self.corpus, self.source)
        first = responses(director.plan(), (self.accepted, "Bring a book."))
        for candidate in (
            [{**first[0], "text": "The library must stay open for 5 hours."}],
            [{**first[0], "text": "The library — it must — stay open for 4 hours — as expected."}],
            [first[0]],
            first,
            ValueError("The writer could not complete the cleanup."),
        ):
            with self.subTest(candidate=candidate):
                writer = Mock(side_effect=[first, candidate])
                result = director.compose(writer, review)
                self.assertEqual(writer.call_count, 2)
                self.assertEqual(result["text"], self.accepted + "\n\nBring a book.")
                self.assertEqual(result["residue"]["cleanup_status"], "retained")
                self.assertNotIn("cleanup_plan", result)

    def test_interactive_cleanup_leaves_review_items_and_fidelity_fallbacks(self):
        draft = self.accepted + "\n\nContact [Your Name].\n\nA book belongs here."
        operations = LocalOperations(self.corpus)
        plan = operations.prepare_rewrite(draft)
        padded = "In today's rapidly evolving world, a book belongs here."
        first = responses(plan, ("The library stays open for five hours.", "Contact [Your Name].", padded))
        result = operations.apply_rewrite(draft, plan["plan_id"], first)
        first_review = result["meaning_review_plan"]
        reviews = {first_review["review_id"]: review(first_review)}
        result = operations.apply_rewrite(draft, plan["plan_id"], first, meaning_reviews=reviews)
        self.assertEqual([item["id"] for item in result["rejected_sections"]], [first[0]["id"]])
        self.assertEqual([item["id"] for item in result["cleanup_plan"]["sections"]], [first[2]["id"]])
        cleanup = [{**first[2], "text": "A book belongs here."}]
        pending = operations.apply_rewrite(draft, plan["plan_id"], first, cleanup_sections=cleanup, meaning_reviews=reviews)
        cleanup_review = pending["meaning_review_plan"]
        self.assertEqual(cleanup_review["sections"][0]["source"], padded)
        reviews[cleanup_review["review_id"]] = review(cleanup_review)
        final = operations.apply_rewrite(draft, plan["plan_id"], first, cleanup_sections=cleanup, meaning_reviews=reviews)
        self.assertEqual(final["text"], draft)
        self.assertEqual(final["residue"]["cleanup_status"], "applied")
        self.assertEqual(final["rejected_sections"], result["rejected_sections"])
        self.assertEqual([(item["rule_id"], item["action"]) for item in final["residue"]["findings"]],
                         [("unfilled-placeholder", "review"), ("stock-opening", "review")])

    def test_targeted_cleanup_preserves_review_text_in_the_same_section(self):
        director = Director(self.corpus, "The library must remain open for 4 hours, rain or shine.")
        first = responses(director.plan(), ("In today's rapidly evolving world, the library — rain or shine — must stay open — for 4 hours.",))
        cleaner = [{**first[0], "text": "The library must stay open for 4 hours, rain or shine."}]
        writer = Mock(side_effect=[first, cleaner])
        result = director.compose(writer, review)
        self.assertEqual({item["rule_id"] for item in writer.call_args.args[0]["leave_in_place"]}, {"em-dash-cluster"})
        self.assertEqual(result["text"], first[0]["text"])
        self.assertEqual(result["residue"]["cleanup_status"], "retained")

    def test_removing_standalone_artifacts_preserves_content_and_format(self):
        text = ("# Library\n\nSure! Here's the revised version:\n\nThe library opens at 8.\n\n"
                "Let me know if you'd like me to rewrite it further.\n")
        director = Director(self.corpus, text)
        plan = director.plan()
        first = responses(plan, [section["source"] for section in plan["sections"]])
        cleanup = [dict(id=section["id"], text="") for section in plan["sections"] if section.get("removable_artifact")]
        self.assertEqual(len(cleanup), 2)
        result = director.compose(Mock(side_effect=[first, cleanup]), review)
        self.assertEqual(result["text"], "# Library\n\nThe library opens at 8.\n")
        self.assertEqual(result["residue"]["cleanup_status"], "applied")
        empty_middle = [first[0], {**first[1], "text": ""}, first[2]]
        self.assertIn("required text", director.apply(plan["plan_id"], empty_middle)["rejected_sections"][0]["reason"])
