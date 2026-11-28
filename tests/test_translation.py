from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from humanize_engine.corpus import Corpus
from humanize_engine.director import Director
from humanize_engine.local import dispatch
from humanize_engine.translation import HOPS, LibreTranslate, LibreTranslateNotListening, compose_translation, prepare_translation


def response(value):
    return BytesIO(json.dumps(value).encode())


class TranslationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(prefix="humanize-translation-")
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name)
        self.corpus = Corpus(self.home / "voice.sqlite3")

    def test_round_trip_passes_each_hop_result_to_the_next_and_holds_back_literals(self):
        draft = '# Report\n\n> Fixed quotation\n\nCheck `logctl` and see [details](https://example.org).\n\nKeep 12 logs.'
        director = Director(self.corpus, draft)
        plan = director.plan()
        api_hops = [("en", "zh-Hans"), ("zh-Hans", "ja"), ("ja", "fi"), ("fi", "en")]
        languages = [{"code": source, "targets": [target]} for source, target in api_hops]
        payloads = []

        def open_request(request, timeout):
            self.assertEqual(request.host, "127.0.0.1:5000")
            if request.selector == "/languages":
                self.assertEqual(request.get_method(), "GET")
                return response(languages)
            self.assertEqual(request.get_method(), "POST")
            self.assertEqual(request.selector, "/translate")
            payload = json.loads(request.data)
            payloads.append(payload)
            return response({"translatedText": [text + f"/{payload['target']}" for text in payload["q"]]})

        with patch.dict(os.environ, {"HUMANIZE_LIBRETRANSLATE_URL": "", "HUMANIZE_LIBRETRANSLATE_API_KEY": ""}), patch(
            "humanize_engine.translation.build_opener", return_value=Mock(open=open_request)
        ):
            prepared = prepare_translation(plan)

        self.assertEqual([(item["source"], item["target"]) for item in payloads], api_hops)
        masked = "Check ZX1XZ and see ZX2XZ."
        self.assertEqual(payloads[0]["q"], [masked, "Keep 12 logs."])
        self.assertEqual(payloads[-1]["q"][0], masked + "/zh-Hans/ja/fi")
        self.assertEqual(prepared["plan_id"], plan["plan_id"])
        self.assertEqual(prepared["task"], "translation_grammar")
        self.assertEqual(prepared["unchanged_context"], plan["unchanged_context"])
        self.assertEqual(prepared["sections"][0]["round_trip"],
                         "Check `logctl` and see [details](https://example.org)./zh-Hans/ja/fi/en")

    def test_corrupted_placeholders_retry_as_fragments(self):
        source = "Call `logctl` before opening the panel."
        plan = Director(self.corpus, source).plan()
        for corrupted in ("Call before opening the panel.", "Call ZX1XZ ZX1XZ now.",
                          "Call zx1xz before opening the panel."):
            with self.subTest(corrupted=corrupted), patch.object(
                LibreTranslate, "round_trip", side_effect=[[corrupted], ["Run", "prior to opening the panel."]]
            ) as round_trip:
                prepared = prepare_translation(plan)
                requests = [call.args[0] for call in round_trip.call_args_list]
                self.assertEqual(requests, [["Call ZX1XZ before opening the panel."],
                                            ["Call", "before opening the panel."]])
                self.assertEqual(prepared["sections"][0]["round_trip"], "Run `logctl` prior to opening the panel.")

    def test_failed_fragment_retry_preserves_original_section(self):
        source = "Call `logctl` before opening the panel."
        plan = Director(self.corpus, source + "\n\nListen for the bell.").plan()
        with patch.object(LibreTranslate, "round_trip", side_effect=[
            ["Call before opening the panel.", "Wait for the bell."], ValueError("Incomplete batch."),
        ]):
            prepared = prepare_translation(plan)
        first, second = prepared["sections"]
        self.assertEqual(first["round_trip"], source)
        self.assertEqual(second["round_trip"], "Wait for the bell.")
        self.assertEqual(prepared["translation"]["translated_sections"], [second["id"]])

    def test_missing_hop_stops_before_posting_any_draft_text(self):
        with patch.dict(os.environ, {"HUMANIZE_LIBRETRANSLATE_URL": ""}):
            translator = LibreTranslate()
        with patch.object(translator, "request", return_value=[{"code": "en", "targets": ["zh"]}]) as request:
            with self.assertRaisesRegex(ValueError, "zh → ja"):
                translator.round_trip(["Test draft."])
            request.assert_called_once_with("/languages", timeout=5)

    def test_reuses_existing_service_without_starting_a_child(self):
        languages = [{"code": source, "targets": [target]} for source, target in HOPS]
        environment = {"HUMANIZE_LIBRETRANSLATE_URL": "", "HUMANIZE_LIBRETRANSLATE_API_KEY": ""}
        with patch.dict(os.environ, environment), patch("humanize_engine.translation.subprocess.Popen") as launch:
            translator = LibreTranslate()
            with patch.object(translator, "request", side_effect=[languages, *[{"translatedText": ["OK"]}] * 4]):
                self.assertEqual(translator.round_trip(["Test draft."]), ["OK"])
            launch.assert_not_called()

    def test_explicitly_configured_service_does_not_fall_back_to_a_child(self):
        with patch.dict(os.environ, {"HUMANIZE_LIBRETRANSLATE_URL": "http://127.0.0.1:5500"}), patch(
            "humanize_engine.translation.subprocess.Popen"
        ) as launch:
            translator = LibreTranslate()
            with patch.object(translator, "request", side_effect=LibreTranslateNotListening("Unavailable.")):
                with self.assertRaisesRegex(LibreTranslateNotListening, "Unavailable"):
                    translator.round_trip(["Test draft."])
            launch.assert_not_called()

    def test_managed_service_stops_on_success_and_translation_error(self):
        languages = [{"code": source, "targets": [target]} for source, target in HOPS]
        executable = str(self.home / "libretranslate")
        environment = {"HUMANIZE_LIBRETRANSLATE_URL": "", "HUMANIZE_LIBRETRANSLATE_EXECUTABLE": executable,
                       "HUMANIZE_LIBRETRANSLATE_API_KEY": "test-key", "LT_DEBUG": "true"}
        for invalid_reply in (False, True):
            with self.subTest(invalid_reply=invalid_reply), patch.dict(os.environ, environment), patch(
                "humanize_engine.translation.socket.socket"
            ) as binding, patch("humanize_engine.translation.subprocess.Popen") as launch, patch.object(
                LibreTranslate, "request", autospec=True
            ) as request:
                binding.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 53321)
                process = launch.return_value
                process.poll.return_value = None
                replies = [] if invalid_reply else ["OK"]
                unavailable = {"status": "Another service"} if invalid_reply else LibreTranslateNotListening("Unavailable.")
                request.side_effect = [unavailable, languages,
                                       *[{"translatedText": replies}] * 4]
                if invalid_reply:
                    with self.assertRaisesRegex(ValueError, "incomplete batch"):
                        LibreTranslate().round_trip(["Test draft."])
                else:
                    self.assertEqual(LibreTranslate().round_trip(["Test draft."]), ["OK"])
                self.assertEqual(launch.call_args.args[0], [executable, "--host", "127.0.0.1", "--port",
                                                          "53321", "--load-only", "en,zh,ja,fi"])
                self.assertNotIn("LT_DEBUG", launch.call_args.kwargs["env"])
                self.assertNotIn("HUMANIZE_LIBRETRANSLATE_API_KEY", launch.call_args.kwargs["env"])
                hosted, _, payload = request.call_args.args
                self.assertEqual(hosted.url, "http://127.0.0.1:53321")
                self.assertNotIn("api_key", payload)
                process.terminate.assert_called_once_with()
                process.wait.assert_called_once_with(timeout=5)

    def test_remote_endpoints_and_partial_results_are_rejected(self):
        with patch.dict(os.environ, {"HUMANIZE_LIBRETRANSLATE_URL": "https://example.org"}):
            with self.assertRaisesRegex(ValueError, "localhost"):
                LibreTranslate()
        with patch.dict(os.environ, {"HUMANIZE_LIBRETRANSLATE_URL": ""}):
            translator = LibreTranslate()
        languages = [{"code": source, "targets": [target]} for source, target in HOPS]
        with patch.object(translator, "request", side_effect=[languages, {"translatedText": []}]):
            with self.assertRaisesRegex(ValueError, "incomplete batch for en → zh"):
                translator.round_trip(["Test draft."])

    def test_fact_alignment_uses_original_and_repairs_translation_drift(self):
        draft = "The service must keep 12 logs if the audit is open."
        drift = "The service may keep thirteen logs."
        repaired = "If the audit is open, the service has to keep twelve logs."
        director = Director(self.corpus, draft)
        section_id = director.plan()["sections"][0]["id"]
        writer = Mock(side_effect=[[{"id": section_id, "text": text}] for text in (drift, repaired)])
        reviewer = Mock(side_effect=[
            [{"id": section_id, "verdict": "changed", "reason": "Quantity, obligation, and condition changed."}],
            [{"id": section_id, "verdict": "preserved", "reason": "The original quantity, obligation, and condition are present."}],
        ])
        with patch("humanize_engine.translation.LibreTranslate.round_trip", return_value=[drift]):
            result = compose_translation(director, writer, reviewer)
        grammar = writer.call_args_list[0].args[0]
        self.assertEqual(grammar["task"], "translation_grammar")
        self.assertEqual(grammar["sections"][0]["round_trip"], drift)
        self.assertEqual(grammar["sections"][0]["source"], draft)
        self.assertEqual(reviewer.call_args_list[0].args[0]["sections"][0]["source"], draft)
        self.assertIn("condition changed", writer.call_args.args[0]["validation_feedback"][0]["reason"])
        self.assertEqual(result["text"], repaired)
        self.assertEqual(result["translation"]["route"], ["en", "zh", "ja", "fi", "en"])
        self.assertEqual(result["rejected_sections"], [])

    def test_in_chat_prepare_uses_the_same_original_for_apply(self):
        draft = "Keep 12 logs."
        with patch("humanize_engine.translation.LibreTranslate.round_trip", return_value=["Keep ten logs."]):
            plan = dispatch(self.home, None, "prepare_translation", {"draft": draft})
        [section] = plan["sections"]
        arguments = {"draft": draft, "plan_id": plan["plan_id"],
                     "sections": [{"id": section["id"], "text": section["round_trip"]}]}
        pending = dispatch(self.home, None, "apply_rewrite", arguments)["meaning_review_plan"]
        self.assertEqual(pending["sections"][0]["source"], draft)
        arguments["meaning_reviews"] = {pending["review_id"]: [
            {"id": section["id"], "verdict": "changed", "reason": "The quantity changed."},
        ]}
        final = dispatch(self.home, None, "apply_rewrite", arguments)
        self.assertEqual(final["text"], draft)
        self.assertIn("quantity changed", final["rejected_sections"][0]["reason"])
