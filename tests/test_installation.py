import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from humanize_engine.corpus import Corpus
from humanize_engine.local import doctor, dispatch, launch_codex, main
from humanize_engine.profiles import DATABASE_NAME, Profiles


class LocalInstallationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory(prefix="humanize-test-")
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def invoke(self, *arguments, payload=None):
        output = StringIO()
        with patch("sys.argv", ["humanize", "--home", str(self.root), "--profile", "default", *arguments]), patch(
            "sys.stdin", StringIO(json.dumps(payload))
        ), redirect_stdout(output):
            main()
        return json.loads(output.getvalue())

    def test_cli_confirmation_starts_analysis_and_status_tracks_resume(self):
        sample = self.root / "confirmed.txt"
        sample.write_text("We inspect the locks at dusk. If the gate sticks, we check the hinge.", encoding="utf-8")
        unconfirmed = self.root / "review.txt"
        unconfirmed.write_text("The lantern is still lit.", encoding="utf-8")
        first = self.invoke("stage", str(sample))["id"]
        second = self.invoke("stage", str(unconfirmed))["id"]
        self.assertEqual(self.invoke("status")["processed_samples"], [])

        with patch("humanize_engine.local.AUTOMATIC_BATCH_UNITS", 4), patch(
            "humanize_engine.local.codex_annotate", side_effect=[[], ValueError("Model unavailable.")]
        ):
            result = self.invoke("call", "confirm", payload={"document_id": first, "purpose": "Notes"})
        self.assertTrue(result["confirmed"])
        self.assertFalse(result["analysis_complete"])
        self.assertEqual(result["analysis_error"], "Model unavailable.")
        self.assertEqual(result["analysis_cursor"], 4)
        pending = self.invoke("status")["pending_samples"]
        self.assertEqual([(item["document_id"], item["next_step"], item["analysis_cursor"]) for item in pending],
                         [(first, "analysis", 4), (second, "review", 0)])

        def annotate(batch):
            return [{"unit_id": batch["units"][0]["id"], "dimension": "tone", "label": "measured",
                     "observation": "The writer uses a measured tone.", "confidence": "high"}]

        with patch("humanize_engine.local.AUTOMATIC_BATCH_UNITS", 4), patch(
            "humanize_engine.local.codex_annotate", side_effect=annotate
        ) as writer:
            analyzed = self.invoke("analyze")["samples"]
            self.assertEqual(writer.call_args_list[0].args[0]["cursor"], 4)
            self.assertGreater(writer.call_count, 1)
            self.assertEqual([item["document_id"] for item in analyzed], [first])
            self.assertTrue(analyzed[0]["analysis_complete"])
            writer.reset_mock()
            self.assertTrue(self.invoke("call", "confirm", payload={"document_id": first})["analysis_complete"])
            writer.assert_not_called()
        status = self.invoke("status")
        self.assertEqual([item["document_id"] for item in status["pending_samples"]], [second])
        self.assertEqual(status["processed_samples"], [{"document_id": first, "name": sample.name, "form": "prose",
                                                        "purpose": "notes", "audience": "",
                                                        "analysis_cursor": analyzed[0]["analysis_cursor"]}])
        self.assertNotIn("We inspect the locks", json.dumps(status))
        self.assertTrue(self.invoke("call", "profile", payload={})["annotation_evidence"])

    def test_blocked_codex_writer_can_continue_through_prepare_and_apply(self):
        draft = "The library must open by 9."
        source = self.root / "draft.txt"
        source.write_text(draft, encoding="utf-8")
        blocked = CompletedProcess([], 1, stderr=(
            "Error: failed to initialize in-process app-server client: Operation not permitted (os error 1)\n"
        ))
        error = StringIO()
        with patch("humanize_engine.local.shutil.which", return_value="codex"), patch(
            "humanize_engine.local.subprocess.run", return_value=blocked
        ) as writer:
            with self.assertRaises(SystemExit) as failed, redirect_stderr(error):
                self.invoke("rewrite", str(source))
            self.assertEqual(failed.exception.code, 1)
            self.assertIn("blocked the standalone Codex app-server", error.getvalue())
            self.assertIn("active Codex chat", error.getvalue())

            plan = self.invoke("call", "prepare_rewrite", payload={"draft": draft})
            section_id = plan["sections"][0]["id"]
            arguments = {"draft": draft, "plan_id": plan["plan_id"]}
            def apply(candidate, verdict, reason):
                payload = {**arguments, "sections": [{"id": section_id, "text": candidate}]}
                pending = self.invoke("call", "apply_rewrite", payload=payload)
                review_id = pending["meaning_review_plan"]["review_id"]
                return self.invoke("call", "apply_rewrite", payload={**payload, "meaning_reviews": {
                    review_id: [{"id": section_id, "verdict": verdict, "reason": reason}],
                }})

            rejected = apply("By ten, the library must open.", "changed", "The deadline changed.")
            self.assertEqual(rejected["text"], draft)
            self.assertTrue(rejected["rejected_sections"])
            accepted = apply("By nine, the library has to open.", "preserved", "The deadline and obligation are equivalent.")
            self.assertEqual(accepted["text"], "By nine, the library has to open.")
            self.assertEqual(accepted["rejected_sections"], [])
            writer.assert_called_once()

    def test_codex_profiles_work_without_services_and_stay_isolated(self):
        first = self.root / "first account"
        second = self.root / "second account"
        staged = dispatch(first, None, "stage", {
            "name": "notes.txt", "form": "prose",
            "payload": base64.b64encode(b"Thank you for the thorough review.").decode(),
        })
        dispatch(first, None, "confirm", {"document_id": staged["id"], "purpose": "email"})
        self.assertEqual(dispatch(first, None, "profile", {})["document_count"], 1)
        self.assertEqual(dispatch(second, None, "profile", {})["document_count"], 0)
        self.assertFalse((first / "humanize.sock").exists())
        if os.name == "posix":
            self.assertEqual(first.stat().st_mode & 0o777, 0o700)
            self.assertEqual((first / "voice.sqlite3").stat().st_mode & 0o777, 0o600)

    def test_git_checkout_worktree_and_download_reject_database_paths(self):
        for marker in ("git_directory", "git_worktree", "download"):
            with self.subTest(marker=marker):
                repository = self.root / marker
                repository.mkdir()
                if marker == "git_directory":
                    (repository / ".git").mkdir()
                elif marker == "git_worktree":
                    (repository / ".git").touch()
                else:
                    (repository / "pyproject.toml").touch()
                    (repository / "humanize_engine").mkdir()
                    (repository / "humanize_engine" / "__main__.py").touch()
                with self.assertRaisesRegex(ValueError, "outside Git"):
                    Corpus(repository / "private" / "anything")
                self.assertFalse((repository / "private").exists())

    @unittest.skipUnless(os.name == "posix", "symbolic links can require special permissions on Windows")
    def test_symlink_into_a_checkout_does_not_bypass_the_data_boundary(self):
        repository = self.root / "repository"
        repository.mkdir(mode=0o700)
        (repository / ".git").mkdir()
        alias = self.root / "alias"
        alias.symlink_to(repository, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "outside Git"):
            Corpus(alias / "private" / "anything")
        self.assertFalse((repository / "private").exists())

    def test_concurrent_local_setup_opens_one_schema(self):
        path = self.root / "profile" / "voice.sqlite3"
        with ThreadPoolExecutor(max_workers=4) as pool:
            counts = list(pool.map(lambda _: Corpus(path).profile()["document_count"], range(4)))
        self.assertEqual(counts, [0] * 4)

    def test_doctor_does_not_create_or_read_a_corpus(self):
        path = self.root / "private"
        result = doctor(path, None)
        self.assertTrue(result["english_pipeline"])
        self.assertEqual(Path(result["database"]), path / "voice.sqlite3")
        self.assertFalse((path / "voice.sqlite3").exists())

    def test_codex_launch_uses_own_private_path_and_requested_model(self):
        with patch("humanize_engine.local.shutil.which", return_value="codex"), patch(
            "humanize_engine.local.subprocess.call", return_value=0
        ) as launch:
            self.assertEqual(launch_codex(self.root), 0)
        arguments = launch.call_args.args[0]
        self.assertEqual(arguments[arguments.index("--add-dir") + 1], str(self.root))
        self.assertIn("gpt-6-luna", arguments)
        self.assertIn('model_reasoning_effort="xhigh"', arguments)
        self.assertEqual(launch.call_args.kwargs["env"]["HUMANIZE_HOME"], str(self.root))

    def test_codex_can_resume_latest_or_a_named_session(self):
        with patch("humanize_engine.local.shutil.which", return_value="codex"), patch(
            "humanize_engine.local.subprocess.call", return_value=0
        ) as launch:
            self.assertEqual(launch_codex(self.root, resume=True), 0)
            latest = launch.call_args.args[0]
            self.assertEqual(launch_codex(self.root, profile="notes", resume=True, session_id="revision notes"), 0)
            named = launch.call_args.args[0]
        self.assertEqual(latest[:2], ["codex", "resume"])
        self.assertEqual(latest[-1], "--last")
        self.assertEqual(named[:-2], latest[:-1])
        self.assertEqual(named[-2:], ["--", "revision notes"])
        self.assertIn("gpt-6-luna", named)
        self.assertIn('model_reasoning_effort="xhigh"', named)
        self.assertEqual(launch.call_args.kwargs["env"]["HUMANIZE_HOME"], str(self.root))
        self.assertEqual(launch.call_args.kwargs["env"]["HUMANIZE_PROFILE"], "notes")

    def test_named_profile_management_preserves_legacy_default_and_isolates_data(self):
        legacy = Corpus(self.root / DATABASE_NAME)
        legacy.save_revision("Existing default draft.", "general")
        profiles = Profiles(self.root)
        self.assertEqual(profiles.names(), ["default"])
        self.assertEqual(profiles.create("Work"), {"name": "work", "created": True})
        self.assertEqual(profiles.create("work"), {"name": "work", "created": False})
        self.assertEqual(profiles.create("essays"), {"name": "essays", "created": True})
        self.assertEqual(profiles.names(), ["default", "essays", "work"])
        self.assertEqual(profiles.show("Work")["profile"]["document_count"], 0)

        with profiles.use("work") as directory:
            staged = dispatch(directory, None, "stage", {
                "name": "notes.txt", "form": "prose",
                "payload": base64.b64encode(b"Thanks for reviewing this draft.").decode(),
            })
            dispatch(directory, None, "confirm", {"document_id": staged["id"], "purpose": "email"})
            dispatch(directory, None, "save_revision", {"draft": "This only belongs to work.", "purpose": "email"})
        self.assertEqual(profiles.show("work")["profile"]["document_count"], 1)
        self.assertEqual(profiles.show("essays")["profile"]["document_count"], 0)
        self.assertEqual(legacy.profile()["document_count"], 0)
        self.assertEqual(len(legacy.status()["saved_revisions"]), 1)

    def test_profile_deletion_checks_batch_and_preserves_unrelated_files(self):
        profiles = Profiles(self.root)
        for name in ("work", "essays", "default"):
            profiles.create(name)
        with self.assertRaisesRegex(ValueError, "No profiles were deleted"):
            profiles.delete(["work", "missing"])
        with profiles.use("essays"):
            with self.assertRaisesRegex(ValueError, "in use"):
                profiles.delete(["work", "essays"])
        self.assertEqual(profiles.names(), ["default", "essays", "work"])

        with profiles.use("work") as directory:
            original = directory / "original-notes.txt"
            original.touch()
            backup = directory / (DATABASE_NAME + ".pre-v2")
            backup.touch(mode=0o600)
        self.assertEqual(profiles.delete(["work", "essays", "WORK"]), {"deleted": ["work", "essays"]})
        self.assertEqual(profiles.names(), ["default"])
        self.assertTrue(original.is_file())
        self.assertFalse(backup.exists())
        with self.assertRaisesRegex(ValueError, "does not exist"):
            profiles.show("work")
        self.assertEqual(profiles.delete(["default"]), {"deleted": ["default"]})
        self.assertEqual(profiles.names(), [])
        self.assertEqual(dispatch(self.root, None, "profile", {})["document_count"], 0)
        self.assertEqual(profiles.names(), ["default"])

    def test_profile_names_cannot_address_other_paths(self):
        profiles = Profiles(self.root)
        for name in ("../outside", "work/notes", "work\\notes", ".", "-start", "has spaces"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "profile name"):
                profiles.create(name)
        self.assertEqual(profiles.names(), [])
