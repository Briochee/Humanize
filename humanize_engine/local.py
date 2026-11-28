"""Run Humanize locally or connect to its optional shared service."""

import argparse
import base64
from contextlib import contextmanager
from functools import partial
import json
import os
from pathlib import Path
import socket
import shutil
from socketserver import StreamRequestHandler, ThreadingTCPServer
import sqlite3
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread

from .corpus import ANNOTATION_CONTRACT, AUTOMATIC_BATCH_UNITS, Corpus
from .director import Director, WRITER_CONTRACT
from .documents import MAX_BYTES, english
from .evaluate import evaluate_files
from .lexicon import FILENAME as LEXICON_FILENAME, install as install_lexicon
from .meaning import REVIEW_CONTRACT, VERDICTS
from .profiles import DATABASE_NAME, DEFAULT_PROFILE, Profiles, profile_name
from .revision import Revision
from .storage import check_private, local_home, outside_checkout, prepare_home, project_root
from .translation import compose_translation, prepare_translation

SOCKET_NAME = "humanize.sock"


class LocalOperations:
    def __init__(self, corpus):
        self.corpus = corpus

    def stage(self, name, payload, form, purpose="", audience=""):
        return self.corpus.stage(name, base64.b64decode(payload, validate=True), form, purpose, audience)

    def prepare_revision(self, draft, purpose=None, form="prose", audience=None):
        return Revision(self.corpus, draft, purpose, form, audience).plan()

    def apply_revision(self, draft, purpose=None, selected=None, form="prose", audience=None, plan_id=None):
        revision = Revision(self.corpus, draft, purpose, form, audience)
        return revision.apply([] if selected is None else selected, plan_id=plan_id)

    def prepare_rewrite(self, draft, purpose=None, form="prose", audience=None):
        return Director(self.corpus, draft, purpose, form, audience).plan()

    def apply_rewrite(self, draft, plan_id, sections, purpose=None, form="prose", audience=None,
                      cleanup_sections=None, meaning_reviews=None):
        return Director(self.corpus, draft, purpose, form, audience).apply(plan_id, sections, cleanup_sections, meaning_reviews)

    def audit_residue(self, draft, purpose=None, form="prose", audience=None):
        director = Director(self.corpus, draft, purpose, form, audience)
        sections = [{"id": section["id"], "text": section["source"]} for section in director.sections]
        return director.residue.inspect(sections, set())

    def prepare_adaptation(self, scenes):
        from .adaptation import adaptation_plan

        return adaptation_plan(self.corpus.matching(), scenes)

    def apply_adaptation(self, scenes, plan_id, candidate):
        from .adaptation import adaptation_plan, render_adaptation

        rows = self.corpus.matching()
        plan = adaptation_plan(rows, scenes)
        if plan["plan_id"] != plan_id:
            raise ValueError("The adaptation plan changed. Prepare it again before rendering.")
        return render_adaptation(rows, plan, candidate)

    def methods(self):
        return {
            "status": self.corpus.status,
            "stage": self.stage,
            "preview": self.corpus.preview,
            "confirm": self.corpus.confirm,
            "remove": self.corpus.remove,
            "contexts": self.corpus.contexts,
            "profile": self.corpus.profile,
            "next_analysis": self.corpus.next_analysis,
            "apply_analysis": self.corpus.apply_analysis,
            "prepare_revision": self.prepare_revision,
            "apply_revision": self.apply_revision,
            "prepare_rewrite": self.prepare_rewrite,
            "apply_rewrite": self.apply_rewrite,
            "audit_residue": self.audit_residue,
            "prepare_adaptation": self.prepare_adaptation,
            "apply_adaptation": self.apply_adaptation,
            "save_revision": self.corpus.save_revision,
            "load_revision": self.corpus.load_revision,
            "discard_revision": self.corpus.discard_revision,
        }


class Handler(StreamRequestHandler):
    timeout = 30

    def handle(self):
        try:
            data = self.rfile.readline()
            if not data.endswith(b"\n"):
                raise ValueError("Incomplete local request.")
            request = json.loads(data)
            if not isinstance(request, dict) or set(request) != {"method", "arguments"}:
                raise ValueError("Invalid local request.")
            operation = self.server.operations.get(request["method"])
            if operation is None or not isinstance(request["arguments"], dict):
                raise ValueError("Unknown local operation or invalid arguments.")
            result = {"result": operation(**request["arguments"])}
        except (ValueError, TypeError) as error:
            result = {"error": str(error)}
        except (OSError, sqlite3.Error):
            result = {"error": "Humanize could not read or update local data. Check service health and permissions."}
        self.wfile.write(json.dumps(result, ensure_ascii=False).encode("utf-8") + b"\n")


class LocalServer(ThreadingTCPServer):
    address_family = getattr(socket, "AF_UNIX", None)
    daemon_threads = True

    def __init__(self, path, corpus):
        self.operations = LocalOperations(corpus).methods()
        super().__init__(str(path), Handler)
        path.chmod(0o600)

    def handle_error(self, request, client_address):
        print("Humanize could not complete a local request.", file=sys.stderr)


@contextmanager
def service(home, db_path=None, nlp=None, lexicon_path=None):
    if os.name != "posix" or not hasattr(socket, "AF_UNIX"):
        raise ValueError("The optional shared service requires macOS or Linux. Run Codex directly on Windows.")
    import fcntl

    home = prepare_home(home)
    path = home / SOCKET_NAME
    lock = os.open(home / "service.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("A Humanize service is already running in this directory.") from None
        if path.is_symlink() or (path.exists() and not stat.S_ISSOCK(path.stat().st_mode)):
            raise ValueError("The socket location is already occupied by another file.")
        path.unlink(missing_ok=True)
        corpus = Corpus(db_path or home / DATABASE_NAME, nlp=nlp, lexicon_path=lexicon_path)
        try:
            with LocalServer(path, corpus) as server:
                yield server, corpus
        finally:
            path.unlink(missing_ok=True)
    finally:
        os.close(lock)


def call(home, method, arguments):
    body = json.dumps({"method": method, "arguments": arguments}, ensure_ascii=False).encode("utf-8") + b"\n"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(60)
        connection.connect(str(home / SOCKET_NAME))
        connection.sendall(body)
        with connection.makefile("rb") as response:
            raw = response.readline()
    if not raw.endswith(b"\n"):
        raise ValueError("The service response was incomplete.")
    result = json.loads(raw)
    if "error" in result:
        raise ValueError(result["error"])
    return result["result"]


def dispatch(home, db_path, method, arguments, *, lexicon_path=None):
    if not isinstance(arguments, dict):
        raise ValueError("Provide a JSON object with the operation's arguments.")
    if method == "prepare_translation":
        plan = dispatch(home, db_path, "prepare_rewrite", arguments, lexicon_path=lexicon_path)
        return prepare_translation(plan)
    home = prepare_home(home)
    endpoint = home / SOCKET_NAME
    if db_path is None and os.name == "posix" and endpoint.is_socket() and not endpoint.is_symlink():
        try:
            return call(home, method, arguments)
        except (FileNotFoundError, ConnectionRefusedError):
            # A stopped service can leave its socket behind. SQLite remains available.
            pass
    operation = LocalOperations(Corpus(db_path or home / DATABASE_NAME, lexicon_path=lexicon_path)).methods().get(method)
    if operation is None:
        raise ValueError(f"Unknown local operation {method}.")
    return operation(**arguments)


def doctor(home, db_path):
    home = prepare_home(home)
    db_path = outside_checkout(db_path or home / DATABASE_NAME)
    if db_path.exists() or db_path.is_symlink():
        check_private(db_path.parent, directory=True)
        check_private(db_path)
    try:
        pipeline = english()
    except (ImportError, ValueError) as error:
        raise ValueError("The English pipeline is unavailable. Run uv sync --locked from the Humanize folder.") from error
    return {
        "python": sys.version.split()[0],
        "english_pipeline": pipeline.meta["version"],
        "data_directory": str(home),
        "database": str(db_path),
        "codex_cli": "on PATH" if shutil.which("codex") else "not on PATH (Codex Desktop can still use the project)",
    }


def launch_codex(home, *, profile=DEFAULT_PROFILE, resume=False, session_id=None):
    executable = shutil.which("codex")
    if not executable:
        raise ValueError("Install the Codex CLI or open this project in Codex Desktop.")
    root = project_root(Path.cwd()) or project_root(Path(__file__).resolve().parent)
    if root is None:
        raise ValueError("Run the launcher from the downloaded Humanize folder.")
    home = prepare_home(home)
    command = [executable, "--cd", str(root), "--add-dir", str(home),
               "--model", "gpt-6-luna", "-c", 'model_reasoning_effort="xhigh"']
    if resume:
        # Use Codex's current-directory filter and its native transcript storage.
        command[1:1] = ["resume"]
        command.extend(("--", session_id) if session_id is not None else ("--last",))
    return subprocess.call(
        command,
        env={**os.environ, "HUMANIZE_HOME": str(home), "HUMANIZE_PROFILE": profile},
    )


def serve(home, db_path, chatgpt=False, port=8765, lexicon_path=None):
    if chatgpt:
        from .chatgpt import configuration, run

        settings = configuration()
    with service(home, db_path, lexicon_path=lexicon_path) as (server, corpus):
        print("Humanize is ready for Codex.", file=sys.stderr)
        if not chatgpt:
            server.serve_forever()
            return
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            run(corpus, settings, port)
        finally:
            server.shutdown()
            thread.join()


def manage_profiles(args, profiles, active):
    if args.db:
        raise ValueError("Profile management uses the databases in the Humanize directory, independent of --db.")
    if args.profile_command == "list":
        return {"active": active, "profiles": profiles.names()}
    if args.profile_command == "create":
        return profiles.create(args.name)
    if args.profile_command == "show":
        return profiles.show(args.name or active)
    return profiles.delete(args.names)


def codex_structured(instructions, payload, response_key, fields):
    executable = shutil.which("codex")
    if not executable:
        raise ValueError("Install the Codex CLI or continue the work in the Humanize project in Codex Desktop.")
    schema = {"type": "object", "additionalProperties": False, "required": [response_key], "properties": {
        response_key: {"type": "array", "items": {"type": "object", "additionalProperties": False,
                      "required": list(fields), "properties": fields}},
    }}
    with TemporaryDirectory(prefix="humanize-writer-") as directory:
        path = Path(directory)
        schema_path, reply = path / "schema.json", path / "reply.json"
        schema_path.write_text(json.dumps(schema), encoding="utf-8")
        command = [executable, "exec", "--ephemeral", "--skip-git-repo-check", "--sandbox", "read-only",
                   "--ignore-user-config", "--disable", "plugins", "--model", "gpt-6-luna",
                   "-c", 'model_reasoning_effort="xhigh"', "--output-schema", str(schema_path), "-o", str(reply), "-"]
        try:
            process = subprocess.run(command, cwd=path, input=instructions + "\n\n" + json.dumps(payload, ensure_ascii=False),
                                     text=True, capture_output=True, timeout=300)
        except subprocess.TimeoutExpired as error:
            raise ValueError("Codex timed out. Retry or continue in a Codex chat.") from error
        except PermissionError as error:
            raise ValueError("This environment blocked launching the standalone Codex writer. Continue in the active Codex chat.") from error
        if process.returncode and any(
            "app-server" in line and ("operation not permitted" in line or "permission denied" in line)
            for line in process.stderr.casefold().splitlines()
        ):
            raise ValueError("This environment blocked the standalone Codex app-server. Continue in the active Codex chat.")
        if process.returncode or not reply.is_file():
            raise ValueError("Codex failed. Check that it is installed, signed in, and can use GPT-6 Luna.")
        result = json.loads(reply.read_text(encoding="utf-8"))
        if not isinstance(result, dict) or set(result) != {response_key} or not isinstance(result[response_key], list):
            raise ValueError("Codex did not return a valid structured response.")
        return result[response_key]


def codex_write(plan):
    return codex_structured(WRITER_CONTRACT, plan, "sections", {"id": {"type": "integer"}, "text": {"type": "string"}})


def codex_review(plan):
    return codex_structured(REVIEW_CONTRACT, {"sections": plan["sections"]}, "verdicts", {
        "id": {"type": "integer"}, "verdict": {"type": "string", "enum": list(VERDICTS)}, "reason": {"type": "string"},
    })


def codex_annotate(batch):
    unit_fields = ("id", "kind", "parent", "sentence_id", "excerpt", "excerpt_truncated", "descriptors")
    payload = {"dimensions": batch["dimensions"], "units": [
        {key: unit[key] for key in unit_fields if key in unit} for unit in batch["units"]
    ]}
    return codex_structured(ANNOTATION_CONTRACT, payload, "annotations", {
        "unit_id": {"type": "integer"}, "dimension": {"type": "string", "enum": list(batch["dimensions"])},
        "label": {"type": "string"}, "observation": {"type": "string"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    })


def analyze_document(operation, document_id):
    arguments = {"document_id": document_id, "batch_size": AUTOMATIC_BATCH_UNITS}
    progress = operation("next_analysis", arguments)
    while not progress["complete"]:
        try:
            progress = operation("apply_analysis", {
                **arguments, "cursor": progress["cursor"], "batch_id": progress["batch_id"],
                "annotations": codex_annotate(progress),
            })
        except ValueError as error:
            return {"document_id": document_id, "analysis_cursor": progress["cursor"], "analysis_complete": False,
                    "analysis_error": str(error)}
        if not progress["complete"]:
            progress = operation("next_analysis", arguments)
    return {"document_id": document_id, "analysis_cursor": progress["cursor"], "analysis_complete": True}


def run_command(args, home, db_path, lexicon_path):
    if args.command == "serve":
        serve(home, db_path, args.chatgpt, args.port, lexicon_path)
        return None
    if args.command == "doctor":
        return doctor(home, db_path)
    operation = partial(dispatch, home, db_path, lexicon_path=lexicon_path)
    if args.command == "status":
        return operation("status", {})
    if args.command == "analyze":
        document_ids = args.document_ids or [
            sample["document_id"] for sample in operation("status", {})["pending_samples"]
            if sample["next_step"] == "analysis"
        ]
        progress = []
        for document_id in dict.fromkeys(document_ids):
            result = analyze_document(operation, document_id)
            progress.append(result)
            if not result["analysis_complete"]:
                break
        return {"samples": progress}
    if args.command in {"rewrite", "translate"}:
        draft = args.path.read_bytes().decode("utf-8") if args.path else sys.stdin.read()
        director = Director(Corpus(db_path or home / DATABASE_NAME), draft, args.purpose, args.form, args.audience)
        if args.command == "translate":
            return compose_translation(director, codex_write, codex_review)
        return director.compose(codex_write, codex_review)
    if args.command == "stage":
        with args.path.open("rb") as source:
            data = source.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise ValueError("Each source must be at most 8 MiB.")
        return operation("stage", {
            "name": args.path.name, "payload": base64.b64encode(data).decode("ascii"), "form": args.form,
            "purpose": args.purpose, "audience": args.audience,
        })
    result = operation(args.method, json.load(sys.stdin))
    if args.method == "confirm" and not result["analysis_complete"]:
        result.update(analyze_document(operation, result["document_id"]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home", type=Path, default=local_home(), help="Private data directory")
    parser.add_argument("--db", type=Path, help="Select a private local database explicitly")
    parser.add_argument("--profile", default=os.environ.get("HUMANIZE_PROFILE") or DEFAULT_PROFILE,
                        help="Choose a named profile for this command or Codex chat")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Check the Python environment and private data location")
    evaluate = commands.add_parser("evaluate", help="Measure editorial patterns in UTF-8 files")
    evaluate.add_argument("files", nargs="+", type=Path)
    evaluate.add_argument("--source", type=Path, help="Original UTF-8 file for fact comparison")
    commands.add_parser("lexicon", help="Install local WordNet data for validated vocabulary choices")
    commands.add_parser("codex", help="Open this project in Codex CLI with GPT-6 Luna at Extra High")
    resume = commands.add_parser("resume", help="Reopen a saved Codex session for Humanize")
    resume.add_argument("session_id", nargs="?", help="Session ID or name (defaults to the latest chat in this folder)")
    commands.add_parser("status", help="List pending samples, processed samples, and saved revision checkpoints")
    analyze = commands.add_parser("analyze", help="Finish analyzing confirmed samples with Codex")
    analyze.add_argument("document_ids", nargs="*", type=int, help="Sample IDs (defaults to all confirmed pending samples)")
    profile = commands.add_parser("profile", help="Create, list, inspect, or delete local profiles")
    profile_commands = profile.add_subparsers(dest="profile_command", required=True)
    profile_commands.add_parser("list", help="List available profile names")
    profile_commands.add_parser("create", help="Create an empty profile").add_argument("name")
    profile_commands.add_parser("show", help="Display a profile and its writing statistics").add_argument("name", nargs="?")
    profile_commands.add_parser("delete", help="Delete one or more profiles by name").add_argument("names", nargs="+")
    serve_command = commands.add_parser("serve", help="Start the shared service")
    serve_command.add_argument("--db", dest="service_db", type=Path, help="Use an existing private SQLite database")
    serve_command.add_argument("--chatgpt", action="store_true", help="Also start the authenticated MCP listener")
    serve_command.add_argument("--port", type=int, default=8765)
    stage = commands.add_parser("stage", help="Import and preview one local writing sample")
    stage.add_argument("path", type=Path)
    stage.add_argument("--form", choices=("prose", "verse"), default="prose")
    stage.add_argument("--purpose", default="")
    stage.add_argument("--audience", default="")
    for command, help_text in (
        ("rewrite", "Compose a profile-directed rewrite using Codex"),
        ("translate", "Run the LibreTranslate round trip, then check grammar and meaning using Codex"),
    ):
        draft_command = commands.add_parser(command, help=help_text)
        draft_command.add_argument("path", nargs="?", type=Path, help="UTF-8 draft file, or read the draft from standard input")
        draft_command.add_argument("--form", choices=("prose", "verse"), default="prose")
        draft_command.add_argument("--purpose")
        draft_command.add_argument("--audience")
    rpc = commands.add_parser("call", help="Read JSON arguments from standard input and call a local operation")
    rpc.add_argument("method")
    args = parser.parse_args()
    try:
        if args.command == "evaluate":
            print(json.dumps(evaluate_files(args.files, args.source), ensure_ascii=False, indent=2))
            return
        active = profile_name(args.profile)
        profiles = Profiles(args.home)
        if args.command == "profile":
            result = manage_profiles(args, profiles, active)
        elif args.command == "lexicon":
            result = {"lexicon": str(install_lexicon(profiles.home))}
        elif args.command in {"codex", "resume"}:
            if args.db:
                raise ValueError("Use --home to choose the private folder for a Codex session.")
            with profiles.use(active):
                pass
            raise SystemExit(launch_codex(
                profiles.home, profile=active, resume=args.command == "resume", session_id=getattr(args, "session_id", None)
            ))
        else:
            db_path = getattr(args, "service_db", None) or args.db
            if db_path:
                if active != DEFAULT_PROFILE or outside_checkout(db_path).resolve().is_relative_to(profiles.directory.resolve()):
                    raise ValueError("Use --profile for managed profiles. Reserve --db for a separate database.")
            with profiles.use(active) as home:
                result = run_command(args, home, db_path, profiles.home / LEXICON_FILENAME)
        if result is not None:
            print(json.dumps(result, ensure_ascii=False, indent=2))
    except KeyboardInterrupt:
        return
    except (OSError, TypeError, ValueError, sqlite3.Error, ImportError) as error:
        parser.exit(1, f"humanize: {error}\n")
