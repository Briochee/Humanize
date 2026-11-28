"""Prepare an English round trip without exposing protected text to the translator."""

from contextlib import contextmanager
from ipaddress import ip_address
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .protection import NON_AUTHORIAL


ROUTE = ("en", "zh", "ja", "fi", "en")
HOPS = tuple(zip(ROUTE, ROUTE[1:]))
BATCH_SIZE = 16
DEFAULT_URL = "http://127.0.0.1:5000"
LOAD_LANGUAGES = ",".join(dict.fromkeys(ROUTE))
STARTUP_TIMEOUT = 300


class LibreTranslateEndpointError(ValueError):
    """The endpoint could not be identified as a LibreTranslate API."""


class LibreTranslateNotListening(LibreTranslateEndpointError):
    """No local listener accepted the HTTP connection."""


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class LibreTranslate:
    def __init__(self, managed_url=None):
        configured_url = os.environ.get("HUMANIZE_LIBRETRANSLATE_URL")
        self.auto_start = not (managed_url or configured_url)
        base = urlsplit(managed_url or configured_url or DEFAULT_URL)
        try:
            local = base.port != 0 and (base.hostname == "localhost" or ip_address(base.hostname).is_loopback)
        except ValueError:
            local = False
        if (not local or base.scheme not in {"http", "https"} or base.username is not None
                or base.query or base.fragment):
            raise ValueError("Set HUMANIZE_LIBRETRANSLATE_URL to an HTTP or HTTPS URL on localhost.")
        self.url = urlunsplit((base.scheme, base.netloc, base.path.rstrip("/"), "", ""))
        self.api_key = None if managed_url else os.environ.get("HUMANIZE_LIBRETRANSLATE_API_KEY")
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def request(self, path, payload=None, *, timeout=120):
        data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = Request(self.url + path, data=data, headers={"Accept": "application/json", "Content-Type": "application/json"})
        try:
            with self.opener.open(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as error:
            error.close()
            raise LibreTranslateEndpointError(
                f"LibreTranslate returned HTTP {error.code} for {path}. Check the local service settings."
            ) from error
        except (URLError, OSError) as error:
            reason = error.reason if isinstance(error, URLError) else error
            if isinstance(reason, ConnectionRefusedError):
                raise LibreTranslateNotListening("No LibreTranslate service is listening at the local URL.") from error
            raise ValueError("Could not reach LibreTranslate. Check access to the local service port.") from error
        except ValueError as error:
            raise LibreTranslateEndpointError(f"LibreTranslate returned invalid JSON for {path}.") from error

    def round_trip(self, passages):
        try:
            languages = self.languages(timeout=5)
        except LibreTranslateEndpointError:
            if not self.auto_start:
                raise
            with managed_libretranslate() as (client, languages):
                return client.translate(passages, languages)
        return self.translate(passages, languages)

    def languages(self, *, timeout):
        languages = self.request("/languages", timeout=timeout)
        if not isinstance(languages, list) or any(
            not isinstance(item, dict) or not isinstance(item.get("code"), str) or not isinstance(item.get("targets"), list)
            for item in languages
        ):
            raise LibreTranslateEndpointError("LibreTranslate returned an invalid language list.")
        return languages

    def translate(self, passages, languages):
        targets = {item["code"]: item["targets"] for item in languages}
        aliases = {"zh": "zh-Hans"} if "zh-Hans" in targets else {}
        hops = [(aliases.get(source, source), aliases.get(target, target)) for source, target in HOPS]
        missing = [f"{source} → {target}" for source, target in hops if target not in targets.get(source, ())]
        if missing:
            raise ValueError(f"LibreTranslate is missing {', '.join(missing)}. Start it with --load-only en,zh,ja,fi.")
        for source, target in hops:
            translated = []
            for start in range(0, len(passages), BATCH_SIZE):
                batch = passages[start:start + BATCH_SIZE]
                payload = {"q": batch, "source": source, "target": target, "format": "text"}
                if self.api_key:
                    payload["api_key"] = self.api_key
                result = self.request("/translate", payload)
                texts = result.get("translatedText") if isinstance(result, dict) else None
                if isinstance(texts, str) and len(batch) == 1:
                    texts = [texts]
                if not isinstance(texts, list) or len(texts) != len(batch) or any(
                    not isinstance(text, str) or not text.strip() for text in texts
                ):
                    raise ValueError(f"LibreTranslate returned an incomplete batch for {source} → {target}.")
                translated.extend(text.strip() for text in texts)
            passages = translated
        return passages


@contextmanager
def managed_libretranslate():
    executable = os.environ.get("HUMANIZE_LIBRETRANSLATE_EXECUTABLE") or shutil.which("libretranslate")
    if not executable:
        raise ValueError("Install LibreTranslate and put libretranslate on PATH, set HUMANIZE_LIBRETRANSLATE_EXECUTABLE, "
                         "or point HUMANIZE_LIBRETRANSLATE_URL at a running local instance.")
    executable = str(Path(executable).expanduser().absolute())
    child_env = {name: value for name, value in os.environ.items()
                 if not name.startswith("LT_") and name not in {"OPENAI_API_KEY", "HUMANIZE_LIBRETRANSLATE_API_KEY"}}
    child_env.setdefault("ARGOS_CHUNK_TYPE", "MINISBD")
    child_env["ARGOS_MODEL_PROVIDER"] = "OPENNMT"
    with TemporaryDirectory(prefix="humanize-libretranslate-") as directory:
        try:
            with socket.socket() as listener:
                listener.bind(("127.0.0.1", 0))
                port = listener.getsockname()[1]
            process = subprocess.Popen([executable, "--host", "127.0.0.1", "--port", str(port), "--load-only", LOAD_LANGUAGES],
                                       cwd=directory, env=child_env, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except OSError as error:
            raise ValueError("Could not start local LibreTranslate. Check the executable and local socket permissions.") from error
        try:
            print("Starting local LibreTranslate. The first run may download language models.", file=sys.stderr)
            client = LibreTranslate(f"http://127.0.0.1:{port}")
            deadline = monotonic() + STARTUP_TIMEOUT
            while process.poll() is None and monotonic() < deadline:
                try:
                    languages = client.languages(timeout=2)
                except LibreTranslateNotListening:
                    sleep(0.25)
                else:
                    if process.poll() is None:
                        yield client, languages
                        return
            if process.poll() is not None:
                raise ValueError("LibreTranslate exited during startup. Check the installation and model setup.")
            raise ValueError("LibreTranslate did not finish starting. Check model downloads and retry.")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def split_passage(text, passages):
    pieces = []

    def add_prose(prose):
        if not any(char.isalpha() for char in prose):
            pieces.append(prose)
            return
        start = len(prose) - len(prose.lstrip())
        end = len(prose.rstrip())
        pieces.extend((prose[:start], len(passages), prose[end:]))
        passages.append(prose[start:end])

    previous = 0
    for match in NON_AUTHORIAL.finditer(text):
        add_prose(text[previous:match.start()])
        pieces.append(match[0])
        previous = match.end()
    add_prose(text[previous:])
    return pieces


def mask_passage(text):
    # Short alphanumeric markers avoid brackets that translation can turn into punctuation.
    prefix = "ZX"
    upper = text.upper()
    while prefix in upper:
        prefix += "X"
    literals = {}

    def hold(match):
        token = f"{prefix}{len(literals) + 1}XZ"
        literals[token] = match[0]
        return token

    masked = NON_AUTHORIAL.sub(hold, text)
    markers = re.compile(rf"{prefix}[0-9]+XZ", re.IGNORECASE)
    if any(char.isalpha() for char in markers.sub("", masked)):
        return masked, literals, markers
    return None


def prepare_translation(plan):
    sections = {}
    for section in plan["sections"]:
        if not section.get("removable_artifact") and (masked := mask_passage(section["source"])):
            sections[section["id"]] = (section["source"], *masked)
    proposals, fallback, fragments = {}, {}, []
    if sections:
        client = LibreTranslate()
        translated = client.round_trip([masked for _, masked, _, _ in sections.values()])
        for (section_id, (source, _, literals, markers)), text in zip(sections.items(), translated, strict=True):
            if sorted(markers.findall(text)) == sorted(literals):
                proposals[section_id] = markers.sub(lambda match: literals[match[0]], text)
            else:
                fallback[section_id] = split_passage(source, fragments)
        if fallback:
            try:
                translated_fragments = client.round_trip(fragments)
            except ValueError:
                pass  # grammar_plan uses the original sections for the failed retry.
            else:
                for section_id, pieces in fallback.items():
                    proposals[section_id] = "".join(translated_fragments[piece] if isinstance(piece, int) else piece
                                                    for piece in pieces)
    trace = {"engine": "LibreTranslate", "route": list(ROUTE),
             "translated_sections": [section_id for section_id in sections if section_id in proposals]}
    return grammar_plan(plan, proposals, trace)


def grammar_plan(plan, proposals, trace):
    return {**plan, "task": "translation_grammar", "translation": trace,
            "sections": [{**section, "round_trip": proposals.get(section["id"], section["source"])}
                         for section in plan["sections"]]}


def compose_translation(director, writer, reviewer):
    prepared = prepare_translation(director.plan())
    trace = prepared["translation"]
    proposals = {section["id"]: section["round_trip"] for section in prepared["sections"]}

    def grammar(plan):
        return writer(plan if plan["task"] == "residue_cleanup" else grammar_plan(plan, proposals, trace))

    return {**director.compose(grammar, reviewer), "translation": trace}
