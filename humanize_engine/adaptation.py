"""Plan and validate a staged adaptation with a verbatim fact record."""

from collections import Counter, defaultdict
import hashlib
import json
import re
from statistics import median_low

from humanize import WORD
from .revision import word_windows


SPEAKER = re.compile(r"[A-Z][A-Z .’'\-]{1,44}:")
DIRECTION = re.compile(r"\[[^\[\]\n]+\]")
TURN_OPENERS = frozenset(("and", "but", "if", "yet", "what", "how", "why", "now", "then", "nay", "ay", "hark", "o"))


def drama_profile(rows):
    observed = defaultdict(list)
    opener_spans = defaultdict(list)
    line_lengths = Counter()
    turn_lengths = Counter()
    for row in rows:
        text = row["text"]
        clues = {}
        openers = {}
        active, size = False, 0
        at = 0
        for line in text.splitlines(keepends=True):
            span = {"document_id": row["id"], "start": at, "end": at + len(line.rstrip())}
            at += len(line)
            line = line.strip()
            cue, direction = SPEAKER.fullmatch(line), DIRECTION.fullmatch(line)
            if cue or not line or direction or line.startswith("#"):
                if size:
                    turn_lengths[size] += 1
                size, active = 0, bool(cue)
                if cue:
                    clues.setdefault("speaker_turn", span)
                if direction:
                    clues.setdefault("stage_direction", span)
                continue
            if not active:
                continue
            words = [match[0].casefold() for match in WORD.finditer(line)]
            if not words:
                continue
            size += 1
            if size == 1 and words[0] in TURN_OPENERS:
                openers.setdefault(words[0], span)
            if "?" in line:
                clues.setdefault("interrogative", span)
            if len(words) <= 14:
                line_lengths[len(words)] += 1
                clues.setdefault("short_line", span)
                if not re.search(r"[.!?;:]$", line):
                    clues.setdefault("line_continuation", span)
        if size:
            turn_lengths[size] += 1
        if "speaker_turn" not in clues:
            continue
        for feature, span in clues.items():
            observed[feature].append(span)
        for opener, span in openers.items():
            opener_spans[opener].append(span)
    if len(observed["speaker_turn"]) < 2:
        raise ValueError("Add at least two confirmed samples with separate speaker cues before planning a staged adaptation.")
    return {
        "sample_documents": len(observed["speaker_turn"]),
        "evidence": {key: spans for key, spans in observed.items() if len(spans) >= 2},
        "turn_openers": {key: spans for key, spans in opener_spans.items() if len(spans) >= 2},
        "median_words_per_short_line": median_low(list(line_lengths.elements())) if line_lengths else None,
        "median_lines_per_turn": median_low(list(turn_lengths.elements())) if turn_lengths else None,
    }


def adaptation_plan(rows, scenes):
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("Supply an ordered list of scenes with verbatim facts.")
    seen = set()
    outlines = []
    for scene in scenes:
        if (not isinstance(scene, dict) or any(not isinstance(scene.get(key), str) or not scene[key].strip()
                                              for key in ("id", "heading", "contrast"))
                or not isinstance(scene.get("facts"), list) or not scene["facts"]
                or any(not isinstance(fact, str) or not fact.strip() for fact in scene["facts"])):
            raise ValueError("Each scene needs an ID, heading, dramatic contrast, and at least one verbatim fact.")
        if scene["id"] in seen:
            raise ValueError("Scene IDs must be unique.")
        seen.add(scene["id"])
        outlines.append({key: scene[key] for key in ("id", "heading", "contrast", "facts")})
    plan = {"version": 1, "voice": drama_profile(rows), "scenes": outlines}
    plan["plan_id"] = hashlib.sha256(json.dumps(plan, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return plan


def render_adaptation(rows, plan, candidate):
    if not isinstance(candidate, list) or len(candidate) != len(plan["scenes"]):
        raise ValueError("Supply one adaptation for every scene in the plan.")
    rendered = []
    for scene, adapted in zip(plan["scenes"], candidate, strict=True):
        if not isinstance(adapted, dict) or adapted.get("id") != scene["id"]:
            raise ValueError("Keep the original scene IDs and order.")
        direction = adapted.get("direction")
        if not isinstance(direction, str) or not DIRECTION.fullmatch(direction):
            raise ValueError(f"Provide a bracketed stage direction for {scene['id']}.")
        turns = adapted.get("turns")
        if not isinstance(turns, list) or len(turns) < 2:
            raise ValueError(f"Provide at least two speaker turns for {scene['id']}.")
        names, passages = set(), [direction]
        for turn in turns:
            if not isinstance(turn, dict):
                raise ValueError("Supply structured speaker turns.")
            speaker, lines = turn.get("speaker"), turn.get("lines")
            if (not isinstance(speaker, str) or not SPEAKER.fullmatch(speaker + ":")
                    or not isinstance(lines, list) or not lines
                    or any(not isinstance(line, str) or not line.strip() or "\n" in line or "\r" in line for line in lines)):
                raise ValueError("Each turn needs a speaker in capitals and a list of single verse lines.")
            names.add(speaker)
            passages.extend(lines)
        if len(names) < 2:
            raise ValueError(f"Use two distinct speakers in {scene['id']}.")
        if re.search(r"\d", " ".join(passages)):
            raise ValueError(f"Keep figures in the fact record for {scene['id']}.")
        rendered.append({"id": scene["id"], "heading": scene["heading"], "facts": scene["facts"],
                         "direction": direction, "turns": turns})
    candidate_windows = set()
    for scene in rendered:
        spoken = " ".join(line for turn in scene["turns"] for line in turn["lines"])
        candidate_windows.update(words for words, _, _ in word_windows(scene["direction"] + " " + spoken))
    for row in rows:
        if any(words in candidate_windows for words, _, _ in word_windows(row["text"])):
            raise ValueError("The adaptation repeats eight consecutive words from a profile sample.")
    return {"plan_id": plan["plan_id"], "scenes": rendered}
