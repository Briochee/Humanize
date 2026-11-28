"""Store and inspect the writing evidence used by the Codex workflow."""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys


from humanize_engine.taxonomy import DIMENSIONS

FORMS = ("prose", "verse")
WORD = re.compile(r"[^\W\d_]+(?:[’'\-][^\W\d_]+)*|\d+(?:[.,]\d+)*")
BLOCK = re.compile(r"\S.*?(?=\n[^\S\n]*\n|\Z)", re.DOTALL)
SENTENCE_END = re.compile(r"[.!?…]+[\"”’')\]]*(?=\s|$)")
TITLE = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr)\.$", re.IGNORECASE)
LINE = re.compile(r"\S[^\n]*")
SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    digest TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    purpose TEXT NOT NULL,
    form TEXT NOT NULL,
    text TEXT NOT NULL,
    units TEXT NOT NULL,
    annotations TEXT NOT NULL DEFAULT '[]'
)
"""


def sentence_spans(text):
    start = 0
    for end in SENTENCE_END.finditer(text):
        if end.group() == "." and TITLE.search(text, start, end.end()):
            continue
        yield start, end.end()
        start = end.end()
    if start < len(text):
        yield start, len(text)


def segment(text, form):
    units = []

    def append(kind, start, end, parent):
        excerpt = text[start:end]
        start += len(excerpt) - len(excerpt.lstrip())
        end -= len(excerpt) - len(excerpt.rstrip())
        unit_id = len(units) + 1
        units.append({"id": unit_id, "kind": kind, "start": start, "end": end, "parent": parent})
        return unit_id

    for block in BLOCK.finditer(text):
        block_kind = "stanza" if form == "verse" else "paragraph"
        block_id = append(block_kind, block.start(), block.end(), None)
        if form == "verse":
            parts = (match.span() for match in LINE.finditer(block.group()))
            part_kind = "line"
        else:
            parts = sentence_spans(block.group().rstrip())
            part_kind = "sentence"
        for start, end in parts:
            start += block.start()
            end += block.start()
            part_id = append(part_kind, start, end, block_id)
            for match in WORD.finditer(text, start, end):
                append("word", match.start(), match.end(), part_id)
    return units


def add_documents(db, paths, purpose, form):
    documents = []
    for path in paths:
        if path.suffix.lower() not in {".txt", ".md", ".markdown"}:
            raise ValueError(f"Unsupported writing sample {path.name}. Use UTF-8 text or Markdown.")
        text = path.read_text(encoding="utf-8-sig")
        units = segment(text, form)
        if not any(unit["kind"] == "word" for unit in units):
            raise ValueError(f"No words found in {path.name}.")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        documents.append((digest, path.name, purpose, form, text, json.dumps(units)))

    results = []
    with db:
        db.execute(SCHEMA)
        for document in documents:
            cursor = db.execute(
                """INSERT INTO documents (digest, name, purpose, form, text, units)
                VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(digest) DO NOTHING""",
                document,
            )
            row = db.execute(
                "SELECT id, name, purpose, form FROM documents WHERE digest = ?", (document[0],)
            ).fetchone()
            if (row["purpose"], row["form"]) != (purpose, form):
                raise ValueError(f"{document[1]} is already recorded as {row['purpose']} ({row['form']}).")
            results.append({**dict(row), "added": cursor.rowcount == 1})
    return results


def read_document(db, document_id):
    row = db.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
    if row is None:
        raise ValueError(f"Document {document_id} does not exist.")
    return row


def document_evidence(row):
    return {
        "id": row["id"], "name": row["name"], "purpose": row["purpose"], "form": row["form"],
        "text": row["text"], "units": json.loads(row["units"]),
        "annotations": json.loads(row["annotations"]),
    }


def save_annotations(db, document_id, annotations, *, commit=True):
    row = read_document(db, document_id)
    unit_ids = {unit["id"] for unit in json.loads(row["units"])}
    if not isinstance(annotations, list):
        raise ValueError("Annotations must be a JSON array.")
    fields = {"unit_id", "dimension", "label", "observation", "confidence"}
    seen = set()
    for item in annotations:
        if not isinstance(item, dict) or item.keys() != fields:
            raise ValueError("Each annotation needs unit_id, dimension, label, observation, and confidence.")
        if type(item["unit_id"]) is not int or item["unit_id"] not in unit_ids:
            raise ValueError("Each annotation must reference a unit in this document.")
        if item["dimension"] not in DIMENSIONS or item["confidence"] not in ("low", "medium", "high"):
            raise ValueError("Use a supported dimension and low, medium, or high confidence.")
        for field in ("label", "observation"):
            if not isinstance(item[field], str) or not item[field].strip():
                raise ValueError(f"Annotation {field} must be nonempty text.")
        item["label"] = item["label"].strip().casefold()
        key = (item["unit_id"], item["dimension"], item["label"])
        if key in seen:
            raise ValueError("An annotation repeats the same unit, dimension, and label.")
        seen.add(key)

    db.execute("UPDATE documents SET annotations = ? WHERE id = ?", (json.dumps(annotations), document_id))
    if commit:
        db.commit()
    return {"document_id": document_id, "annotations": len(annotations)}


def build_profile(db, purpose=None, form=None, *, rows=None):
    if rows is None:
        purposes = dict(db.execute("SELECT purpose, COUNT(*) FROM documents GROUP BY purpose ORDER BY purpose"))
        rows = db.execute(
            """SELECT * FROM documents
            WHERE (? IS NULL OR purpose = ?) AND (? IS NULL OR form = ?) ORDER BY id""",
            (purpose, purpose, form, form),
        )
    else:
        purposes = dict(Counter(row["purpose"] for row in rows))
    units = Counter()
    words = Counter()
    word_lengths = Counter()
    part_lengths = {"sentence": Counter(), "line": Counter()}
    block_lengths = {"paragraph": Counter(), "stanza": Counter()}
    phrases = Counter()
    punctuation = Counter()
    lemmas = Counter()
    parts_of_speech = Counter()
    morphology = Counter()
    dependencies = Counter()
    clauses = Counter()
    openers = Counter()
    closers = Counter()
    contractions = 0
    labels = Counter()
    annotation_evidence = []
    samples = []
    document_count = 0
    for row in rows:
        document_count += 1
        evidence = document_evidence(row)
        text = evidence["text"]
        by_id = {unit["id"]: unit for unit in evidence["units"]}
        part_words = {}
        block_parts = Counter()
        blocks = [unit for unit in by_id.values() if unit["kind"] in {"paragraph", "stanza", "heading", "list_item"}]
        for block in blocks:
            punctuation.update(char for char in text[block["start"]:block["end"]] if char in ",;:!?—–…()")
        for unit in by_id.values():
            kind = unit["kind"]
            units[kind] += 1
            if kind in part_lengths:
                part_words[unit["id"]] = []
                if kind != "sentence" or evidence["form"] != "verse":
                    block_parts[unit["parent"]] += 1
            if kind == "sentence" and "clause_count" in unit:
                clauses[unit["clause_count"]] += 1
            if kind == "word":
                token = text[unit["start"]:unit["end"]]
                words[token.casefold()] += 1
                word_lengths[len(token)] += 1
                if unit["parent"] in part_words:
                    part_words[unit["parent"]].append(token.casefold())
                sentence_id = unit.get("sentence_id")
                if sentence_id and sentence_id != unit["parent"]:
                    part_words[sentence_id].append(token.casefold())
                if unit.get("pos"):
                    lemmas[unit["lemma"]] += 1
                    parts_of_speech[unit["pos"]] += 1
                    dependencies[unit["dependency"]] += 1
                    morphology.update(unit["morph"].split("|") if unit["morph"] else [])
                    contractions += unit.get("contraction", False)
        for unit_id, count in block_parts.items():
            block_kind = by_id[unit_id]["kind"]
            if block_kind in block_lengths:
                block_lengths[block_kind][count] += 1
        for unit_id, tokens in part_words.items():
            kind = by_id[unit_id]["kind"]
            part_lengths[kind][len(tokens)] += 1
            if not tokens or (evidence["form"] == "verse" and kind == "sentence"):
                continue
            openers[" ".join(tokens[:2])] += 1
            closers[" ".join(tokens[-2:])] += 1
            phrases.update(" ".join(tokens[index:index + size])
                           for size in (2, 3) for index in range(len(tokens) - size + 1))

        if len(samples) < 6 and blocks:
            first_block = blocks[0]
            samples.append({
                "document_id": row["id"], "unit_id": first_block["id"],
                "excerpt": text[first_block["start"]:min(first_block["end"], first_block["start"] + 500)],
            })
        for item in evidence["annotations"]:
            labels[item["dimension"], item["label"], item["confidence"]] += 1
            if len(annotation_evidence) < 24:
                annotation_evidence.append({"document_id": row["id"], **item})

    return {
        "profile_version": 1, "purpose": purpose, "form": form, "available_purposes": purposes,
        "document_count": document_count, "unit_counts": dict(units),
        "distinct_words": len(words), "common_words": words.most_common(30),
        "word_lengths": dict(word_lengths), "words_per_unit": part_lengths, "units_per_block": block_lengths,
        "repeated_phrases": [(phrase, count) for phrase, count in phrases.most_common(30) if count > 1],
        "punctuation": dict(punctuation), "samples": samples,
        "common_lemmas": lemmas.most_common(30), "parts_of_speech": dict(parts_of_speech),
        "morphology": dict(morphology), "dependencies": dict(dependencies), "clauses_per_sentence": dict(clauses),
        "contractions": contractions, "common_openings": openers.most_common(20), "common_endings": closers.most_common(20),
        "annotation_counts": [
            {"dimension": dimension, "label": label, "confidence": confidence, "count": count}
            for (dimension, label, confidence), count in labels.most_common()
        ],
        "annotation_evidence": annotation_evidence,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True, help="SQLite file for this writer")
    commands = parser.add_subparsers(dest="command", required=True)

    add = commands.add_parser("add", help="Add writing samples with a shared purpose and form")
    add.add_argument("--purpose", required=True)
    add.add_argument("--form", choices=FORMS, default="prose")
    add.add_argument("paths", nargs="+", type=Path)
    profile = commands.add_parser("profile", help="Print a writing profile as JSON")
    profile.add_argument("--purpose")
    profile.add_argument("--form", choices=FORMS)
    show = commands.add_parser("show", help="Print one document and its units as JSON")
    show.add_argument("document_id", type=int)
    annotate = commands.add_parser("annotate", help="Replace a document's annotations from JSON on stdin")
    annotate.add_argument("document_id", type=int)
    args = parser.parse_args()

    try:
        from humanize_engine.storage import check_private, outside_checkout, prepare_home

        args.db = outside_checkout(args.db)
        prepare_home(args.db.parent)
        if args.command == "add":
            try:
                descriptor = os.open(args.db, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                pass
            else:
                os.close(descriptor)
        purpose = getattr(args, "purpose", None)
        if purpose is not None:
            purpose = purpose.strip().casefold()
            if not purpose:
                raise ValueError("The writing purpose cannot be blank.")
        if args.command != "add" and not args.db.is_file():
            raise ValueError("Writing database does not exist. Add samples first.")
        check_private(args.db)

        with closing(sqlite3.connect(args.db)) as db:
            db.row_factory = sqlite3.Row
            if db.execute("PRAGMA user_version").fetchone()[0] >= 2:
                raise ValueError("Use python -m humanize_engine to access a migrated corpus.")
            if args.command == "add":
                result = add_documents(db, args.paths, purpose, args.form)
            elif args.command == "profile":
                result = build_profile(db, purpose, args.form)
            elif args.command == "show":
                result = document_evidence(read_document(db, args.document_id))
            else:
                result = save_annotations(db, args.document_id, json.load(sys.stdin))
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (OSError, sqlite3.Error, ValueError) as error:
        parser.exit(1, f"humanize: {error}\n")


if __name__ == "__main__":
    main()
