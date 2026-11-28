"""Learn reusable writing preferences without passing sample topics to revision."""

from collections import Counter, defaultdict
import json
from statistics import median_low

from .documents import analyze_structure
from .protection import NON_AUTHORIAL, merge_spans, overlap
from .taxonomy import DESCRIPTORS, connective


class WriterStyle:
    def __init__(self, rows, nlp, *, purpose=None, audience=None, form=None):
        self.evidence = defaultdict(lambda: defaultdict(dict))
        self.same_form = {row["id"] for row in rows if row["form"] == form}
        self.related = {
            row["id"] for row in rows
            if purpose and row["purpose"] == purpose and (audience is None or row["audience"] == audience)
        }
        self.document_count = len(rows)
        for row in rows:
            self.read_document(row, nlp)

    def record(self, dimension, scope, value, row, unit):
        document_id = row["id"]
        self.evidence[dimension, scope][value].setdefault(document_id, {
            "document_id": document_id, "start": unit["start"], "end": unit["end"],
        })

    def read_document(self, row, nlp):
        stored = json.loads(row["units"])
        units = stored
        if not units or not units[0].get("construction_version"):
            units, _ = analyze_structure(row["text"], row["form"], nlp)
        conditions = defaultdict(list)
        word_counts = Counter()
        block_counts = Counter()
        sentence_kind = "line" if row["form"] == "verse" else "sentence"
        block_kind = "stanza" if row["form"] == "verse" else "paragraph"
        by_id = {unit["id"]: unit for unit in units}
        quoted = merge_spans(match.span() for match in NON_AUTHORIAL.finditer(row["text"]))
        for key, replacement, start, end, _ in grammar_forms(row["text"], units):
            if not overlap(start, end, quoted):
                self.record("function_words", key, replacement, row, {"start": start, "end": end})
        for unit in units:
            if (condition := unit.get("condition")) and not overlap(unit["start"], unit["end"], quoted):
                conditions[condition["relation"]].append((condition["position"], unit))
            if unit["kind"] == sentence_kind and by_id[unit["parent"]]["kind"] == block_kind:
                block_counts[unit["parent"]] += 1
            if unit["kind"] == sentence_kind:
                opener = connective(row["text"][unit["start"]:unit["end"]])
                if opener and not overlap(unit["start"], unit["start"] + opener[2], quoted):
                    relation, wording, _ = opener
                    self.record("connector", relation, wording, row, unit)
            if unit["kind"] == "word":
                word_counts[unit["parent"]] += 1
                value = row["text"][unit["start"]:unit["end"]].casefold()
                if (unit.get("pos") in {"NOUN", "VERB", "ADJ", "ADV"} and value.isalpha()
                        and not overlap(unit["start"], unit["end"], quoted)):
                    self.record("vocabulary", lexical_slot(unit), (unit["lemma"].casefold(), value), row, unit)
        for relation, instances in conditions.items():
            counts = Counter(position for position, _ in instances).most_common()
            if len(counts) == 1 or counts[0][1] > counts[1][1]:
                position = counts[0][0]
                unit = next(unit for observed, unit in instances if observed == position)
                self.record("condition_position", relation, position, row, unit)
        lengths = [count for parent, count in word_counts.items() if by_id[parent]["kind"] == sentence_kind]
        if lengths:
            self.record("cadence", sentence_kind, median_low(lengths), row, units[0])
        if block_counts:
            self.record("block_size", block_kind, median_low(list(block_counts.values())), row, units[0])
        self.read_annotations(row, stored)

    def read_annotations(self, row, units):
        by_id = {unit["id"]: unit for unit in units}
        ordered = defaultdict(list)
        for unit in units:
            ordered[unit["kind"]].append(unit)
        roles = defaultdict(list)
        labels = Counter()
        examples = {}
        for item in json.loads(row["annotations"]):
            dimension, label = item["dimension"], item["label"]
            if item["confidence"] == "low" or dimension not in DESCRIPTORS or label not in DESCRIPTORS[dimension][1]:
                continue
            unit = by_id.get(item["unit_id"])
            if unit is None:
                continue
            labels[dimension, label] += 1
            examples[dimension, label] = unit
            if dimension == "discourse_role" and unit["kind"] in {"sentence", "paragraph", "list_item", "line", "stanza"}:
                roles[unit["id"]].append(label)
        for (dimension, label), _ in labels.items():
            self.record("label", dimension, label, row, examples[dimension, label])
        for kind in ("sentence", "paragraph", "list_item", "line", "stanza"):
            items = sorted(ordered[kind], key=lambda unit: unit["start"])
            for left, right in zip(items, items[1:]):
                first, second = roles.get(left["id"], ()), roles.get(right["id"], ())
                if len(first) == len(second) == 1 and first != second:
                    pair = first[0], second[0]
                    self.record("discourse_order", kind, pair, row, left)
                    if kind == "sentence":
                        boundary = "keep" if left["parent"] == right["parent"] else "split"
                        self.record("paragraph_boundary", pair, boundary, row, right)

    def options(self, dimension, scope):
        return self.evidence.get((dimension, scope), {})

    def preference(self, dimension, scope):
        options = self.options(dimension, scope)
        ranked = sorted(options.items(), key=lambda item: self.rank(item[1]), reverse=True)
        if not ranked or len(ranked[0][1]) < 2:
            return None
        if len(ranked) > 1 and self.rank(ranked[0][1]) == self.rank(ranked[1][1]):
            return None
        value, evidence = ranked[0]
        return {"value": value, "evidence": list(evidence.values())}

    def rank(self, evidence):
        return len(evidence), len(self.same_form.intersection(evidence)), len(self.related.intersection(evidence))

    def typical(self, dimension, scope):
        observations = [(value, span) for value, evidence in self.options(dimension, scope).items()
                        for span in evidence.values()]
        if len(observations) < 2:
            return None
        return {"value": median_low([value for value, _ in observations]),
                "evidence": [span for _, span in observations]}

    def summary(self, form):
        sentence_kind, block_kind = ("line", "stanza") if form == "verse" else ("sentence", "paragraph")
        return {
            "document_count": self.document_count,
            "cadence": self.typical("cadence", sentence_kind),
            "block_size": self.typical("block_size", block_kind),
            "condition_positions": {
                label: preference for label in ("condition", "exception", "timing")
                if (preference := self.preference("condition_position", label))
            },
            "style_labels": {
                scope: preference for scope in DESCRIPTORS
                if (preference := self.preference("label", scope))
            },
            "rhetorical_appeals": {
                label: list(evidence.values())
                for label, evidence in self.options("label", "rhetorical_appeal").items() if len(evidence) >= 2
            },
            "discourse_order": {
                kind: preference for kind in (sentence_kind, block_kind, "list_item")
                if (preference := self.preference("discourse_order", kind))
            },
        }


def lexical_slot(unit):
    return unit["pos"], unit.get("dependency"), unit.get("morph")


def grammar_forms(text, units):
    words = [unit for unit in units if unit["kind"] == "word"]
    for index, unit in enumerate(words):
        if unit.get("pos") != "PRON":
            continue
        start, end = unit["start"], unit["end"]
        surface = text[start:end].casefold().replace("’", "'")
        if unit.get("contraction") and surface.endswith(("'m", "'re", "'ve")):
            yield unit["lemma"].casefold(), surface, start, end, unit["parent"]
            continue
        if index + 2 >= len(words):
            continue
        auxiliary, following = words[index + 1:index + 3]
        if (unit["parent"] != auxiliary["parent"] or unit["parent"] != following["parent"]
                or auxiliary.get("pos") != "AUX" or not text[end:auxiliary["start"]].isspace()
                or not text[auxiliary["end"]:following["start"]].isspace()
                or following.get("pos") == "CCONJ"):
            continue
        lemma = auxiliary["lemma"].casefold()
        verb = text[auxiliary["start"]:auxiliary["end"]].casefold()
        if not (verb in {"am", "are"} or (verb == "have" and auxiliary.get("dependency") == "aux")):
            continue
        yield f"{unit['lemma'].casefold()} {lemma}", f"{surface} {verb}", start, auxiliary["end"], unit["parent"]
