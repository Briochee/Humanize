"""Plan a revision from draft content and the writer's measured preferences."""

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import json
import re

from humanize import FORMS, WORD, build_profile
from .corpus import clean_label
from .documents import analyze_structure
from .lexicon import local_index
from .protection import NON_AUTHORIAL, PROTECTED, intersections, merge_spans, overlap
from .style import WriterStyle, grammar_forms, lexical_slot
from .taxonomy import DRAFT_ROLES, TAXONOMY_VERSION, connective

PLAN_VERSION = 2
PARAGRAPH_REFLOW_LENGTH = 160
PIPE_ROW = re.compile(r"(?m)^[^\r\n]*\|[^\r\n]*$")
TECHNICAL_PURPOSE = re.compile(r"\b(?:spec(?:ification)?s?|requirements?|contracts?|compliance|technical)\b")
ORDER_SENSITIVE = re.compile(
    r"\b(?:then|before|after|until|first|last|previous|next|it|its|this|that|these|those|same|above|below)\b",
    re.IGNORECASE,
)
UNORDERED = re.compile(r"(?im)^.*\bin (?:any|no particular) order\s*:\s*\n+")
BULLET_PAIR = re.compile(r"(?P<bullet>[-*+]) (?P<first>[^\n]+)\n(?P=bullet) (?P<second>[^\n]+)")
OBLIGATION = re.compile(r"\b(?:must|shall|required)\b", re.IGNORECASE)
CONDITION_SCOPE = re.compile(r"\b(?:only|except|either)\b", re.IGNORECASE)
OPENING_ROLES = {"example": "example", "contrast": "contrast", "concession": "qualification", "result": "implication",
                 "summary": "conclusion"}


@dataclass(frozen=True)
class Edit:
    id: str
    kind: str
    unit_ids: tuple
    start: int
    end: int
    replacement: str
    evidence_documents: tuple
    automatic: bool


def word_windows(text, size=8):
    words = deque(maxlen=size)
    starts = deque(maxlen=size)
    for match in WORD.finditer(text):
        words.append(match[0].casefold().replace("’", "'"))
        starts.append(match.start())
        if len(words) == size:
            yield tuple(words), starts[0], match.end()


def nonoverlapping(edits, reserved=()):
    kept = []
    for edit in sorted(edits, key=lambda item: (item.start, -item.end)):
        if (kept and kept[-1].end > edit.start) or overlap(edit.start, edit.end, reserved):
            continue
        kept.append(edit)
    return kept


def copied_edits(text, rendered_spans, forbidden_windows):
    rejected = set()
    index = 0
    for words, start, end in word_windows(text):
        if words not in forbidden_windows:
            continue
        while index < len(rendered_spans) and rendered_spans[index][1] <= start:
            index += 1
        for position in range(index, len(rendered_spans)):
            edit_start, _, edit_id = rendered_spans[position]
            if edit_start >= end:
                break
            rejected.add(edit_id)
    return rejected


def draft_role(text):
    label, separator, _ = text.partition(":")
    if separator and label.casefold() in DRAFT_ROLES:
        return label.casefold()
    if OBLIGATION.search(text):
        return "requirement"
    opener = connective(text)
    if opener and opener[0] in OPENING_ROLES:
        return OPENING_ROLES[opener[0]]
    return "claim"


def case_initial(text, upper):
    letter = text[0].upper() if upper else text[0].lower()
    return letter + text[1:] if len(letter) == 1 else text


class Revision:
    def __init__(self, corpus, draft, purpose=None, form="prose", audience=None):
        if not isinstance(draft, str) or not draft.strip():
            raise ValueError("Provide a nonempty draft.")
        if form not in FORMS:
            raise ValueError("Choose prose or verse for the draft.")
        purpose = clean_label(purpose) if purpose is not None else ""
        audience = clean_label(audience) if audience is not None else None
        self.draft = draft
        self.context = {"purpose": purpose or None, "form": form, "audience": audience}
        self.technical = bool(TECHNICAL_PURPOSE.search(purpose))
        self.notes = []
        self.edits = {}
        self.units, entities = analyze_structure(draft, form, corpus.nlp, find_sentence_splits=form == "prose")
        kind = "line" if form == "verse" else "sentence"
        self.parts = [unit for unit in self.units if unit["kind"] == kind]
        self.literals = merge_spans(match.span() for match in NON_AUTHORIAL.finditer(draft))
        self.protected = merge_spans([match.span() for match in PROTECTED.finditer(draft)] + entities)
        rows = corpus.matching()
        self.samples = [row["text"] for row in rows]
        self.style = WriterStyle(rows, corpus.nlp, purpose=purpose, audience=audience, form=form)
        self.voice = self.style.summary(form)
        counts = build_profile(None, form=form, rows=[row for row in rows if row["form"] == form])
        self.voice.update({key: counts[key] for key in ("words_per_unit", "units_per_block", "contractions", "punctuation")})
        self.planned_units = []
        self.organization = []
        for unit in self.parts:
            self.plan_unit(unit)
        if form == "prose":
            self.plan_paragraphs()
            self.plan_unordered_items()
            self.plan_grammar()
        if not self.technical:
            self.plan_vocabulary(local_index(corpus.lexicon_path))
        if not self.edits:
            self.notes.append("No supported edit candidates found in this draft.")
        draft_digest = hashlib.sha256(draft.encode()).hexdigest()
        plan_inputs = (PLAN_VERSION, draft_digest, self.context, self.voice, sorted(self.edits))
        self.plan_id = hashlib.sha256(json.dumps(plan_inputs, sort_keys=True).encode()).hexdigest()
        self.draft_digest = draft_digest

    def add(self, kind, unit_ids, start, end, replacement, evidence=(), *, automatic=False, moving=False):
        original = self.draft[start:end]
        if original == replacement:
            return None
        protected = intersections(start, end, self.protected)
        if protected:
            if not moving:
                return None
            for left, right in protected:
                literal = self.draft[left:right]
                if left < start or right > end or replacement.count(literal) < original.count(literal):
                    return None
        documents = tuple(sorted({item["document_id"] for item in evidence}))
        value = (PLAN_VERSION, kind, unit_ids, start, end, original, replacement, documents, automatic)
        edit_id = hashlib.sha256(repr(value).encode()).hexdigest()[:20]
        self.edits[edit_id] = Edit(edit_id, kind, unit_ids, start, end, replacement, documents, automatic)
        return edit_id

    def plan_unit(self, unit):
        start, end = unit["start"], unit["end"]
        text = self.draft[start:end]
        plan = {
            "unit_id": unit["id"], "parent_id": unit["parent"], "role": draft_role(text),
            "source_range": [start, end], "construction": "retain", "lexical_choices": [],
            "protected_ranges": intersections(start, end, self.protected),
        }
        self.planned_units.append(plan)
        if condition := unit.get("condition"):
            self.plan_condition(unit, plan, condition)
        if opener := connective(text):
            relation, wording, width = opener
            preferred = self.style.preference("connector", relation)
            plan["opening_relation"] = relation
            if preferred and preferred["value"] != wording:
                replacement = case_initial(preferred["value"], text[0].isupper())
                edit_id = self.add("connection", (unit["id"],), start, start + width, replacement, preferred["evidence"])
                if edit_id:
                    plan["connection"] = {"operation_id": edit_id, "wording": replacement, **preferred}
        if unit.get("splits"):
            cadence = self.voice["cadence"]
            for left, right, replacement in unit["splits"]:
                learned = cadence and (
                    sum(1 for _ in WORD.finditer(self.draft, start, end)) > cadence["value"] * 2
                )
                edit_id = self.add("sentence_split", (unit["id"],), left, right, replacement,
                                   cadence["evidence"] if learned else (), automatic=bool(learned))
                if edit_id:
                    plan.setdefault("sentence_splits", []).append(edit_id)
                    if learned and plan["construction"] == "retain":
                        plan["construction"] = "split independent clauses"
                        plan["cadence"] = cadence

    def plan_condition(self, unit, plan, condition):
        relation = condition["relation"]
        start, end = unit["start"], unit["end"]
        plan["clauses"] = {
            "relation": relation, "condition": condition["condition"], "main": condition["claim"],
        }
        current = condition["position"]
        plan["construction"] = f"{relation} {current}"
        target = self.voice["condition_positions"].get(relation)
        position = target["value"] if target else "first" if self.technical and relation == "condition" else current
        if (position == current or overlap(start, end, self.literals)
                or CONDITION_SCOPE.search(self.draft, start, end)
                or self.draft[end - 1:end] != "."):
            return
        cs, ce = condition["condition"]
        ms, me = condition["claim"]
        dependent, main = self.draft[cs:ce].strip(), self.draft[ms:me].strip()
        if not dependent or not main:
            return
        if position == "first":
            if main.split()[0].istitle() and main.split()[0] != "I" and not overlap(ms, ms + 1, self.protected):
                main = case_initial(main, False)
            replacement = case_initial(dependent, True) + ", " + main + "."
        else:
            replacement = case_initial(main, True) + " " + case_initial(dependent, False) + "."
        evidence = target["evidence"] if target else ()
        edit_id = self.add("condition_order", (unit["id"],), start, end, replacement, evidence,
                           automatic=bool(target), moving=True)
        if edit_id:
            plan["construction_choice"] = {"construction": f"{relation} {position}", "evidence": evidence,
                                           "operation_id": edit_id}
            if target:
                plan["construction"] = plan["construction_choice"]["construction"]

    def plan_paragraphs(self):
        paragraphs = {
            unit["id"]: unit for unit in self.units if unit["kind"] == "paragraph"
            and not PIPE_ROW.search(self.draft, unit["start"], unit["end"])
        }
        target = self.voice["block_size"]
        roles = {unit["unit_id"]: unit["role"] for unit in self.planned_units}
        positions = {}
        paragraph_gap = "\r\n\r\n" if "\r\n" in self.draft else "\n\n"
        for left, right in zip(self.parts, self.parts[1:]):
            parent = left["parent"]
            if parent not in paragraphs or right["parent"] not in paragraphs:
                continue
            paragraph = paragraphs[parent]
            pair = roles[left["id"]], roles[right["id"]]
            rhetorical = self.style.preference("paragraph_boundary", pair)
            start, end = left["end"], right["start"]
            original = self.draft[start:end]
            if parent != right["parent"]:
                if rhetorical and rhetorical["value"] == "keep" and original == paragraph_gap:
                    self.organize("paragraph_join", (left["id"], right["id"]), start, end, " ", rhetorical)
                continue
            positions[parent] = positions.get(parent, 0) + 1
            if rhetorical:
                if rhetorical["value"] != "split":
                    continue
            elif target:
                if positions[parent] % target["value"]:
                    continue
            elif paragraph["end"] - paragraph["start"] < PARAGRAPH_REFLOW_LENGTH:
                continue
            if not original.isspace() or "\n" in original or "\r" in original:
                continue
            self.organize("paragraph_break", (left["id"], right["id"]), start, end, paragraph_gap, rhetorical or target)

    def organize(self, kind, unit_ids, start, end, replacement, preference=None, *, moving=False):
        evidence = preference["evidence"] if preference else ()
        edit_id = self.add(kind, unit_ids, start, end, replacement, evidence, automatic=bool(preference), moving=moving)
        if edit_id:
            self.organization.append({"kind": kind, "unit_ids": unit_ids, "operation_id": edit_id, "evidence": evidence})

    def plan_unordered_items(self):
        for header in UNORDERED.finditer(self.draft):
            pair = BULLET_PAIR.match(self.draft, header.end())
            if not pair or ORDER_SENSITIVE.search(pair[0]):
                continue
            related = tuple(unit["id"] for unit in self.parts if pair.start() <= unit["start"] < pair.end())
            if len(related) != 2:
                continue
            preferred = self.voice["discourse_order"].get("list_item") or self.voice["discourse_order"].get("sentence")
            roles = draft_role(pair["first"]), draft_role(pair["second"])
            learned = preferred and preferred["value"] == roles[::-1] and roles[0] != roles[1]
            if preferred and not learned:
                continue
            bullet = pair["bullet"]
            self.organize("unordered_list_swap", related, *pair.span(), f"{bullet} {pair['second']}\n{bullet} {pair['first']}",
                          preferred if learned else None, moving=True)

    def plan_vocabulary(self, senses):
        if not senses:
            return
        by_id = {plan["unit_id"]: plan for plan in self.planned_units}
        for unit in self.units:
            if unit["kind"] != "word" or unit["parent"] not in by_id:
                continue
            start, end = unit["start"], unit["end"]
            surface = self.draft[start:end]
            lemma = unit["lemma"].casefold()
            tag = unit["pos"]
            sense = senses.get((tag, lemma), ())
            if len(sense) != 1 or not surface.isalpha() or surface.isupper() or overlap(start, end, self.protected):
                continue
            options = self.style.options("vocabulary", lexical_slot(unit))
            source_support = len(options.get((lemma, surface.casefold()), ()))
            alternatives = [
                (value, evidence) for (candidate, value), evidence in options.items()
                if candidate != lemma and senses.get((tag, candidate)) == sense
                and len(evidence) >= 2 and len(evidence) > source_support
            ]
            alternatives.sort(key=lambda item: self.style.rank(item[1]), reverse=True)
            if not alternatives or (len(alternatives) > 1 and
                                   self.style.rank(alternatives[0][1]) == self.style.rank(alternatives[1][1])):
                continue
            replacement, observed = alternatives[0]
            if surface[0].isupper():
                replacement = case_initial(replacement, True)
            evidence = list(observed.values())
            edit_id = self.add("vocabulary", (unit["parent"],), start, end, replacement, evidence, automatic=True)
            if edit_id:
                by_id[unit["parent"]]["lexical_choices"].append({
                    "source_range": [start, end], "word": replacement, "evidence": evidence, "operation_id": edit_id,
                })

    def plan_grammar(self):
        by_id = {plan["unit_id"]: plan for plan in self.planned_units}
        for key, surface, start, end, parent in grammar_forms(self.draft, self.units):
            preferred = self.style.preference("function_words", key)
            if not preferred or surface == preferred["value"] or parent not in by_id:
                continue
            replacement = case_initial(preferred["value"], self.draft[start].isupper())
            edit_id = self.add("grammar", (parent,), start, end, replacement, preferred["evidence"])
            if edit_id:
                by_id[parent].setdefault("grammar_choices", []).append({
                    "operation_id": edit_id, "construction": replacement, "evidence": preferred["evidence"],
                })

    def plan(self):
        return {
            "plan_id": self.plan_id, "context": self.context, "notes": self.notes, "voice": self.voice,
            "writing_plan": {
                "version": PLAN_VERSION, "taxonomy_version": TAXONOMY_VERSION,
                "draft_digest": self.draft_digest,
                "target_style": self.voice, "units": self.planned_units, "organization": self.organization,
            },
            "units": [
                {"id": unit["id"], "start": unit["start"], "text": self.draft[unit["start"]:unit["end"]]}
                for unit in self.parts
            ],
            "automatic_edits": [asdict(edit) for edit in self.edits.values() if edit.automatic],
            "allowed_edits": [asdict(edit) for edit in self.edits.values() if not edit.automatic],
        }

    def apply(self, selected, plan_id=None):
        if plan_id is not None and self.plan_id != plan_id:
            raise ValueError("The writing plan changed. Prepare it again before applying edits.")
        if not isinstance(selected, list) or any(not isinstance(item, str) for item in selected):
            raise ValueError("Revision operations must be a list of allowed edit IDs.")
        automatic = [edit for edit in self.edits.values() if edit.automatic]
        selected_ids = set(selected)
        candidates = [edit for edit in self.edits.values() if not edit.automatic and edit.id in selected_ids]
        automatic_kept = nonoverlapping(automatic)
        applied = automatic_kept + nonoverlapping(candidates, [(edit.start, edit.end) for edit in automatic_kept])
        rejected = len(automatic) + len(selected_ids) - len(applied)
        text, spans = self.render(applied)
        if applied:
            forbidden = set()
            for sample in self.samples:
                forbidden.update(words for words, _, _ in word_windows(sample))
            forbidden.difference_update(words for words, _, _ in word_windows(self.draft))
            while forbidden and (copied := copied_edits(text, spans, forbidden)):
                rejected += len(copied)
                applied = [edit for edit in applied if edit.id not in copied]
                text, spans = self.render(applied)
        changed = {unit_id for edit in applied for unit_id in edit.unit_ids}
        notes = list(self.notes)
        if rejected:
            notes.append(f"{rejected} unsupported, conflicting, or copied operations were discarded.")
        if not applied and not self.notes:
            notes.append("No supported edit was selected for this draft.")
        return {
            "text": text, "matched_context": self.context,
            "applied_operations": [asdict(edit) for edit in applied], "notes": notes,
            "preserved_sections": [
                {"unit_id": unit["id"], "start": unit["start"], "end": unit["end"]}
                for unit in self.parts if unit["id"] not in changed
            ],
        }

    def render(self, applied):
        chunks, spans = [], []
        original_end = rendered_end = 0
        for edit in sorted(applied, key=lambda edit: edit.start):
            chunks.extend((self.draft[original_end:edit.start], edit.replacement))
            rendered_start = rendered_end + edit.start - original_end
            rendered_end = rendered_start + len(edit.replacement)
            spans.append((rendered_start, rendered_end, edit.id))
            original_end = edit.end
        chunks.append(self.draft[original_end:])
        return "".join(chunks), spans
