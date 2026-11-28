"""Versioned editorial findings for an already composed draft."""

from collections import defaultdict
from functools import lru_cache
from importlib.resources import files
import re
import tomllib

from .documents import block_spans
from .protection import NON_AUTHORIAL, intersections


@lru_cache(maxsize=1)
def rule_catalog():
    with files(__package__).joinpath("residue_rules.toml").open("rb") as source:
        catalog = tomllib.load(source)
    rules = tuple({**rule, "pattern": re.compile(rule["pattern"], re.IGNORECASE)} for rule in catalog["rules"])
    return catalog["version"], rules


def surface_key(text):
    return " ".join(text.casefold().replace("’", "'").split()).rstrip(",.!?:;")


def occurrences(sections, rules, form):
    blocks = [(section, start, section["text"][start:end]) for section in sections
              for kind, start, end in block_spans(section["text"], form)
              if kind in {"paragraph", "stanza", "list_item"}]
    findings = defaultdict(list)
    for index, (section, offset, text) in enumerate(blocks):
        protected = [match.span() for match in NON_AUTHORIAL.finditer(text)]
        for rule in rules:
            if rule["scope"] == "opening" and index != 0:
                continue
            if rule["scope"] == "closing" and index != len(blocks) - 1:
                continue
            if form == "verse" and rule["category"] != "tool artifact":
                continue
            for match in rule["pattern"].finditer(text):
                start, end = match.span()
                locks = intersections(start, end, protected)
                # Report a bare placeholder or leaked marker, including its own brackets. Keep
                # enclosing links, quotations and code out of the audit.
                if locks and not (rule["action"] == "review" and rule["category"] == "tool artifact"
                                  and all(start <= left < right <= end for left, right in locks)):
                    continue
                findings[rule["id"]].append({"section_id": section["id"], "range": [offset + start, offset + end],
                                             "text": match[0]})
    return findings


class ResidueAudit:
    def __init__(self, rows, context):
        self.rows = rows
        self.context = context
        self.version, self.rules = rule_catalog()
        self.habits = {}

    def profile_evidence(self, rule, text):
        rule_id = rule["id"]
        if rule_id not in self.habits:
            practices = defaultdict(list)
            checked = set()
            for row in self.rows:
                if row["form"] != self.context["form"] or any(
                    self.context[key] and row[key] and self.context[key] != row[key] for key in ("purpose", "audience")
                ) or row["text"] in checked:
                    continue
                checked.add(row["text"])
                matches = occurrences([{"id": row["id"], "text": row["text"]}], (rule,), row["form"])
                if len(matches[rule_id]) < rule.get("minimum", 1):
                    continue
                seen = set()
                for hit in matches[rule_id]:
                    key = surface_key(hit["text"])
                    if key not in seen:
                        practices[key].append({"document_id": row["id"], "range": hit["range"]})
                        seen.add(key)
            self.habits[rule_id] = practices
        evidence = self.habits[rule_id][surface_key(text)]
        return evidence[:4] if len(evidence) >= 2 else []

    def inspect(self, sections, rejected):
        candidates = occurrences(sections, self.rules, self.context["form"])
        findings = []
        for rule in self.rules:
            hits = candidates[rule["id"]]
            if len(hits) < rule.get("minimum", 1):
                continue
            for hit in hits:
                evidence = self.profile_evidence(rule, hit["text"]) if rule.get("profile_override") else []
                action = rule["action"]
                if evidence:
                    action = "profile supported"
                elif hit["section_id"] in rejected or self.context["form"] == "verse":
                    action = "review"
                findings.append({**hit, "rule_id": rule["id"], "category": rule["category"], "action": action,
                                 "guidance": rule["guidance"], "profile_evidence": evidence})
        targeted = any(item["action"] == "targeted" for item in findings)
        return {"rule_version": self.version, "findings": findings,
                "cleanup_status": "available" if targeted else "not needed"}

    def standalone_artifacts(self, sections):
        rules = tuple(rule for rule in self.rules if rule["category"] == "tool artifact" and rule["action"] == "targeted")
        text = {section["id"]: section["text"].strip() for section in sections}
        return {hit["section_id"] for hits in occurrences(sections, rules, self.context["form"]).values()
                for hit in hits if hit["text"].strip() == text[hit["section_id"]]}
