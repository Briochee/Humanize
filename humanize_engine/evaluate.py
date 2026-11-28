"""Measure editorial patterns and report observable factual differences."""

from collections import Counter
from statistics import mean, pstdev

from humanize import WORD
from .director import fact_differences
from .documents import analyze_structure, english
from .residue import ResidueAudit
from .taxonomy import connective


def length_stats(lengths):
    average = mean(lengths) if lengths else 0
    deviation = pstdev(lengths) if lengths else 0
    return {"mean": average, "stdev": deviation, "coefficient_of_variation": deviation / average if average else 0}


def measure(text, audit, nlp):
    normalized = text.replace("’", "'")
    words = [word.casefold() for word in WORD.findall(normalized)]
    units, _ = analyze_structure(normalized, "prose", nlp)
    sentences = [unit for unit in units if unit["kind"] == "sentence"]
    sentence_words = Counter(unit["sentence_id"] for unit in units if unit["kind"] == "word")
    paragraphs = [len(WORD.findall(normalized, unit["start"], unit["end"]))
                  for unit in units if unit["kind"] == "paragraph"]
    opening_count = sum(connective(normalized[unit["start"]:unit["end"]]) is not None for unit in sentences)
    contractions = sum(unit.get("contraction", False) for unit in units if unit["kind"] == "word")
    counts = Counter(item["category"] for item in audit.inspect([{"id": 1, "text": text}], set())["findings"])
    trigrams = set(zip(words, words[1:], words[2:]))
    trigram_count = max(0, len(words) - 2)
    windows = [words[start:start + 200] for start in range(0, len(words), 200)]
    return {
        "word_count": len(words),
        "residue_rule_version": audit.version,
        "style_tells_per_1000_words": {category: 1000 * counts[category] / max(1, len(words))
                                       for category in sorted({rule["category"] for rule in audit.rules})},
        "sentence_length": length_stats([sentence_words[unit["id"]] for unit in sentences]),
        "paragraph_length_cv": length_stats(paragraphs)["coefficient_of_variation"],
        "connective_opening_share": opening_count / max(1, len(sentences)),
        "contractions_per_1000_words": 1000 * contractions / max(1, len(words)),
        "repeated_trigram_rate": (trigram_count - len(trigrams)) / max(1, trigram_count),
        "mean_ttr_200": mean(len(set(window)) / len(window) for window in windows) if windows else 0,
    }


def evaluate_files(paths, source=None):
    original = source.read_text(encoding="utf-8") if source is not None else None
    nlp = english()
    audit = ResidueAudit([], {"form": "prose"})
    reports = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        report = {"path": str(path), **measure(text, audit, nlp)}
        if original is not None:
            report["fact_differences"] = fact_differences(original, text, nlp)
        reports.append(report)
    return {"files": reports}
