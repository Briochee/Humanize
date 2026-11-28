"""Identify literal content that revision must preserve."""

from bisect import bisect_left, bisect_right
import re

NON_AUTHORIAL = re.compile(
    r'https?://\S+|(?<![\w.+-])[\w.+-]+@[\w.-]+\.[\w.-]+|\[[^\]\n]+\](?:\([^\n)]+\))?'
    r'|`[^`\n]+`|\$\$[\s\S]+?\$\$|(?<![\\$])\$(?![\s$])[^$\r\n]+(?<![\\\s])\$(?![\d$])'
    r'|“[^”]*”|(?<!\d)"[^"\n]*"|‘(?!\d)(?:[^’]|’(?=[^\W_]))*’(?![^\W_])|(?<!\w)\'[^\'\n]+\'(?!\w)',
)
PROTECTED_WORDS = re.compile(
    r"\b(?:no|nor|never|not|may|might|can|could|would|should|shall|must|will|"
    r"always|only|some|all|each|every|approximately|at least|at most|before|after|first|last|next|"
    r"then|later|earlier|since|until|previously|subsequently|finally)\b|n['’]t\b",
    re.IGNORECASE,
)
PROTECTED = re.compile(NON_AUTHORIAL.pattern + r"|\b[\w.-]*\d[\w.-]*\b|" + PROTECTED_WORDS.pattern, re.IGNORECASE)


def overlap(start, end, spans):
    index = bisect_left(spans, (end,))
    return index > 0 and spans[index - 1][1] > start


def intersections(start, end, spans):
    first = bisect_right(spans, start, key=lambda span: span[1])
    return spans[first:bisect_left(spans, (end,))]


def merge_spans(spans):
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged
