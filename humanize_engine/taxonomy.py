"""The shared rubric for measurements, annotations, and rewrite direction."""

from collections import Counter, defaultdict
import re


TAXONOMY_VERSION = 3
DESCRIPTORS = {
    "unit_type": ("The linguistic or structural unit being described.",
                  ("document", "heading", "paragraph", "list item", "stanza", "line", "sentence", "clause", "phrase", "word")),
    "diction": ("Vocabulary choice, complexity, and specificity in its grammatical setting.",
                ("plain", "precise", "technical", "colloquial", "idiomatic", "figurative", "abstract", "concrete",
                 "specialized", "elevated", "regional", "archaic", "slang", "euphemistic", "inclusive", "sensory",
                 "evaluative", "nominalized", "borrowed", "coined")),
    "lexical_complexity": ("How familiar and structurally complex a word is in context.",
                            ("everyday", "specialized", "morphologically complex", "obscure", "context dependent",
                             "compound word", "derived word", "abbreviation", "acronym", "polysemous",
                             "short surface form", "long surface form", "function word", "content word")),
    "specificity": ("How narrowly a word or passage identifies its meaning.",
                    ("general", "qualified", "specific", "technical term", "named entity")),
    "grammar": ("Observable sentence construction, voice, syntax, or punctuation.",
                ("active", "passive", "imperative", "declarative", "interrogative", "simple", "compound", "complex",
                 "compound-complex", "coordination", "subordination", "parallelism", "ellipsis", "fragment", "parenthetical",
                 "apposition", "relative clause", "participial phrase", "inversion", "cleft", "contraction", "modal",
                 "asymmetric coordination", "serial coordination", "asyndeton", "polysyndeton", "nominal phrase",
                 "main clause", "dependent clause", "exclamation", "multi-clause")),
    "sentence_opening": ("What the writer puts first in a sentence.",
                         ("subject first", "condition first", "time first", "claim first", "evidence first", "qualification first",
                          "transition first", "setting first", "question first", "imperative first", "quotation first",
                          "dependent clause first", "prepositional phrase first", "participial phrase first")),
    "cadence": ("Rhythm and variation in the length and shape of comparable units.",
                ("clipped", "even", "varied", "accumulative", "periodic", "repetitive", "measured", "staccato", "flowing",
                 "balanced", "accelerating", "decelerating", "alternating length", "interrupted", "end-weighted")),
    "register": ("The language's level of formality and relationship to the reader.",
                 ("informal", "conversational", "neutral", "professional", "academic", "formal", "ceremonial", "technical",
                  "intimate", "public-facing", "bureaucratic", "instructional", "literary", "journalistic", "legal")),
    "tone": ("The attitude conveyed by the writing.",
             ("direct", "warm", "reserved", "measured", "urgent", "cautious", "earnest", "wry", "empathetic", "assertive",
              "skeptical", "dry", "playful", "restrained", "reassuring", "conciliatory", "critical", "solemn", "detached",
              "celebratory", "indignant", "wistful", "introspective", "deadpan", "reverent")),
    "stance": ("How the writer approaches claims, ideas, and uncertainty.",
               ("analytical", "reflective", "philosophical", "explanatory", "evaluative", "descriptive", "tentative",
                "argumentative", "qualifying", "questioning", "observational", "exploratory", "interpretive", "comparative",
                "diagnostic", "prescriptive", "advisory", "speculative", "counterfactual", "self-critical")),
    "rhetorical_appeal": ("Credibility, emotion, or reasoning. Apply each supported appeal separately.",
                          ("ethos", "pathos", "logos")),
    "discourse_role": ("The job a unit performs in the writing.",
                       ("opening", "background", "claim", "requirement", "instruction", "condition", "rationale",
                        "evidence", "example", "qualification", "exception", "contrast", "implication", "conclusion", "call to action",
                        "definition", "objection", "rebuttal", "summary", "limitations", "proposal", "recommendation", "transition",
                        "scene setting", "turn", "resolution", "acknowledgment", "thesis", "framing question",
                        "procedural step", "personal witness", "emotional disclosure", "sensory observation", "retrospective reflection",
                        "prospective reflection", "deliberation", "prediction", "counterfactual", "invitation to reflect",
                        "decision criterion", "boundary condition", "assumption", "definition by contrast", "narrative action")),
    "discourse_relation": ("The relationship expressed between adjacent ideas.",
                           ("addition", "contrast", "concession", "cause", "result", "condition", "chronology",
                            "example", "restatement", "qualification", "summary", "elaboration", "analogy", "exception",
                            "comparison", "correction", "evidence", "background", "problem-solution", "means-end")),
    "organization": ("The sequence in which the writer develops the material.",
                     ("claim before evidence", "evidence before claim", "condition before requirement",
                      "requirement before condition", "general to specific", "specific to general", "chronological",
                      "problem to solution", "question to answer", "comparison", "thematic", "cause to effect", "effect to cause",
                      "example to generalization", "objection to rebuttal", "parallel points", "cumulative", "circular", "nested")),
    "rhetorical_device": ("A recognizable device used to develop, emphasize, or frame the material.",
                          ("analogy", "metaphor", "simile", "personification", "irony", "understatement", "hyperbole",
                           "antithesis", "anaphora", "epistrophe", "chiasmus", "rhetorical question", "direct address",
                           "repetition", "allusion", "enumeration", "tricolon", "concrete detail", "counterexample")),
    "verse_structure": ("Observable sound, line, stanza, and turn patterns in verse.",
                        ("end-stopped", "enjambed", "caesura", "refrain", "volta", "end rhyme", "internal rhyme", "slant rhyme",
                         "free verse", "regular meter", "irregular meter", "alliteration", "assonance", "consonance", "couplet",
                         "tercet", "quatrain", "irregular stanza", "open line ending")),
    "credibility_strategy": ("How the writer builds or limits trust in a claim.",
                             ("firsthand witness", "attributed source", "disclosed uncertainty", "concession of limits",
                              "accountable commitment", "shared experience", "transparent method", "independent corroboration",
                              "professional judgment", "distinction between observation and inference")),
    "emotional_strategy": ("How an emotion is conveyed through a linguistic choice.",
                            ("direct naming", "bodily sensation", "sensory detail", "emotional restraint", "displaced through object",
                             "contrast between feeling and action", "retrospective disclosure", "affective question", "escalating tension",
                             "grief through absence", "shared vulnerability", "hope through concrete wish", "humor as release",
                             "invitation to identify", "ironic distance")),
    "reasoning_strategy": ("How the writer makes an inference or builds a decision.",
                           ("conditional inference", "causal explanation", "comparison of alternatives", "deductive claim",
                            "inductive generalization", "reasoning by analogy", "example as evidence", "counterexample",
                            "cost and consequence", "criterion and test", "qualified prediction", "acknowledged uncertainty",
                            "scope and exception", "separation of evidence from conclusion")),
    "paragraph_shape": ("How a paragraph or stanza groups and advances its units.",
                        ("single turn", "multi-sentence development", "thesis and support", "evidence and reflection",
                         "instruction and rationale", "question and response", "scene and reaction", "claim and qualification",
                         "parallel development", "closing turn", "spiral return", "uninterrupted scene")),
    "perspective": ("How the writer positions a voice or reader in the passage.",
                    ("first person singular", "first person plural", "second person address", "third person account",
                     "collective witness", "reader as participant", "interior monologue", "withheld perspective")),
    "time_orientation": ("How the writer situates a thought or event in time.",
                         ("present observation", "retrospective", "prospective", "conditional future", "habitual", "timeless",
                          "memory within scene", "anticipation within scene")),
}

DIMENSIONS = tuple(DESCRIPTORS)
DRAFT_ROLES = frozenset(DESCRIPTORS["discourse_role"][1])
RHETORICAL_DIMENSIONS = frozenset({"rhetorical_appeal", "discourse_role", "discourse_relation", "organization",
                                 "credibility_strategy", "emotional_strategy", "reasoning_strategy", "paragraph_shape"})
FUNCTION_POS = frozenset({"ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ"})
CONTENT_POS = frozenset({"ADJ", "ADV", "NOUN", "VERB"})

# Cue patterns assign tentative labels to observable constructions, never replacement wording.
ROLE_CUES = tuple((re.compile(pattern, re.IGNORECASE), labels) for pattern, labels in (
    (r"^(?:my (?:argument|claim|point) is|i argue|we argue|the central (?:point|claim) is)\b",
     {"discourse_role": "thesis"}),
    (r"\b(?:i|we) (?:(?:can|could) (?:still |almost )?(?:see|hear|feel)|saw|heard|watched|noticed|witnessed)\b",
     {"discourse_role": "personal witness", "rhetorical_appeal": "ethos", "credibility_strategy": "firsthand witness"}),
    (r"\b(?:i|we) (?:felt|feared|dreaded|missed|loved|grieved|hated|was afraid|were afraid)\b",
     {"discourse_role": "emotional disclosure", "rhetorical_appeal": "pathos", "emotional_strategy": "direct naming"}),
    (r"\b(?:i|we) (?:hope|wish|long for|pray)\b",
     {"discourse_role": "prospective reflection", "rhetorical_appeal": "pathos",
      "emotional_strategy": "direct naming", "time_orientation": "prospective"}),
    (r"\b(?:i|we) (?:remember|recalled|realized|realised|used to)\b",
     {"discourse_role": "retrospective reflection", "time_orientation": "retrospective"}),
    (r"\b(?:i|we|you) (?:wonder|wondered|ask myself|asked myself|cannot decide)\b",
     {"discourse_role": "deliberation", "stance": "questioning"}),
    (r"\b(?:according to|as reported by)\b",
     {"discourse_role": "evidence", "rhetorical_appeal": "ethos", "credibility_strategy": "attributed source"}),
    (r"\b(?:because|therefore|as a result)\b",
     {"rhetorical_appeal": "logos", "reasoning_strategy": "causal explanation"}),
    (r"\b(?:i am not sure|i cannot tell|we do not know|i do not know)\b",
     {"credibility_strategy": "disclosed uncertainty", "stance": "tentative"}),
))

# These terms identify the relationship already expressed in a sentence opening.
CONNECTIVE_LABELS = {
    term: relation
    for relation, terms in {
        "addition": ("also", "additionally", "in addition", "furthermore", "moreover"),
        "contrast": ("however", "by contrast", "in contrast", "on the other hand"),
        "concession": ("nevertheless", "nonetheless", "even so", "that said"),
        "result": ("therefore", "thus", "consequently", "accordingly", "as a result", "for that reason"),
        "example": ("for example", "for instance", "to illustrate", "as an illustration"),
        "restatement": ("in other words", "put differently", "put another way", "to put it another way", "to rephrase that"),
        "summary": ("in summary", "to sum up", "to recap", "in brief", "in short"),
    }.items()
    for term in terms
}


def connective(text):
    head, comma, _ = text.partition(",")
    if comma:
        normalized = " ".join(head.casefold().split())
        if relation := CONNECTIVE_LABELS.get(normalized):
            return relation, normalized, len(head)
    return None


def describe_units(text, units):
    """Attach observable labels to the same unit IDs that annotations reference."""
    if not units or units[0].get("descriptors_version") == TAXONOMY_VERSION:
        return units
    parts = defaultdict(list)
    for unit in units:
        parts[unit["parent"]].append(unit)
        if unit["kind"] == "word" and unit.get("sentence_id") not in {None, unit["parent"]}:
            parts[unit["sentence_id"]].append(unit)
    for unit in units:
        kind = unit["kind"]
        labels = {"unit_type": [kind.replace("_", " ")]}
        surface = text[unit["start"]:unit["end"]] if kind in {"word", "sentence", "line"} else ""
        if kind == "word":
            length = sum(char.isalpha() for char in surface)
            labels["lexical_complexity"] = []
            if unit.get("pos") in FUNCTION_POS:
                labels["lexical_complexity"].append("function word")
            if unit.get("pos") in CONTENT_POS:
                labels["lexical_complexity"].append("content word")
            if length >= 9:
                labels["lexical_complexity"].append("long surface form")
            elif length <= 4:
                labels["lexical_complexity"].append("short surface form")
            if unit.get("pos") == "PROPN":
                labels["specificity"] = ["named entity"]
            if unit.get("contraction"):
                labels["grammar"] = ["contraction"]
            if not labels["lexical_complexity"]:
                del labels["lexical_complexity"]
        elif kind == "phrase":
            labels["grammar"] = ["nominal phrase"]
        elif kind == "clause":
            role = unit.get("role")
            labels["grammar"] = ["main clause" if role in {"claim", "main"} else "dependent clause"]
            if role in {"claim", "condition"}:
                labels["discourse_role"] = [role]
        elif kind == "sentence":
            labels.update(sentence_labels(surface, unit, parts[unit["id"]]))
        elif kind == "line":
            ending = surface.rstrip('”\"’)] ')
            if ending:
                labels["verse_structure"] = ["end-stopped" if ending[-1] in ".?!:;" else "open line ending"]
        unit["descriptors"] = labels

    for unit in units:
        if unit["kind"] not in {"paragraph", "stanza", "list_item"}:
            continue
        sentences = [child for child in parts[unit["id"]] if child["kind"] == "sentence"]
        if not sentences:
            continue
        roles = Counter(role for child in sentences for role in child["descriptors"].get("discourse_role", ()))
        labels = unit["descriptors"]
        if roles:
            labels["discourse_role"] = [role for role, count in roles.most_common() if count == max(roles.values())]
        labels["paragraph_shape"] = ["single turn" if len(sentences) == 1 else "multi-sentence development"]
        first = sentences[0]["descriptors"].get("discourse_role", ())
        rest = {role for sentence in sentences[1:] for role in sentence["descriptors"].get("discourse_role", ())}
        if "thesis" in first and rest.intersection({"evidence", "example", "rationale"}):
            labels["paragraph_shape"].append("thesis and support")
        if "procedural step" in first and "rationale" in rest:
            labels["paragraph_shape"].append("instruction and rationale")
        if unit["kind"] == "stanza":
            index = 0
            for line in (child for child in parts[unit["id"]] if child["kind"] == "line"):
                while index < len(sentences) and sentences[index]["end"] <= line["start"]:
                    index += 1
                if index >= len(sentences):
                    break
                sentence = sentences[index]
                if sentence["start"] >= line["end"] or not line["descriptors"].get("verse_structure"):
                    continue
                if line["descriptors"]["verse_structure"] == ["open line ending"] and sentence["end"] > line["end"]:
                    line["descriptors"]["verse_structure"].append("enjambed")
    units[0]["descriptors_version"] = TAXONOMY_VERSION
    return units


def sentence_labels(surface, unit, children):
    labels = defaultdict(list)
    for pattern, values in ROLE_CUES:
        if not pattern.search(surface):
            continue
        for dimension, label in values.items():
            labels[dimension].append(label)
    if opener := connective(surface):
        labels["discourse_relation"].append(opener[0])
        role = {"example": "example", "result": "implication", "contrast": "contrast", "summary": "conclusion"}.get(opener[0])
        if role:
            labels["discourse_role"].append(role)
        if opener[0] == "result":
            labels["rhetorical_appeal"].append("logos")
    if condition := unit.get("condition"):
        labels["sentence_opening"].append("condition first" if condition["position"] == "first" else "claim first")
        labels["discourse_relation"].append(condition["relation"] if condition["relation"] != "timing" else "chronology")
        if condition["relation"] == "condition":
            labels["reasoning_strategy"].append("conditional inference")
    words = [child for child in children if child["kind"] == "word"]
    if surface.rstrip('”\"’)] ').endswith("?"):
        labels["grammar"].append("interrogative")
        labels["discourse_role"].append("framing question")
    elif words and words[0].get("dependency") == "ROOT" and words[0].get("pos") == "VERB" and not any(
        word.get("dependency") in {"nsubj", "nsubjpass"} for word in words
    ):
        labels["grammar"].append("imperative")
        labels["discourse_role"].append("procedural step")
    elif words and any(word.get("dependency") in {"nsubj", "nsubjpass"} for word in words):
        labels["grammar"].append("declarative")
    if words:
        if words[0].get("dependency") in {"nsubj", "nsubjpass"}:
            labels["sentence_opening"].append("subject first")
        elif words[0].get("pos") == "ADP" and words[0].get("dependency") == "prep":
            labels["sentence_opening"].append("prepositional phrase first")
        if labels.get("grammar") == ["declarative"]:
            root = next((word for word in words if word.get("dependency") == "ROOT"), None)
            subject = next((word for word in words if word.get("dependency") in {"nsubj", "nsubjpass"}), None)
            if root and subject and root["start"] < subject["start"]:
                labels["grammar"].append("inversion")
    if unit.get("clause_count", 0) > 1:
        labels["grammar"].append("multi-clause")
    if any(word.get("dependency") == "ROOT" and "Tense=Past" in word.get("morph", "") for word in words):
        labels["time_orientation"].append("retrospective")
    first_person = re.search(r"\b(i|me|my|mine|we|us|our|ours)\b", surface, re.IGNORECASE)
    if first_person:
        labels["perspective"].append("first person singular" if first_person[0].lower() in {"i", "me", "my", "mine"}
                                     else "first person plural")
    return {dimension: list(dict.fromkeys(values)) for dimension, values in labels.items()}


def rubric():
    return {key: {"description": description, "labels": labels} for key, (description, labels) in DESCRIPTORS.items()}
