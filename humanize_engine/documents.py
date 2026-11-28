"""Extract writing and retain addressable source structure."""

from functools import lru_cache
from io import BytesIO
from pathlib import Path
import re
from zipfile import BadZipFile, ZipFile

from humanize import FORMS, WORD
from .taxonomy import describe_units

MAX_BYTES = 8 * 1024 * 1024
MAX_PAGES = 200
ANALYSIS_CHUNK_SIZE = 50_000
FORMATS = {".txt", ".md", ".markdown", ".docx", ".pdf"}
HEADING = re.compile(r"^ {0,3}#{1,6}(?:\s+|$)")
LIST = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
QUOTE = re.compile(r"^ {0,3}>")
CHUNK_BREAK = re.compile(r"(?<=[.!?…])\s+|\n+")
SCOPED_OPENERS = {
    "after", "although", "assuming", "because", "before", "both", "despite", "during",
    "either", "given", "if", "neither", "once", "only", "provided", "unless",
    "until", "when", "where", "whether", "while",
}
FINITE_TAGS = {"MD", "VBD", "VBP", "VBZ"}
CONDITION_MARKERS = {"if": "condition", "unless": "exception", "when": "timing"}
CLAUSAL_DEPENDENCIES = {"ROOT", "advcl", "ccomp", "relcl", "acl", "xcomp"}


def extract(name, data, form):
    if form not in FORMS:
        raise ValueError("Choose prose or verse.")
    suffix = Path(name).suffix.lower()
    if suffix not in FORMATS:
        raise ValueError("Use UTF-8 text, Markdown, DOCX, or a text-based PDF.")
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Each source must be nonempty and at most 8 MiB.")
    if suffix == ".docx":
        text = extract_docx(data, form)
    elif suffix == ".pdf":
        text = extract_pdf(data, form)
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError("Save the source as UTF-8 and try again.") from error
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    if "\x00" in text or not WORD.search(text):
        raise ValueError("No usable writing found. Check the extraction or supply a text version.")
    return text


def extract_docx(data, form):
    from docx import Document
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    from docx.opc.exceptions import PackageNotFoundError
    from lxml.etree import XMLSyntaxError

    try:
        with ZipFile(BytesIO(data)) as archive:
            if sum(item.file_size for item in archive.infolist()) > 32 * 1024 * 1024:
                raise ValueError("The Word document expands beyond the supported size.")
        document = Document(BytesIO(data))
        parts = []
        for item in document.iter_inner_content():
            if isinstance(item, Paragraph):
                style = item.style.name
                if style.startswith(("Heading", "Title")):
                    parts.append(("heading", f"# {item.text}"))
                elif style.startswith("List") or item._p.xpath("./w:pPr/w:numPr"):
                    parts.append(("list", f"- {item.text}"))
                else:
                    parts.append(("body", item.text))
            elif isinstance(item, Table):
                parts.append(("table", "\n".join(" | ".join(cell.text for cell in row.cells) for row in item.rows)))
    except (BadZipFile, PackageNotFoundError, XMLSyntaxError, KeyError) as error:
        raise ValueError("Word extraction failed. Open and resave the DOCX, or supply plain text.") from error
    text = ""
    previous = None
    for kind, part in parts:
        join_lines = previous == kind and (kind == "list" or (kind == "body" and form == "verse"))
        if text:
            text += "\n" if join_lines else "\n\n"
        text += part
        previous = kind
    return text


def extract_pdf(data, form):
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise ValueError("Unlock the PDF or supply a plain-text export.")
        if len(reader.pages) > MAX_PAGES:
            raise ValueError("Split the PDF into documents of at most 200 pages.")
        pages = []
        for page in reader.pages:
            try:
                text = page.extract_text(extraction_mode="layout", layout_mode_space_vertically=True)
            except KeyError as error:
                if error.args != ("/Contents",):
                    raise
                text = ""  # Older pypdf raises for blank pages without a content stream.
            pages.append(text or "")
        if not any(WORD.search(page) for page in pages):
            raise ValueError("The PDF has no text layer. Use an OCR export or paste the text.")
        if any(not WORD.search(text) and page.images for text, page in zip(pages, reader.pages, strict=True)):
            raise ValueError("The PDF includes an image-only page. Use an OCR export to avoid missing text.")
    except PdfReadError as error:
        raise ValueError("PDF extraction failed. Supply a text-based PDF or a plain-text export.") from error
    return "\n\n".join(page.rstrip() for page in pages)


@lru_cache(maxsize=1)
def english():
    import spacy

    try:
        return spacy.load("en_core_web_sm")
    except OSError as error:
        raise ValueError("Install the English pipeline en_core_web_sm before analyzing writing.") from error


def block_spans(text, form):
    start = end = None
    kind = None
    fence = None
    position = 0
    for raw in text.splitlines(keepends=True):
        line = raw.rstrip("\r\n")
        match = FENCE.match(line)
        if fence:
            if match and match[1].startswith(fence) and not line[match.end():].strip():
                fence = None
            position += len(raw)
            continue
        if not line.strip() or match or QUOTE.match(line):
            next_kind = None
        elif HEADING.match(line):
            next_kind = "heading"
        elif LIST.match(line):
            next_kind = "list_item"
        else:
            next_kind = "stanza" if form == "verse" else "paragraph"
        if start is not None and (kind != next_kind or next_kind in {"heading", "list_item"}):
            yield kind, start, end
            start = None
        if next_kind:
            if start is None:
                start = position
            end = position + len(line.rstrip())
        if match:
            fence = match[1]
        kind = next_kind
        position += len(raw)
    if start is not None:
        yield kind, start, end


def analysis_inputs(text, form, chunk_size):
    for kind, start, end in block_spans(text, form):
        offset = start
        if kind in {"heading", "list_item"}:
            matcher = HEADING if kind == "heading" else LIST
            prefix = matcher.match(text[start:end])
            if prefix:
                offset += prefix.end()
        while end - offset > chunk_size:
            boundary = offset + chunk_size
            midpoint = offset + chunk_size // 2
            cut = None
            for match in CHUNK_BREAK.finditer(text, midpoint, boundary):
                cut = match.end()
            if cut is None:
                whitespace = max(text.rfind(" ", midpoint, boundary), text.rfind("\t", midpoint, boundary))
                cut = whitespace + 1 if whitespace >= midpoint else boundary
            yield text[offset:cut].replace("’", "'"), (kind, start, end, offset)
            offset = cut
        yield text[offset:end].replace("’", "'"), (kind, start, end, offset)


def sentence_splits(sentence, offset):
    """Find boundaries where both sides can stand on their own."""
    if not sentence.text.rstrip().endswith("."):
        return []
    tokens = [token for token in sentence if not token.is_space]
    if tokens[0].lower_ in SCOPED_OPENERS:
        return []
    if any(token.dep_ == "advcl" and token.i < sentence.root.i for token in sentence.root.children):
        return []
    independent = []
    for token in tokens:
        if token.pos_ not in {"VERB", "AUX"}:
            continue
        subject = next((child for child in token.children if child.dep_ in {"nsubj", "nsubjpass"}), None)
        if subject is not None and (token.tag_ in FINITE_TAGS or any(
            child.dep_ in {"aux", "auxpass"} and child.tag_ in FINITE_TAGS for child in token.children
        )):
            independent.append((token, subject))

    splits = []
    depth = 0
    for index, token in enumerate(tokens[1:-1], start=1):
        previous, following = tokens[index - 1], tokens[index + 1]
        if previous.text in {"(", "[", "{"}:
            depth += 1
        elif previous.text in {")", "]", "}"}:
            depth = max(0, depth - 1)
        semicolon = token.text == ";"
        coordinator = token.dep_ == "cc" and token.lower_ in {"and", "but", "yet"}
        if depth or not (semicolon or coordinator):
            continue
        if not following.text[0].isalnum() or following.pos_ == "CCONJ" or following.lower_ in SCOPED_OPENERS:
            continue
        if not any(
            left.i < token.i < subject.i <= right.i and left_subject.i < token.i
            and (semicolon or (left == sentence.root and right.dep_ == "conj" and right.head == left))
            for left, left_subject in independent for right, subject in independent
        ):
            continue

        start = token.idx
        if coordinator:
            start = previous.idx if previous.text in {",", ";"} else previous.idx + len(previous.text)
        if start > sentence.start_char and sentence.doc.text[start - 1] in ".!?…":
            continue
        end = following.idx
        if any(char in sentence.doc.text[start:end] for char in "\r\n"):
            continue
        replacement = ". "
        if token.lower_ in {"but", "yet"}:
            replacement += token.text.capitalize() + " "
        elif following.text[0].islower():
            initial = following.text[0].upper()
            if len(initial) != 1:
                continue
            end += 1
            replacement += initial
        splits.append((offset + start, offset + end, replacement))
    return splits


def condition_slots(sentence, offset):
    """Identify a single, explicitly scoped condition attached to the main predicate."""
    root = sentence.root
    if not sentence.text.rstrip().endswith(".") or not any(
        child.dep_ in {"nsubj", "nsubjpass"} for child in root.children
    ):
        return None
    if any(child.dep_ in {"conj", "ccomp", "parataxis"} for child in root.children):
        return None
    clauses = [child for child in root.children if child.dep_ == "advcl"]
    if len(clauses) != 1:
        return None
    clause = clauses[0]
    tokens = list(clause.subtree)
    first = tokens[0]
    if first.dep_ != "mark" or first.lower_ not in CONDITION_MARKERS:
        return None
    if not any(child.dep_ in {"nsubj", "nsubjpass"} for child in clause.children):
        return None
    if len(tokens) != tokens[-1].i - first.i + 1:
        return None
    text = sentence.doc.text
    start = sentence.start_char + len(sentence.text) - len(sentence.text.lstrip())
    end = sentence.end_char - 1
    condition_start = first.idx
    condition_end = min(tokens[-1].idx + len(tokens[-1]), end)
    if condition_start == start and clause.i < root.i:
        # The comma may be assigned to either clause by the parser.
        comma = re.match(r"\s*,\s*", text[condition_end:end])
        if comma:
            claim_start = condition_end + comma.end()
        elif text[condition_start:condition_end].rstrip().endswith(","):
            condition_end = text.rfind(",", condition_start, condition_end)
            claim_start = condition_end + 1
            claim_start += len(text[claim_start:end]) - len(text[claim_start:end].lstrip())
        else:
            return None
        position = "first"
        claim_end = end
    elif clause.i > root.i and not text[condition_end:end].strip():
        position = "last"
        claim_start = start
        claim_end = len(text[:condition_start].rstrip(" ,\t"))
    else:
        return None
    if claim_start >= claim_end or any(char in text[start:end] for char in "\r\n;:()"):
        return None
    return {
        "relation": CONDITION_MARKERS[first.lower_], "position": position,
        "condition": [offset + condition_start, offset + condition_end],
        "claim": [offset + claim_start, offset + claim_end],
    }


def analyze_structure(text, form, nlp=None, *, find_sentence_splits=False):
    nlp = nlp or english()
    units = []

    def add(kind, start, end, parent, **features):
        unit_id = len(units) + 1
        units.append({"id": unit_id, "kind": kind, "start": start, "end": end, "parent": parent, **features})
        return unit_id

    document_id = add("document", 0, len(text), None, construction_version=1)
    chunks = analysis_inputs(text, form, min(ANALYSIS_CHUNK_SIZE, nlp.max_length))
    entities = []
    block_start = None
    for doc, (kind, start, end, offset) in nlp.pipe(chunks, as_tuples=True, batch_size=16):
        if start != block_start:
            block_start = start
            block_id = add(kind, start, end, document_id)
            lines = []
            line_index = 0
            if kind == "stanza":
                line_start = start
                for line in text[start:end].splitlines(keepends=True):
                    line_id = add("line", line_start, line_start + len(line.rstrip()), block_id)
                    line_start += len(line)
                    lines.append((line_start, line_id))
        for entity in doc.ents:
            entities.append((offset + entity.start_char, offset + entity.end_char))
        sentences = {}
        for sentence in doc.sents:
            content = sentence.text
            leading = len(content) - len(content.lstrip())
            trailing = len(content.rstrip())
            if leading == trailing:
                continue
            sentence_id = add(
                "sentence", offset + sentence.start_char + leading, offset + sentence.start_char + trailing,
                block_id, clause_count=sum(token.dep_ in CLAUSAL_DEPENDENCIES for token in sentence),
            )
            sentence_unit = units[-1]
            if (condition := condition_slots(sentence, offset)) is not None:
                sentence_unit["condition"] = condition
                for role in ("condition", "claim"):
                    add("clause", *condition[role], sentence_id, role=role)
            else:
                for token in sentence:
                    if token.dep_ in CLAUSAL_DEPENDENCIES and token.pos_ in {"VERB", "AUX"}:
                        left, right = token.left_edge, token.right_edge
                        add("clause", offset + left.idx, offset + right.idx + len(right), sentence_id,
                            role="main" if token.dep_ == "ROOT" else "subordinate")
            if find_sentence_splits and kind in {"paragraph", "list_item"}:
                sentence_unit["splits"] = sentence_splits(sentence, offset)
            for token in sentence:
                sentences[token.i] = sentence_id
        for chunk in doc.noun_chunks:
            if parent := sentences.get(chunk.start):
                add("phrase", offset + chunk.start_char, offset + chunk.end_char, parent, role="noun phrase")
        for word in WORD.finditer(doc.text):
            start = offset + word.start()
            tokens = doc.char_span(word.start(), word.end(), alignment_mode="expand")
            token = tokens[0]
            sentence_id = sentences.get(token.i)
            parent = sentence_id or block_id
            if lines:
                while start >= lines[line_index][0]:
                    line_index += 1
                parent = lines[line_index][1]
            contracted = re.search(
                r"(?:n't|'(?:m|re|ve|ll|d))$|^(?:it|he|she|that|there|who|what|here|how)'s$",
                word[0], re.IGNORECASE,
            )
            add(
                "word", start, offset + word.end(), parent,
                lemma=" ".join(item.lemma_ or item.text.casefold() for item in tokens),
                pos=token.pos_, morph=str(token.morph), dependency=token.dep_,
                contraction=bool(contracted), sentence_id=sentence_id,
            )
    return describe_units(text, units), entities
