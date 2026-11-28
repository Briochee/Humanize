"""Use a local WordNet index to verify lexical choices attested by the writer."""

from functools import lru_cache
import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

from .storage import check_private, prepare_home

FILENAME = "wordnet.zip"
URL = "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/wordnet.zip"
SHA256 = "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59"
PARTS = {"NOUN": "noun", "VERB": "verb", "ADJ": "adj", "ADV": "adv"}


def install(home):
    target = prepare_home(home) / FILENAME
    if target.exists() or target.is_symlink():
        check_private(target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != SHA256:
            raise ValueError("The installed WordNet archive failed verification.")
        return target
    with urlopen(URL, timeout=30) as response:
        data = response.read(12 * 1024 * 1024)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("The downloaded WordNet archive failed verification.")
    descriptor, temporary = tempfile.mkstemp(dir=target.parent)
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(data)
        Path(temporary).replace(target)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return target


@lru_cache(maxsize=4)
def read_index(path, modified):
    # Each WordNet index row ends with its synset offsets.
    index = {}
    with ZipFile(path) as archive:
        for tag, name in PARTS.items():
            with archive.open(f"wordnet/index.{name}") as file:
                for row in file:
                    if row.startswith(b" "):
                        continue
                    fields = row.decode("ascii").split()
                    if fields:
                        count = int(fields[2])
                        index[(tag, fields[0])] = tuple(fields[-count:])
    return index


def local_index(path):
    if not path.exists() and not path.is_symlink():
        return {}
    check_private(path)
    return read_index(path, path.stat().st_mtime_ns)
