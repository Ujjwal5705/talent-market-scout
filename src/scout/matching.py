"""Remove duplicate postings and decide which ones are really about the requested role."""

import re
from collections import defaultdict

from scout.schemas import Posting

# Words that change the level or setup of a job but not what the job is
IGNORED_WORDS = {
    "senior", "sr", "junior", "jr", "lead", "principal", "staff", "entry", "level", "mid",
    "i", "ii", "iii", "iv", "remote", "hybrid", "onsite", "the", "a", "of", "and", "for",
}  # fmt: skip


OPENING_LENGTH = 200
VAGUE_PLACE_WORDS = {"county", "city", "greater", "north", "south", "east", "west"}


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9+#]+", text.lower())


def key_words(title: str) -> set[str]:
    """Words that define the role, with a light plural trim so 'analysts' matches 'analyst'."""
    words = [w for w in _words(title) if w not in IGNORED_WORDS]
    return {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words}


def title_matches(title: str, variants: list[str]) -> bool:
    """True when the title contains every key word of at least one variant."""
    words = key_words(title)
    return any(wanted and wanted <= words for wanted in map(key_words, variants))


def dedupe(postings: list[Posting]) -> list[Posting]:
    """Keep one copy of each job.

    The same job often appears again with a new id, or with another version of the employer name
    such as "Parsons" and "Parsons Corporation". Two ads are the same when the title and the
    opening text match and they are in the same city. The same job in two cities counts twice.
    """
    ids: set[str] = set()
    places: dict[tuple[str, str], list[set[str]]] = defaultdict(list)
    unique = []
    for posting in postings:
        if posting.id in ids:
            continue
        ids.add(posting.id)
        text = posting.description[:OPENING_LENGTH] or posting.company or posting.id
        ad = (" ".join(_words(posting.title)), " ".join(_words(text)))
        place = set(_words(posting.location or "")) - VAGUE_PLACE_WORDS
        if any(place & other or place == other for other in places[ad]):
            continue
        places[ad].append(place)
        unique.append(posting)
    return unique
