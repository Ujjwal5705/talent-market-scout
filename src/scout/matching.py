"""Remove duplicate postings and decide which ones are really about the requested role."""

import re

from scout.schemas import Posting

# Words that change the level or setup of a job but not what the job is
IGNORED_WORDS = {
    "senior", "sr", "junior", "jr", "lead", "principal", "staff", "entry", "level", "mid",
    "i", "ii", "iii", "iv", "remote", "hybrid", "onsite", "the", "a", "of", "and", "for",
}  # fmt: skip


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9+#]+", text.lower())


def _key_words(title: str) -> set[str]:
    """Words that define the role, with a light plural trim so 'analysts' matches 'analyst'."""
    words = [w for w in _words(title) if w not in IGNORED_WORDS]
    return {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w for w in words}


def title_matches(title: str, variants: list[str]) -> bool:
    """True when the title contains every key word of at least one variant."""
    words = _key_words(title)
    return any(wanted and wanted <= words for wanted in map(_key_words, variants))


def dedupe(postings: list[Posting]) -> list[Posting]:
    """Keep one copy of each job.

    The same job often appears several times with a new id because it was sent to more than
    one publisher, so we also compare title, company and location. When the company is
    missing we compare the description instead.
    """
    seen: set[tuple] = set()
    unique = []
    for posting in postings:
        title = " ".join(_words(posting.title))
        place = " ".join(_words(posting.location or ""))
        source = posting.company or posting.description[:200]
        keys = {("id", posting.id), ("ad", title, " ".join(_words(source)), place)}
        if keys.isdisjoint(seen):
            unique.append(posting)
        seen |= keys
    return unique
