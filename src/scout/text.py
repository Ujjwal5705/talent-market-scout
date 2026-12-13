"""Small text helpers for anything the LLM writes."""

import re

DASH = "[\N{EN DASH}\N{EM DASH}]"
THIN_SPACES = "[\N{NO-BREAK SPACE}\N{NARROW NO-BREAK SPACE}\N{THIN SPACE}]"


def tidy(text: str) -> str:
    """Use plain punctuation, so the brief reads the same wherever it is pasted."""
    text = re.sub(THIN_SPACES, " ", text)
    text = text.replace("\N{NON-BREAKING HYPHEN}", "-").replace(
        "\N{RIGHT SINGLE QUOTATION MARK}", "'"
    )
    text = re.sub(rf"(?<=\d)\s*{DASH}\s*(?=\d)", " to ", text)
    text = re.sub(rf"\s*{DASH}\s*", ", ", text)
    text = re.sub(r"\s*\x3b\s*", ", ", text)  # x3b is a semicolon
    return re.sub(r"\s+", " ", text).strip()


# "one" is left out because it is mostly used as in "one of the"
NUMBER_WORDS = re.compile(
    r"\b(two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen"
    r"|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety"
    r"|hundred|thousand|million|lakhs?|crores?|half|third|quarters?|dozens?|double|twice)\b",
    re.I,
)


def numbers_in(text: str) -> set[str]:
    """All numbers in a text, without thousands separators."""
    return {n.replace(",", "").rstrip(".") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def unsupported_numbers(text: str, source: str) -> set[str]:
    """Numbers in the text that the source never mentions.

    Numbers written as words always count as unsupported, because they cannot be compared.
    """
    words = {w.lower() for w in NUMBER_WORDS.findall(text)} - {
        w.lower() for w in NUMBER_WORDS.findall(source)
    }
    return (numbers_in(text) - numbers_in(source)) | words
