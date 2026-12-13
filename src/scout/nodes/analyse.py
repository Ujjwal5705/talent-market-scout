"""Nodes that read the postings in parallel batches."""

from langgraph.runtime import Runtime

from scout.context import ScoutContext
from scout.llm import LLMError
from scout.prompts import EXTRACT
from scout.schemas import AnalysedPosting, BatchExtraction, Posting
from scout.skills import appears_in
from scout.state import BatchInput

# Small batches skip fewer ads, and several fit next to each other in a minute's allowance
BATCH_SIZE = 15
OUTPUT_TOKENS_PER_POSTING = 35


def make_batches(postings: list[Posting]) -> list[list[Posting]]:
    return [postings[i : i + BATCH_SIZE] for i in range(0, len(postings), BATCH_SIZE)]


def analyse_batch(batch: BatchInput, runtime: Runtime[ScoutContext]) -> dict:
    """Read one batch. A batch that fails is reported and does not stop the others."""
    waiting, analysed, problem = batch["postings"], [], ""
    for _ in range(2):  # models sometimes skip ads, so ask once more for the missing ones
        try:
            extraction = _read_ads(batch["role"], waiting, runtime.context.llm)
        except LLMError as error:
            problem = f" {error}"
            break
        analysed += _keep_what_is_in_the_text(waiting, extraction)
        done = {a.posting_id for a in analysed}
        waiting = [p for p in waiting if p.id not in done]
        if not waiting:
            break
    warnings = [f"{len(waiting)} postings could not be analysed.{problem}"] if waiting else []
    return {"analysed": analysed, "warnings": warnings}


def _read_ads(role: str, postings: list[Posting], llm) -> BatchExtraction:
    ads = "\n\n".join(
        f"[{ref}] {p.title}\n{p.description}" for ref, p in enumerate(postings, start=1)
    )
    return llm.structured(
        BatchExtraction,
        EXTRACT,
        f"Role being hired: {role}\n\n{ads}",
        expected_output=OUTPUT_TOKENS_PER_POSTING * len(postings),
        task="read",
    )


def _keep_what_is_in_the_text(
    postings: list[Posting], extraction: BatchExtraction
) -> list[AnalysedPosting]:
    """Match results to postings and drop any skill or pay the ad does not contain."""
    analysed = {}
    for item in extraction.items:
        if not 1 <= item.ref <= len(postings):
            continue
        posting = postings[item.ref - 1]
        text = f"{posting.title} {posting.description}"
        pay = item.pay_text if item.pay_text and item.pay_text in text else None
        analysed[posting.id] = AnalysedPosting(
            posting_id=posting.id,
            relevant=item.relevant,
            skills=[s for s in item.skills if appears_in(s, text)],
            pay_text=pay,
        )
    return list(analysed.values())
