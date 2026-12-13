"""Things a run needs but that do not belong in the saved state, such as API clients."""

from dataclasses import dataclass
from typing import Any

from scout.adzuna import AdzunaClient


@dataclass
class ScoutContext:
    llm: Any  # ScoutLLM, or a fake one in tests
    jobs: AdzunaClient
    user_id: str = ""  # whose preferences to use. Empty means nothing is remembered
    review_plan: bool = False  # pause so the user can approve or edit the search plan
