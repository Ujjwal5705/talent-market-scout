"""Nodes that remember user preferences between runs with a LangGraph Store.

The checkpointer remembers one run on one thread. The store is shared by every run of a user.
"""

from langgraph.runtime import Runtime

from scout.adzuna import COUNTRY_CURRENCY
from scout.context import ScoutContext
from scout.state import ScoutState

KEY = "preferences"


def _namespace(user_id: str) -> tuple[str, str]:
    return ("users", user_id)


def load_preferences(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Read what we know about this user. Runs without a store or a user id start empty."""
    user = runtime.context.user_id
    saved = runtime.store.get(_namespace(user), KEY) if runtime.store and user else None
    return {"preferences": saved.value if saved else {}}


def save_preferences(state: ScoutState, runtime: Runtime[ScoutContext]) -> dict:
    """Remember the currency when the user asked for one in this run."""
    user, asked = runtime.context.user_id, (state["request"].currency or "").upper()
    known = state.get("preferences") or {}
    usable = asked in COUNTRY_CURRENCY.values() and asked != known.get("currency")
    if runtime.store and user and usable:
        runtime.store.put(_namespace(user), KEY, {**known, "currency": asked})
    return {}
