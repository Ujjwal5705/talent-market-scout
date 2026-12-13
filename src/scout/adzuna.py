"""Small client for the Adzuna job search API.

It retries on rate limits, timeouts and server errors, and raises JobsApiError with a
readable message for anything else. API keys travel in the URL, so raw httpx errors are
never passed on because they would print the keys.
"""

import html
import logging
import re
import time

import httpx
from pydantic import BaseModel

from scout.schemas import Posting

BASE_URL = "https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
PAGE_SIZE = 50
MAX_ATTEMPTS = 3
TIMEOUT_SECONDS = 15
MAX_WAIT_SECONDS = 20

# Countries Adzuna covers, with the currency its salaries are quoted in
COUNTRY_CURRENCY = {
    "at": "EUR",
    "au": "AUD",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "gb": "GBP",
    "in": "INR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "us": "USD",
    "za": "ZAR",
}

# httpx logs full request URLs at INFO level, and ours contain keys
logging.getLogger("httpx").setLevel(logging.WARNING)


class JobsApiError(Exception):
    """A jobs API failure that is safe to show to the user."""


class SearchPage(BaseModel):
    total: int  # everything Adzuna matched, not only what it returned
    postings: list[Posting]


def country_code(text: str) -> str:
    """Adzuna uses ISO codes, where the UK is 'gb'. Models often write 'uk'."""
    code = text.strip().lower()
    return {"uk": "gb", "usa": "us"}.get(code, code)


def clean_text(value: str | None) -> str:
    """Remove HTML tags and entities and collapse whitespace."""
    text = re.sub(r"<[^>]+>", " ", html.unescape(value or ""))
    return re.sub(r"\s+", " ", text).strip()


def clean_link(url: str | None) -> str | None:
    """Adzuna puts our app id in every link. Keep only the public address of the ad."""
    return url.split("?")[0].replace("/land/ad/", "/details/") if url else None


def parse_posting(raw: dict, currency: str) -> Posting | None:
    """Turn one API result into a Posting, or None when it has no id or title."""
    title = clean_text(raw.get("title"))
    if not raw.get("id") or not title:
        return None
    return Posting(
        id=str(raw["id"]),
        title=title,
        company=clean_text((raw.get("company") or {}).get("display_name")) or None,
        location=clean_text((raw.get("location") or {}).get("display_name")) or None,
        description=clean_text(raw.get("description")),
        created=raw.get("created"),
        url=clean_link(raw.get("redirect_url")),
        salary_min=raw.get("salary_min"),
        salary_max=raw.get("salary_max"),
        salary_is_predicted=str(raw.get("salary_is_predicted", "0")) == "1",
        currency=currency,
    )


class AdzunaClient:
    def __init__(self, app_id: str, app_key: str, http: httpx.Client | None = None, sleep=None):
        self._auth = {"app_id": app_id, "app_key": app_key}
        self._http = http or httpx.Client(timeout=TIMEOUT_SECONDS)
        self._sleep = sleep or time.sleep

    def search(
        self,
        title: str,
        where: str,
        country: str,
        max_days_old: int,
        page: int = 1,
        skill: str | None = None,
        remote_only: bool = False,
    ) -> SearchPage:
        """Fetch one page of ads that have every word of the title in their own title.

        With a skill, only ads that also mention it anywhere in their full text are matched.
        Adzuna searches the whole ad even though it only returns the first 500 characters.

        Searching the full text instead returns about three times as many ads, and most of
        those only mention the role in passing.
        """
        country = country_code(country)
        if country not in COUNTRY_CURRENCY:
            supported = ", ".join(sorted(COUNTRY_CURRENCY))
            raise JobsApiError(f"Adzuna has no data for '{country}'. Supported: {supported}")
        params = {
            **self._auth,
            "title_only": title,
            "max_days_old": max_days_old,
            "results_per_page": PAGE_SIZE,
            "content-type": "application/json",
        }
        if where:
            params["where"] = where
        # There is no remote filter, so look for the word in the ad
        words = ["remote"] if remote_only else []
        if skill and " " in skill:
            # The words of a longer skill can appear far apart, so they have to be together
            params["what_phrase"] = skill
        elif skill:
            # A phrase search misses about a third of the ads here. Checked by hand with SQL
            words.append(skill)
        if words:
            params["what"] = " ".join(words)
        data = self._get(BASE_URL.format(country=country, page=page), params)
        currency = COUNTRY_CURRENCY[country]
        parsed = (parse_posting(raw, currency) for raw in data.get("results") or [])
        return SearchPage(total=data.get("count") or 0, postings=[p for p in parsed if p])

    def _get(self, url: str, params: dict) -> dict:
        problem = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            wait = 2.0**attempt
            try:
                response = self._http.get(url, params=params)
            except httpx.TimeoutException:
                problem = "the jobs API timed out"
            except httpx.HTTPError as error:
                problem = f"could not reach the jobs API ({type(error).__name__})"
            else:
                if response.status_code == 200:
                    try:
                        return response.json()
                    except ValueError:
                        problem = "the jobs API returned something that is not JSON"
                elif response.status_code == 429:
                    problem = "the jobs API rate limit was hit"
                    wait = _retry_after(response) or wait
                elif response.status_code >= 500:
                    problem = f"the jobs API had a server error ({response.status_code})"
                elif response.status_code in (401, 403):
                    raise JobsApiError("The jobs API rejected the keys. Check ADZUNA_* in .env")
                else:
                    raise JobsApiError(f"The jobs API refused the search ({response.status_code})")
            if attempt < MAX_ATTEMPTS:
                self._sleep(min(wait, MAX_WAIT_SECONDS))
        raise JobsApiError(f"Gave up after {MAX_ATTEMPTS} tries because {problem}")


def _retry_after(response: httpx.Response) -> float | None:
    try:
        return float(response.headers["retry-after"])
    except (KeyError, ValueError):
        return None
