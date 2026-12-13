import httpx
import pytest
import respx

from scout.adzuna import AdzunaClient, JobsApiError, parse_posting

URL = "https://api.adzuna.com/v1/api/jobs/in/search/1"
JOB = {
    "id": "42",
    "title": "<strong>Data</strong> Analyst",
    "description": "SQL &amp; Python   needed",
    "company": {"display_name": "Acme"},
    "location": {"display_name": "Bangalore, Karnataka"},
    "created": "2026-12-01T10:00:00Z",
    "redirect_url": "https://www.adzuna.in/details/42",
    "salary_min": 600000,
    "salary_is_predicted": "1",
}


@pytest.fixture
def waits():
    return []


@pytest.fixture
def client(waits):
    return AdzunaClient("my-id", "my-secret", sleep=waits.append)


def search(client):
    return client.search("data analyst", "Bangalore", "in", 30)


@respx.mock
def test_search_cleans_postings(client):
    respx.get(URL).respond(json={"count": 900, "results": [JOB, {"id": None, "title": "x"}]})
    page = search(client)
    assert page.total == 900
    assert len(page.postings) == 1
    posting = page.postings[0]
    assert posting.title == "Data Analyst"
    assert posting.description == "SQL & Python needed"
    assert posting.salary_is_predicted is True
    assert posting.currency == "INR"


@respx.mock
def test_rate_limit_waits_then_recovers(client, waits):
    respx.get(URL).mock(
        side_effect=[
            httpx.Response(429, headers={"retry-after": "7"}),
            httpx.Response(200, json={"count": 1, "results": [JOB]}),
        ]
    )
    assert len(search(client).postings) == 1
    assert waits == [7.0]


@respx.mock
def test_timeouts_give_up_without_leaking_keys(client, waits):
    respx.get(URL).mock(side_effect=httpx.ReadTimeout("url had my-secret in it"))
    with pytest.raises(JobsApiError) as error:
        search(client)
    assert "timed out" in str(error.value)
    assert "my-secret" not in str(error.value)
    assert len(waits) == 2


@respx.mock
def test_bad_keys_fail_at_once(client, waits):
    respx.get(URL).respond(401)
    with pytest.raises(JobsApiError, match="rejected the keys"):
        search(client)
    assert waits == []


def test_unsupported_country(client):
    with pytest.raises(JobsApiError, match="no data for 'ae'"):
        client.search("nurse", "Dubai", "ae", 30)


def test_posting_with_missing_parts():
    posting = parse_posting({"id": 1, "title": "Welder"}, "USD")
    assert posting.company is None
    assert posting.description == ""
