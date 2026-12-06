import time
from datetime import date
from types import SimpleNamespace

import httpx
import pytest

from backgrounder.config import Settings
from backgrounder.llm import GPT4oMini
from backgrounder.models import SearchResult
from backgrounder.search_providers.base import ProviderManager, SearchProvider
from backgrounder.search_providers.providers import (
    GoogleSearchProvider,
    LangSearchProvider,
    SearXNGSearchProvider,
    enabled_providers,
)
from backgrounder.workflow import diverse_sources


class ExampleProvider(SearchProvider):
    def __init__(self, name, delay=0):
        self.name = name
        self.delay = delay

    def search(self, query, max_results, domains=None):
        time.sleep(self.delay)
        return [
            SearchResult(
                title="Shared result",
                url="https://shared.example/report?utm_source=test",
                provider=self.name,
                query=query,
                rank=1,
            ),
            SearchResult(
                title=query,
                url=f"https://{query}.example/report",
                provider=self.name,
                query=query,
                rank=2,
            ),
        ]


def test_search_deduplicates_and_preserves_query_associations_deterministically():
    manager = ProviderManager([ExampleProvider("slow", 0.03), ExampleProvider("fast")])

    results, failures = manager.search(["alpha", "beta"], 2)

    assert not failures
    assert [result.title for result in results] == ["Shared result", "alpha", "beta"]
    assert results[0].provider == "slow"
    assert results[0].matched_queries == ["alpha", "beta"]


def test_search_uses_fallback_only_for_queries_that_fail_or_return_no_results():
    calls = []

    class Provider(ExampleProvider):
        def search(self, query, max_results, domains=None):
            calls.append((self.name, query))
            if self.name == "first" and query == "error":
                raise RuntimeError("unavailable")
            if self.name == "first" and query == "empty":
                return []
            return super().search(query, max_results, domains)

    results, failures = ProviderManager(
        [Provider("first"), Provider("second"), Provider("third")]
    ).search(["success", "error", "empty"], 2)

    assert ("second", "success") not in calls
    assert ("second", "error") in calls
    assert ("second", "empty") in calls
    assert not any(name == "third" for name, _ in calls)
    assert {result.provider for result in results} == {"first", "second"}
    assert failures["first: error"] == "unavailable"
    assert failures["first: empty"] == "No results returned."


def test_search_retries_first_provider_before_falling_back():
    calls = []

    class RetryProvider(ExampleProvider):
        def search(self, query, max_results, domains=None):
            calls.append(self.name)
            if self.name == "first" and calls.count("first") < 3:
                raise httpx.ConnectError("temporarily unavailable")
            return super().search(query, max_results, domains)

    results, failures = ProviderManager([RetryProvider("first"), RetryProvider("second")]).search(
        ["test"], 2
    )
    assert calls == ["first", "first", "first"]
    assert results[0].provider == "first"
    assert not failures


def test_fallback_priority_prefers_openai_before_configured_langsearch():
    settings = Settings(
        _env_file=None,
        openai_api_key="test",
        langsearch_api_key="test",
        brave_search_api_key="test",
        exa_api_key="test",
        searxng_url="http://localhost:8888",
    )
    providers = enabled_providers(settings, GPT4oMini(settings))
    assert [provider.name for provider in providers] == [
        "openai_web_search",
        "langsearch",
        "brave",
        "exa",
        "searxng",
        "google_unofficial",
        "ddgs_metasearch",
    ]


def test_selection_balances_queries_before_reusing_a_query():
    results = [
        SearchResult(title=title, url=url, provider="test", query=query)
        for title, url, query in [
            ("history 1", "https://a.example/one", "history"),
            ("history 2", "https://b.example/two", "history"),
            ("finance", "https://a.example/finance", "finance"),
        ]
    ]

    assert [result.title for result in diverse_sources(results, 2)] == [
        "history 1",
        "finance",
    ]


def test_hosted_search_collects_unique_urls_before_applying_result_limit():
    def citation(url):
        return SimpleNamespace(type="url_citation", url=url, title=url)

    annotations = [
        citation("https://example.com/first?utm_source=one"),
        citation("https://example.com/first?utm_source=two"),
        citation("https://example.com/second"),
    ]
    response = SimpleNamespace(
        output=[SimpleNamespace(content=[SimpleNamespace(annotations=annotations)])],
        usage=None,
        id="response",
    )
    llm = GPT4oMini(Settings(_env_file=None, openai_api_key="test"))
    llm._client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: response))

    results = llm.web_search("test query", 2)

    assert len(results) == 2
    assert results[1]["url"] == "https://example.com/second"


def test_hosted_search_adds_uncited_sources_after_citations():
    response = SimpleNamespace(
        output=[
            SimpleNamespace(
                action=SimpleNamespace(
                    sources=[
                        SimpleNamespace(url="https://example.com/cited"),
                        SimpleNamespace(url="https://example.com/uncited"),
                    ]
                )
            ),
            SimpleNamespace(
                content=[
                    SimpleNamespace(
                        annotations=[
                            SimpleNamespace(
                                type="url_citation",
                                url="https://example.com/cited",
                                title="Cited report",
                            )
                        ]
                    )
                ]
            ),
        ],
        usage=None,
        id="response",
    )
    arguments = {}

    def create(**kwargs):
        arguments.update(kwargs)
        return response

    llm = GPT4oMini(Settings(_env_file=None, openai_api_key="test"))
    llm._client = SimpleNamespace(responses=SimpleNamespace(create=create))

    results = llm.web_search("test query", 2)

    assert arguments["include"] == ["web_search_call.action.sources"]
    assert [item["url"] for item in results] == [
        "https://example.com/cited",
        "https://example.com/uncited",
    ]


def test_langsearch_maps_results_and_domain_filter(monkeypatch):
    seen = {}

    def post(url, **kwargs):
        seen.update(url=url, **kwargs)
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "data": {
                    "webPages": {
                        "value": [
                            {
                                "url": "https://example.org/report",
                                "name": "Report",
                                "snippet": "A discovery snippet",
                                "datePublished": "2024-06-03T00:00:00Z",
                            }
                        ]
                    }
                }
            },
        )

    monkeypatch.setattr("backgrounder.search_providers.providers.httpx.post", post)
    provider = LangSearchProvider("test-key", 12)

    results = provider.search("query", 80, ["example.org"])

    assert seen["json"] == {"query": "query", "count": 50, "includeDomains": ["example.org"]}
    assert seen["headers"]["Authorization"] == "Bearer test-key"
    assert results[0].title == "Report"
    assert results[0].published_at == date(2024, 6, 3)
    assert results[0].provider == "langsearch"


def test_langsearch_enabled_only_with_key():
    llm = GPT4oMini(Settings(_env_file=None, openai_api_key="test"))
    assert "langsearch" not in [p.name for p in enabled_providers(Settings(_env_file=None), llm)]
    assert "langsearch" in [
        p.name for p in enabled_providers(Settings(_env_file=None, langsearch_api_key="test"), llm)
    ]
    assert Settings(_env_file=None, LANGSEARCH_API="test").langsearch_api_key is not None


def test_google_provider_uses_installed_google_backend(monkeypatch):
    seen = {}

    class FakeDDGS:
        def __init__(self, timeout):
            seen["timeout"] = timeout

        def text(self, query, **kwargs):
            seen.update(query=query, **kwargs)
            return [{"href": "https://example.org/report", "title": "Report", "body": "Snippet"}]

    monkeypatch.setattr("backgrounder.search_providers.providers.DDGS", FakeDDGS)
    results = GoogleSearchProvider(12).search("test query", 3)

    assert seen == {"timeout": 12, "query": "test query", "max_results": 3, "backend": "google"}
    assert results[0].provider == "google_unofficial"


def test_searxng_maps_results_and_enforces_domain_filter(monkeypatch):
    seen = {}

    def get(url, **kwargs):
        seen.update(url=url, **kwargs)
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            json={
                "results": [
                    {"url": "https://notexample.org/report", "title": "Wrong domain"},
                    {
                        "url": "https://news.example.org/report",
                        "title": "Report",
                        "content": "Discovery only",
                        "publishedDate": "2024-06-03T00:00:00Z",
                    },
                ],
                "unresponsive_engines": [],
            },
        )

    monkeypatch.setattr("backgrounder.search_providers.providers.httpx.get", get)
    provider = SearXNGSearchProvider("http://127.0.0.1:8888/", 12)

    results = provider.search("query", 5, ["example.org"])

    assert seen["url"] == "http://127.0.0.1:8888/search"
    assert seen["params"]["format"] == "json"
    assert [r.title for r in results] == ["Report"]
    assert results[0].published_at == date(2024, 6, 3)


def test_searxng_surfaces_all_failed_engines(monkeypatch):
    def get(url, **kwargs):
        return httpx.Response(
            200,
            request=httpx.Request("GET", url),
            json={"results": [], "unresponsive_engines": [["engine", "unavailable"]]},
        )

    monkeypatch.setattr("backgrounder.search_providers.providers.httpx.get", get)
    manager = ProviderManager([SearXNGSearchProvider("http://localhost:8888", 1)])
    results, failures = manager.search(["query"], 5)

    assert not results
    assert "searxng: query" in failures


@pytest.mark.parametrize(
    "url", ["file:///etc", "http://user:pass@localhost", "http://localhost?q=1"]
)
def test_searxng_rejects_invalid_base_urls(url):
    with pytest.raises(ValueError, match="SEARXNG_URL"):
        SearXNGSearchProvider(url, 1)


@pytest.mark.parametrize("status, expected_calls", [(503, 3), (401, 1)])
def test_search_retries_transient_http_errors_only(monkeypatch, status, expected_calls):
    calls = []

    def post(url, **kwargs):
        calls.append(1)
        code = 200 if status == 503 and len(calls) == 3 else status
        return httpx.Response(
            code,
            request=httpx.Request("POST", url),
            json={"data": {"webPages": {"value": []}}},
        )

    monkeypatch.setattr("backgrounder.search_providers.providers.httpx.post", post)
    results, failures = ProviderManager([LangSearchProvider("test", 1)]).search(["query"], 5)

    assert results == []
    assert len(calls) == expected_calls
    assert failures
    if status == 503:
        assert failures["langsearch: query"] == "No results returned."
