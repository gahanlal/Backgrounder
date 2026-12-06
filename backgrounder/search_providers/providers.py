import logging
from datetime import date
from urllib.parse import urlparse, urlsplit

import httpx
from ddgs import DDGS

from backgrounder.config import Settings
from backgrounder.llm import GPT4oMini
from backgrounder.models import SearchResult
from backgrounder.search_providers.base import SearchProvider

logger = logging.getLogger(__name__)


class OpenAIWebSearchProvider(SearchProvider):
    name = "openai_web_search"

    def __init__(self, llm: GPT4oMini):
        self._llm = llm

    def search(
        self, query: str, max_results: int, domains: list[str] | None = None
    ) -> list[SearchResult]:
        matches: list[SearchResult] = []
        for rank, citation in enumerate(self._llm.web_search(query, max_results, domains), start=1):
            url = citation["url"]
            matches.append(
                SearchResult(
                    title=citation["title"],
                    url=url,
                    publisher=urlparse(url).hostname,
                    provider=self.name,
                    query=query,
                    rank=rank,
                )
            )
        return matches


class BraveSearchProvider(SearchProvider):
    name = "brave"
    endpoint = "https://api.search.brave.com/res/v1/web/search"

    def __init__(self, api_key: str, timeout: float):
        self._api_key = api_key
        self._timeout = timeout

    def search(
        self, query: str, max_results: int, domains: list[str] | None = None
    ) -> list[SearchResult]:
        scoped_query = query
        if domains:
            scoped_query += " " + " OR ".join(f"site:{domain}" for domain in domains)
        response = httpx.get(
            self.endpoint,
            params={"q": scoped_query, "count": max_results},
            headers={"X-Subscription-Token": self._api_key, "Accept": "application/json"},
            timeout=self._timeout,
        )
        response.raise_for_status()
        items = response.json().get("web", {}).get("results", [])
        return [
            SearchResult(
                title=item.get("title") or item["url"],
                url=item["url"],
                snippet=item.get("description", ""),
                publisher=item.get("profile", {}).get("long_name")
                or urlparse(item["url"]).hostname,
                published_at=_parse_date(item.get("page_age")),
                provider=self.name,
                query=query,
                rank=index,
            )
            for index, item in enumerate(items[:max_results], start=1)
            if item.get("url")
        ]


class ExaSearchProvider(SearchProvider):
    name = "exa"
    endpoint = "https://api.exa.ai/search"

    def __init__(self, api_key: str, timeout: float):
        self._api_key = api_key
        self._timeout = timeout

    def search(
        self, query: str, max_results: int, domains: list[str] | None = None
    ) -> list[SearchResult]:
        payload: dict[str, object] = {
            "query": query,
            "numResults": max_results,
            "type": "auto",
            "contents": {"text": {"maxCharacters": 1200}},
        }
        if domains:
            payload["includeDomains"] = domains
        response = httpx.post(
            self.endpoint,
            json=payload,
            headers={"x-api-key": self._api_key},
            timeout=self._timeout,
        )
        response.raise_for_status()
        return [
            SearchResult(
                title=item.get("title") or item["url"],
                url=item["url"],
                snippet=item.get("text", ""),
                publisher=urlparse(item["url"]).hostname,
                published_at=_parse_date(item.get("publishedDate")),
                provider=self.name,
                query=query,
                rank=index,
            )
            for index, item in enumerate(response.json().get("results", []), start=1)
            if item.get("url")
        ]


class LangSearchProvider(SearchProvider):
    name = "langsearch"
    endpoint = "https://api.langsearch.com/v1/web-search"

    def __init__(self, api_key: str, timeout: float):
        self._api_key = api_key
        self._timeout = timeout

    def search(
        self, query: str, max_results: int, domains: list[str] | None = None
    ) -> list[SearchResult]:
        if max_results < 1:
            raise ValueError("LangSearch requires at least one result.")
        payload: dict[str, object] = {"query": query, "count": min(max_results, 50)}
        if domains:
            payload["includeDomains"] = domains
        response = httpx.post(
            self.endpoint,
            json=payload,
            headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=self._timeout,
        )
        response.raise_for_status()
        items = response.json()["data"]["webPages"]["value"]
        return [
            SearchResult(
                title=item.get("name") or item["url"],
                url=item["url"],
                snippet=item.get("snippet") or "",
                publisher=urlparse(item["url"]).hostname,
                published_at=_parse_date(item.get("datePublished")),
                provider=self.name,
                query=query,
                rank=index,
            )
            for index, item in enumerate(items[:max_results], start=1)
        ]


class SearXNGSearchProvider(SearchProvider):
    name = "searxng"

    def __init__(self, base_url: str, timeout: float):
        parsed = urlsplit(base_url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError(
                "SEARXNG_URL must be an HTTP(S) base URL without credentials or query."
            )
        self._endpoint = f"{base_url.rstrip('/')}/search"
        self._timeout = timeout

    def search(
        self, query: str, max_results: int, domains: list[str] | None = None
    ) -> list[SearchResult]:
        if max_results < 1:
            raise ValueError("SearXNG requires at least one result.")
        scoped_query = query
        if domains:
            scoped_query += " (" + " OR ".join(f"site:{domain}" for domain in domains) + ")"
        response = httpx.get(
            self._endpoint,
            params={"q": scoped_query, "format": "json", "categories": "general"},
            timeout=self._timeout,
        )
        response.raise_for_status()
        data = response.json()
        items = data["results"]
        unresponsive = data.get("unresponsive_engines", [])
        if unresponsive:
            logger.warning("SearXNG reported %d unavailable engines.", len(unresponsive))
            if not items:
                raise RuntimeError("SearXNG returned no results and reported unavailable engines.")
        results = []
        for item in items:
            url = item["url"]
            host = (urlparse(url).hostname or "").lower()
            if domains and not any(
                host == domain.lower().rstrip(".")
                or host.endswith("." + domain.lower().rstrip("."))
                for domain in domains
            ):
                continue
            results.append(
                SearchResult(
                    title=item.get("title") or url,
                    url=url,
                    snippet=item.get("content") or "",
                    publisher=host or None,
                    published_at=_parse_date(item.get("publishedDate")),
                    provider=self.name,
                    query=query,
                    rank=len(results) + 1,
                )
            )
            if len(results) >= max_results:
                break
        return results


class DDGSSearchProvider(SearchProvider):
    name = "ddgs_metasearch"
    backend = "auto"

    def __init__(self, timeout: float):
        self._timeout = timeout

    def search(
        self, query: str, max_results: int, domains: list[str] | None = None
    ) -> list[SearchResult]:
        scoped_query = query
        if domains:
            scoped_query += " " + " OR ".join(f"site:{domain}" for domain in domains)
        items = DDGS(timeout=self._timeout).text(
            scoped_query, max_results=max_results, backend=self.backend
        )
        return [
            SearchResult(
                title=item.get("title") or item["href"],
                url=item["href"],
                snippet=item.get("body", ""),
                publisher=urlparse(item["href"]).hostname,
                provider=self.name,
                query=query,
                rank=index,
            )
            for index, item in enumerate(items, start=1)
            if item.get("href")
        ]


class GoogleSearchProvider(DDGSSearchProvider):
    name = "google_unofficial"
    backend = "google"


def enabled_providers(settings: Settings, llm: GPT4oMini) -> list[SearchProvider]:
    timeout = settings.request_timeout_seconds
    providers: list[SearchProvider] = [OpenAIWebSearchProvider(llm)]
    if settings.langsearch_api_key:
        providers.append(
            LangSearchProvider(settings.langsearch_api_key.get_secret_value(), timeout)
        )
    if settings.brave_search_api_key:
        providers.append(
            BraveSearchProvider(settings.brave_search_api_key.get_secret_value(), timeout)
        )
    if settings.exa_api_key:
        providers.append(ExaSearchProvider(settings.exa_api_key.get_secret_value(), timeout))
    if settings.searxng_url:
        providers.append(SearXNGSearchProvider(settings.searxng_url, timeout))
    providers.extend([GoogleSearchProvider(timeout), DDGSSearchProvider(timeout)])
    return providers


def _parse_date(value: object) -> date | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None
