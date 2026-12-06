import logging
import re
from abc import ABC, abstractmethod
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx
from ddgs.exceptions import RatelimitException, TimeoutException
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from backgrounder.models import SearchResult

logger = logging.getLogger(__name__)
TRACKING_PARAMETERS = re.compile(r"^(utm_.+|fbclid|gclid|ref)$", re.IGNORECASE)


def is_transient_search_error(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TransportError, RatelimitException, TimeoutException)):
        return True
    return isinstance(exc, httpx.HTTPStatusError) and (
        exc.response.status_code == 429 or 500 <= exc.response.status_code < 600
    )


@retry(
    retry=retry_if_exception(is_transient_search_error),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.25, max=1),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
def _search_with_retry(
    provider: "SearchProvider", query: str, max_results: int, domains: list[str] | None
) -> list[SearchResult]:
    return provider.search(query, max_results, domains)


def normalize_url(url: str) -> str:
    parts = urlsplit(url.strip())
    query = urlencode(
        [
            (key, value)
            for key, value in parse_qsl(parts.query, keep_blank_values=True)
            if not TRACKING_PARAMETERS.match(key)
        ]
    )
    return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path, query, ""))


def merge_search_results(results: list[SearchResult]) -> list[SearchResult]:
    deduplicated: dict[str, SearchResult] = {}
    for result in results:
        key = normalize_url(str(result.canonical_url or result.url))
        queries = [result.query, *result.matched_queries]
        if key not in deduplicated:
            deduplicated[key] = result.model_copy(
                update={"matched_queries": list(dict.fromkeys(queries))}
            )
        else:
            existing = deduplicated[key]
            for query in queries:
                if query not in existing.matched_queries:
                    existing.matched_queries.append(query)
    return list(deduplicated.values())


class SearchProvider(ABC):
    name: str

    @abstractmethod
    def search(
        self, query: str, max_results: int, domains: list[str] | None = None
    ) -> list[SearchResult]:
        raise NotImplementedError


class ProviderManager:
    def __init__(self, providers: list[SearchProvider], max_workers: int = 5):
        self._providers = providers
        self._max_workers = max_workers

    def search(
        self,
        queries: list[str],
        max_results_per_provider: int,
        domains: list[str] | None = None,
    ) -> tuple[list[SearchResult], dict[str, str]]:
        if max_results_per_provider < 1:
            raise ValueError("At least one search result must be requested.")
        unique_queries = list(dict.fromkeys(q.strip() for q in queries if q.strip()))

        def search_query(query: str) -> tuple[list[SearchResult], dict[str, str]]:
            failures: dict[str, str] = {}
            for provider in self._providers:
                try:
                    results = _search_with_retry(provider, query, max_results_per_provider, domains)
                except Exception as exc:
                    logger.warning(
                        "Search provider request failed",
                        extra={"provider": provider.name, "query": query, "error": str(exc)},
                    )
                    failures[f"{provider.name}: {query}"] = str(exc)
                    continue
                if results:
                    return results, failures
                logger.warning(
                    "Search provider returned no results",
                    extra={"provider": provider.name, "query": query},
                )
                failures[f"{provider.name}: {query}"] = "No results returned."
            return [], failures

        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            outcomes = list(executor.map(search_query, unique_queries))
        failures = {
            key: value for _, query_failures in outcomes for key, value in query_failures.items()
        }
        results = [
            (index, position, query, result)
            for index, (query, (query_results, _)) in enumerate(
                zip(unique_queries, outcomes, strict=True)
            )
            for position, result in enumerate(query_results)
        ]
        ordered = [
            result.model_copy(update={"matched_queries": [query, *result.matched_queries]})
            for _, _, query, result in sorted(
                results, key=lambda item: (item[3].rank or 10**6, item[0], item[1])
            )
        ]
        return merge_search_results(ordered), failures
