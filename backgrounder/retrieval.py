import hashlib
import logging
import math
import re
import textwrap
import urllib.robotparser
from collections import Counter
from datetime import UTC, date, datetime
from urllib.parse import urlparse

import httpx
import pymupdf
import trafilatura
from bs4 import BeautifulSoup
from playwright.sync_api import Error as PlaywrightError
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from backgrounder.config import Settings
from backgrounder.models import Passage, SearchResult, SourceDocument
from backgrounder.search_providers.base import is_transient_search_error, normalize_url

logger = logging.getLogger(__name__)
USER_AGENT = "EditorialIntelligenceResearch/0.1"
MAX_PDF_BYTES = 20 * 1024 * 1024
MAX_PDF_PAGES = 200
MAX_RETAINED_PASSAGES = 120
PASSAGE_LENGTH = 1000
QUERY_STOP_WORDS = {
    "about",
    "after",
    "and",
    "are",
    "before",
    "between",
    "but",
    "for",
    "from",
    "how",
    "into",
    "its",
    "latest",
    "more",
    "news",
    "not",
    "of",
    "over",
    "recent",
    "report",
    "research",
    "the",
    "their",
    "this",
    "was",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
}


def select_relevant_passages(passages: list[Passage], query: str, limit: int) -> list[Passage]:
    if len(passages) <= limit:
        return list(passages)
    terms = {
        term
        for term in re.findall(r"\w+", query.lower())
        if len(term) >= 3 and term not in QUERY_STOP_WORDS
    }
    matches = [
        set(re.findall(r"\w+", passage.text[:PASSAGE_LENGTH].lower())) & terms
        for passage in passages
    ]
    frequencies = Counter(term for match in matches for term in match)
    if not frequencies:
        return passages[:limit]
    weights = {
        term: math.log((len(passages) + 1) / (frequency + 1)) + 1
        for term, frequency in frequencies.items()
    }
    initial = set(range(min(2, limit)))
    ranked = sorted(
        range(len(passages)),
        key=lambda index: (-sum(weights[term] for term in matches[index]), index),
    )
    selected = initial | set(
        [index for index in ranked if index not in initial][: limit - len(initial)]
    )
    return [passages[index] for index in sorted(selected)]


def _chunks(text: str) -> list[str]:
    return textwrap.wrap(text, width=PASSAGE_LENGTH, break_on_hyphens=False)


@retry(
    retry=retry_if_exception(is_transient_search_error),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.25, max=1),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
def _http_get(url: str, timeout: float) -> httpx.Response:
    response = httpx.get(
        url, follow_redirects=True, timeout=timeout, headers={"User-Agent": USER_AGENT}
    )
    if response.status_code == 429 or response.status_code >= 500:
        response.raise_for_status()
    return response


class SourceRetriever:
    def __init__(self, settings: Settings):
        self._timeout = settings.request_timeout_seconds
        self._cache: dict[str, SourceDocument] = {}

    def retrieve(self, result: SearchResult) -> SourceDocument:
        cache_key = normalize_url(str(result.canonical_url or result.url))
        if cache_key in self._cache:
            return self._cache[cache_key].model_copy(deep=True)
        try:
            allowed = self._allowed_by_robots(str(result.url))
        except httpx.HTTPError as error:
            message = f"Could not verify robots.txt access policy: {error}"
            logger.info(
                "Source retrieval stopped because access policy was unavailable",
                extra={"url": str(result.url), "error": message},
            )
            return SourceDocument(id=result.id, result=result, retrieval_error=message)
        if not allowed:
            return SourceDocument(
                id=result.id,
                result=result,
                retrieval_error="Retrieval disallowed by the website's robots.txt policy.",
            )
        try:
            pdf_data: bytes | None = None
            response = _http_get(str(result.url), self._timeout)
            response.raise_for_status()
            content_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
            if content_type == "application/pdf" or response.content.startswith(b"%PDF-"):
                pdf_data = response.content
                html = ""
            else:
                html = response.text
            retrieved_url = str(response.url)
        except httpx.HTTPStatusError as http_error:
            message = f"Source returned HTTP {http_error.response.status_code}."
            logger.info(
                "Source retrieval rejected",
                extra={"url": str(result.url), "error": message},
            )
            return SourceDocument(id=result.id, result=result, retrieval_error=message)
        except httpx.TransportError as http_error:
            try:
                html, retrieved_url = self._retrieve_with_browser(str(result.url))
            except PlaywrightError as browser_error:
                message = (
                    f"HTTP retrieval failed: {http_error}; "
                    f"browser retrieval failed: {browser_error}"
                )
                logger.info(
                    "Source retrieval failed",
                    extra={"url": str(result.url), "error": message},
                )
                return SourceDocument(id=result.id, result=result, retrieval_error=message)

        if urlparse(retrieved_url).scheme not in {"http", "https"}:
            return SourceDocument(
                id=result.id, result=result, retrieval_error="Retrieved page has an invalid URL."
            )
        result = SearchResult.model_validate(
            {
                **result.model_dump(),
                "canonical_url": retrieved_url,
                "retrieved_at": datetime.now(UTC),
            }
        )
        if pdf_data is not None:
            source = self._extract_pdf(result, pdf_data)
            if source.passages:
                self._cache[cache_key] = source
            return source
        soup = BeautifulSoup(html, "html.parser")

        extracted = trafilatura.bare_extraction(
            html,
            include_comments=False,
            include_tables=True,
            favor_precision=True,
            with_metadata=True,
        )
        text = extracted.text or "" if extracted else ""
        if extracted:
            result_updates = {}
            if extracted.title:
                result_updates["title"] = extracted.title
            published_at = _parse_date(extracted.date)
            if published_at:
                result_updates["published_at"] = published_at
            if result_updates:
                result = SearchResult.model_validate({**result.model_dump(), **result_updates})
        if not text.strip():
            text = soup.get_text("\n", strip=True)
        if not text.strip():
            return SourceDocument(
                id=result.id,
                result=result,
                retrieval_error="No readable page text extracted.",
            )

        paragraphs = [re.sub(r"\s+", " ", part).strip() for part in text.splitlines()]
        passages: list[Passage] = []
        for paragraph in paragraphs:
            if len(paragraph) < 40:
                continue
            for chunk in _chunks(paragraph):
                digest = hashlib.sha256(chunk.encode("utf-8")).hexdigest()
                passages.append(Passage(source_id=result.id, text=chunk, content_hash=digest))

        content = "\n\n".join(passage.text for passage in passages)
        if not content:
            content = text.strip()
        source = SourceDocument(
            id=result.id,
            result=result,
            content=content[:100_000],
            content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            passages=select_relevant_passages(
                passages, " ".join([result.query, *result.matched_queries]), MAX_RETAINED_PASSAGES
            ),
            retrieval_error=(
                f"Only {MAX_RETAINED_PASSAGES} of {len(passages)} extracted passages were retained."
                if len(passages) > MAX_RETAINED_PASSAGES
                else None
            ),
        )
        self._cache[cache_key] = source
        return source

    def _extract_pdf(self, result: SearchResult, data: bytes) -> SourceDocument:
        if len(data) > MAX_PDF_BYTES:
            return SourceDocument(
                id=result.id,
                result=result,
                retrieval_error="PDF exceeds the 20 MB extraction limit.",
            )
        passages: list[Passage] = []
        limitations: list[str] = []
        try:
            with pymupdf.open(stream=data, filetype="pdf") as document:
                if document.needs_pass:
                    return SourceDocument(
                        id=result.id, result=result, retrieval_error="PDF requires a password."
                    )
                page_count = min(len(document), MAX_PDF_PAGES)
                for page_index in range(page_count):
                    page = document.load_page(page_index)
                    for block in page.get_text("blocks", sort=True):
                        text = re.sub(r"\s+", " ", block[4]).strip()
                        if len(text) >= 40:
                            for chunk in _chunks(text):
                                passages.append(
                                    Passage(
                                        source_id=result.id,
                                        text=chunk,
                                        page_number=page_index + 1,
                                        content_hash=hashlib.sha256(
                                            chunk.encode("utf-8")
                                        ).hexdigest(),
                                    )
                                )
                if len(document) > MAX_PDF_PAGES:
                    limitations.append(f"Only the first {MAX_PDF_PAGES} PDF pages were extracted.")
        except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
            logger.warning("PDF extraction failed: %s", error)
            return SourceDocument(
                id=result.id, result=result, retrieval_error="PDF could not be extracted."
            )
        if not passages:
            return SourceDocument(
                id=result.id,
                result=result,
                retrieval_error="No readable PDF text found; scanned pages require OCR.",
            )
        if len(passages) > MAX_RETAINED_PASSAGES:
            limitations.append(
                f"Only {MAX_RETAINED_PASSAGES} of {len(passages)} extracted PDF passages "
                "were retained."
            )
        passages = select_relevant_passages(
            passages, " ".join([result.query, *result.matched_queries]), MAX_RETAINED_PASSAGES
        )
        content = "\n\n".join(passage.text for passage in passages)
        return SourceDocument(
            id=result.id,
            result=result,
            content=content[:100_000],
            content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
            passages=passages,
            retrieval_error=" ".join(limitations) or None,
        )

    def _allowed_by_robots(self, url: str) -> bool:
        parsed = urlparse(url)
        robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
        response = _http_get(robots_url, self._timeout)
        if response.status_code == 404:
            return True
        response.raise_for_status()
        parser = urllib.robotparser.RobotFileParser()
        parser.set_url(robots_url)
        parser.parse(response.text.splitlines())
        return parser.can_fetch(USER_AGENT, url)

    def _retrieve_with_browser(self, url: str) -> tuple[str, str]:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            try:
                page = browser.new_page(user_agent=USER_AGENT)
                try:
                    page.goto(url, wait_until="domcontentloaded", timeout=int(self._timeout * 1000))
                except PlaywrightTimeoutError:
                    pass
                return page.content(), page.url
            finally:
                browser.close()


def _parse_date(value: object) -> date | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None
