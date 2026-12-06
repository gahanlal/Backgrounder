import logging
from types import SimpleNamespace

import httpx
import pymupdf
import pytest

from backgrounder.config import Settings
from backgrounder.models import SearchResult
from backgrounder.retrieval import SourceRetriever
from backgrounder.search_providers.base import normalize_url


def test_normalize_url_removes_tracking_parameters_and_fragment() -> None:
    normalized = normalize_url("HTTPS://Example.com/story?utm_source=news&id=4#top")

    assert normalized == "https://example.com/story?id=4"


def test_retriever_does_not_fetch_disallowed_source(monkeypatch) -> None:
    retriever = SourceRetriever(Settings(_env_file=None))
    monkeypatch.setattr(retriever, "_allowed_by_robots", lambda _url: False)
    result = SearchResult(
        title="Example",
        url="https://example.com/story",
        provider="test",
        query="example",
    )

    source = retriever.retrieve(result)

    assert source.id == result.id
    assert source.passages == []
    assert source.retrieval_error == "Retrieval disallowed by the website's robots.txt policy."


def test_http_rejection_reports_status_and_host_only_in_debug_logs(monkeypatch, caplog):
    retriever = SourceRetriever(Settings(_env_file=None))
    monkeypatch.setattr(retriever, "_allowed_by_robots", lambda _url: True)
    monkeypatch.setattr(
        "backgrounder.retrieval.httpx.get",
        lambda url, **kwargs: httpx.Response(403, request=httpx.Request("GET", url)),
    )
    result = SearchResult(
        title="Example",
        url="https://example.com/report?token=private-value",
        provider="test",
        query="example",
    )
    with caplog.at_level(logging.INFO, logger="backgrounder.retrieval"):
        source = retriever.retrieve(result)
    assert source.retrieval_error == "Source returned HTTP 403."
    assert "Source retrieval rejected" not in caplog.text
    with caplog.at_level(logging.DEBUG, logger="backgrounder.retrieval"):
        source = retriever.retrieve(result)
    assert "example.com" in caplog.text
    assert "HTTP 403" in caplog.text
    assert "private-value" not in caplog.text


def test_unavailable_robots_policy_reports_http_status_without_info_log(monkeypatch, caplog):
    retriever = SourceRetriever(Settings(_env_file=None))
    monkeypatch.setattr(
        "backgrounder.retrieval.httpx.get",
        lambda url, **kwargs: httpx.Response(403, request=httpx.Request("GET", url)),
    )
    result = SearchResult(
        title="Example", url="https://example.com/report", provider="test", query="example"
    )
    with caplog.at_level(logging.INFO, logger="backgrounder.retrieval"):
        source = retriever.retrieve(result)
    assert source.retrieval_error == "Could not verify robots.txt access policy: HTTP 403."
    assert "Source retrieval stopped" not in caplog.text
    assert "example.com" not in caplog.text


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        ("[SSL: CERTIFICATE_VERIFY_FAILED] hostname mismatch", "TLS certificate validation failed"),
        ("[Errno 11001] getaddrinfo failed", "DNS resolution failed"),
    ],
)
def test_robots_connection_errors_report_safe_category(monkeypatch, error, reason):
    retriever = SourceRetriever(Settings(_env_file=None))

    def fail(_url):
        raise httpx.ConnectError(error + " private-query-value")

    monkeypatch.setattr(retriever, "_allowed_by_robots", fail)
    result = SearchResult(
        title="Example", url="https://example.com/report", provider="test", query="example"
    )
    source = retriever.retrieve(result)
    assert reason in source.retrieval_error
    assert "private-query-value" not in source.retrieval_error


def test_access_challenge_is_not_used_as_evidence(monkeypatch):
    retriever = SourceRetriever(Settings(_env_file=None))
    monkeypatch.setattr(retriever, "_allowed_by_robots", lambda _url: True)
    response = httpx.Response(
        200,
        text="<html><title>Checking your browser...</title><p>Please wait.</p></html>",
        request=httpx.Request("GET", "https://example.com/report"),
    )
    monkeypatch.setattr("backgrounder.retrieval.httpx.get", lambda *args, **kwargs: response)
    result = SearchResult(
        title="Example", url="https://example.com/report", provider="test", query="example"
    )
    source = retriever.retrieve(result)
    assert not source.passages
    assert source.retrieval_error == "Page is an access challenge, not readable source content."


def test_retriever_cites_actual_page_not_its_claimed_canonical_url(monkeypatch) -> None:
    retriever = SourceRetriever(Settings(_env_file=None))
    monkeypatch.setattr(retriever, "_allowed_by_robots", lambda _url: True)
    html = (
        '<link rel="canonical" href="https://unrelated.example/wrong">'
        "<p>The report contains enough descriptive text to be stored as a passage.</p>"
    )
    response = httpx.Response(
        200, text=html, request=httpx.Request("GET", "https://actual.example/final")
    )
    monkeypatch.setattr("backgrounder.retrieval.httpx.get", lambda *args, **kwargs: response)
    result = SearchResult(
        title="Example", url="https://example.com/start", provider="test", query="example"
    )

    source = retriever.retrieve(result)

    assert str(source.result.url) == "https://example.com/start"
    assert str(source.result.canonical_url) == "https://actual.example/final"
    assert source.passages


def test_extraction_preserves_backslashes_without_parsing_serialized_json(monkeypatch) -> None:
    retriever = SourceRetriever(Settings(_env_file=None))
    monkeypatch.setattr(retriever, "_allowed_by_robots", lambda _url: True)
    response = httpx.Response(
        200, text="<html>content</html>", request=httpx.Request("GET", "https://example.com/report")
    )
    monkeypatch.setattr("backgrounder.retrieval.httpx.get", lambda *args, **kwargs: response)
    text = r"A detailed extracted report includes a \q sequence that is not a JSON escape."
    monkeypatch.setattr(
        "backgrounder.retrieval.trafilatura.bare_extraction",
        lambda *args, **kwargs: SimpleNamespace(text=text, title="Report", date=None),
    )
    result = SearchResult(
        title="Example", url="https://example.com/report", provider="test", query="example"
    )
    source = retriever.retrieve(result)
    assert source.passages[0].text == text


def test_pdf_is_extracted_as_text_with_page_provenance(monkeypatch) -> None:
    document = pymupdf.open()
    document.new_page().insert_text(
        (72, 72), "This financial report contains the primary evidence for the annual results."
    )
    pdf_bytes = document.tobytes()
    document.close()
    retriever = SourceRetriever(Settings(_env_file=None))
    monkeypatch.setattr(retriever, "_allowed_by_robots", lambda _url: True)
    response = httpx.Response(
        200,
        content=pdf_bytes,
        headers={"content-type": "application/pdf"},
        request=httpx.Request("GET", "https://example.com/report.pdf"),
    )
    monkeypatch.setattr("backgrounder.retrieval.httpx.get", lambda *args, **kwargs: response)
    result = SearchResult(
        title="Report", url="https://example.com/report.pdf", provider="test", query="example"
    )
    source = retriever.retrieve(result)
    assert source.passages[0].page_number == 1
    assert "primary evidence" in source.passages[0].text
    assert "stream" not in source.passages[0].text


def test_invalid_pdf_is_rejected(monkeypatch) -> None:
    retriever = SourceRetriever(Settings(_env_file=None))
    monkeypatch.setattr(retriever, "_allowed_by_robots", lambda _url: True)
    response = httpx.Response(
        200,
        content=b"%PDF-invalid",
        headers={"content-type": "application/pdf"},
        request=httpx.Request("GET", "https://example.com/report.pdf"),
    )
    monkeypatch.setattr("backgrounder.retrieval.httpx.get", lambda *args, **kwargs: response)
    result = SearchResult(
        title="Report", url="https://example.com/report.pdf", provider="test", query="example"
    )
    source = retriever.retrieve(result)
    assert not source.passages
    assert source.retrieval_error == "PDF could not be extracted."


def test_pdf_retains_relevant_passage_beyond_first_120_blocks():
    document = pymupdf.open()
    for index in range(130):
        page = document.new_page()
        text = (
            "The audited revenue was 120 million dollars during the financial year."
            if index == 124
            else "This page contains introductory discussion of organizational operations."
        )
        page.insert_text((72, 72), text)
    pdf_bytes = document.tobytes()
    document.close()
    retriever = SourceRetriever(Settings(_env_file=None))
    result = SearchResult(
        title="Report",
        url="https://example.com/report.pdf",
        provider="test",
        query="audited revenue",
    )

    source = retriever._extract_pdf(result, pdf_bytes)

    assert len(source.passages) == 120
    assert any(p.page_number == 125 and "revenue" in p.text for p in source.passages)
    assert "120 of 130" in source.retrieval_error


def test_long_paragraph_is_split_so_later_details_can_be_assessed(monkeypatch):
    retriever = SourceRetriever(Settings(_env_file=None))
    monkeypatch.setattr(retriever, "_allowed_by_robots", lambda _url: True)
    response = httpx.Response(
        200, text="<html>content</html>", request=httpx.Request("GET", "https://example.com/report")
    )
    monkeypatch.setattr("backgrounder.retrieval.httpx.get", lambda *args, **kwargs: response)
    text = "Introduction " * 120 + "Audited revenue reached 120 million dollars."
    monkeypatch.setattr(
        "backgrounder.retrieval.trafilatura.bare_extraction",
        lambda *args, **kwargs: SimpleNamespace(text=text, title="Report", date=None),
    )
    result = SearchResult(
        title="Report", url="https://example.com/report", provider="test", query="revenue"
    )

    source = retriever.retrieve(result)

    assert len(source.passages) > 1
    assert all(len(p.text) <= 1000 for p in source.passages)
    assert any("Audited revenue" in p.text for p in source.passages)


def test_retrieval_retries_transient_http_failure(monkeypatch):
    retriever = SourceRetriever(Settings(_env_file=None))
    monkeypatch.setattr(retriever, "_allowed_by_robots", lambda _url: True)
    calls = []

    def get(url, **kwargs):
        calls.append(1)
        status = 503 if len(calls) == 1 else 200
        return httpx.Response(
            status,
            text="<p>This report has enough useful content to produce a retrieved passage.</p>",
            request=httpx.Request("GET", url),
        )

    monkeypatch.setattr("backgrounder.retrieval.httpx.get", get)
    result = SearchResult(
        title="Report", url="https://example.com/report", provider="test", query="report"
    )

    assert retriever.retrieve(result).passages
    assert len(calls) == 2
