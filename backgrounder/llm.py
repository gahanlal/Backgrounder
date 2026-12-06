import logging
from time import perf_counter
from typing import TypeVar

from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from pydantic import BaseModel, ValidationError
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from backgrounder.config import Settings
from backgrounder.search_providers.base import normalize_url

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMConfigurationError(RuntimeError):
    pass


class GPT4oMini:
    """Shared structured-output client; all model requests use the configured single model."""

    def __init__(self, settings: Settings):
        if settings.openai_api_key is None:
            raise LLMConfigurationError("OPENAI_API_KEY is required to run research.")
        self._settings = settings
        self._client = OpenAI(
            api_key=settings.openai_api_key.get_secret_value(),
            timeout=settings.request_timeout_seconds,
            max_retries=0,
        )

    @retry(
        retry=retry_if_exception_type(
            (
                APIConnectionError,
                APITimeoutError,
                InternalServerError,
                RateLimitError,
                ValidationError,
            )
        ),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def structured(self, instructions: str, prompt: str, model_type: type[T]) -> T:
        started = perf_counter()
        response = self._client.responses.parse(
            model=self._settings.model,
            instructions=instructions,
            input=prompt,
            max_output_tokens=self._settings.max_structured_output_tokens,
            text_format=model_type,
        )
        result = response.output_parsed
        if result is None:
            raise ValueError(f"{model_type.__name__} response did not contain structured output.")
        usage = getattr(response, "usage", None)
        logger.info(
            "Structured model request completed",
            extra={
                "model": self._settings.model,
                "model_type": model_type.__name__,
                "duration_ms": round((perf_counter() - started) * 1000),
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
                "estimated_cost_usd": self._estimated_cost(usage),
                "response_id": getattr(response, "id", None),
            },
        )
        return result

    @retry(
        retry=retry_if_exception_type(
            (APIConnectionError, APITimeoutError, InternalServerError, RateLimitError)
        ),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def text(self, instructions: str, prompt: str, max_output_tokens: int = 5000) -> str:
        started = perf_counter()
        response = self._client.responses.create(
            model=self._settings.model,
            instructions=instructions,
            input=prompt,
            max_output_tokens=max_output_tokens,
        )
        text = response.output_text
        if not text:
            raise ValueError("Model response did not contain text.")
        usage = getattr(response, "usage", None)
        logger.info(
            "Text model request completed",
            extra={
                "model": self._settings.model,
                "duration_ms": round((perf_counter() - started) * 1000),
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
                "estimated_cost_usd": self._estimated_cost(usage),
                "response_id": getattr(response, "id", None),
            },
        )
        return text

    @retry(
        retry=retry_if_exception_type(
            (APIConnectionError, APITimeoutError, InternalServerError, RateLimitError)
        ),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    def web_search(
        self, query: str, max_results: int, domains: list[str] | None = None
    ) -> list[dict[str, str]]:
        tool: dict[str, object] = {"type": "web_search"}
        if domains:
            tool["filters"] = {"allowed_domains": domains}
        started = perf_counter()
        response = self._client.responses.create(
            model=self._settings.model,
            tools=[tool],
            include=["web_search_call.action.sources"],
            input=f"Find relevant sources for this research query: {query}",
            max_output_tokens=1200,
        )
        citations: list[dict[str, str]] = []
        seen_urls: set[str] = set()
        for output in response.output:
            for content in getattr(output, "content", []):
                for annotation in getattr(content, "annotations", []):
                    if getattr(annotation, "type", None) == "url_citation":
                        url = getattr(annotation, "url", None)
                        if url and normalize_url(url) not in seen_urls:
                            seen_urls.add(normalize_url(url))
                            citations.append(
                                {
                                    "url": url,
                                    "title": getattr(annotation, "title", None) or url,
                                }
                            )
                            if len(citations) >= max_results:
                                break
                if len(citations) >= max_results:
                    break
            if len(citations) >= max_results:
                break
        if len(citations) < max_results:
            for output in response.output:
                action = getattr(output, "action", None)
                for source in getattr(action, "sources", None) or []:
                    url = getattr(source, "url", None)
                    if url and normalize_url(url) not in seen_urls:
                        seen_urls.add(normalize_url(url))
                        citations.append({"url": url, "title": url})
                        if len(citations) >= max_results:
                            break
                if len(citations) >= max_results:
                    break
        usage = getattr(response, "usage", None)
        logger.info(
            "Hosted web search completed",
            extra={
                "model": self._settings.model,
                "query": query,
                "result_count": len(citations),
                "duration_ms": round((perf_counter() - started) * 1000),
                "input_tokens": getattr(usage, "input_tokens", None),
                "output_tokens": getattr(usage, "output_tokens", None),
                "estimated_cost_usd": self._estimated_cost(usage),
                "response_id": getattr(response, "id", None),
            },
        )
        return citations

    def _estimated_cost(self, usage: object) -> float | None:
        input_rate = self._settings.openai_input_cost_per_million
        output_rate = self._settings.openai_output_cost_per_million
        input_tokens = getattr(usage, "input_tokens", None)
        output_tokens = getattr(usage, "output_tokens", None)
        if (
            input_rate is None
            or output_rate is None
            or input_tokens is None
            or output_tokens is None
        ):
            return None
        return round(
            (input_tokens * input_rate + output_tokens * output_rate) / 1_000_000,
            8,
        )
