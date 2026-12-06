from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from streamlit import secrets as streamlit_secrets


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openai_api_key: SecretStr | None = None
    database_url: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("DATABASE_URL", "SUPABASE_DB_URL", "CS", "database_url"),
    )
    brave_search_api_key: SecretStr | None = None
    exa_api_key: SecretStr | None = None
    langsearch_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("LANGSEARCH_API_KEY", "LANGSEARCH_API", "langsearch_api_key"),
    )
    searxng_url: str | None = None
    supabase_url: str | None = None
    supabase_key: SecretStr | None = None
    supabase_service_role_key: SecretStr | None = None
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    model: Literal["gpt-4o-mini"] = "gpt-4o-mini"
    request_timeout_seconds: float = 30.0
    max_search_results: int = 8
    max_search_queries: int = 6
    max_sources_to_retrieve: int = 12
    max_gap_search_queries: int = 3
    max_additional_sources: int = 4
    max_research_workers: int = Field(default=3, ge=1, le=5)
    max_structured_output_tokens: int = Field(default=8192, ge=1, le=16384)
    openai_input_cost_per_million: float | None = None
    openai_output_cost_per_million: float | None = None


@lru_cache
def get_settings() -> Settings:
    streamlit_secrets.load_if_toml_exists()
    return Settings()
