import pytest
from streamlit.runtime.secrets import Secrets
from streamlit.runtime.secrets import config as streamlit_config

from backgrounder import config


def test_trusted_source_domains_read_json_hostnames_and_reject_urls(monkeypatch):
    monkeypatch.setenv("TRUSTED_SOURCE_DOMAINS", '["NEWS.EXAMPLE"]')
    assert config.Settings(_env_file=None).trusted_source_domains == ["news.example"]

    monkeypatch.setenv("TRUSTED_SOURCE_DOMAINS", '["https://news.example/story"]')
    with pytest.raises(ValueError, match="hostnames without schemes or paths"):
        config.Settings(_env_file=None)


def test_streamlit_root_secrets_are_loaded_before_settings(monkeypatch, tmp_path):
    secrets_file = tmp_path / "secrets.toml"
    secrets_file.write_text(
        'OPENAI_API_KEY = "streamlit-test-key"\n'
        'LANGSEARCH_API = "streamlit-langsearch-key"\n'
        'CS = "postgresql://test:test@localhost/test"\n',
        encoding="utf-8",
    )
    for key in ("OPENAI_API_KEY", "LANGSEARCH_API", "CS"):
        monkeypatch.setenv(key, "temporary")
    for key in ("LANGSEARCH_API_KEY", "DATABASE_URL", "SUPABASE_DB_URL"):
        monkeypatch.delenv(key, raising=False)
    get_option = streamlit_config.get_option
    monkeypatch.setattr(
        streamlit_config,
        "get_option",
        lambda name: [str(secrets_file)] if name == "secrets.files" else get_option(name),
    )
    monkeypatch.setattr(config, "streamlit_secrets", Secrets())
    config.get_settings.cache_clear()
    try:
        settings = config.get_settings()
        assert settings.openai_api_key.get_secret_value() == "streamlit-test-key"
        assert settings.langsearch_api_key.get_secret_value() == "streamlit-langsearch-key"
        assert settings.database_url.get_secret_value() == "postgresql://test:test@localhost/test"
    finally:
        config.get_settings.cache_clear()


def test_missing_streamlit_secrets_preserves_dotenv(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text("OPENAI_API_KEY=dotenv-test-key\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    get_option = streamlit_config.get_option
    missing_secrets = tmp_path / "missing.toml"
    monkeypatch.setattr(
        streamlit_config,
        "get_option",
        lambda name: [str(missing_secrets)] if name == "secrets.files" else get_option(name),
    )
    monkeypatch.setattr(config, "streamlit_secrets", Secrets())
    config.get_settings.cache_clear()
    try:
        assert config.get_settings().openai_api_key.get_secret_value() == "dotenv-test-key"
    finally:
        config.get_settings.cache_clear()
