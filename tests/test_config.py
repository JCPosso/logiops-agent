from logiops.config import Settings


def test_settings_defaults():
    settings = Settings(_env_file=None)
    assert settings.database_url == "sqlite:///./logiops.db"
    assert settings.confidence_threshold == 0.55


def test_settings_reads_explicit_values():
    settings = Settings(_env_file=None, openrouter_api_key="test-key")
    assert settings.openrouter_api_key == "test-key"
