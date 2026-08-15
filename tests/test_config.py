from logiops.config import Settings


def test_settings_defaults():
    settings = Settings(_env_file=None)
    assert settings.database_url == "sqlite:///./logiops.db"
    assert settings.confidence_threshold == 0.55
    assert settings.escalation_log_path == "./data/escalations.jsonl"


def test_settings_reads_explicit_values():
    settings = Settings(_env_file=None, openrouter_api_key="test-key")
    assert settings.openrouter_api_key == "test-key"


def test_settings_escalation_log_path_is_configurable():
    settings = Settings(_env_file=None, escalation_log_path="/tmp/custom-escalations.jsonl")
    assert settings.escalation_log_path == "/tmp/custom-escalations.jsonl"
