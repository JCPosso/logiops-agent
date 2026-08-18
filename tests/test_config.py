from logiops.config import Settings


def test_settings_defaults():
    settings = Settings(_env_file=None)
    assert settings.database_url == "sqlite:///./logiops.db"
    assert settings.confidence_threshold == 0.45
    assert settings.escalation_log_path == "./data/escalations.jsonl"
    assert settings.llm_provider == "ollama"
    assert settings.ollama_model == "llama3.1:8b"
    assert settings.ollama_base_url == "http://localhost:11434/v1"


def test_settings_reads_explicit_values():
    settings = Settings(_env_file=None, openrouter_api_key="test-key")
    assert settings.openrouter_api_key == "test-key"


def test_settings_escalation_log_path_is_configurable():
    settings = Settings(_env_file=None, escalation_log_path="/tmp/custom-escalations.jsonl")
    assert settings.escalation_log_path == "/tmp/custom-escalations.jsonl"
