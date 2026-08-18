from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    llm_provider: str = "ollama"

    ollama_model: str = "llama3.1:8b"
    ollama_base_url: str = "http://localhost:11434/v1"

    openrouter_api_key: str = ""
    openrouter_model: str = "nvidia/nemotron-nano-9b-v2:free"
    openrouter_fallback_model: str = "openrouter/free"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    database_url: str = "sqlite:///./logiops.db"
    chroma_persist_dir: str = "./data/chroma"
    confidence_threshold: float = 0.45
    escalation_log_path: str = "./data/escalations.jsonl"


def get_settings() -> Settings:
    return Settings()
