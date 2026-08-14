from langchain_openai import ChatOpenAI

from logiops.config import Settings
from logiops.llm.provider import get_chat_model


def test_get_chat_model_uses_settings():
    settings = Settings(
        _env_file=None,
        openrouter_api_key="test-key",
        openrouter_model="test/model",
        openrouter_base_url="https://example.com/v1",
    )

    model = get_chat_model(settings)

    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "test/model"
