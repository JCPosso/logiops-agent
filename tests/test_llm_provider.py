from unittest.mock import MagicMock

from openai import APIConnectionError, NotFoundError, RateLimitError

from logiops.config import Settings
from logiops.llm.provider import FallbackChatModel, get_chat_model


def _fake_response(text: str):
    class Response:
        content = text

    return Response()


def _fake_error(cls):
    if cls is APIConnectionError:
        return cls(request=MagicMock())
    status_code = 404 if cls is NotFoundError else 429
    return cls("boom", response=MagicMock(status_code=status_code), body=None)


def test_get_chat_model_defaults_to_ollama_as_primary():
    settings = Settings(
        _env_file=None,
        ollama_model="test/ollama-model",
        ollama_base_url="http://localhost:11434/v1",
        openrouter_api_key="test-key",
        openrouter_model="test/openrouter-model",
    )

    model = get_chat_model(settings)

    assert isinstance(model, FallbackChatModel)
    assert model._primary.model_name == "test/ollama-model"
    assert model._fallback.model_name == "test/openrouter-model"


def test_get_chat_model_uses_openrouter_when_configured():
    settings = Settings(
        _env_file=None,
        llm_provider="openrouter",
        openrouter_api_key="test-key",
        openrouter_model="test/model",
        openrouter_fallback_model="test/fallback-model",
        openrouter_base_url="https://example.com/v1",
    )

    model = get_chat_model(settings)

    assert isinstance(model, FallbackChatModel)
    assert model._primary.model_name == "test/model"
    assert model._fallback.model_name == "test/fallback-model"


def test_fallback_model_uses_primary_when_it_succeeds():
    primary = MagicMock()
    fallback = MagicMock()
    primary.invoke.return_value = _fake_response("from primary")

    model = FallbackChatModel(primary, fallback)
    result = model.invoke("hello")

    assert result.content == "from primary"
    fallback.invoke.assert_not_called()


def test_fallback_model_retries_on_not_found():
    primary = MagicMock()
    fallback = MagicMock()
    primary.invoke.side_effect = _fake_error(NotFoundError)
    fallback.invoke.return_value = _fake_response("from fallback")

    model = FallbackChatModel(primary, fallback)
    result = model.invoke("hello")

    assert result.content == "from fallback"


def test_fallback_model_retries_on_rate_limit():
    primary = MagicMock()
    fallback = MagicMock()
    primary.invoke.side_effect = _fake_error(RateLimitError)
    fallback.invoke.return_value = _fake_response("from fallback")

    model = FallbackChatModel(primary, fallback)
    result = model.invoke("hello")

    assert result.content == "from fallback"


def test_fallback_model_retries_when_primary_is_unreachable():
    primary = MagicMock()
    fallback = MagicMock()
    primary.invoke.side_effect = _fake_error(APIConnectionError)
    fallback.invoke.return_value = _fake_response("from fallback")

    model = FallbackChatModel(primary, fallback)
    result = model.invoke("hello")

    assert result.content == "from fallback"


def test_fallback_model_propagates_when_both_fail():
    primary = MagicMock()
    fallback = MagicMock()
    primary.invoke.side_effect = _fake_error(NotFoundError)
    fallback.invoke.side_effect = _fake_error(NotFoundError)

    model = FallbackChatModel(primary, fallback)

    try:
        model.invoke("hello")
        assert False, "expected NotFoundError to propagate"
    except NotFoundError:
        pass
