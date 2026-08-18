from __future__ import annotations

from openai import APIConnectionError, NotFoundError, RateLimitError

from langchain_openai import ChatOpenAI

from logiops.config import Settings


class FallbackChatModel:
    """Wraps a primary and fallback ChatOpenAI, retrying on the fallback when the
    primary model is unreachable (e.g. Ollama not running), has rotated out of
    the free tier, or is temporarily rate-limited. Tracks which one actually
    answered the last call via `last_model_used`."""

    def __init__(self, primary: ChatOpenAI, fallback: ChatOpenAI, primary_label: str, fallback_label: str):
        self._primary = primary
        self._fallback = fallback
        self._primary_label = primary_label
        self._fallback_label = fallback_label
        self.last_model_used: str | None = None

    def invoke(self, prompt: str):
        try:
            result = self._primary.invoke(prompt)
            self.last_model_used = self._primary_label
            return result
        except (NotFoundError, RateLimitError, APIConnectionError):
            result = self._fallback.invoke(prompt)
            self.last_model_used = self._fallback_label
            return result


def get_chat_model(settings: Settings) -> FallbackChatModel:
    ollama = ChatOpenAI(
        model=settings.ollama_model,
        api_key="ollama",  # unused by Ollama, but ChatOpenAI requires a value
        base_url=settings.ollama_base_url,
        temperature=0,
    )
    openrouter = ChatOpenAI(
        model=settings.openrouter_model,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        temperature=0,
    )
    openrouter_fallback = ChatOpenAI(
        model=settings.openrouter_fallback_model,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        temperature=0,
    )

    ollama_label = f"Ollama ({settings.ollama_model})"
    openrouter_label = f"OpenRouter ({settings.openrouter_model})"
    openrouter_fallback_label = f"OpenRouter ({settings.openrouter_fallback_model})"

    if settings.llm_provider == "ollama":
        return FallbackChatModel(ollama, openrouter, ollama_label, openrouter_label)
    return FallbackChatModel(openrouter, openrouter_fallback, openrouter_label, openrouter_fallback_label)
