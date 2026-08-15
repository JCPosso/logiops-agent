from __future__ import annotations

from openai import NotFoundError, RateLimitError

from langchain_openai import ChatOpenAI

from logiops.config import Settings


class FallbackChatModel:
    """Wraps a primary and fallback ChatOpenAI, retrying on the fallback when the
    primary model has rotated out of the free tier or is temporarily rate-limited."""

    def __init__(self, primary: ChatOpenAI, fallback: ChatOpenAI):
        self._primary = primary
        self._fallback = fallback

    def invoke(self, prompt: str):
        try:
            return self._primary.invoke(prompt)
        except (NotFoundError, RateLimitError):
            return self._fallback.invoke(prompt)


def get_chat_model(settings: Settings) -> FallbackChatModel:
    primary = ChatOpenAI(
        model=settings.openrouter_model,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        temperature=0,
    )
    fallback = ChatOpenAI(
        model=settings.openrouter_fallback_model,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        temperature=0,
    )
    return FallbackChatModel(primary, fallback)
