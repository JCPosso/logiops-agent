from __future__ import annotations

from typing import TypedDict


class AgentState(TypedDict, total=False):
    conversation_id: str
    question: str
    history: list[dict]
    tool_calls: list[str]
    rag_results: list[dict]
    sql_result: dict | None
    escalated: bool
    answer: str
    sources: list[str]
