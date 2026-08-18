from __future__ import annotations

from typing import TypedDict


class AgentState(TypedDict, total=False):
    conversation_id: str
    question: str
    history: list[dict]
    tool_calls: list[str]
    rag_results: list[dict]
    rag_error: str
    sql_result: dict | None
    sql_error: str
    escalated: bool
    escalation_reason: str
    route_error: str
    synthesis_error: str
    answer: str
    sources: list[str]
    model_used: str | None
