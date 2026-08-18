# src/logiops/api/main.py
from __future__ import annotations

import uuid
from collections import deque
from functools import lru_cache

from fastapi import Depends, FastAPI
from pydantic import BaseModel

from logiops.agent.orchestrator import build_orchestrator
from logiops.config import get_settings
from logiops.db.loader import get_engine
from logiops.llm.provider import get_chat_model
from logiops.tools.escalation_tool import EscalationTool
from logiops.tools.rag_tool import RagTool
from logiops.tools.sql_tool import SqlTool

app = FastAPI(title="LogiOps Agent")

MAX_TURNS_PER_CONVERSATION = 20

# Caps memory/prompt growth for a single very long conversation. This does NOT
# bound the number of distinct conversations tracked in this dict, which is
# left unbounded (acceptable for a single-user demo).
_conversations: dict[str, deque] = {}


class ChatRequest(BaseModel):
    conversation_id: str | None = None
    question: str


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    sources: list[str]
    model_used: str | None = None


@lru_cache
def get_agent():
    # Tool-level exceptions (SQL validation errors, DB errors, network errors) are
    # caught inside the orchestrator's rag_node/sql_node and degrade gracefully into
    # rag_error/sql_error state fields instead of propagating here as an unhandled
    # 500, so this endpoint deliberately does not wrap the call in a broad
    # try/except (that would also swallow genuinely unexpected bugs).
    settings = get_settings()
    llm = get_chat_model(settings)
    rag_tool = RagTool(persist_dir=settings.chroma_persist_dir)
    sql_tool = SqlTool(engine=get_engine(settings.database_url), llm=llm)
    escalation_tool = EscalationTool(log_path=settings.escalation_log_path)
    return build_orchestrator(llm, rag_tool, sql_tool, escalation_tool, settings)


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, agent=Depends(get_agent)) -> ChatResponse:
    conversation_id = request.conversation_id or str(uuid.uuid4())
    # Copy the stored history before passing it downstream: the same deque object
    # backs `_conversations[conversation_id]`, and appending to it below would
    # otherwise retroactively mutate the history already handed to the agent.
    history = list(_conversations.get(conversation_id, deque(maxlen=MAX_TURNS_PER_CONVERSATION)))

    result = agent.invoke(
        {"conversation_id": conversation_id, "question": request.question, "history": history}
    )

    _conversations.setdefault(
        conversation_id, deque(maxlen=MAX_TURNS_PER_CONVERSATION)
    ).append({"question": request.question, "answer": result["answer"]})

    return ChatResponse(
        conversation_id=conversation_id,
        answer=result["answer"],
        sources=result.get("sources", []),
        model_used=result.get("model_used"),
    )
