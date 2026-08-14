from __future__ import annotations

from langgraph.graph import END, StateGraph

from logiops.agent.router import decide_tools
from logiops.agent.state import AgentState

SYNTHESIS_PROMPT = """Responde la pregunta del usuario usando únicamente la \
siguiente información. Cita la fuente de cada dato que uses.

Historial de la conversación:
{history_context}

Pregunta: {question}

Información de documentos:
{rag_context}

Información de base de datos:
{sql_context}

Respuesta:"""


def build_orchestrator(llm, rag_tool, sql_tool, escalation_tool, settings):
    def route_node(state: AgentState) -> AgentState:
        tools = decide_tools(llm, state["question"])
        return {**state, "tool_calls": tools}

    def rag_node(state: AgentState) -> AgentState:
        if "rag" not in state["tool_calls"]:
            return state
        try:
            results = rag_tool.query(state["question"])
            low_confidence = not results or max(r.score for r in results) < settings.confidence_threshold
            tool_calls = (
                state["tool_calls"]
                if not low_confidence
                else list(dict.fromkeys([*state["tool_calls"], "escalate"]))
            )
            return {
                **state,
                "rag_results": [{"text": r.text, "source": r.source} for r in results],
                "tool_calls": tool_calls,
            }
        except Exception as exc:
            # Degrade gracefully: a tool failure should not crash the whole graph
            # or surface as an unhandled 500 from the API (see api/main.py).
            return {**state, "rag_results": [], "rag_error": str(exc)}

    def sql_node(state: AgentState) -> AgentState:
        if "sql" not in state["tool_calls"]:
            return state
        try:
            result = sql_tool.run(state["question"])
            return {**state, "sql_result": {"sql": result.sql, "rows": result.rows}}
        except Exception as exc:
            # Degrade gracefully: a tool failure should not crash the whole graph
            # or surface as an unhandled 500 from the API (see api/main.py).
            return {**state, "sql_result": None, "sql_error": str(exc)}

    def escalate_node(state: AgentState) -> AgentState:
        if "escalate" not in state["tool_calls"]:
            return {**state, "escalated": False}
        escalation_tool.escalate(
            reason="tool router marked this question for escalation",
            question=state["question"],
            conversation_id=state["conversation_id"],
        )
        return {**state, "escalated": True}

    def synthesize_node(state: AgentState) -> AgentState:
        rag_context = "\n".join(
            f"[{r['source']}] {r['text']}" for r in state.get("rag_results", [])
        ) or "N/A"
        sql_context = str((state.get("sql_result") or {}).get("rows", [])) or "N/A"
        history_context = "\n".join(
            f"Usuario: {h['question']}\nAgente: {h['answer']}" for h in state.get("history", [])
        ) or "N/A"

        prompt = SYNTHESIS_PROMPT.format(
            question=state["question"],
            rag_context=rag_context,
            sql_context=sql_context,
            history_context=history_context,
        )
        answer = llm.invoke(prompt).content

        sources = [r["source"] for r in state.get("rag_results", [])]
        if state.get("sql_result"):
            sources.append("database")
        if state.get("escalated"):
            answer += "\n\nEste caso fue escalado a un agente humano."

        return {**state, "answer": answer, "sources": sources}

    graph = StateGraph(AgentState)
    graph.add_node("route", route_node)
    graph.add_node("rag", rag_node)
    graph.add_node("sql", sql_node)
    graph.add_node("escalate", escalate_node)
    graph.add_node("synthesize", synthesize_node)

    graph.set_entry_point("route")
    graph.add_edge("route", "rag")
    graph.add_edge("rag", "sql")
    graph.add_edge("sql", "escalate")
    graph.add_edge("escalate", "synthesize")
    graph.add_edge("synthesize", END)

    return graph.compile()
