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

# How far below the top RAG match's score a chunk can be and still be treated
# as relevant enough to show the LLM / cite as a source. This corpus is tiny
# (a handful of chunks per document), so a plain top-k retrieval otherwise
# pulls in a chunk from nearly every document regardless of relevance.
RAG_RELEVANCE_MARGIN = 0.03

# An unscoped SQL query (e.g. "all delayed shipments") can return dozens of
# rows. Dumping all of them into the synthesis prompt bloats it enough to
# noticeably slow down a local model and can derail it into treating the raw
# rows as data to process rather than context to answer from. Cap what's
# shown to the LLM; the full result set is still returned by SqlTool itself.
MAX_SQL_ROWS_IN_CONTEXT = 20

# How many recent turns of conversation history to give the LLM — both for
# final answer synthesis and for scoping a follow-up SQL question (e.g. "y
# qué pasa si se retrasa?" needs to know which carrier/order was just asked
# about).
HISTORY_TURNS_IN_CONTEXT = 5


def _recent_history(state: AgentState) -> list[dict]:
    return state.get("history", [])[-HISTORY_TURNS_IN_CONTEXT:]


def build_orchestrator(llm, rag_tool, sql_tool, escalation_tool, settings):
    def route_node(state: AgentState) -> AgentState:
        try:
            tools = decide_tools(llm, state["question"])
        except Exception as exc:
            # An LLM/network failure here must not crash the whole graph or
            # surface as an unhandled 500 from the API (see api/main.py).
            # Fall back to the same safe default decide_tools uses when it
            # cannot parse a response.
            return {
                **state,
                "tool_calls": ["escalate"],
                "route_error": str(exc),
                "escalation_reason": "router LLM call failed",
            }
        return {**state, "tool_calls": tools}

    def rag_node(state: AgentState) -> AgentState:
        if "rag" not in state.get("tool_calls", []):
            return state
        try:
            results = rag_tool.query(state["question"])
            low_confidence = not results or max(r.score for r in results) < settings.confidence_threshold
            if results:
                top_score = max(r.score for r in results)
                relevant_results = [r for r in results if r.score >= top_score - RAG_RELEVANCE_MARGIN]
            else:
                relevant_results = []
            update = {}
            tool_calls = state.get("tool_calls", [])
            if low_confidence:
                if "escalate" not in tool_calls:
                    # Only claim credit for the escalation if RAG's own low
                    # confidence is what's adding it. If the router already
                    # decided to escalate (e.g. "rag, escalate"), don't
                    # overwrite its (possibly very different) reason.
                    update["escalation_reason"] = "low RAG confidence"
                tool_calls = list(dict.fromkeys([*tool_calls, "escalate"]))
            return {
                **state,
                "rag_results": [{"text": r.text, "source": r.source} for r in relevant_results],
                "tool_calls": tool_calls,
                **update,
            }
        except Exception as exc:
            # Degrade gracefully: a tool failure should not crash the whole graph
            # or surface as an unhandled 500 from the API (see api/main.py).
            return {**state, "rag_results": [], "rag_error": str(exc)}

    def sql_node(state: AgentState) -> AgentState:
        if "sql" not in state.get("tool_calls", []):
            return state
        try:
            result = sql_tool.run(state["question"], history=_recent_history(state))
            return {**state, "sql_result": {"sql": result.sql, "rows": result.rows}}
        except Exception as exc:
            # Degrade gracefully: a tool failure should not crash the whole graph
            # or surface as an unhandled 500 from the API (see api/main.py).
            return {**state, "sql_result": None, "sql_error": str(exc)}

    def escalate_node(state: AgentState) -> AgentState:
        if "escalate" not in state.get("tool_calls", []):
            return {**state, "escalated": False}
        escalation_tool.escalate(
            reason=state.get("escalation_reason", "tool router marked this question for escalation"),
            question=state["question"],
            conversation_id=state["conversation_id"],
        )
        return {**state, "escalated": True}

    def synthesize_node(state: AgentState) -> AgentState:
        rag_error = state.get("rag_error")
        sql_error = state.get("sql_error")

        if state.get("rag_results"):
            rag_context = "\n".join(
                f"[{r['source']}] {r['text']}" for r in state["rag_results"]
            )
        elif rag_error:
            rag_context = f"Error al consultar documentos: {rag_error}"
        else:
            rag_context = "N/A"

        sql_result = state.get("sql_result")
        if sql_result:
            rows = sql_result.get("rows", [])
            if len(rows) > MAX_SQL_ROWS_IN_CONTEXT:
                shown_rows = rows[:MAX_SQL_ROWS_IN_CONTEXT]
                truncation_note = (
                    f"\n(Mostrando {MAX_SQL_ROWS_IN_CONTEXT} de {len(rows)} filas "
                    "devueltas; hay más filas de las que se muestran aquí.)"
                )
            else:
                shown_rows = rows
                truncation_note = ""
            sql_context = (
                f"SQL ejecutado: {sql_result.get('sql', '')}\n"
                f"Resultados: {shown_rows}{truncation_note}"
            )
        elif sql_error:
            sql_context = f"Error al consultar base de datos: {sql_error}"
        else:
            sql_context = "N/A"

        history_context = "\n".join(
            f"Usuario: {h['question']}\nAgente: {h['answer']}" for h in _recent_history(state)
        ) or "N/A"

        sources = [r["source"] for r in state.get("rag_results", [])]
        if state.get("sql_result") and state["sql_result"].get("rows"):
            sources.append("database")
        # Multiple RAG chunks commonly come from the same source file; collapse
        # duplicates while preserving first-seen order for display.
        sources = list(dict.fromkeys(sources))

        prompt = SYNTHESIS_PROMPT.format(
            question=state["question"],
            rag_context=rag_context,
            sql_context=sql_context,
            history_context=history_context,
        )
        try:
            answer = llm.invoke(prompt).content
        except Exception as exc:
            # An LLM/network failure here must not crash the whole graph or
            # surface as an unhandled 500 from the API (see api/main.py).
            answer = (
                "No se pudo generar una respuesta debido a un error del "
                "proveedor de IA. Por favor intenta de nuevo."
            )
            if state.get("escalated"):
                answer += "\n\nEste caso fue escalado a un agente humano."
            return {**state, "answer": answer, "sources": sources, "synthesis_error": str(exc)}

        if state.get("escalated"):
            answer += "\n\nEste caso fue escalado a un agente humano."

        model_used = getattr(llm, "last_model_used", None)
        return {**state, "answer": answer, "sources": sources, "model_used": model_used}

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
