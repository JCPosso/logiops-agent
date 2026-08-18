from logiops.agent.orchestrator import build_orchestrator
from logiops.config import Settings


def make_settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


class FakeLLM:
    def __init__(self, responses: list[str], fail_at: int | None = None, fail_message: str = "LLM provider error"):
        self._responses = list(responses)
        self.prompts = []
        self._fail_at = fail_at
        self._fail_message = fail_message
        self._call_count = 0
        self.last_model_used = "Fake Model"

    def invoke(self, prompt: str):
        self._call_count += 1
        self.prompts.append(prompt)
        if self._fail_at is not None and self._call_count == self._fail_at:
            raise RuntimeError(self._fail_message)

        class Response:
            content = self._responses.pop(0)

        return Response()


class FakeRagTool:
    def __init__(self, score: float = 0.9):
        self._score = score
        self.calls = 0

    def query(self, question, k=3):
        self.calls += 1
        score = self._score

        class Result:
            text = "TransAndes entrega en 24 horas."
            source = "sla.md"

        Result.score = score
        return [Result()]


class FakeSqlTool:
    def __init__(self):
        self.calls = 0
        self.history_seen = None

    def run(self, question, history=None):
        self.calls += 1
        self.history_seen = history

        class Result:
            sql = "SELECT estado FROM shipments WHERE order_id = 4521"
            rows = [{"estado": "retrasado"}]

        return Result()


class FakeSqlToolManyRows:
    def __init__(self, num_rows: int):
        self._num_rows = num_rows
        self.calls = 0

    def run(self, question, history=None):
        self.calls += 1

        class Result:
            sql = "SELECT * FROM shipments WHERE estado = 'retrasado'"
            rows = [{"id": i} for i in range(self._num_rows)]

        return Result()


class FailingSqlTool:
    def run(self, question, history=None):
        raise RuntimeError("database is unreachable")


class FakeRagToolDuplicateSource:
    def __init__(self):
        self.calls = 0

    def query(self, question, k=3):
        self.calls += 1

        class Result:
            text = "TransAndes entrega en 24 horas."
            source = "sla_transportistas.md"
            score = 0.9

        return [Result(), Result(), Result()]


class FakeSqlToolEmptyRows:
    def __init__(self):
        self.calls = 0

    def run(self, question, history=None):
        self.calls += 1

        class Result:
            sql = "SELECT estado FROM shipments WHERE order_id = 9999"
            rows = []

        return Result()


class FakeRagToolMixedRelevance:
    """Returns one clearly-relevant chunk and two much weaker ones, mimicking
    a tiny corpus where top-k retrieval pulls in unrelated documents."""

    def __init__(self):
        self.calls = 0

    def query(self, question, k=3):
        self.calls += 1

        class Strong:
            text = "Plazo de devolución: 15 días."
            source = "politicas_devolucion.md"
            score = 0.54

        class Weak1:
            text = "TransAndes entrega en 24 horas."
            source = "sla_transportistas.md"
            score = 0.49

        class Weak2:
            text = "Notificar al cliente en menos de 4 horas."
            source = "manual_excepciones.md"
            score = 0.485

        return [Strong(), Weak1(), Weak2()]


class FakeEscalationTool:
    def __init__(self):
        self.calls = []

    def escalate(self, reason, question, conversation_id):
        self.calls.append((reason, question, conversation_id))


def test_orchestrator_combines_rag_and_sql():
    llm = FakeLLM(responses=["rag, sql", "El pedido 4521 está retrasado según [sla.md]."])
    agent = build_orchestrator(llm, FakeRagTool(), FakeSqlTool(), FakeEscalationTool(), make_settings())

    result = agent.invoke(
        {"conversation_id": "conv-1", "question": "¿Por qué está retrasado el pedido 4521?", "history": []}
    )

    assert "retrasado" in result["answer"]
    assert "sla.md" in result["sources"]
    assert "database" in result["sources"]


def test_orchestrator_escalates_when_router_says_so():
    llm = FakeLLM(responses=["escalate", "Tu caso fue registrado."])
    escalation_tool = FakeEscalationTool()
    rag_tool = FakeRagTool()
    sql_tool = FakeSqlTool()
    agent = build_orchestrator(llm, rag_tool, sql_tool, escalation_tool, make_settings())

    result = agent.invoke(
        {"conversation_id": "conv-2", "question": "Quiero un reembolso ya", "history": []}
    )

    assert result["escalated"] is True
    assert len(escalation_tool.calls) == 1
    assert "escalado a un agente humano" in result["answer"]
    assert escalation_tool.calls[0][0] == "tool router marked this question for escalation"
    assert rag_tool.calls == 0
    assert sql_tool.calls == 0


def test_orchestrator_includes_history_in_synthesis_prompt():
    llm = FakeLLM(responses=["sql", "El pedido sigue retrasado."])
    agent = build_orchestrator(llm, FakeRagTool(), FakeSqlTool(), FakeEscalationTool(), make_settings())

    history = [{"question": "¿Dónde está el pedido 4521?", "answer": "Está en tránsito."}]
    result = agent.invoke(
        {"conversation_id": "conv-3", "question": "¿Y ahora qué estado tiene?", "history": history}
    )

    synthesis_prompt = llm.prompts[-1]
    assert "Está en tránsito." in synthesis_prompt


def test_orchestrator_escalates_on_low_rag_confidence():
    llm = FakeLLM(responses=["rag", "No estoy seguro, pero esto es lo que encontré."])
    escalation_tool = FakeEscalationTool()
    low_confidence_rag = FakeRagTool(score=0.1)
    agent = build_orchestrator(
        llm, low_confidence_rag, FakeSqlTool(), escalation_tool, make_settings(confidence_threshold=0.55)
    )

    result = agent.invoke(
        {"conversation_id": "conv-4", "question": "¿Cuál es el protocolo ante un caso raro?", "history": []}
    )

    assert result["escalated"] is True
    assert len(escalation_tool.calls) == 1
    assert escalation_tool.calls[0][0] == "low RAG confidence"


def test_orchestrator_survives_sql_tool_failure():
    llm = FakeLLM(responses=["sql", "Aquí está la respuesta a pesar del error."])
    agent = build_orchestrator(llm, FakeRagTool(), FailingSqlTool(), FakeEscalationTool(), make_settings())

    result = agent.invoke(
        {"conversation_id": "conv-5", "question": "¿Cuántos pedidos hay?", "history": []}
    )

    assert result["answer"] == "Aquí está la respuesta a pesar del error."


def test_synthesize_surfaces_sql_error_in_prompt():
    llm = FakeLLM(responses=["sql", "Respuesta a pesar del error."])
    agent = build_orchestrator(llm, FakeRagTool(), FailingSqlTool(), FakeEscalationTool(), make_settings())

    agent.invoke({"conversation_id": "conv-6", "question": "¿Cuántos pedidos hay?", "history": []})

    synthesis_prompt = llm.prompts[-1]
    assert "Error al consultar base de datos: database is unreachable" in synthesis_prompt
    assert "N/A" not in synthesis_prompt.split("Información de base de datos:")[1]


def test_orchestrator_survives_route_llm_failure():
    llm = FakeLLM(responses=["Tu caso fue registrado."], fail_at=1)
    escalation_tool = FakeEscalationTool()
    agent = build_orchestrator(llm, FakeRagTool(), FakeSqlTool(), escalation_tool, make_settings())

    result = agent.invoke(
        {"conversation_id": "conv-7", "question": "¿Qué pasó con mi pedido?", "history": []}
    )

    assert result["tool_calls"] == ["escalate"]
    assert result["route_error"] == "LLM provider error"
    assert result["escalated"] is True
    assert len(escalation_tool.calls) == 1
    assert result["escalation_reason"] == "router LLM call failed"
    assert escalation_tool.calls[0][0] == "router LLM call failed"


def test_orchestrator_survives_synthesize_llm_failure():
    llm = FakeLLM(responses=["sql"], fail_at=2)
    agent = build_orchestrator(llm, FakeRagTool(), FakeSqlTool(), FakeEscalationTool(), make_settings())

    result = agent.invoke(
        {"conversation_id": "conv-8", "question": "¿Cuántos pedidos hay?", "history": []}
    )

    assert result["answer"]
    assert "error" in result["answer"].lower()
    assert result["synthesis_error"] == "LLM provider error"
    assert result["sources"] == ["database"]


def test_orchestrator_caps_history_to_last_five_turns():
    llm = FakeLLM(responses=["sql", "Respuesta final."])
    agent = build_orchestrator(llm, FakeRagTool(), FakeSqlTool(), FakeEscalationTool(), make_settings())

    history = [
        {"question": f"pregunta antigua {i}", "answer": f"respuesta antigua {i}"} for i in range(8)
    ]
    result = agent.invoke(
        {"conversation_id": "conv-9", "question": "¿Y ahora qué estado tiene?", "history": history}
    )

    synthesis_prompt = llm.prompts[-1]
    assert "pregunta antigua 7" in synthesis_prompt
    assert "pregunta antigua 3" in synthesis_prompt
    assert "pregunta antigua 2" not in synthesis_prompt
    assert result["answer"] == "Respuesta final."


def test_low_rag_confidence_does_not_override_router_escalation_reason():
    llm = FakeLLM(responses=["rag, escalate", "Resultado con baja confianza."])
    escalation_tool = FakeEscalationTool()
    low_confidence_rag = FakeRagTool(score=0.1)
    agent = build_orchestrator(
        llm, low_confidence_rag, FakeSqlTool(), escalation_tool, make_settings(confidence_threshold=0.55)
    )

    result = agent.invoke(
        {"conversation_id": "conv-10", "question": "Quiero un reembolso urgente", "history": []}
    )

    assert result["escalated"] is True
    assert len(escalation_tool.calls) == 1
    # The router already chose to escalate independently of RAG's low
    # confidence; low confidence must not claim credit for (or mask) that
    # decision's reason.
    assert escalation_tool.calls[0][0] != "low RAG confidence"
    assert escalation_tool.calls[0][0] == "tool router marked this question for escalation"


def test_escalation_notice_preserved_when_synthesis_fails_after_escalation():
    llm = FakeLLM(responses=["escalate"], fail_at=2)
    escalation_tool = FakeEscalationTool()
    agent = build_orchestrator(llm, FakeRagTool(), FakeSqlTool(), escalation_tool, make_settings())

    result = agent.invoke(
        {"conversation_id": "conv-11", "question": "Quiero un reembolso ya", "history": []}
    )

    assert result["escalated"] is True
    assert len(escalation_tool.calls) == 1
    assert result["synthesis_error"] == "LLM provider error"
    assert "escalado a un agente humano" in result["answer"]


def test_orchestrator_deduplicates_sources_from_repeated_rag_chunks():
    llm = FakeLLM(responses=["rag", "Respuesta con fuentes duplicadas."])
    agent = build_orchestrator(
        llm, FakeRagToolDuplicateSource(), FakeSqlTool(), FakeEscalationTool(), make_settings()
    )

    result = agent.invoke(
        {"conversation_id": "conv-12", "question": "¿Cuál es el SLA de TransAndes?", "history": []}
    )

    assert result["sources"].count("sla_transportistas.md") == 1


def test_orchestrator_excludes_database_source_when_sql_returns_no_rows():
    llm = FakeLLM(responses=["sql", "No se encontraron resultados."])
    agent = build_orchestrator(
        llm, FakeRagTool(), FakeSqlToolEmptyRows(), FakeEscalationTool(), make_settings()
    )

    result = agent.invoke(
        {"conversation_id": "conv-13", "question": "¿Cuántos pedidos hay del cliente 9999?", "history": []}
    )

    assert "database" not in result["sources"]


def test_synthesize_prompt_includes_generated_sql():
    llm = FakeLLM(responses=["sql", "Respuesta con SQL visible."])
    agent = build_orchestrator(llm, FakeRagTool(), FakeSqlTool(), FakeEscalationTool(), make_settings())

    agent.invoke({"conversation_id": "conv-14", "question": "¿Cuántos pedidos hay?", "history": []})

    synthesis_prompt = llm.prompts[-1]
    assert "SELECT estado FROM shipments WHERE order_id = 4521" in synthesis_prompt


def test_rag_node_excludes_chunks_far_below_top_relevance_score():
    llm = FakeLLM(responses=["rag", "Respuesta usando solo el chunk relevante."])
    agent = build_orchestrator(
        llm, FakeRagToolMixedRelevance(), FakeSqlTool(), FakeEscalationTool(), make_settings()
    )

    result = agent.invoke(
        {
            "conversation_id": "conv-15",
            "question": "¿Cuántos días tengo para devolver un producto de electrónica?",
            "history": [],
        }
    )

    assert result["sources"] == ["politicas_devolucion.md"]
    synthesis_prompt = llm.prompts[-1]
    assert "sla_transportistas.md" not in synthesis_prompt
    assert "manual_excepciones.md" not in synthesis_prompt


def test_orchestrator_reports_which_model_answered():
    llm = FakeLLM(responses=["sql", "Respuesta final."])
    agent = build_orchestrator(llm, FakeRagTool(), FakeSqlTool(), FakeEscalationTool(), make_settings())

    result = agent.invoke(
        {"conversation_id": "conv-16", "question": "¿Cuántos pedidos hay?", "history": []}
    )

    assert result["model_used"] == "Fake Model"


def test_orchestrator_model_used_is_none_when_llm_has_no_tracking():
    class UntrackedLLM:
        def __init__(self):
            self._responses = ["sql", "Respuesta sin tracking."]

        def invoke(self, prompt):
            class Response:
                content = self._responses.pop(0)

            return Response()

    llm = UntrackedLLM()
    agent = build_orchestrator(llm, FakeRagTool(), FakeSqlTool(), FakeEscalationTool(), make_settings())

    result = agent.invoke(
        {"conversation_id": "conv-17", "question": "¿Cuántos pedidos hay?", "history": []}
    )

    assert result["model_used"] is None


def test_sql_node_passes_recent_history_to_sql_tool():
    llm = FakeLLM(responses=["sql", "Respuesta final."])
    sql_tool = FakeSqlTool()
    agent = build_orchestrator(llm, FakeRagTool(), sql_tool, FakeEscalationTool(), make_settings())

    history = [{"question": "¿Cuál es el SLA de TransAndes?", "answer": "24 horas."}]
    agent.invoke(
        {
            "conversation_id": "conv-18",
            "question": "¿y qué pasa si se retrasa?",
            "history": history,
        }
    )

    assert sql_tool.history_seen == history


def test_synthesize_truncates_large_sql_result_sets():
    llm = FakeLLM(responses=["sql", "Hay varios envíos retrasados."])
    agent = build_orchestrator(
        llm, FakeRagTool(), FakeSqlToolManyRows(num_rows=90), FakeEscalationTool(), make_settings()
    )

    agent.invoke(
        {"conversation_id": "conv-19", "question": "¿qué pedidos están retrasados?", "history": []}
    )

    synthesis_prompt = llm.prompts[-1]
    assert "'id': 19" in synthesis_prompt  # row 20 (0-indexed 19) is the last kept row
    assert "'id': 20" not in synthesis_prompt  # row 21 is truncated
    assert "Mostrando 20 de 90 filas" in synthesis_prompt
