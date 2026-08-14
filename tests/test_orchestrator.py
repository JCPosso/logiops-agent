from logiops.agent.orchestrator import build_orchestrator
from logiops.config import Settings


def make_settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


class FakeLLM:
    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.prompts = []

    def invoke(self, prompt: str):
        self.prompts.append(prompt)

        class Response:
            content = self._responses.pop(0)

        return Response()


class FakeRagTool:
    def __init__(self, score: float = 0.9):
        self._score = score

    def query(self, question, k=3):
        score = self._score

        class Result:
            text = "TransAndes entrega en 24 horas."
            source = "sla.md"

        Result.score = score
        return [Result()]


class FakeSqlTool:
    def run(self, question):
        class Result:
            sql = "SELECT estado FROM shipments WHERE order_id = 4521"
            rows = [{"estado": "retrasado"}]

        return Result()


class FailingSqlTool:
    def run(self, question):
        raise RuntimeError("database is unreachable")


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
    agent = build_orchestrator(llm, FakeRagTool(), FakeSqlTool(), escalation_tool, make_settings())

    result = agent.invoke(
        {"conversation_id": "conv-2", "question": "Quiero un reembolso ya", "history": []}
    )

    assert result["escalated"] is True
    assert len(escalation_tool.calls) == 1
    assert "escalado a un agente humano" in result["answer"]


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


def test_orchestrator_survives_sql_tool_failure():
    llm = FakeLLM(responses=["sql", "Aquí está la respuesta a pesar del error."])
    agent = build_orchestrator(llm, FakeRagTool(), FailingSqlTool(), FakeEscalationTool(), make_settings())

    result = agent.invoke(
        {"conversation_id": "conv-5", "question": "¿Cuántos pedidos hay?", "history": []}
    )

    assert result["answer"] == "Aquí está la respuesta a pesar del error."
