from logiops.agent.orchestrator import build_orchestrator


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
    def query(self, question, k=3):
        class Result:
            text = "TransAndes entrega en 24 horas."
            source = "sla.md"

        return [Result()]


class FakeSqlTool:
    def run(self, question):
        class Result:
            sql = "SELECT estado FROM shipments WHERE order_id = 4521"
            rows = [{"estado": "retrasado"}]

        return Result()


class FakeEscalationTool:
    def __init__(self):
        self.calls = []

    def escalate(self, reason, question, conversation_id):
        self.calls.append((reason, question, conversation_id))


def test_orchestrator_combines_rag_and_sql():
    llm = FakeLLM(responses=["rag, sql", "El pedido 4521 está retrasado según [sla.md]."])
    agent = build_orchestrator(llm, FakeRagTool(), FakeSqlTool(), FakeEscalationTool())

    result = agent.invoke(
        {"conversation_id": "conv-1", "question": "¿Por qué está retrasado el pedido 4521?", "history": []}
    )

    assert "retrasado" in result["answer"]
    assert "sla.md" in result["sources"]
    assert "database" in result["sources"]


def test_orchestrator_escalates_when_router_says_so():
    llm = FakeLLM(responses=["escalate", "Tu caso fue registrado."])
    escalation_tool = FakeEscalationTool()
    agent = build_orchestrator(llm, FakeRagTool(), FakeSqlTool(), escalation_tool)

    result = agent.invoke(
        {"conversation_id": "conv-2", "question": "Quiero un reembolso ya", "history": []}
    )

    assert result["escalated"] is True
    assert len(escalation_tool.calls) == 1
    assert "escalado a un agente humano" in result["answer"]


def test_orchestrator_includes_history_in_synthesis_prompt():
    llm = FakeLLM(responses=["sql", "El pedido sigue retrasado."])
    agent = build_orchestrator(llm, FakeRagTool(), FakeSqlTool(), FakeEscalationTool())

    history = [{"question": "¿Dónde está el pedido 4521?", "answer": "Está en tránsito."}]
    result = agent.invoke(
        {"conversation_id": "conv-3", "question": "¿Y ahora qué estado tiene?", "history": history}
    )

    synthesis_prompt = llm.prompts[-1]
    assert "Está en tránsito." in synthesis_prompt
