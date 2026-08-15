# tests/test_api.py
import pytest
from fastapi.testclient import TestClient

from logiops.api.main import app, get_agent


class FakeAgent:
    def __init__(self):
        self.received_states = []

    def invoke(self, state):
        self.received_states.append(state)
        return {"answer": "Respuesta de prueba", "sources": ["sla.md", "database"]}


@pytest.fixture
def override_agent():
    def _apply(fake_agent):
        app.dependency_overrides[get_agent] = lambda: fake_agent

    yield _apply
    app.dependency_overrides.clear()


def test_chat_endpoint_returns_answer_and_sources(override_agent):
    fake_agent = FakeAgent()
    override_agent(fake_agent)
    client = TestClient(app)

    response = client.post("/chat", json={"question": "¿Dónde está mi pedido?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Respuesta de prueba"
    assert body["sources"] == ["sla.md", "database"]
    assert "conversation_id" in body


def test_chat_endpoint_reuses_conversation_id(override_agent):
    fake_agent = FakeAgent()
    override_agent(fake_agent)
    client = TestClient(app)

    first = client.post("/chat", json={"question": "primera pregunta"}).json()
    second = client.post(
        "/chat",
        json={"conversation_id": first["conversation_id"], "question": "segunda pregunta"},
    ).json()

    assert second["conversation_id"] == first["conversation_id"]
    assert fake_agent.received_states[1]["history"] == [
        {"question": "primera pregunta", "answer": "Respuesta de prueba"}
    ]


def test_chat_conversation_history_capped_at_max_turns(override_agent):
    fake_agent = FakeAgent()
    override_agent(fake_agent)
    client = TestClient(app)

    conversation_id = None
    for i in range(25):
        payload = {"question": f"pregunta {i}"}
        if conversation_id:
            payload["conversation_id"] = conversation_id
        response = client.post("/chat", json=payload).json()
        conversation_id = response["conversation_id"]

    last_history = fake_agent.received_states[-1]["history"]
    assert len(last_history) == 20
    assert last_history[0]["question"] == "pregunta 4"
    assert last_history[-1]["question"] == "pregunta 23"
