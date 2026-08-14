# tests/test_api.py
from fastapi.testclient import TestClient

from logiops.api.main import app, get_agent


class FakeAgent:
    def __init__(self):
        self.received_states = []

    def invoke(self, state):
        self.received_states.append(state)
        return {"answer": "Respuesta de prueba", "sources": ["sla.md", "database"]}


def test_chat_endpoint_returns_answer_and_sources():
    fake_agent = FakeAgent()
    app.dependency_overrides[get_agent] = lambda: fake_agent
    client = TestClient(app)

    response = client.post("/chat", json={"question": "¿Dónde está mi pedido?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Respuesta de prueba"
    assert body["sources"] == ["sla.md", "database"]
    assert "conversation_id" in body

    app.dependency_overrides.clear()


def test_chat_endpoint_reuses_conversation_id():
    fake_agent = FakeAgent()
    app.dependency_overrides[get_agent] = lambda: fake_agent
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

    app.dependency_overrides.clear()
