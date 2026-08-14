# tests/test_api.py
from fastapi.testclient import TestClient

from logiops.api.main import app, get_agent


class FakeAgent:
    def invoke(self, state):
        return {"answer": "Respuesta de prueba", "sources": ["sla.md", "database"]}


def _override_get_agent():
    return FakeAgent()


def test_chat_endpoint_returns_answer_and_sources():
    app.dependency_overrides[get_agent] = _override_get_agent
    client = TestClient(app)

    response = client.post("/chat", json={"question": "¿Dónde está mi pedido?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Respuesta de prueba"
    assert body["sources"] == ["sla.md", "database"]
    assert "conversation_id" in body

    app.dependency_overrides.clear()


def test_chat_endpoint_reuses_conversation_id():
    app.dependency_overrides[get_agent] = _override_get_agent
    client = TestClient(app)

    first = client.post("/chat", json={"question": "primera pregunta"}).json()
    second = client.post(
        "/chat",
        json={"conversation_id": first["conversation_id"], "question": "segunda pregunta"},
    ).json()

    assert second["conversation_id"] == first["conversation_id"]

    app.dependency_overrides.clear()
