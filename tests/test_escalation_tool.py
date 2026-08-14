import json

from logiops.tools.escalation_tool import EscalationTool


def test_escalate_writes_ticket_to_log(tmp_path):
    log_path = tmp_path / "tickets.jsonl"
    tool = EscalationTool(log_path=str(log_path))

    ticket = tool.escalate(
        reason="baja confianza",
        question="¿Dónde está mi pedido perdido?",
        conversation_id="conv-1",
    )

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    logged = json.loads(lines[0])
    assert logged["reason"] == "baja confianza"
    assert logged["conversation_id"] == "conv-1"
    assert ticket.conversation_id == "conv-1"


def test_escalate_appends_multiple_tickets(tmp_path):
    log_path = tmp_path / "tickets.jsonl"
    tool = EscalationTool(log_path=str(log_path))

    tool.escalate(reason="a", question="q1", conversation_id="conv-1")
    tool.escalate(reason="b", question="q2", conversation_id="conv-2")

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
