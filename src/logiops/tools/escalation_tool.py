from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone


@dataclass
class EscalationTicket:
    reason: str
    question: str
    conversation_id: str
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class EscalationTool:
    def __init__(self, log_path: str):
        self._log_path = log_path
        directory = os.path.dirname(log_path)
        if directory:
            os.makedirs(directory, exist_ok=True)

    def escalate(self, reason: str, question: str, conversation_id: str) -> EscalationTicket:
        ticket = EscalationTicket(reason=reason, question=question, conversation_id=conversation_id)
        with open(self._log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(ticket), ensure_ascii=False) + "\n")
        return ticket
