from __future__ import annotations

import re

VALID_TOOLS = {"rag", "sql", "escalate"}

ROUTER_PROMPT = """Decide qué herramientas necesita esta pregunta sobre \
operaciones logísticas. Responde con una lista separada por comas usando \
solo estos valores: rag, sql, escalate.

- rag: si la pregunta requiere consultar políticas, SLAs o manuales.
- sql: si la pregunta requiere datos de pedidos, envíos o inventario.
- escalate: si la pregunta es un reclamo grave o pide una acción que un \
  agente automatizado no debería resolver solo.

Pregunta: {question}
Herramientas:"""


def decide_tools(llm, question: str) -> list[str]:
    response = llm.invoke(ROUTER_PROMPT.format(question=question))
    found = re.findall(r"\b(rag|sql|escalate)\b", response.content.lower())
    tools = list(dict.fromkeys(found))  # dedupe, preserve order
    return tools or ["escalate"]
