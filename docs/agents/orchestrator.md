# Orchestrator Agent

> Status: implemented — see `specs/2026-08-14-logiops-agent-design.md` for the design history.

Agente LangGraph que orquesta la conversación. Por cada mensaje del usuario:

1. Decide qué herramienta(s) necesita: RAG Tool, SQL Tool, Escalation Tool,
   o una combinación.
2. Ejecuta la(s) herramienta(s) y recibe sus resultados (documentos
   relevantes y/o filas de base de datos).
3. Sintetiza una respuesta final citando las fuentes usadas.
4. Mantiene memoria conversacional multi-turno (p. ej. seguir hablando del
   mismo pedido sin que el usuario repita el número).

Ver fichas de cada herramienta en `../tools/`.
