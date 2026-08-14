# Architecture

> Status: implemented — see `specs/2026-08-14-logiops-agent-design.md` for the design history.

```
Usuario (Streamlit UI)
        │
        ▼
LangGraph Agent (orquestador)
        │
        ├── RAG Tool ──────► Vector DB (Chroma local)
        │                        │
        │                    Documentos: SLAs de transportistas,
        │                    políticas de devolución/inventario,
        │                    manual de manejo de excepciones
        │
        ├── SQL Tool ──────► PostgreSQL
        │                        │
        │                    Pedidos / Envíos / Inventario /
        │                    Transportistas / Almacenes
        │
        └── Escalation Tool ──► Log de "ticket" simulado
                                 (cuando confianza < umbral o el
                                 caso requiere acción humana)
        │
        ▼
OpenRouter (LLM, modelos free) → Respuesta con fuentes citadas
```

FastAPI expone el agente como servicio; Streamlit consume ese servicio como
cliente de demo.
