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
LLM (Ollama local, con fallback a OpenRouter) → Respuesta con fuentes citadas
```

FastAPI expone el agente como servicio; Streamlit consume ese servicio como
cliente de demo.

Proveedor de LLM configurable vía `LLM_PROVIDER` (`ollama` por defecto, o
`openrouter`). La interfaz `get_chat_model` en `src/logiops/llm/provider.py`
construye el modelo primario según esta variable y cae automáticamente al
secundario si el primario no responde (Ollama caído, modelo de OpenRouter
rotado fuera del tier gratis, o rate-limit).
