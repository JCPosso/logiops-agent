# LogiOps Agent

Asistente agéntico para operaciones de retail/logística. Combina **RAG**
sobre documentos operativos (SLAs de transportistas, políticas de
devolución, manual de excepciones), **SQL en lenguaje natural** sobre datos
de pedidos/envíos/inventario, y **escalamiento simulado a un humano** cuando
la confianza es baja o el caso lo requiere — todo orquestado con LangGraph.

Proyecto de portafolio de IA, ancorado en un dominio real (retail/transporte)
en vez de un ejemplo genérico. Ver `specs/` para el diseño completo y el
historial de decisiones.

**Qué demuestra:** RAG con embeddings y filtrado por relevancia, agentes con
LangGraph, tool calling, NL→SQL con validación de solo lectura, memoria
conversacional multi-turno, evaluación sin métricas inventadas, y una capa
de fallback entre proveedores de LLM (local ↔ nube).

## Quickstart

### Opción A — Ollama local (recomendado, sin Docker)

```bash
pip install -e .
ollama pull llama3.1:8b        # requiere https://ollama.com instalado
cp .env.example .env           # LLM_PROVIDER=ollama ya es el default
python scripts/seed_db.py      # usa SQLite por defecto
python scripts/ingest_docs.py
uvicorn logiops.api.main:app --reload
# en otra terminal:
streamlit run ui/streamlit_app.py
```

### Opción B — PostgreSQL vía Docker (fiel al diseño original)

```bash
pip install -e .
docker compose up -d
cp .env.example .env
# edita .env: DATABASE_URL=postgresql+psycopg2://logiops:logiops@localhost:5432/logiops
python scripts/seed_db.py
python scripts/ingest_docs.py
uvicorn logiops.api.main:app --reload
streamlit run ui/streamlit_app.py
```

En ambos casos necesitas una API key gratuita de [OpenRouter](https://openrouter.ai)
en `.env` (`OPENROUTER_API_KEY`) — se usa como respaldo automático si Ollama
no está corriendo o el modelo local falla.

Preguntas de ejemplo para probar el chat: ver `docs/example-questions.md`.

## Configuración (`.env`)

| Variable | Default | Qué hace |
|---|---|---|
| `LLM_PROVIDER` | `ollama` | `ollama` o `openrouter` — cuál es el proveedor primario |
| `OLLAMA_MODEL` | `llama3.1:8b` | Modelo local servido por Ollama |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | Endpoint OpenAI-compatible de Ollama |
| `OPENROUTER_API_KEY` | *(vacío)* | Requerida — usada como respaldo (o primario si `LLM_PROVIDER=openrouter`) |
| `OPENROUTER_MODEL` | `nvidia/nemotron-nano-9b-v2:free` | El catálogo gratuito de OpenRouter rota sin aviso — si falla con 404, cambia este valor |
| `OPENROUTER_FALLBACK_MODEL` | `openrouter/free` | Auto-router de OpenRouter, respaldo del respaldo |
| `DATABASE_URL` | `sqlite:///./logiops.db` | Cambiar a Postgres si usas la Opción B |
| `CONFIDENCE_THRESHOLD` | `0.45` | Umbral de score de RAG bajo el cual se escala a un humano |

Si el modelo primario no responde (Ollama apagado, modelo de OpenRouter
rotado fuera del tier gratis, rate-limit), el sistema cae automáticamente al
secundario sin que el usuario note un error.

## Pruebas

```bash
pytest -v
```

## Documentación

- `docs/architecture.md`, `docs/agents/`, `docs/tools/`, `docs/data-model.md`,
  `docs/evaluation.md` — documentación técnica del sistema construido.
- `docs/example-questions.md` — preguntas de ejemplo para probar el chat.
- `specs/` — spec de diseño y plan de implementación originales.

## Limitaciones conocidas

- Datos y documentos son sintéticos; no validado contra datos reales de producción.
- El escalamiento a humano es simulado (log en `data/escalations.jsonl`), no se integra con un sistema de tickets real.
- Modelos gratuitos (locales o de OpenRouter) pueden razonar mal en preguntas con límites numéricos exactos ("supera 6 horas" vs "exactamente 6"), preguntas de negación sin nombres explícitos ("¿cuáles NO...?"), o consultas SQL que combinan dos análisis distintos en una sola pregunta.
- Sin soporte de preguntas en inglés — el modelo de embeddings y todos los documentos/datos están en español (ver `docs/evaluation.md`).
