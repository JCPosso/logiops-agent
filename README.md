# LogiOps Agent

Agentic assistant for retail/logistics operations. Combines RAG over
operational documents (carrier SLAs, return policies) with SQL access to
orders/shipments/inventory data, and escalates to a human when confidence
is low.

Status: implemented — see docs/ for architecture, specs/ for design history.

## Quickstart

```bash
pip install -e .
docker compose up -d
python scripts/seed_db.py
python scripts/ingest_docs.py
uvicorn logiops.api.main:app --reload
# in another terminal:
streamlit run ui/streamlit_app.py
```
