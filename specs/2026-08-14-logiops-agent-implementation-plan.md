# LogiOps Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build LogiOps Agent — an agent that answers retail/logistics operations questions by combining RAG over operational documents, SQL over a synthetic orders/shipments/inventory database, and simulated human escalation, exposed via FastAPI and a Streamlit demo UI.

**Architecture:** A LangGraph orchestrator routes each question to a RAG tool (Chroma + Sentence Transformers), a SQL tool (SQLAlchemy + LLM-generated read-only SQL), and/or an escalation tool (JSONL ticket log), then synthesizes a final cited answer. FastAPI exposes `/chat`; Streamlit is a thin client on top of it.

**Tech Stack:** Python, FastAPI, LangGraph, LangChain (`langchain-openai` against OpenRouter), Chroma, Sentence Transformers, SQLAlchemy, PostgreSQL (Docker) / SQLite (tests), Streamlit, Faker, pytest.

**Spec:** `specs/2026-08-14-logiops-agent-design.md`

## Global Constraints

- All external providers (LLM, vector DB) sit behind our own interfaces (`llm/provider.py`, `tools/rag_tool.py`) so a free-tier change doesn't ripple through the codebase.
- SQL tool executes **read-only** queries only — any generated SQL that isn't a plain `SELECT` must be rejected, never executed.
- Escalation is **simulated** (a JSONL log entry) — no real ticketing system integration in this plan.
- No fabricated metrics — the evaluation harness only reports what it actually measured.
- All data and documents are synthetic (Faker-generated / authored by us), never real company data.
- Commits: short English messages (`type: description`), no `Co-Authored-By` trailer.

---

### Task 1: Project scaffolding & config

**Files:**
- Create: `pyproject.toml`
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `src/logiops/__init__.py`
- Create: `src/logiops/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces: `Settings` (pydantic-settings model) with fields `openrouter_api_key: str`, `openrouter_model: str`, `openrouter_base_url: str`, `database_url: str`, `chroma_persist_dir: str`, `confidence_threshold: float`; `get_settings() -> Settings`.

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[tool.pytest.ini_options]
pythonpath = ["src", "."]
testpaths = ["tests"]
```

- [ ] **Step 2: Create `requirements.txt`**

```text
fastapi
uvicorn[standard]
streamlit
langgraph
langchain
langchain-openai
chromadb
sentence-transformers
sqlalchemy
psycopg2-binary
faker
pydantic
pydantic-settings
requests
pytest
pytest-mock
httpx
```

- [ ] **Step 3: Create `.env.example`**

```text
OPENROUTER_API_KEY=
OPENROUTER_MODEL=meta-llama/llama-3.3-70b-instruct:free
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
DATABASE_URL=postgresql+psycopg2://logiops:logiops@localhost:5432/logiops
CHROMA_PERSIST_DIR=./data/chroma
CONFIDENCE_THRESHOLD=0.55
```

- [ ] **Step 4: Install dependencies**

Run: `pip install -r requirements.txt`

- [ ] **Step 5: Create `src/logiops/__init__.py`**

Empty file.

- [ ] **Step 6: Write the failing test**

```python
# tests/test_config.py
from logiops.config import Settings


def test_settings_defaults():
    settings = Settings(_env_file=None)
    assert settings.database_url == "sqlite:///./logiops.db"
    assert settings.confidence_threshold == 0.55


def test_settings_reads_explicit_values():
    settings = Settings(_env_file=None, openrouter_api_key="test-key")
    assert settings.openrouter_api_key == "test-key"
```

- [ ] **Step 7: Run test to verify it fails**

Run: `pytest tests/test_config.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'logiops.config'`

- [ ] **Step 8: Write minimal implementation**

```python
# src/logiops/config.py
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    openrouter_api_key: str = ""
    openrouter_model: str = "meta-llama/llama-3.3-70b-instruct:free"
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    database_url: str = "sqlite:///./logiops.db"
    chroma_persist_dir: str = "./data/chroma"
    confidence_threshold: float = 0.55


def get_settings() -> Settings:
    return Settings()
```

- [ ] **Step 9: Run test to verify it passes**

Run: `pytest tests/test_config.py -v`
Expected: PASS

- [ ] **Step 10: Commit**

```bash
git add pyproject.toml requirements.txt .env.example src/logiops/__init__.py src/logiops/config.py tests/test_config.py
git commit -m "feat: add project scaffolding and settings"
```

---

### Task 2: Synthetic data generator

**Files:**
- Create: `src/logiops/data/__init__.py`
- Create: `src/logiops/data/generate_synthetic.py`
- Test: `tests/test_generate_synthetic.py`

**Interfaces:**
- Consumes: nothing (pure generator, no dependency on earlier tasks).
- Produces: `generate_dataset(seed: int = 42, num_customers: int = 200, num_orders: int = 500, num_skus: int = 50) -> dict` returning a dict with keys `customers`, `warehouses`, `inventory`, `carriers`, `orders`, `order_items`, `shipments`, each a `list[dict]`.

- [ ] **Step 1: Create `src/logiops/data/__init__.py`**

Empty file.

- [ ] **Step 2: Write the failing test**

```python
# tests/test_generate_synthetic.py
from logiops.data.generate_synthetic import generate_dataset


def test_generate_dataset_counts():
    data = generate_dataset(seed=1, num_customers=20, num_orders=50, num_skus=10)
    assert len(data["customers"]) == 20
    assert len(data["inventory"]) == 10
    assert len(data["orders"]) == 50
    assert len(data["carriers"]) == 5
    assert len(data["warehouses"]) == 3


def test_generate_dataset_has_low_stock_items():
    data = generate_dataset(seed=1, num_skus=50)
    low_stock = [row for row in data["inventory"] if row["stock"] < row["stock_minimo"]]
    assert len(low_stock) > 0


def test_generate_dataset_has_shipment_incidents():
    data = generate_dataset(seed=1, num_orders=200)
    incidents = [s for s in data["shipments"] if s["incidencia"] is not None]
    assert len(incidents) > 0


def test_generate_dataset_is_deterministic():
    data_a = generate_dataset(seed=7, num_orders=30)
    data_b = generate_dataset(seed=7, num_orders=30)
    assert data_a["customers"] == data_b["customers"]
    assert data_a["shipments"] == data_b["shipments"]
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/test_generate_synthetic.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'logiops.data.generate_synthetic'`

- [ ] **Step 4: Write minimal implementation**

```python
# src/logiops/data/generate_synthetic.py
from __future__ import annotations

import random
from datetime import timedelta

from faker import Faker

CITIES = ["Bogotá", "Medellín", "Cali", "Barranquilla", "Bucaramanga"]
PRODUCT_CATEGORIES = ["Electrónica", "Hogar", "Ropa", "Deportes", "Juguetes"]
CARRIER_NAMES = ["TransAndes", "RapidoYa", "CargoExpress", "LogiCol", "FlechaSur"]
ORDER_STATUSES = ["pendiente", "en_proceso", "enviado", "entregado", "cancelado"]


def generate_dataset(
    seed: int = 42,
    num_customers: int = 200,
    num_orders: int = 500,
    num_skus: int = 50,
) -> dict:
    Faker.seed(seed)
    random.seed(seed)
    fake = Faker("es_CO")

    customers = [
        {
            "id": i,
            "nombre": fake.name(),
            "ciudad": random.choice(CITIES),
            "tipo_cliente": random.choice(["individual", "empresa"]),
        }
        for i in range(1, num_customers + 1)
    ]

    warehouses = [
        {"id": i, "nombre": f"Bodega {city}", "ciudad": city, "capacidad": random.randint(5000, 20000)}
        for i, city in enumerate(CITIES[:3], start=1)
    ]

    inventory = []
    for i in range(1, num_skus + 1):
        warehouse_id = random.choice(warehouses)["id"]
        stock_minimo = random.randint(10, 50)
        if random.random() < 0.15:
            stock = random.randint(0, stock_minimo - 1)
        else:
            stock = random.randint(stock_minimo, stock_minimo * 10)
        inventory.append(
            {
                "id": i,
                "warehouse_id": warehouse_id,
                "sku": f"SKU-{i:04d}",
                "producto": f"{random.choice(PRODUCT_CATEGORIES)} {fake.word().capitalize()}",
                "stock": stock,
                "stock_minimo": stock_minimo,
            }
        )

    carriers = [
        {
            "id": i,
            "nombre": name,
            "zona_cobertura": random.choice(CITIES),
            "sla_horas_entrega": random.choice([24, 48, 72]),
        }
        for i, name in enumerate(CARRIER_NAMES, start=1)
    ]

    orders = []
    order_items = []
    shipments = []
    item_id = 1
    for order_id in range(1, num_orders + 1):
        customer = random.choice(customers)
        order_date = fake.date_time_between(start_date="-90d", end_date="now")
        status = random.choice(ORDER_STATUSES)
        orders.append(
            {
                "id": order_id,
                "customer_id": customer["id"],
                "fecha": order_date.isoformat(),
                "estado": status,
                "total": 0.0,
            }
        )

        total = 0.0
        for _ in range(random.randint(1, 4)):
            sku_row = random.choice(inventory)
            cantidad = random.randint(1, 5)
            price = round(random.uniform(10000, 300000), 2)
            total += price * cantidad
            order_items.append(
                {"id": item_id, "order_id": order_id, "sku": sku_row["sku"], "cantidad": cantidad}
            )
            item_id += 1
        orders[-1]["total"] = round(total, 2)

        if status in ("enviado", "entregado"):
            carrier = random.choice(carriers)
            warehouse = random.choice(warehouses)
            dispatch = order_date + timedelta(hours=random.randint(1, 12))
            estimated = dispatch + timedelta(hours=carrier["sla_horas_entrega"])

            roll = random.random()
            if roll < 0.15:
                shipment_status = "retrasado"
                actual = estimated + timedelta(hours=random.randint(6, 48))
                incidencia = "retraso en tránsito"
            elif roll < 0.20:
                shipment_status = "perdido"
                actual = None
                incidencia = "mercancía extraviada"
            elif status == "entregado":
                shipment_status = "entregado"
                actual = estimated - timedelta(hours=random.randint(0, 5))
                incidencia = None
            else:
                shipment_status = "en_transito"
                actual = None
                incidencia = None

            shipments.append(
                {
                    "id": order_id,
                    "order_id": order_id,
                    "carrier_id": carrier["id"],
                    "warehouse_id": warehouse["id"],
                    "estado": shipment_status,
                    "fecha_despacho": dispatch.isoformat(),
                    "fecha_estimada": estimated.isoformat(),
                    "fecha_real": actual.isoformat() if actual else None,
                    "incidencia": incidencia,
                }
            )

    return {
        "customers": customers,
        "warehouses": warehouses,
        "inventory": inventory,
        "carriers": carriers,
        "orders": orders,
        "order_items": order_items,
        "shipments": shipments,
    }
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_generate_synthetic.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/logiops/data/ tests/test_generate_synthetic.py
git commit -m "feat: add synthetic dataset generator"
```

---

### Task 3: Database schema, loader & Postgres service

**Files:**
- Create: `src/logiops/db/__init__.py`
- Create: `src/logiops/db/schema.py`
- Create: `src/logiops/db/loader.py`
- Create: `docker-compose.yml`
- Create: `scripts/seed_db.py`
- Test: `tests/test_db_loader.py`

**Interfaces:**
- Consumes: `generate_dataset()` output shape from Task 2.
- Produces: `get_engine(database_url: str) -> Engine`, `init_schema(engine: Engine) -> None`, `load_dataset(engine: Engine, dataset: dict) -> None`, `TABLES: dict[str, Table]`.

- [ ] **Step 1: Create `src/logiops/db/__init__.py`**

Empty file.

- [ ] **Step 2: Write the failing test**

```python
# tests/test_db_loader.py
from sqlalchemy import select

from logiops.data.generate_synthetic import generate_dataset
from logiops.db.loader import get_engine, init_schema, load_dataset
from logiops.db.schema import TABLES


def test_init_schema_creates_all_tables():
    engine = get_engine("sqlite:///:memory:")
    init_schema(engine)
    with engine.connect() as conn:
        for table in TABLES.values():
            result = conn.execute(select(table))
            assert result.fetchall() == []


def test_load_dataset_inserts_rows():
    engine = get_engine("sqlite:///:memory:")
    init_schema(engine)
    dataset = generate_dataset(seed=3, num_customers=10, num_orders=20, num_skus=5)
    load_dataset(engine, dataset)

    with engine.connect() as conn:
        customers_rows = conn.execute(select(TABLES["customers"])).fetchall()
        orders_rows = conn.execute(select(TABLES["orders"])).fetchall()

    assert len(customers_rows) == 10
    assert len(orders_rows) == 20
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/test_db_loader.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'logiops.db.schema'`

- [ ] **Step 4: Write minimal implementation**

```python
# src/logiops/db/schema.py
from sqlalchemy import Column, Float, Integer, MetaData, String, Table

metadata = MetaData()

customers = Table(
    "customers", metadata,
    Column("id", Integer, primary_key=True),
    Column("nombre", String, nullable=False),
    Column("ciudad", String, nullable=False),
    Column("tipo_cliente", String, nullable=False),
)

warehouses = Table(
    "warehouses", metadata,
    Column("id", Integer, primary_key=True),
    Column("nombre", String, nullable=False),
    Column("ciudad", String, nullable=False),
    Column("capacidad", Integer, nullable=False),
)

inventory = Table(
    "inventory", metadata,
    Column("id", Integer, primary_key=True),
    Column("warehouse_id", Integer, nullable=False),
    Column("sku", String, nullable=False),
    Column("producto", String, nullable=False),
    Column("stock", Integer, nullable=False),
    Column("stock_minimo", Integer, nullable=False),
)

carriers = Table(
    "carriers", metadata,
    Column("id", Integer, primary_key=True),
    Column("nombre", String, nullable=False),
    Column("zona_cobertura", String, nullable=False),
    Column("sla_horas_entrega", Integer, nullable=False),
)

orders = Table(
    "orders", metadata,
    Column("id", Integer, primary_key=True),
    Column("customer_id", Integer, nullable=False),
    Column("fecha", String, nullable=False),
    Column("estado", String, nullable=False),
    Column("total", Float, nullable=False),
)

order_items = Table(
    "order_items", metadata,
    Column("id", Integer, primary_key=True),
    Column("order_id", Integer, nullable=False),
    Column("sku", String, nullable=False),
    Column("cantidad", Integer, nullable=False),
)

shipments = Table(
    "shipments", metadata,
    Column("id", Integer, primary_key=True),
    Column("order_id", Integer, nullable=False),
    Column("carrier_id", Integer, nullable=False),
    Column("warehouse_id", Integer, nullable=False),
    Column("estado", String, nullable=False),
    Column("fecha_despacho", String, nullable=False),
    Column("fecha_estimada", String, nullable=False),
    Column("fecha_real", String, nullable=True),
    Column("incidencia", String, nullable=True),
)

TABLES = {
    "customers": customers,
    "warehouses": warehouses,
    "inventory": inventory,
    "carriers": carriers,
    "orders": orders,
    "order_items": order_items,
    "shipments": shipments,
}
```

```python
# src/logiops/db/loader.py
from sqlalchemy import create_engine
from sqlalchemy.engine import Engine

from logiops.db.schema import TABLES, metadata


def get_engine(database_url: str) -> Engine:
    return create_engine(database_url)


def init_schema(engine: Engine) -> None:
    metadata.create_all(engine)


def load_dataset(engine: Engine, dataset: dict) -> None:
    with engine.begin() as conn:
        for table_name, table in TABLES.items():
            rows = dataset.get(table_name, [])
            if rows:
                conn.execute(table.insert(), rows)
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_db_loader.py -v`
Expected: PASS

- [ ] **Step 6: Create `docker-compose.yml`**

```yaml
services:
  postgres:
    image: postgres:16
    environment:
      POSTGRES_USER: logiops
      POSTGRES_PASSWORD: logiops
      POSTGRES_DB: logiops
    ports:
      - "5432:5432"
    volumes:
      - logiops_pgdata:/var/lib/postgresql/data

volumes:
  logiops_pgdata:
```

- [ ] **Step 7: Create `scripts/seed_db.py`**

```python
# scripts/seed_db.py
from logiops.config import get_settings
from logiops.data.generate_synthetic import generate_dataset
from logiops.db.loader import get_engine, init_schema, load_dataset


def main() -> None:
    settings = get_settings()
    engine = get_engine(settings.database_url)
    init_schema(engine)
    load_dataset(engine, generate_dataset())
    print("Seeded database with synthetic data.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 8: Commit**

```bash
git add src/logiops/db/ docker-compose.yml scripts/seed_db.py tests/test_db_loader.py
git commit -m "feat: add database schema, loader and postgres service"
```

---

### Task 4: RAG tool with seed documents

**Files:**
- Create: `src/logiops/documents/seed_docs/sla_transportistas.md`
- Create: `src/logiops/documents/seed_docs/politicas_devolucion.md`
- Create: `src/logiops/documents/seed_docs/manual_excepciones.md`
- Create: `src/logiops/tools/__init__.py`
- Create: `src/logiops/tools/rag_tool.py`
- Test: `tests/test_rag_tool.py`

**Interfaces:**
- Produces: `RagResult` (dataclass: `text: str`, `source: str`, `score: float`); `RagTool(persist_dir: str, embedding_model: str = "all-MiniLM-L6-v2")` with `.ingest_directory(docs_dir: str) -> int` and `.query(question: str, k: int = 3) -> list[RagResult]`.

- [ ] **Step 1: Create seed documents**

```markdown
<!-- src/logiops/documents/seed_docs/sla_transportistas.md -->
# SLA de Transportistas

## TransAndes
- Cobertura: Bogotá
- Tiempo de entrega comprometido: 24 horas desde el despacho.
- Protocolo ante retraso: si la entrega supera el SLA en más de 12 horas,
  TransAndes debe notificar al cliente y ofrecer reembolso del costo de
  envío.
- Protocolo ante pérdida: reposición del pedido sin costo en un plazo
  máximo de 5 días hábiles.

## RapidoYa
- Cobertura: Medellín
- Tiempo de entrega comprometido: 48 horas desde el despacho.
- Protocolo ante retraso: notificación automática al cliente cuando el
  retraso supera 6 horas; sin compensación económica.
- Protocolo ante pérdida: investigación de 48 horas antes de confirmar
  pérdida; reembolso total del valor del pedido si se confirma.

## CargoExpress
- Cobertura: Cali
- Tiempo de entrega comprometido: 72 horas desde el despacho.
- Protocolo ante retraso: sin penalización si el retraso es menor a 24
  horas.
- Protocolo ante pérdida: reembolso parcial (80% del valor) tras 7 días
  sin ubicar el paquete.

## LogiCol
- Cobertura: Barranquilla
- Tiempo de entrega comprometido: 48 horas desde el despacho.
- Protocolo ante retraso: escalar a soporte humano si el retraso supera
  las 24 horas.
- Protocolo ante pérdida: reposición o reembolso a elección del cliente.

## FlechaSur
- Cobertura: Bucaramanga
- Tiempo de entrega comprometido: 72 horas desde el despacho.
- Protocolo ante retraso: sin acción automática; requiere que el cliente
  reporte el caso.
- Protocolo ante pérdida: reembolso total del valor del pedido en 10 días
  hábiles.
```

```markdown
<!-- src/logiops/documents/seed_docs/politicas_devolucion.md -->
# Políticas de Devolución y Garantías

## Electrónica
- Plazo de devolución: 15 días calendario desde la entrega.
- Requiere producto en empaque original y sin señales de uso.
- Garantía extendida: 12 meses por defectos de fábrica.

## Hogar
- Plazo de devolución: 30 días calendario desde la entrega.
- No requiere empaque original si el producto está en buen estado.
- Garantía: 6 meses por defectos de fábrica.

## Ropa
- Plazo de devolución: 10 días calendario desde la entrega.
- Debe conservar etiquetas originales.
- No aplica garantía por defectos de fábrica, solo cambio por talla.

## Deportes
- Plazo de devolución: 15 días calendario desde la entrega.
- Garantía: 6 meses por defectos de fábrica.

## Juguetes
- Plazo de devolución: 30 días calendario desde la entrega.
- Garantía: 3 meses por defectos de fábrica.
- No se aceptan devoluciones de productos usados por higiene.
```

```markdown
<!-- src/logiops/documents/seed_docs/manual_excepciones.md -->
# Manual de Manejo de Excepciones

## Pedido dañado en tránsito
1. Confirmar el daño con foto enviada por el cliente.
2. Verificar el estado del envío en el sistema de logística.
3. Ofrecer reposición inmediata sin costo, sin esperar la devolución del
   producto dañado.
4. Si no hay stock disponible, ofrecer reembolso total.

## Stock insuficiente al momento del despacho
1. Verificar el stock real en el almacén antes de confirmar el pedido.
2. Si el stock es insuficiente, notificar al cliente en menos de 4 horas.
3. Ofrecer producto sustituto equivalente o cancelación con reembolso
   inmediato.

## Pedido no recibido dentro del SLA
1. Consultar el SLA del transportista correspondiente.
2. Si el retraso supera el umbral definido en el SLA, aplicar el
   protocolo de compensación de ese transportista.
3. Si el cliente reporta pérdida total, escalar el caso a soporte humano.

## Reclamo de cliente sobre cobro incorrecto
1. Verificar el total del pedido contra los ítems facturados.
2. Si hay discrepancia, escalar a soporte humano — no se procesan ajustes
   de cobro automáticamente.
```

- [ ] **Step 2: Create `src/logiops/tools/__init__.py`**

Empty file.

- [ ] **Step 3: Write the failing test**

```python
# tests/test_rag_tool.py
import pytest

from logiops.tools.rag_tool import RagTool


@pytest.fixture
def sample_docs_dir(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "sla.md").write_text(
        "TransAndes entrega en 24 horas. Si hay retraso mayor a 12 horas, "
        "se reembolsa el costo de envío al cliente."
    )
    (docs_dir / "devoluciones.md").write_text(
        "Los productos de electrónica se pueden devolver en 15 días "
        "calendario si conservan el empaque original."
    )
    return str(docs_dir)


def test_ingest_directory_returns_chunk_count(tmp_path, sample_docs_dir):
    tool = RagTool(persist_dir=str(tmp_path / "chroma"))
    count = tool.ingest_directory(docs_dir=sample_docs_dir)
    assert count >= 2


def test_query_returns_relevant_source(tmp_path, sample_docs_dir):
    tool = RagTool(persist_dir=str(tmp_path / "chroma"))
    tool.ingest_directory(docs_dir=sample_docs_dir)

    results = tool.query("¿Cuánto tiempo tiene TransAndes para entregar?")

    assert len(results) > 0
    assert results[0].source == "sla.md"
```

- [ ] **Step 4: Run test to verify it fails**

Run: `pytest tests/test_rag_tool.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'logiops.tools.rag_tool'`

- [ ] **Step 5: Write minimal implementation**

```python
# src/logiops/tools/rag_tool.py
from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import chromadb
from chromadb.utils import embedding_functions

DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "documents", "seed_docs")
COLLECTION_NAME = "logiops_docs"


def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


@dataclass
class RagResult:
    text: str
    source: str
    score: float


class RagTool:
    def __init__(self, persist_dir: str, embedding_model: str = "all-MiniLM-L6-v2"):
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embedding_model
        )
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME, embedding_function=self._embedder
        )

    def ingest_directory(self, docs_dir: str = DOCS_DIR) -> int:
        ids, documents, metadatas = [], [], []
        for path in sorted(glob.glob(os.path.join(docs_dir, "*.md"))):
            source = os.path.basename(path)
            with open(path, encoding="utf-8") as f:
                text = f.read()
            for i, chunk in enumerate(_chunk_text(text)):
                ids.append(f"{source}-{i}")
                documents.append(chunk)
                metadatas.append({"source": source})

        if documents:
            self._collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        return len(documents)

    def query(self, question: str, k: int = 3) -> list[RagResult]:
        results = self._collection.query(query_texts=[question], n_results=k)
        output = []
        for text, metadata, distance in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            output.append(RagResult(text=text, source=metadata["source"], score=1 - distance))
        return output
```

- [ ] **Step 6: Run test to verify it passes**

Run: `pytest tests/test_rag_tool.py -v`
Expected: PASS (first run downloads the ~90MB `all-MiniLM-L6-v2` model — needs network once)

- [ ] **Step 7: Commit**

```bash
git add src/logiops/documents/ src/logiops/tools/__init__.py src/logiops/tools/rag_tool.py tests/test_rag_tool.py
git commit -m "feat: add RAG tool with seed documents"
```

---

### Task 5: LLM provider wrapper

**Files:**
- Create: `src/logiops/llm/__init__.py`
- Create: `src/logiops/llm/provider.py`
- Test: `tests/test_llm_provider.py`

**Interfaces:**
- Consumes: `Settings` from Task 1.
- Produces: `get_chat_model(settings: Settings) -> ChatOpenAI`.

- [ ] **Step 1: Create `src/logiops/llm/__init__.py`**

Empty file.

- [ ] **Step 2: Write the failing test**

```python
# tests/test_llm_provider.py
from langchain_openai import ChatOpenAI

from logiops.config import Settings
from logiops.llm.provider import get_chat_model


def test_get_chat_model_uses_settings():
    settings = Settings(
        _env_file=None,
        openrouter_api_key="test-key",
        openrouter_model="test/model",
        openrouter_base_url="https://example.com/v1",
    )

    model = get_chat_model(settings)

    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "test/model"
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/test_llm_provider.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'logiops.llm.provider'`

- [ ] **Step 4: Write minimal implementation**

```python
# src/logiops/llm/provider.py
from __future__ import annotations

from langchain_openai import ChatOpenAI

from logiops.config import Settings


def get_chat_model(settings: Settings) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.openrouter_model,
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        temperature=0,
    )
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_llm_provider.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/logiops/llm/ tests/test_llm_provider.py
git commit -m "feat: add swappable LLM provider wrapper"
```

---

### Task 6: SQL tool

**Files:**
- Create: `src/logiops/tools/sql_tool.py`
- Test: `tests/test_sql_tool.py`

**Interfaces:**
- Consumes: `get_engine`, `init_schema`, `load_dataset` from Task 3 (tests only); any object exposing `.invoke(prompt: str) -> object with .content: str` as the LLM (matches `ChatOpenAI` from Task 5).
- Produces: `is_select_only(sql: str) -> bool`; `NotSelectQueryError(ValueError)`; `SqlToolResult` (dataclass: `sql: str`, `rows: list[dict]`, `source: str = "database"`); `SqlTool(engine: Engine, llm)` with `.generate_sql(question: str) -> str` and `.run(question: str) -> SqlToolResult`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_sql_tool.py
import pytest

from logiops.db.loader import get_engine, init_schema, load_dataset
from logiops.tools.sql_tool import NotSelectQueryError, SqlTool, is_select_only


class FakeLLM:
    def __init__(self, sql: str):
        self._sql = sql

    def invoke(self, prompt: str):
        class Response:
            content = self._sql

        return Response()


@pytest.fixture
def seeded_engine():
    engine = get_engine("sqlite:///:memory:")
    init_schema(engine)
    load_dataset(
        engine,
        {
            "customers": [
                {"id": 1, "nombre": "Ana", "ciudad": "Bogotá", "tipo_cliente": "individual"}
            ],
        },
    )
    return engine


def test_is_select_only_accepts_select():
    assert is_select_only("SELECT * FROM customers")


def test_is_select_only_rejects_mutations():
    assert not is_select_only("DELETE FROM customers")
    assert not is_select_only("UPDATE customers SET nombre='x'")


def test_sql_tool_runs_generated_select(seeded_engine):
    llm = FakeLLM("SELECT nombre, ciudad FROM customers WHERE id = 1")
    tool = SqlTool(engine=seeded_engine, llm=llm)

    result = tool.run("¿Cómo se llama el cliente 1 y en qué ciudad está?")

    assert result.rows == [{"nombre": "Ana", "ciudad": "Bogotá"}]


def test_sql_tool_rejects_non_select(seeded_engine):
    llm = FakeLLM("DELETE FROM customers")
    tool = SqlTool(engine=seeded_engine, llm=llm)

    with pytest.raises(NotSelectQueryError):
        tool.run("Borra el cliente 1")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_sql_tool.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'logiops.tools.sql_tool'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/logiops/tools/sql_tool.py
from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.engine import Engine

SCHEMA_DESCRIPTION = """
customers(id, nombre, ciudad, tipo_cliente)
warehouses(id, nombre, ciudad, capacidad)
inventory(id, warehouse_id, sku, producto, stock, stock_minimo)
carriers(id, nombre, zona_cobertura, sla_horas_entrega)
orders(id, customer_id, fecha, estado, total)
order_items(id, order_id, sku, cantidad)
shipments(id, order_id, carrier_id, warehouse_id, estado, fecha_despacho,
          fecha_estimada, fecha_real, incidencia)
"""

NL2SQL_PROMPT = """Eres un experto en SQL. Dado el siguiente esquema:

{schema}

Convierte la pregunta del usuario en una única consulta SQL de solo lectura
(SELECT). Responde solo con el SQL, sin explicaciones ni bloques de código.

Pregunta: {question}
SQL:"""


class NotSelectQueryError(ValueError):
    pass


def is_select_only(sql: str) -> bool:
    normalized = sql.strip().strip(";").strip().lower()
    if not normalized.startswith("select"):
        return False
    forbidden = ["insert", "update", "delete", "drop", "alter", "create"]
    return not any(word in normalized for word in forbidden)


@dataclass
class SqlToolResult:
    sql: str
    rows: list[dict]
    source: str = "database"


class SqlTool:
    def __init__(self, engine: Engine, llm):
        self._engine = engine
        self._llm = llm

    def generate_sql(self, question: str) -> str:
        prompt = NL2SQL_PROMPT.format(schema=SCHEMA_DESCRIPTION, question=question)
        response = self._llm.invoke(prompt)
        return response.content.strip()

    def run(self, question: str) -> SqlToolResult:
        sql = self.generate_sql(question)
        if not is_select_only(sql):
            raise NotSelectQueryError(f"Generated query is not a read-only SELECT: {sql}")

        with self._engine.connect() as conn:
            result = conn.execute(text(sql))
            rows = [dict(row) for row in result.mappings()]

        return SqlToolResult(sql=sql, rows=rows)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_sql_tool.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/logiops/tools/sql_tool.py tests/test_sql_tool.py
git commit -m "feat: add read-only SQL tool"
```

---

### Task 7: Escalation tool

**Files:**
- Create: `src/logiops/tools/escalation_tool.py`
- Test: `tests/test_escalation_tool.py`

**Interfaces:**
- Produces: `EscalationTicket` (dataclass: `reason: str`, `question: str`, `conversation_id: str`, `created_at: str`); `EscalationTool(log_path: str)` with `.escalate(reason: str, question: str, conversation_id: str) -> EscalationTicket`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_escalation_tool.py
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_escalation_tool.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'logiops.tools.escalation_tool'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/logiops/tools/escalation_tool.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_escalation_tool.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/logiops/tools/escalation_tool.py tests/test_escalation_tool.py
git commit -m "feat: add simulated escalation tool"
```

---

### Task 8: Agent router (tool selection)

**Files:**
- Create: `src/logiops/agent/__init__.py`
- Create: `src/logiops/agent/router.py`
- Test: `tests/test_router.py`

**Interfaces:**
- Consumes: any object with `.invoke(prompt: str) -> object with .content: str` (matches `ChatOpenAI` from Task 5, and the `FakeLLM` test double pattern used across this plan).
- Produces: `decide_tools(llm, question: str) -> list[str]`, values drawn from `{"rag", "sql", "escalate"}`.

- [ ] **Step 1: Create `src/logiops/agent/__init__.py`**

Empty file.

- [ ] **Step 2: Write the failing test**

```python
# tests/test_router.py
from logiops.agent.router import decide_tools


class FakeLLM:
    def __init__(self, content: str):
        self._content = content

    def invoke(self, prompt: str):
        class Response:
            content = self._content

        return Response()


def test_decide_tools_parses_multiple_tools():
    llm = FakeLLM("rag, sql")
    assert decide_tools(llm, "¿Por qué se retrasó mi pedido y qué dice el SLA?") == ["rag", "sql"]


def test_decide_tools_defaults_to_escalate_on_empty_response():
    llm = FakeLLM("ninguna")
    assert decide_tools(llm, "algo raro") == ["escalate"]


def test_decide_tools_ignores_invalid_values():
    llm = FakeLLM("rag, volando")
    assert decide_tools(llm, "pregunta") == ["rag"]
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/test_router.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'logiops.agent.router'`

- [ ] **Step 4: Write minimal implementation**

```python
# src/logiops/agent/router.py
from __future__ import annotations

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
    raw_tools = [t.strip().lower() for t in response.content.split(",")]
    tools = [t for t in raw_tools if t in VALID_TOOLS]
    return tools or ["escalate"]
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_router.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/logiops/agent/__init__.py src/logiops/agent/router.py tests/test_router.py
git commit -m "feat: add agent tool router"
```

---

### Task 9: Orchestrator graph (wiring + multi-turn memory)

**Files:**
- Create: `src/logiops/agent/state.py`
- Create: `src/logiops/agent/orchestrator.py`
- Test: `tests/test_orchestrator.py`

**Interfaces:**
- Consumes: `decide_tools` from Task 8; `RagTool.query` from Task 4 (returns objects with `.text`, `.source`); `SqlTool.run` from Task 6 (returns object with `.sql`, `.rows`); `EscalationTool.escalate` from Task 7.
- Produces: `AgentState` (TypedDict); `build_orchestrator(llm, rag_tool, sql_tool, escalation_tool)` returning a compiled LangGraph runnable whose `.invoke(state: dict) -> dict` accepts `{"conversation_id": str, "question": str, "history": list[dict]}` (`history` items shaped `{"question": str, "answer": str}`) and returns a dict including `answer: str`, `sources: list[str]`, `escalated: bool`.

- [ ] **Step 1: Write the failing test**

```python
# tests/test_orchestrator.py
from logiops.agent.orchestrator import build_orchestrator


class FakeLLM:
    def __init__(self, responses: list[str]):
        self._responses = list(responses)
        self.prompts = []

    def invoke(self, prompt: str):
        self.prompts.append(prompt)

        class Response:
            content = self._responses.pop(0)

        return Response()


class FakeRagTool:
    def query(self, question, k=3):
        class Result:
            text = "TransAndes entrega en 24 horas."
            source = "sla.md"

        return [Result()]


class FakeSqlTool:
    def run(self, question):
        class Result:
            sql = "SELECT estado FROM shipments WHERE order_id = 4521"
            rows = [{"estado": "retrasado"}]

        return Result()


class FakeEscalationTool:
    def __init__(self):
        self.calls = []

    def escalate(self, reason, question, conversation_id):
        self.calls.append((reason, question, conversation_id))


def test_orchestrator_combines_rag_and_sql():
    llm = FakeLLM(responses=["rag, sql", "El pedido 4521 está retrasado según [sla.md]."])
    agent = build_orchestrator(llm, FakeRagTool(), FakeSqlTool(), FakeEscalationTool())

    result = agent.invoke(
        {"conversation_id": "conv-1", "question": "¿Por qué está retrasado el pedido 4521?", "history": []}
    )

    assert "retrasado" in result["answer"]
    assert "sla.md" in result["sources"]
    assert "database" in result["sources"]


def test_orchestrator_escalates_when_router_says_so():
    llm = FakeLLM(responses=["escalate", "Tu caso fue registrado."])
    escalation_tool = FakeEscalationTool()
    agent = build_orchestrator(llm, FakeRagTool(), FakeSqlTool(), escalation_tool)

    result = agent.invoke(
        {"conversation_id": "conv-2", "question": "Quiero un reembolso ya", "history": []}
    )

    assert result["escalated"] is True
    assert len(escalation_tool.calls) == 1
    assert "escalado a un agente humano" in result["answer"]


def test_orchestrator_includes_history_in_synthesis_prompt():
    llm = FakeLLM(responses=["sql", "El pedido sigue retrasado."])
    agent = build_orchestrator(llm, FakeRagTool(), FakeSqlTool(), FakeEscalationTool())

    history = [{"question": "¿Dónde está el pedido 4521?", "answer": "Está en tránsito."}]
    result = agent.invoke(
        {"conversation_id": "conv-3", "question": "¿Y ahora qué estado tiene?", "history": history}
    )

    synthesis_prompt = llm.prompts[-1]
    assert "Está en tránsito." in synthesis_prompt
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_orchestrator.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'logiops.agent.orchestrator'`

- [ ] **Step 3: Write minimal implementation**

```python
# src/logiops/agent/state.py
from __future__ import annotations

from typing import TypedDict


class AgentState(TypedDict, total=False):
    conversation_id: str
    question: str
    history: list[dict]
    tool_calls: list[str]
    rag_results: list[dict]
    sql_result: dict | None
    escalated: bool
    answer: str
    sources: list[str]
```

```python
# src/logiops/agent/orchestrator.py
from __future__ import annotations

from langgraph.graph import END, StateGraph

from logiops.agent.router import decide_tools
from logiops.agent.state import AgentState

SYNTHESIS_PROMPT = """Responde la pregunta del usuario usando únicamente la \
siguiente información. Cita la fuente de cada dato que uses.

Historial de la conversación:
{history_context}

Pregunta: {question}

Información de documentos:
{rag_context}

Información de base de datos:
{sql_context}

Respuesta:"""


def build_orchestrator(llm, rag_tool, sql_tool, escalation_tool):
    def route_node(state: AgentState) -> AgentState:
        tools = decide_tools(llm, state["question"])
        return {**state, "tool_calls": tools}

    def rag_node(state: AgentState) -> AgentState:
        if "rag" not in state["tool_calls"]:
            return state
        results = rag_tool.query(state["question"])
        return {**state, "rag_results": [{"text": r.text, "source": r.source} for r in results]}

    def sql_node(state: AgentState) -> AgentState:
        if "sql" not in state["tool_calls"]:
            return state
        result = sql_tool.run(state["question"])
        return {**state, "sql_result": {"sql": result.sql, "rows": result.rows}}

    def escalate_node(state: AgentState) -> AgentState:
        if "escalate" not in state["tool_calls"]:
            return {**state, "escalated": False}
        escalation_tool.escalate(
            reason="tool router marked this question for escalation",
            question=state["question"],
            conversation_id=state["conversation_id"],
        )
        return {**state, "escalated": True}

    def synthesize_node(state: AgentState) -> AgentState:
        rag_context = "\n".join(
            f"[{r['source']}] {r['text']}" for r in state.get("rag_results", [])
        ) or "N/A"
        sql_context = str(state.get("sql_result", {}).get("rows", [])) or "N/A"
        history_context = "\n".join(
            f"Usuario: {h['question']}\nAgente: {h['answer']}" for h in state.get("history", [])
        ) or "N/A"

        prompt = SYNTHESIS_PROMPT.format(
            question=state["question"],
            rag_context=rag_context,
            sql_context=sql_context,
            history_context=history_context,
        )
        answer = llm.invoke(prompt).content

        sources = [r["source"] for r in state.get("rag_results", [])]
        if state.get("sql_result"):
            sources.append("database")
        if state.get("escalated"):
            answer += "\n\nEste caso fue escalado a un agente humano."

        return {**state, "answer": answer, "sources": sources}

    graph = StateGraph(AgentState)
    graph.add_node("route", route_node)
    graph.add_node("rag", rag_node)
    graph.add_node("sql", sql_node)
    graph.add_node("escalate", escalate_node)
    graph.add_node("synthesize", synthesize_node)

    graph.set_entry_point("route")
    graph.add_edge("route", "rag")
    graph.add_edge("rag", "sql")
    graph.add_edge("sql", "escalate")
    graph.add_edge("escalate", "synthesize")
    graph.add_edge("synthesize", END)

    return graph.compile()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/test_orchestrator.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/logiops/agent/state.py src/logiops/agent/orchestrator.py tests/test_orchestrator.py
git commit -m "feat: add LangGraph orchestrator with multi-turn memory"
```

---

### Task 10: FastAPI service

**Files:**
- Create: `src/logiops/api/__init__.py`
- Create: `src/logiops/api/main.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `build_orchestrator` from Task 9; `get_settings` from Task 1; `get_chat_model` from Task 5; `RagTool` from Task 4; `SqlTool` from Task 6; `EscalationTool` from Task 7; `get_engine` from Task 3.
- Produces: FastAPI `app` with `POST /chat` accepting `{"conversation_id": str | None, "question": str}` and returning `{"conversation_id": str, "answer": str, "sources": list[str]}`.

- [ ] **Step 1: Create `src/logiops/api/__init__.py`**

Empty file.

- [ ] **Step 2: Write the failing test**

```python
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
```

- [ ] **Step 3: Run test to verify it fails**

Run: `pytest tests/test_api.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'logiops.api.main'`

- [ ] **Step 4: Write minimal implementation**

```python
# src/logiops/api/main.py
from __future__ import annotations

import uuid

from fastapi import Depends, FastAPI
from pydantic import BaseModel

from logiops.agent.orchestrator import build_orchestrator
from logiops.config import get_settings
from logiops.db.loader import get_engine
from logiops.llm.provider import get_chat_model
from logiops.tools.escalation_tool import EscalationTool
from logiops.tools.rag_tool import RagTool
from logiops.tools.sql_tool import SqlTool

app = FastAPI(title="LogiOps Agent")

_conversations: dict[str, list[dict]] = {}


class ChatRequest(BaseModel):
    conversation_id: str | None = None
    question: str


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    sources: list[str]


def get_agent():
    settings = get_settings()
    llm = get_chat_model(settings)
    rag_tool = RagTool(persist_dir=settings.chroma_persist_dir)
    sql_tool = SqlTool(engine=get_engine(settings.database_url), llm=llm)
    escalation_tool = EscalationTool(log_path="./data/escalations.jsonl")
    return build_orchestrator(llm, rag_tool, sql_tool, escalation_tool)


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest, agent=Depends(get_agent)) -> ChatResponse:
    conversation_id = request.conversation_id or str(uuid.uuid4())
    history = _conversations.get(conversation_id, [])

    result = agent.invoke(
        {"conversation_id": conversation_id, "question": request.question, "history": history}
    )

    _conversations.setdefault(conversation_id, []).append(
        {"question": request.question, "answer": result["answer"]}
    )

    return ChatResponse(
        conversation_id=conversation_id,
        answer=result["answer"],
        sources=result.get("sources", []),
    )
```

- [ ] **Step 5: Run test to verify it passes**

Run: `pytest tests/test_api.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/logiops/api/ tests/test_api.py
git commit -m "feat: add FastAPI chat endpoint"
```

---

### Task 11: Streamlit demo UI

**Files:**
- Create: `ui/streamlit_app.py`

**Interfaces:**
- Consumes: `POST /chat` from Task 10 over HTTP (no direct Python import — it's a separate client process).

This task has no automated test: Streamlit apps aren't meaningfully unit-testable with plain pytest, and adding the `streamlit.testing` harness is disproportionate for this project's scope. Verify manually instead (Step 3).

- [ ] **Step 1: Create `ui/streamlit_app.py`**

```python
# ui/streamlit_app.py
import requests
import streamlit as st

API_URL = "http://localhost:8000/chat"

st.set_page_config(page_title="LogiOps Agent", page_icon="📦")
st.title("LogiOps Agent")
st.caption("Asistente de operaciones logísticas — RAG + SQL + escalamiento")

if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

question = st.chat_input("Escribe tu pregunta sobre pedidos, envíos o inventario...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    response = requests.post(
        API_URL,
        json={"conversation_id": st.session_state.conversation_id, "question": question},
        timeout=60,
    )
    data = response.json()
    st.session_state.conversation_id = data["conversation_id"]

    answer = data["answer"]
    if data.get("sources"):
        answer += "\n\n**Fuentes:** " + ", ".join(data["sources"])

    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.write(answer)
```

- [ ] **Step 2: Start the API in one terminal**

Run: `uvicorn logiops.api.main:app --reload`

- [ ] **Step 3: Start Streamlit and manually verify**

Run: `streamlit run ui/streamlit_app.py`

Manually check: ask a question mixing RAG + SQL (e.g. "¿por qué está retrasado el pedido X y qué dice el SLA?"), confirm the answer renders with a "Fuentes" line, and confirm a second message in the same session keeps the same `conversation_id` (check via browser dev tools or by asking a follow-up that references "eso").

- [ ] **Step 4: Commit**

```bash
git add ui/streamlit_app.py
git commit -m "feat: add streamlit demo UI"
```

---

### Task 12: Evaluation harness

**Files:**
- Create: `eval/__init__.py`
- Create: `eval/dataset.py`
- Create: `eval/run_eval.py`
- Test: `tests/test_eval.py`

**Interfaces:**
- Consumes: `RagTool.query` (Task 4) and `SqlTool.generate_sql` (Task 6) shapes.
- Produces: `evaluate_rag(rag_tool, k: int = 3) -> dict` (`{"precision_at_k": float, "total": int}`); `evaluate_sql(sql_tool) -> dict` (`{"valid_sql_rate": float, "total": int}`).

- [ ] **Step 1: Create `eval/__init__.py`**

Empty file.

- [ ] **Step 2: Create `eval/dataset.py`**

```python
# eval/dataset.py
RAG_EVAL_SET = [
    {
        "question": "¿Cuál es el SLA de entrega de TransAndes?",
        "expected_source": "sla_transportistas.md",
    },
    {
        "question": "¿Cuántos días tengo para devolver un producto de electrónica?",
        "expected_source": "politicas_devolucion.md",
    },
    {
        "question": "¿Qué debo hacer si un pedido llega dañado?",
        "expected_source": "manual_excepciones.md",
    },
]

SQL_EVAL_SET = [
    {
        "question": "¿Cuántos clientes hay registrados?",
        "expected_sql_contains": ["count", "customers"],
    },
    {
        "question": "¿Qué transportistas cubren Bogotá?",
        "expected_sql_contains": ["carriers", "bogot"],
    },
]
```

- [ ] **Step 3: Write the failing test**

```python
# tests/test_eval.py
from eval.dataset import RAG_EVAL_SET, SQL_EVAL_SET
from eval.run_eval import evaluate_rag, evaluate_sql


class FakeRagResult:
    def __init__(self, source):
        self.source = source


class FakeRagTool:
    def __init__(self, mapping):
        self._mapping = mapping

    def query(self, question, k=3):
        return [FakeRagResult(self._mapping[question])]


class FakeSqlTool:
    def __init__(self, mapping):
        self._mapping = mapping

    def generate_sql(self, question):
        return self._mapping[question]


def test_evaluate_rag_computes_precision_at_k():
    mapping = {case["question"]: case["expected_source"] for case in RAG_EVAL_SET}
    rag_tool = FakeRagTool(mapping)

    metrics = evaluate_rag(rag_tool)

    assert metrics["precision_at_k"] == 1.0
    assert metrics["total"] == len(RAG_EVAL_SET)


def test_evaluate_sql_computes_valid_sql_rate():
    mapping = {
        "¿Cuántos clientes hay registrados?": "SELECT COUNT(*) FROM customers",
        "¿Qué transportistas cubren Bogotá?": "SELECT * FROM carriers WHERE zona_cobertura = 'Bogotá'",
    }
    sql_tool = FakeSqlTool(mapping)

    metrics = evaluate_sql(sql_tool)

    assert metrics["valid_sql_rate"] == 1.0
    assert metrics["total"] == len(SQL_EVAL_SET)
```

- [ ] **Step 4: Run test to verify it fails**

Run: `pytest tests/test_eval.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'eval.run_eval'`

- [ ] **Step 5: Write minimal implementation**

```python
# eval/run_eval.py
from __future__ import annotations

from eval.dataset import RAG_EVAL_SET, SQL_EVAL_SET
from logiops.config import get_settings
from logiops.db.loader import get_engine
from logiops.llm.provider import get_chat_model
from logiops.tools.rag_tool import RagTool
from logiops.tools.sql_tool import SqlTool


def evaluate_rag(rag_tool, k: int = 3) -> dict:
    hits = 0
    for case in RAG_EVAL_SET:
        results = rag_tool.query(case["question"], k=k)
        sources = [r.source for r in results]
        if case["expected_source"] in sources:
            hits += 1
    return {"precision_at_k": hits / len(RAG_EVAL_SET), "total": len(RAG_EVAL_SET)}


def evaluate_sql(sql_tool) -> dict:
    hits = 0
    for case in SQL_EVAL_SET:
        sql = sql_tool.generate_sql(case["question"]).lower()
        if all(term in sql for term in case["expected_sql_contains"]):
            hits += 1
    return {"valid_sql_rate": hits / len(SQL_EVAL_SET), "total": len(SQL_EVAL_SET)}


def main() -> None:
    settings = get_settings()
    llm = get_chat_model(settings)
    rag_tool = RagTool(persist_dir=settings.chroma_persist_dir)
    sql_tool = SqlTool(engine=get_engine(settings.database_url), llm=llm)

    print("RAG eval:", evaluate_rag(rag_tool))
    print("SQL eval:", evaluate_sql(sql_tool))


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: Run test to verify it passes**

Run: `pytest tests/test_eval.py -v`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add eval/ tests/test_eval.py
git commit -m "feat: add RAG and SQL evaluation harness"
```

---

## Post-plan checklist

- [ ] Run the full suite once: `pytest -v` — all tasks' tests green together.
- [ ] Run `python scripts/seed_db.py` against the Dockerized Postgres (`docker compose up -d`) for a real end-to-end manual smoke test.
- [ ] Run `python -m eval.run_eval` against the real Postgres + Chroma + OpenRouter setup and paste the numbers into `docs/evaluation.md`.
