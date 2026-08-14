from __future__ import annotations

import re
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


_CODE_FENCE_RE = re.compile(r"^```(?:sql)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


def _strip_code_fence(raw: str) -> str:
    """Strip a leading/trailing markdown code fence (e.g. ```sql ... ```) if present."""
    match = _CODE_FENCE_RE.match(raw.strip())
    return match.group(1).strip() if match else raw


def is_select_only(sql: str) -> bool:
    """
    Validate that SQL is a safe, read-only SELECT query.

    Hardenings:
    1. Strips -- line comments and /* */ block comments
    2. Rejects multiple statements (semicolon before end means stacked statement)
    3. Uses word-boundary regex to match forbidden keywords (fixes false positives
       like "created_at" matching "create" substring)
    4. Expanded forbidden list includes REPLACE, TRUNCATE, EXEC, GRANT, PRAGMA, etc.
    """
    # Strip comments first to remove obfuscation like DE/**/LETE
    # Remove /* ... */ block comments
    sql_no_block_comments = re.sub(r'/\*.*?\*/', '', sql, flags=re.DOTALL)
    # Remove -- line comments
    sql_no_comments = re.sub(r'--.*$', '', sql_no_block_comments, flags=re.MULTILINE)

    # Strip whitespace and check for multiple statements
    # Only allow at most one semicolon, and only as trailing character
    stripped = sql_no_comments.strip().rstrip(";").strip()

    # Check if there's any semicolon left (indicates a second statement)
    if ";" in stripped:
        return False

    # Must start with SELECT (case-insensitive)
    if not stripped.lower().startswith("select"):
        return False

    # Check for forbidden keywords using word boundaries (case-insensitive)
    # Expanded list includes REPLACE, TRUNCATE, EXEC, EXECUTE, GRANT, REVOKE, ATTACH, PRAGMA, VACUUM, MERGE, CALL
    forbidden_pattern = r'\b(insert|update|delete|drop|alter|create|replace|truncate|exec|execute|grant|revoke|attach|pragma|vacuum|merge|call)\b'
    if re.search(forbidden_pattern, stripped, flags=re.IGNORECASE):
        return False

    return True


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
        raw = self._llm.invoke(prompt).content.strip()
        return _strip_code_fence(raw)

    def run(self, question: str) -> SqlToolResult:
        sql = self.generate_sql(question)
        if not is_select_only(sql):
            raise NotSelectQueryError(f"Generated query is not a read-only SELECT: {sql}")

        with self._engine.connect() as conn:
            result = conn.execute(text(sql))
            rows = [dict(row) for row in result.mappings()]

        return SqlToolResult(sql=sql, rows=rows)
