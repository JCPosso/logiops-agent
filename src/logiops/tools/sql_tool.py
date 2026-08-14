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


_CODE_FENCE_RE = re.compile(r"```(?:sql)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)

# Matches SQL single-quoted string literals, honoring the standard '' escape
# convention (e.g. 'don''t'). Used only to blank out literal contents before
# scanning for forbidden keywords / stray semicolons - never for the
# startswith("select"/"with") check.
_STRING_LITERAL_RE = re.compile(r"'(?:[^']|'')*'")


def _strip_code_fence(raw: str) -> str:
    """Strip a markdown code fence (e.g. ```sql ... ```) found anywhere in the text.

    If a fenced block is found (even surrounded by prose), its contents are
    extracted. If multiple fenced blocks are present, the first one is used.
    If no fence is found at all, the original text is returned unchanged.
    """
    match = _CODE_FENCE_RE.search(raw.strip())
    return match.group(1).strip() if match else raw


def _blank_string_literals(sql: str) -> str:
    """Replace the contents of single-quoted string literals with an empty literal.

    This prevents forbidden-keyword and stray-semicolon detection from
    triggering on legitimate values inside string literals (e.g. a WHERE
    clause filtering on estado = 'call center').
    """
    return _STRING_LITERAL_RE.sub("''", sql)


def is_select_only(sql: str) -> bool:
    """
    Validate that SQL is a safe, read-only SELECT query.

    Hardenings:
    1. Strips -- line comments and /* */ block comments
    2. Rejects multiple statements (semicolon before end means stacked statement)
    3. Uses word-boundary regex to match forbidden keywords (fixes false positives
       like "created_at" matching "create" substring)
    4. Expanded forbidden list includes REPLACE, TRUNCATE, EXEC, GRANT, PRAGMA, etc.
    5. Rejects more than one trailing semicolon (e.g. "SELECT 1;;;")
    6. Accepts read-only CTEs (WITH ... SELECT ...) in addition to plain SELECT
    7. Blanks out single-quoted string literal contents before the keyword/
       semicolon scan so values like 'delete' or 'call center' aren't false
       positives
    """
    # Strip comments first to remove obfuscation like DE/**/LETE
    # Remove /* ... */ block comments
    sql_no_block_comments = re.sub(r'/\*.*?\*/', '', sql, flags=re.DOTALL)
    # Remove -- line comments
    sql_no_comments = re.sub(r'--.*$', '', sql_no_block_comments, flags=re.MULTILINE)

    # Blank out string literal contents so their contents can't be mistaken for
    # forbidden keywords or stray statement-separating semicolons.
    scan_target = _blank_string_literals(sql_no_comments)

    # Strip whitespace and remove at most one trailing semicolon.
    stripped = scan_target.strip()
    if stripped.endswith(";"):
        stripped = stripped[:-1].rstrip()

    # Check if there's any semicolon left (indicates a second statement, or
    # more than one trailing semicolon)
    if ";" in stripped:
        return False

    # Must start with SELECT or WITH (case-insensitive) - WITH allows
    # legitimate read-only CTEs.
    lowered = stripped.lower()
    if not (lowered.startswith("select") or lowered.startswith("with")):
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
