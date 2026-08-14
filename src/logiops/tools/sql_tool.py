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

# Tokenizes string literals and comments in a single left-to-right scan.
# A string literal and a comment can never start at the same character
# position (strings start with `'`, comments start with `-` or `/`), so a
# single combined pattern resolves the ambiguity correctly - unlike running
# comment-stripping and string-blanking as two separate passes, which lets a
# `--` inside a properly-closed string literal be misread as starting a real
# comment and silently erase a real mutating keyword that follows it.
_TOKEN_RE = re.compile(
    r"'(?:[^']|'')*'"  # string literal (SQL's '' escape convention)
    r"|--[^\n]*"  # line comment
    r"|/\*.*?\*/",  # block comment
    re.DOTALL,
)


def _strip_code_fence(raw: str) -> str:
    """Strip a markdown code fence (e.g. ```sql ... ```) found anywhere in the text.

    If a fenced block is found (even surrounded by prose), its contents are
    extracted. If multiple fenced blocks are present, the first one is used.
    If no fence is found at all, the original text is returned unchanged.
    """
    match = _CODE_FENCE_RE.search(raw.strip())
    return match.group(1).strip() if match else raw


def _sanitize_for_scan(sql: str) -> str:
    """Blank string literal contents and strip comments in a single combined pass.

    String literals are replaced with an empty literal (`''`) so their
    contents can't be mistaken for forbidden keywords or stray
    statement-separating semicolons. Comments are replaced with a single
    space. Doing both in one regex substitution (rather than two separate
    passes) avoids a `--` inside a genuine string literal being misread as
    starting a comment, which would erase real SQL that follows it.
    """

    def _replace(match: re.Match) -> str:
        text = match.group(0)
        if text.startswith("'"):
            return "''"
        return " "

    return _TOKEN_RE.sub(_replace, sql)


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
    7. Blanks string literal contents and strips comments in a SINGLE combined
       pass (see `_sanitize_for_scan`) so that a `--` inside a properly-closed
       string literal can't be misread as starting a comment and hide a real
       mutating keyword that follows it, and so values like 'delete' or
       'call center' aren't false positives
    """
    # Tokenize comments and string literals together in one pass. Doing this
    # as a single combined regex (instead of stripping comments first and
    # then blanking strings as two separate passes) is essential: since a
    # string and a comment can never start at the same position, one pass
    # resolves the ambiguity correctly with no ordering bug.
    scan_target = _sanitize_for_scan(sql)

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
