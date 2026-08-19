from __future__ import annotations

import re
from dataclasses import dataclass

from sqlalchemy import text
from sqlalchemy.engine import Engine

SCHEMA_DESCRIPTION = """
customers(id, nombre, ciudad, tipo_cliente)
warehouses(id, nombre, ciudad, capacidad)
inventory(id, warehouse_id, sku, producto, stock, stock_minimo, precio_unitario)
carriers(id, nombre, zona_cobertura, sla_horas_entrega)
orders(id, customer_id, fecha, estado, total)
  - orders.estado solo puede ser: pendiente, en_proceso, enviado, entregado, cancelado
order_items(id, order_id, sku, cantidad)
shipments(id, order_id, carrier_id, warehouse_id, estado, fecha_despacho,
          fecha_estimada, fecha_real, incidencia)
  - shipments.estado solo puede ser: en_transito, entregado, retrasado, perdido

IMPORTANTE: orders.estado y shipments.estado son columnas DISTINTAS con
valores DISTINTOS. "retrasado" y "perdido" SOLO existen en shipments.estado
— orders.estado nunca tiene esos valores. Para preguntas sobre envíos
retrasados, perdidos, o en tránsito, filtra por shipments.estado (haciendo
JOIN con shipments si es necesario), nunca por orders.estado.

IMPORTANTE: no existe llave foránea directa entre inventory y shipments.
Para relacionar un SKU de inventory con el envío o transportista que lo
entregó, la única ruta correcta es: inventory.sku = order_items.sku, luego
order_items.order_id = shipments.order_id, luego shipments.carrier_id =
carriers.id. NUNCA compares inventory.id o inventory.warehouse_id
directamente contra shipments.warehouse_id: son conceptos distintos
(inventory.warehouse_id es dónde se almacena ese SKU; shipments.warehouse_id
es desde dónde se despachó ESE envío en particular — no tienen por qué
coincidir, y comparar inventory.id contra shipments.warehouse_id no tiene
ningún sentido relacional).

IMPORTANTE: nunca uses la forma "LIMIT filas_a_saltar, cantidad" (sintaxis
de MySQL). Esta base de datos es SQLite/PostgreSQL — usa siempre "LIMIT n"
para traer los primeros n resultados (el ORDER BY ya define el orden), o
"LIMIT n OFFSET m" si de verdad necesitas saltar filas. Ejemplo: para "el
top 1" escribe "ORDER BY columna DESC LIMIT 1", NUNCA "LIMIT 5, 1" — esta
última sintaxis salta las primeras 5 filas y devuelve la sexta, lo cual
casi nunca es lo que se pidió y puede devolver cero filas si hay pocas.
"""

NL2SQL_PROMPT = """Eres un experto en SQL. Dado el siguiente esquema:

{schema}

Historial de la conversación (úsalo solo para entender preguntas de
seguimiento que dependen de contexto previo, p. ej. a qué transportista o
pedido se refiere "y qué pasa si..."):
{history_context}

Convierte la pregunta del usuario en una única consulta SQL de solo lectura
(SELECT). Responde solo con el SQL, sin explicaciones ni bloques de código.

Pregunta: {question}
SQL:"""


class NotSelectQueryError(ValueError):
    pass


_CODE_FENCE_RE = re.compile(r"```(?:sql)?\s*\n?(.*?)\n?```", re.DOTALL | re.IGNORECASE)

# Tokenizes string literals, quoted/bracketed identifiers, and comments in a
# single left-to-right scan. None of these token kinds can start at the same
# character position as another (strings start with `'`, double-quoted
# identifiers with `"`, bracketed identifiers with `[`, comments with `-` or
# `/`), so a single combined pattern resolves the ambiguity correctly -
# unlike running comment-stripping and string-blanking as separate passes,
# which lets a stray `--` or `'` inside a properly-closed literal/identifier
# be misread as starting a real comment or string, silently erasing a real
# mutating keyword that follows it.
_TOKEN_RE = re.compile(
    r"'(?:[^']|'')*'"  # single-quoted string literal (SQL's '' escape convention)
    r'|"(?:[^"]|"")*"'  # double-quoted identifier
    r"|\[[^\]]*\]"  # bracketed identifier
    r"|`(?:[^`]|``)*`"  # backtick-quoted identifier (SQLite/MySQL compatibility)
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
    """Blank string literals, tokenize quoted identifiers, and strip comments
    in a single combined pass.

    - Single-quoted string literals are replaced with an empty literal (`''`)
      so their contents can't be mistaken for forbidden keywords or stray
      statement-separating semicolons.
    - Double-quoted, bracketed, and backtick-quoted identifiers are kept
      as-is: they aren't string content (so nothing needs blanking), but
      they must still be consumed as a single token so a stray `'` inside
      one (e.g. `"a'"`, `` `a'` ``) can't desync the scan and get misread as
      opening/closing an unrelated string literal.
    - Comments are replaced with a single space (not removed entirely) - a
      SQL comment is semantically a token separator, so this is what a real
      SQL engine treats it as. This intentionally still allows
      comment-obfuscated keyword splits like `DE/**/LETE` to sanitize to
      "DE LETE" rather than "DELETE": that string isn't valid executable SQL
      to any real engine in the first place (no engine glues two identifier
      fragments across a comment into one keyword), so it would fail at
      execution with a syntax error regardless of what this validator
      returns - trying to reject it here bought nothing and, when
      implemented as removing the comment outright, an obfuscation like
      `DELETE/**/FROM` (already-complete keywords merely separated by a
      comment, which SQLite parses and executes just fine) collapsed into
      "DELETEFROM"/"DELETE FROM" in a way that (depending on exact spacing)
      could dodge the keyword regex - a real, exploitable regression. Hence:
      space, not empty.

    Doing all of this in one combined regex substitution (rather than
    separate passes) is essential: since none of these token kinds can start
    at the same character position as another, a single left-to-right scan
    resolves the ambiguity correctly, whereas stripping comments and
    blanking strings/identifiers separately lets a stray `--` or `'` inside
    a genuine literal/identifier be misread as starting a different token
    kind, silently erasing real SQL that follows it.

    NOTE - this is a best-effort pre-filter, not a complete guarantee: it
    does not attempt to tokenize every dialect-specific quoting/comment form
    that exists across SQL engines (e.g. PostgreSQL dollar-quoted strings
    `$$...$$`/`$tag$...$tag$`, `E'...'` backslash-escaped literals, or nested
    block comments). Chasing every such form here is unbounded whack-a-mole.
    For this project's PostgreSQL deployment, the actual safety boundary
    against a write is the read-only transaction `SqlTool.run` opens at the
    protocol level (see its docstring), which refuses any write regardless
    of whether this regex correctly parsed the query.
    """

    def _replace(match: re.Match) -> str:
        text = match.group(0)
        if text.startswith("'"):
            return "''"
        if text.startswith('"') or text.startswith("[") or text.startswith("`"):
            return text  # identifiers: keep as-is, just tokenized safely
        return " "  # comment: a token separator, not empty string

    return _TOKEN_RE.sub(_replace, sql)


def is_select_only(sql: str) -> bool:
    """
    Validate that SQL LOOKS LIKE a safe, read-only SELECT query.

    IMPORTANT - honest framing: this is a best-effort syntactic pre-filter,
    not a complete safety guarantee. It catches common LLM-generated mutation
    patterns (plain mutations, semicolon-stacked statements, comment- or
    CTE-obfuscated mutations, non-blocklisted mutating keywords) but a
    hand-rolled regex tokenizer can always be one SQL-dialect quoting/comment
    form behind a real parser (see `_sanitize_for_scan`'s docstring for
    examples of forms intentionally NOT handled here, e.g. PostgreSQL
    dollar-quoted strings). For this project's PostgreSQL deployment, the
    actual safety boundary against a write is the read-only transaction that
    `SqlTool.run` opens at the protocol level, which PostgreSQL itself
    enforces regardless of whether this function correctly parsed the query.
    This function should be treated as defense-in-depth, not the sole guard.

    Hardenings:
    1. Strips -- line comments and /* */ block comments
    2. Rejects multiple statements (semicolon before end means stacked statement)
    3. Uses word-boundary regex to match forbidden keywords (fixes false positives
       like "created_at" matching "create" substring)
    4. Expanded forbidden list includes REPLACE, TRUNCATE, EXEC, GRANT, PRAGMA, etc.
    5. Rejects more than one trailing semicolon (e.g. "SELECT 1;;;")
    6. Accepts read-only CTEs (WITH ... SELECT ...) in addition to plain SELECT
    7. Blanks string literal contents, tokenizes quoted/bracketed/backtick
       identifiers, and replaces comments with a token-separating space, all
       in a SINGLE combined pass (see `_sanitize_for_scan`) so that a stray
       `--` or `'` inside a properly-closed literal/identifier can't be
       misread as starting a different token kind and hide a real mutating
       keyword that follows it, and so values like 'delete' or 'call center'
       aren't false positives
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

    def generate_sql(self, question: str, history: list[dict] | None = None) -> str:
        history_context = (
            "\n".join(f"Usuario: {h['question']}\nAgente: {h['answer']}" for h in (history or []))
            or "N/A"
        )
        prompt = NL2SQL_PROMPT.format(
            schema=SCHEMA_DESCRIPTION, question=question, history_context=history_context
        )
        raw = self._llm.invoke(prompt).content.strip()
        return _strip_code_fence(raw)

    def run(self, question: str, history: list[dict] | None = None) -> SqlToolResult:
        """Generate SQL for `question`, validate it, and execute it read-only.

        `is_select_only` is a best-effort syntactic pre-filter (see its
        docstring) - it is not the real safety boundary. For a PostgreSQL
        engine, the actual guarantee against a write comes from opening the
        connection in a read-only transaction at the protocol level
        (`postgresql_readonly=True`, which issues `SET TRANSACTION READ
        ONLY`): PostgreSQL itself then refuses any write regardless of
        whether the query was disguised in a form the regex validator didn't
        recognize (e.g. dollar-quoted strings, `E'...'` escapes, nested
        comments). This is not applied to SQLite: SQLAlchemy has no
        equivalent protocol-level read-only transaction option for it, and
        this project's SQLite usage is test/dev-only with synthetic data.
        """
        sql = self.generate_sql(question, history)
        if not is_select_only(sql):
            raise NotSelectQueryError(f"Generated query is not a read-only SELECT: {sql}")

        with self._engine.connect() as conn:
            if self._engine.dialect.name == "postgresql":
                conn = conn.execution_options(postgresql_readonly=True)
            result = conn.execute(text(sql))
            rows = [dict(row) for row in result.mappings()]

        return SqlToolResult(sql=sql, rows=rows)
