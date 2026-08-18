import pytest

from logiops.db.loader import get_engine, init_schema, load_dataset
from logiops.tools.sql_tool import NotSelectQueryError, SqlTool, _strip_code_fence, is_select_only


class FakeLLM:
    def __init__(self, sql: str):
        self._sql = sql
        self.prompts = []

    def invoke(self, prompt: str):
        self.prompts.append(prompt)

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


def test_generate_sql_includes_history_for_followup_questions(seeded_engine):
    llm = FakeLLM("SELECT nombre FROM customers WHERE id = 1")
    tool = SqlTool(engine=seeded_engine, llm=llm)
    history = [{"question": "¿Cuál es el SLA de TransAndes?", "answer": "24 horas."}]

    tool.generate_sql("¿y qué pasa si se retrasa?", history=history)

    assert "TransAndes" in llm.prompts[-1]
    assert "24 horas." in llm.prompts[-1]


def test_generate_sql_without_history_shows_na():
    llm = FakeLLM("SELECT 1")
    tool = SqlTool(engine=None, llm=llm)

    tool.generate_sql("¿cuántos pedidos hay?")

    assert "N/A" in llm.prompts[-1]


class FakeDialect:
    def __init__(self, name: str):
        self.name = name


class FakeResult:
    def mappings(self):
        return [{"one": 1}]


class FakeConnection:
    """Records execution_options() calls so tests can assert the real
    protocol-level read-only-transaction safety boundary (postgresql_readonly)
    is actually requested, without needing a real PostgreSQL server."""

    def __init__(self):
        self.execution_options_calls: list[dict] = []

    def execution_options(self, **kwargs):
        self.execution_options_calls.append(kwargs)
        return self

    def execute(self, stmt):
        return FakeResult()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeEngine:
    def __init__(self, dialect_name: str):
        self.dialect = FakeDialect(dialect_name)
        self.last_connection: FakeConnection | None = None

    def connect(self):
        self.last_connection = FakeConnection()
        return self.last_connection


def test_sql_tool_opens_postgresql_readonly_transaction_for_postgres_engine():
    """For a PostgreSQL-dialect engine, SqlTool.run must request a read-only
    transaction at the protocol level (postgresql_readonly=True). This is
    the real safety boundary against a write - it doesn't depend on
    is_select_only having parsed the query correctly, so it also closes
    dialect-specific bypass forms (e.g. dollar-quoted strings) the regex
    validator doesn't attempt to handle.
    """
    engine = FakeEngine("postgresql")
    tool = SqlTool(engine=engine, llm=FakeLLM("SELECT 1"))

    tool.run("test question")

    assert engine.last_connection is not None
    assert engine.last_connection.execution_options_calls == [{"postgresql_readonly": True}]


def test_sql_tool_does_not_request_postgresql_readonly_for_sqlite_engine():
    """The postgresql_readonly execution option must only be requested for a
    postgresql-dialect engine, not for sqlite (which has no equivalent
    protocol-level option in SQLAlchemy)."""
    engine = FakeEngine("sqlite")
    tool = SqlTool(engine=engine, llm=FakeLLM("SELECT 1"))

    tool.run("test question")

    assert engine.last_connection is not None
    assert engine.last_connection.execution_options_calls == []


# Additional tests for security hardening
def test_is_select_only_rejects_comment_obfuscated_stacked_mutation():
    """Reject mutation hidden in SQL comment (e.g., DE/**/LETE)."""
    assert not is_select_only("SELECT * FROM customers; DE/**/LETE FROM customers")


def test_is_select_only_rejects_non_blocklisted_stacked_mutation():
    """Reject non-blocklisted mutating keywords like REPLACE and TRUNCATE."""
    assert not is_select_only("SELECT 1; REPLACE INTO customers (id, nombre) VALUES (1, 'x')")
    assert not is_select_only("SELECT * FROM customers; TRUNCATE TABLE customers")


def test_is_select_only_rejects_cte_wrapped_mutation():
    """Reject mutation wrapped in a CTE (Common Table Expression)."""
    assert not is_select_only("WITH x AS (DELETE FROM customers) SELECT * FROM x")


def test_is_select_only_accepts_column_names_with_forbidden_keywords():
    """Accept legitimate queries with column names containing forbidden keyword substrings (e.g., created_at)."""
    assert is_select_only("SELECT created_at FROM orders")
    assert is_select_only("SELECT updated_by, altered_date FROM orders")
    assert is_select_only("SELECT id, created_at, updated_by FROM customers WHERE id = 1")


def test_is_select_only_rejects_multiple_trailing_semicolons():
    """Reject multiple trailing semicolons; only exactly one trailing semicolon is allowed."""
    assert not is_select_only("SELECT 1;;;")


def test_is_select_only_accepts_read_only_cte():
    """Accept a read-only CTE (WITH ... SELECT ...)."""
    assert is_select_only("WITH t AS (SELECT 1) SELECT * FROM t")


def test_is_select_only_accepts_string_literals_with_forbidden_keyword_substrings():
    """Accept legitimate queries filtering on string literal values that look like forbidden keywords."""
    assert is_select_only("SELECT * FROM shipments WHERE incidencia = 'delete'")
    assert is_select_only("SELECT * FROM carriers WHERE estado = 'call center'")


def test_is_select_only_rejects_mutation_with_string_literal():
    """Reject a stacked mutation even when it contains a string literal."""
    assert not is_select_only("SELECT 1; DELETE FROM customers WHERE nombre = 'test'")


def test_is_select_only_rejects_mutation_hidden_by_comment_marker_inside_string():
    """Reject a mutation that comes after a string literal containing a `--`
    marker. A naive comment-stripping-then-string-blanking pipeline would
    treat the `--` inside the properly-closed string literal as starting a
    real comment and erase the real DELETE that follows, causing a false
    accept. See: security review PoC that actually deleted a row via
    SqlTool.run against a seeded in-memory engine.
    """
    assert not is_select_only(
        "WITH x AS (SELECT 'z -- ' FROM customers) DELETE FROM customers WHERE nombre = 'z'"
    )


def test_is_select_only_rejects_mutation_hidden_by_quote_inside_double_quoted_identifier():
    """Reject a mutation that comes after a double-quoted identifier containing
    a stray single quote. Without tokenizing double-quoted identifiers as a
    single unit, the stray `'` inside `"a'"` would be misread as opening a
    string literal, desyncing the scan and hiding the real DELETE that
    follows. See: security review round-2 PoC that actually deleted rows
    (and the deletion persisted) via SqlTool.run against a seeded engine.
    """
    assert not is_select_only(
        "WITH x AS (SELECT \"a'\" FROM customers) DELETE FROM customers WHERE nombre <> \"z'\" "
    )


def test_is_select_only_rejects_mutation_hidden_by_quote_inside_bracketed_identifier():
    """Reject a mutation that comes after a bracketed identifier containing a
    stray single quote, for the same desync reason as the double-quoted
    identifier case above.
    """
    assert not is_select_only(
        "WITH x AS (SELECT [a'] FROM customers) DELETE FROM customers WHERE nombre <> [z']"
    )


def test_is_select_only_rejects_comment_obfuscated_complete_keyword():
    """Reject a mutation where already-complete keywords are merely
    separated by a comment (e.g. DELETE/**/FROM), which real SQL engines
    (including SQLite) parse and execute just fine - a comment is
    semantically a token separator (whitespace), not empty string. This is
    the live-exploitable case (round-3 security review PoC that actually
    deleted rows on SQLite): comments must sanitize to a space, not to an
    empty string, or this collapses into text that can dodge the
    forbidden-keyword regex.

    Note: `DE/**/LETE FROM customers` (splitting a keyword's own letters
    mid-word via a comment) is intentionally NOT rejected as a
    single-statement case any more - no real SQL engine glues two identifier
    fragments across a comment into one keyword, so that string isn't valid
    executable SQL to begin with and would fail at execution regardless of
    what this validator returns. Chasing it here bought nothing while
    reopening this real bypass, so it was reverted.
    """
    assert not is_select_only("WITH x AS (SELECT 1) DELETE/**/FROM customers")


def test_is_select_only_rejects_mutation_hidden_by_quote_inside_backtick_identifier():
    """Reject a mutation that comes after a backtick-quoted identifier
    containing a stray single quote, for the same desync reason as the
    double-quoted/bracketed identifier cases above. SQLite (this project's
    default DATABASE_URL) accepts backtick-quoted identifiers as a
    MySQL-compatibility feature.
    """
    assert not is_select_only(
        "WITH x AS (SELECT id AS `a'` FROM customers) DELETE FROM customers WHERE nombre <> 'z'"
    )


# Tests for markdown code-fence stripping in LLM output
def test_strip_code_fence_removes_sql_fenced_block():
    fenced = "```sql\nSELECT 1\n```"
    assert _strip_code_fence(fenced) == "SELECT 1"


def test_strip_code_fence_removes_plain_fenced_block():
    fenced = "```\nSELECT 1\n```"
    assert _strip_code_fence(fenced) == "SELECT 1"


def test_strip_code_fence_leaves_unfenced_text_unchanged():
    assert _strip_code_fence("SELECT 1") == "SELECT 1"


def test_strip_code_fence_extracts_block_with_leading_prose():
    fenced = "Here is the SQL:\n```sql\nSELECT 1\n```"
    assert _strip_code_fence(fenced) == "SELECT 1"


def test_strip_code_fence_extracts_block_with_trailing_prose():
    fenced = "```sql\nSELECT 1\n```\nHope that helps"
    assert _strip_code_fence(fenced) == "SELECT 1"


def test_sql_tool_runs_fenced_generated_select(seeded_engine):
    llm = FakeLLM("```sql\nSELECT nombre, ciudad FROM customers WHERE id = 1\n```")
    tool = SqlTool(engine=seeded_engine, llm=llm)

    result = tool.run("¿Cómo se llama el cliente 1 y en qué ciudad está?")

    assert result.sql == "SELECT nombre, ciudad FROM customers WHERE id = 1"
    assert result.rows == [{"nombre": "Ana", "ciudad": "Bogotá"}]
