import pytest

from logiops.db.loader import get_engine, init_schema, load_dataset
from logiops.tools.sql_tool import NotSelectQueryError, SqlTool, _strip_code_fence, is_select_only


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


def test_is_select_only_rejects_comment_split_keyword_without_semicolon():
    """Reject a comment-obfuscated keyword (DE/**/LETE) even with no semicolon
    present, i.e. the single-statement case. Replacing comments with a space
    instead of removing them entirely would turn "DE/**/LETE" into "DE LETE",
    which no longer matches the forbidden-keyword word-boundary regex - this
    must be caught independent of the multi-statement check.
    """
    assert not is_select_only("WITH x AS (SELECT 1) DE/**/LETE FROM customers")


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
