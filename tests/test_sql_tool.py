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


# Tests for markdown code-fence stripping in LLM output
def test_strip_code_fence_removes_sql_fenced_block():
    fenced = "```sql\nSELECT 1\n```"
    assert _strip_code_fence(fenced) == "SELECT 1"


def test_strip_code_fence_removes_plain_fenced_block():
    fenced = "```\nSELECT 1\n```"
    assert _strip_code_fence(fenced) == "SELECT 1"


def test_strip_code_fence_leaves_unfenced_text_unchanged():
    assert _strip_code_fence("SELECT 1") == "SELECT 1"


def test_sql_tool_runs_fenced_generated_select(seeded_engine):
    llm = FakeLLM("```sql\nSELECT nombre, ciudad FROM customers WHERE id = 1\n```")
    tool = SqlTool(engine=seeded_engine, llm=llm)

    result = tool.run("¿Cómo se llama el cliente 1 y en qué ciudad está?")

    assert result.sql == "SELECT nombre, ciudad FROM customers WHERE id = 1"
    assert result.rows == [{"nombre": "Ana", "ciudad": "Bogotá"}]
