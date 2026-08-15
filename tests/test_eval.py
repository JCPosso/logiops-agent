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


def test_evaluate_rag_computes_hit_rate_at_k():
    mapping = {case["question"]: case["expected_source"] for case in RAG_EVAL_SET}
    rag_tool = FakeRagTool(mapping)

    metrics = evaluate_rag(rag_tool)

    assert metrics["hit_rate_at_k"] == 1.0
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


def test_evaluate_sql_excludes_non_select_statements():
    mapping = {
        "¿Cuántos clientes hay registrados?": "DELETE FROM customers",
        "¿Qué transportistas cubren Bogotá?": "SELECT * FROM carriers WHERE zona_cobertura = 'Bogotá'",
    }
    sql_tool = FakeSqlTool(mapping)

    metrics = evaluate_sql(sql_tool)

    assert metrics["valid_sql_rate"] == 0.5
    assert metrics["total"] == len(SQL_EVAL_SET)


def test_evaluate_sql_rejects_mutation_disguised_as_select():
    # This SQL passes the substring check (contains "count" and "customers")
    # but must be rejected by `is_select_only` specifically, since it's a
    # CTE-obfuscated DELETE. This proves evaluate_sql actually calls
    # is_select_only rather than relying on the substring check alone.
    mapping = {
        "¿Cuántos clientes hay registrados?": (
            "WITH x AS (DELETE FROM customers RETURNING *) SELECT count(*) FROM x"
        ),
        "¿Qué transportistas cubren Bogotá?": "SELECT * FROM carriers WHERE zona_cobertura = 'Bogotá'",
    }
    sql_tool = FakeSqlTool(mapping)

    metrics = evaluate_sql(sql_tool)

    assert metrics["valid_sql_rate"] == 0.5
    assert metrics["total"] == len(SQL_EVAL_SET)
