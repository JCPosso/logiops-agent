from __future__ import annotations

from eval.dataset import RAG_EVAL_SET, SQL_EVAL_SET
from logiops.config import get_settings
from logiops.db.loader import get_engine
from logiops.llm.provider import get_chat_model
from logiops.tools.rag_tool import RagTool
from logiops.tools.sql_tool import SqlTool, is_select_only


def evaluate_rag(rag_tool, k: int = 3) -> dict:
    """Hit-rate@k: whether the expected source appears anywhere in the top-k
    results. This is NOT precision (fraction of the k results that are
    relevant) — hence the metric name.
    """
    hits = 0
    for case in RAG_EVAL_SET:
        results = rag_tool.query(case["question"], k=k)
        sources = [r.source for r in results]
        if case["expected_source"] in sources:
            hits += 1
    return {"hit_rate_at_k": hits / len(RAG_EVAL_SET), "total": len(RAG_EVAL_SET)}


def evaluate_sql(sql_tool) -> dict:
    """A generated SQL counts as valid only if it both passes the read-only
    SELECT validator (`is_select_only`) and contains the expected terms.
    """
    hits = 0
    for case in SQL_EVAL_SET:
        sql = sql_tool.generate_sql(case["question"])
        sql_lower = sql.lower()
        if is_select_only(sql) and all(term in sql_lower for term in case["expected_sql_contains"]):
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
