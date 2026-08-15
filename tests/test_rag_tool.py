import pytest

from logiops.tools.rag_tool import RagTool, _chunk_text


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


def test_chunk_text_rejects_overlap_equal_to_chunk_size():
    with pytest.raises(ValueError):
        _chunk_text("some text", chunk_size=10, overlap=10)


def test_chunk_text_rejects_overlap_greater_than_chunk_size():
    with pytest.raises(ValueError):
        _chunk_text("some text", chunk_size=10, overlap=15)
