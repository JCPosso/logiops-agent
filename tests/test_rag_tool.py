import pytest

from logiops.tools.rag_tool import RagTool, _chunk_by_section, _chunk_text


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


def test_chunk_by_section_splits_one_chunk_per_heading():
    text = (
        "# SLA de Transportistas\n\n"
        "## TransAndes\n"
        "- Tiempo de entrega: 24 horas.\n\n"
        "## RapidoYa\n"
        "- Tiempo de entrega: 48 horas.\n"
    )

    chunks = _chunk_by_section(text)

    assert len(chunks) == 2
    assert "TransAndes" in chunks[0] and "24 horas" in chunks[0]
    assert "RapidoYa" not in chunks[0]
    assert "RapidoYa" in chunks[1] and "48 horas" in chunks[1]
    assert "TransAndes" not in chunks[1]
    # The top-level title is kept as shared context in every chunk.
    assert "SLA de Transportistas" in chunks[0]
    assert "SLA de Transportistas" in chunks[1]


def test_chunk_by_section_falls_back_to_chunk_text_without_headings():
    text = "Just a plain paragraph with no section headers at all."

    chunks = _chunk_by_section(text)

    assert chunks == _chunk_text(text)
