import pytest

from logiops.tools.rag_tool import RagTool, _chunk_by_section, _chunk_text, _extract_section_heading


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


def test_extract_section_heading_returns_heading_text():
    chunk = "# SLA de Transportistas\n\n## CargoExpress\n- Cobertura: Cali.\n"
    assert _extract_section_heading(chunk) == "CargoExpress"


def test_extract_section_heading_returns_empty_string_without_heading():
    assert _extract_section_heading("Just plain text with no heading.") == ""


@pytest.fixture
def carriers_docs_dir(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "carriers.md").write_text(
        "# Transportistas\n\n"
        "## Alfa\n- Cobertura: Ciudad Uno.\n- Entrega comprometida: 24 horas.\n"
        "- Protocolo ante retraso: reembolso del costo de envío.\n\n"
        "## Beta\n- Cobertura: Ciudad Dos.\n- Entrega comprometida: 48 horas.\n"
        "- Protocolo ante retraso: notificación automática al cliente.\n\n"
        "## Gamma\n- Cobertura: Ciudad Tres.\n- Entrega comprometida: 72 horas.\n"
        "- Protocolo ante retraso: sin penalización si es menor a 24 horas.\n\n"
        "## Delta\n- Cobertura: Ciudad Cuatro.\n- Entrega comprometida: 48 horas.\n"
        "- Protocolo ante retraso: escalar a soporte humano.\n\n"
        "## Epsilon\n- Cobertura: Ciudad Cinco.\n- Entrega comprometida: 72 horas.\n"
        "- Protocolo ante retraso: el cliente debe reportar el caso.\n"
    )
    return str(docs_dir)


def test_query_includes_named_section_ranked_outside_top_k(tmp_path, carriers_docs_dir):
    tool = RagTool(persist_dir=str(tmp_path / "chroma"))
    tool.ingest_directory(docs_dir=carriers_docs_dir)

    # k=1 guarantees at most one of these two explicitly-named carriers comes
    # from pure semantic ranking — the other can only appear via the keyword
    # match on its section heading.
    results = tool.query("Compara Alfa y Gamma, ¿cuál conviene más?", k=1)

    combined_text = " ".join(r.text for r in results)
    assert "Alfa" in combined_text
    assert "Gamma" in combined_text
    assert len(results) >= 2


def test_query_boosts_named_sections_that_already_rank_inside_top_k(tmp_path, carriers_docs_dir):
    tool = RagTool(persist_dir=str(tmp_path / "chroma"))
    tool.ingest_directory(docs_dir=carriers_docs_dir)

    # k=3 naturally covers all three named carriers here (they're the closest
    # semantic matches), but with three DIFFERENT scores. A downstream
    # relevance-margin filter comparing each score against the single best
    # one could still drop the two lower-scoring ones unless every
    # explicitly-named result is boosted to the same top score.
    results = tool.query("Compara Alfa, Beta y Gamma, ¿cuál conviene más?", k=3)

    named = {"Alfa", "Beta", "Gamma"}
    matched = [r for r in results if any(name in r.text for name in named)]
    assert len(matched) == 3
    scores = {r.score for r in matched}
    assert len(scores) == 1  # all boosted to the exact same (top) score
