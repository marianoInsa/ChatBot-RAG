"""Tests unitarios para app/services/chunking.py."""
from pathlib import Path

from langchain_core.documents import Document

from app.services.chunking import split_documents_structured


def test_markdown_preserva_producto_y_tabla_en_un_chunk():
    catalogo_path = Path(__file__).resolve().parents[2] / "corpus" / "catalogo.md"
    content = catalogo_path.read_text(encoding="utf-8")
    doc = Document(
        page_content=content,
        metadata={"source": "catalogo.md", "source_type": "markdown", "title": "catalogo", "page": None},
    )

    chunks = split_documents_structured([doc], markdown_chunk_size=1400, markdown_chunk_overlap=150)

    uspallata = [c for c in chunks if "Aparador Uspallata" in c.page_content and "180 x 45 x 75 cm" in c.page_content]
    araucaria = [c for c in chunks if "Mesa de Centro Araucaria" in c.page_content and "42 kg" in c.page_content]
    belgrano = [c for c in chunks if "Silla de Trabajo Belgrano" in c.page_content and "EN 1335" in c.page_content]
    precios = [c for c in chunks if "Escritorio Costa" in c.page_content and "$250.000" in c.page_content]

    assert len(uspallata) >= 1
    assert len(araucaria) >= 1
    assert len(belgrano) >= 1
    assert len(precios) >= 1


def test_markdown_subdivide_secciones_largas_conservando_prefijo():
    long_body = ("Detalle técnico importante. " * 40).strip()
    md = (
        "# Manual de Marca\n\n"
        "## Sección Extensa\n\n"
        "### Subsección A\n"
        f"{long_body}\n"
    )
    doc = Document(
        page_content=md,
        metadata={"source": "manual.md", "source_type": "markdown", "title": "manual", "page": None},
    )

    chunks = split_documents_structured([doc], markdown_chunk_size=400, markdown_chunk_overlap=50)

    assert len(chunks) > 1
    assert all("Sección Extensa" in c.page_content for c in chunks)
    assert all(c.metadata["source"] == "manual.md" for c in chunks)


def test_pdf_y_web_usan_chunk_size_y_preservan_metadata():
    text = " ".join(
        f"Oración número {i} con información logística de envío al interior."
        for i in range(30)
    )
    doc = Document(
        page_content=text,
        metadata={"source": "politica-de-envios.pdf", "source_type": "pdf", "page": 1},
    )

    chunks = split_documents_structured([doc], chunk_size=500, chunk_overlap=100)

    assert len(chunks) >= 2
    assert all(len(c.page_content) <= 500 for c in chunks)
    assert all(c.metadata["source"] == "politica-de-envios.pdf" for c in chunks)
    assert all(c.metadata["page"] == 1 for c in chunks)


def test_deduplicate_chunks_elimina_duplicados_y_preserva_al_menos_uno_por_fuente():
    from app.services.chunking import deduplicate_chunks

    c1 = Document(
        page_content="La garantía extendida Herencia Viva cubre 10 años en estructura y 5 años en acabados.",
        metadata={"source": "manual-de-marca.md"},
    )
    c2 = Document(
        page_content="La garantía extendida Herencia Viva cubre 10 años en estructura y 5 años en acabados.",
        metadata={"source": "sustentabilidad-materiales.pdf"},
    )
    c3 = Document(
        page_content="La garantía extendida Herencia Viva cubre 10 años en estructura y 5 años en acabados, además de restauración.",
        metadata={"source": "sustentabilidad-materiales.pdf"},
    )

    deduped = deduplicate_chunks([c1, c2, c3], similarity_threshold=0.85)

    sources = {c.metadata["source"] for c in deduped}
    assert sources == {"manual-de-marca.md", "sustentabilidad-materiales.pdf"}
    assert len(deduped) == 2
    assert any("restauración" in c.page_content for c in deduped)
