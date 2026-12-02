from langchain_core.documents import Document

from evals.runner import retrieved_sources


def test_retrieved_sources_convierte_pagina_metadata_a_pagina_visor():
    docs = [
        Document(
            page_content="contenido",
            metadata={"source": "/home/insa/Code/ChatBot-RAG/corpus/catalogo.pdf", "page": 2},
        ),
        Document(
            page_content="contenido web",
            metadata={"source": "https://hermanos-jota-flame.vercel.app/contacto/", "page": None},
        ),
    ]

    sources = retrieved_sources(docs)

    assert sources[0].page == 3
    assert sources[1].page is None
    assert sources[0].source == "catalogo.pdf"
    assert sources[1].source == "https://hermanos-jota-flame.vercel.app/contacto"
