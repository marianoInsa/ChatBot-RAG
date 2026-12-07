"""Tests para app/loaders/markdown.py"""


class TestMarkdownLoader:
    """Tests para la clase MarkdownLoader."""

    def test_carga_markdown_valido(self, tmp_path):
        """Debe cargar el archivo completo y conservar UTF-8."""
        path = tmp_path / "catalogo.md"
        path.write_text("# Catálogo\n\nMueble de mármol.", encoding="utf-8")

        from app.loaders.markdown import MarkdownLoader

        docs = MarkdownLoader(path).load()

        assert len(docs) == 1
        assert docs[0].page_content == "# Catálogo\n\nMueble de mármol."
        assert docs[0].metadata["source_type"] == "markdown"
        assert docs[0].metadata["source"].endswith("catalogo.md")
        assert docs[0].metadata["title"] == "catalogo"
        assert docs[0].metadata["page"] is None

    def test_archivo_vacio_retorna_lista_vacia(self, tmp_path):
        """No debe generar documentos si el archivo sólo tiene whitespace."""
        path = tmp_path / "vacio.md"
        path.write_text(" \n\t", encoding="utf-8")

        from app.loaders.markdown import MarkdownLoader

        assert MarkdownLoader(path).load() == []

    def test_error_de_lectura_retorna_lista_vacia(self, tmp_path):
        """Debe tolerar archivos inexistentes sin romper la ingesta."""
        from app.loaders.markdown import MarkdownLoader

        assert MarkdownLoader(tmp_path / "no-existe.md").load() == []
