"""Tests de UI y helpers para streamlit_app.py."""
from pathlib import Path
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def test_streamlit_ui_renderiza_fuentes_y_preserva_historial():
    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = {
        "response": "El envío en AMBA es con flete propio.",
        "sources": [
            {
                "source": "politica-de-envios.pdf",
                "source_type": "pdf",
                "page": 3,
                "title": "Política de Envíos",
            },
            {
                "source": "https://www.andreani.com/preguntas-frecuentes",
                "source_type": "web",
                "page": None,
                "title": "Preguntas frecuentes | Andreani",
            },
        ],
    }

    with patch("requests.post", return_value=mock_resp):
        at = AppTest.from_file(APP_PATH)
        at.run()

        at.sidebar.text_input[0].input("gsk_fake_key").run()
        at.sidebar.button[0].click().run()

        at.chat_input[0].set_value("¿Cómo son los envíos?").run()

        assert len(at.expander) == 1
        assert at.expander[0].label == "Fuentes (2)"
        expander_md = "\n".join(m.value for m in at.expander[0].markdown)
        assert "politica-de-envios.pdf" in expander_md
        assert "pág. 3" in expander_md
        assert "https://www.andreani.com/preguntas-frecuentes" in expander_md
        assert "D:\\" not in expander_md

        # Al enviar una segunda pregunta (respuesta sin fuentes), el primer mensaje conserva sus citas en historial
        mock_resp_no_sources = MagicMock()
        mock_resp_no_sources.raise_for_status.return_value = None
        mock_resp_no_sources.json.return_value = {
            "response": "No tengo información disponible sobre ese tema."
        }
        with patch("requests.post", return_value=mock_resp_no_sources):
            at.chat_input[0].set_value("¿Reparan bicicletas?").run()

        assert len(at.expander) == 1
        assert at.expander[0].label == "Fuentes (2)"
        assert len(at.session_state["messages"]) == 5
        assert len(at.session_state["messages"][2]["sources"]) == 2
        assert at.session_state["messages"][4]["sources"] == []


def test_streamlit_helpers_parseo_y_formateo_defensivo():
    from streamlit_app import format_source_item, parse_chat_api_payload

    ans, srcs = parse_chat_api_payload({"response": "Hola"})
    assert ans == "Hola"
    assert srcs == []

    ans2, srcs2 = parse_chat_api_payload(
        {"response": "Ok", "sources": [{"source": ""}, {"source": "catalogo.md"}]}
    )
    assert ans2 == "Ok"
    assert srcs2 == [{"source": "catalogo.md"}]

    pdf_str = format_source_item(
        {
            "source": r"D:\CODE\corpus\politica-de-envios.pdf",
            "source_type": "pdf",
            "page": 4,
            "title": "Envíos",
        }
    )
    assert pdf_str == "Envíos (politica-de-envios.pdf) — pág. 4"
    assert "D:\\" not in pdf_str

    web_str = format_source_item(
        {
            "source": "https://www.andreani.com/preguntas-frecuentes/",
            "source_type": "web",
            "page": None,
            "title": "Andreani",
        }
    )
    assert web_str == "[Andreani](https://www.andreani.com/preguntas-frecuentes)"
