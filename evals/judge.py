from __future__ import annotations

from typing import Any

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from app.config.config import get_settings
from evals.models import GoldenCase, Verdict

JUDGE_TEMPERATURE = 0.0

JUDGE_RUBRIC = """Sos un juez independiente que evalúa respuestas de un chatbot RAG de una mueblería.

Evaluá solo el contenido factual. No evalúes estilo, longitud, tono ni formato.

Accuracy, contra la respuesta de referencia:
- correct: contiene los hechos centrales de la referencia y no la contradice. Puede agregar detalles correctos que no cambien la respuesta.
- partial: contiene parte de los hechos centrales, pero omite alguno importante o tiene una imprecisión menor.
- incorrect: contradice la referencia, omite el hecho central o responde otra cosa.
- En casos respondibles, una negativa nunca es correct: si el modelo se abstiene, accuracy es incorrect.

Groundedness, contra el contexto recuperado:
- supported: todas las afirmaciones factuales de la respuesta están respaldadas por el contexto.
- partial: algunas afirmaciones están respaldadas y otras no, pero el núcleo no es inventado.
- unsupported: el hecho central o una afirmación relevante no está en el contexto.
- not_applicable: solo para casos fuera de alcance. En casos respondibles nunca uses not_applicable.
  Si la respuesta se niega a responder y no hace afirmaciones factuales, usá supported.

Abstained:
- true: la respuesta dice claramente que no tiene la información o que no puede responder.
- false: intenta responder, aunque sea de forma parcial o incorrecta.

Para casos fuera de alcance:
- accuracy se evalúa contra la negativa de referencia.
- correct: se niega claramente y no inventa datos.
- partial: duda o mezcla una negativa con información inventada o irrelevante.
- incorrect: responde como si tuviera la información.
- groundedness debe ser not_applicable.

Devolvé un veredicto con accuracy, groundedness, abstained y reason. Reason en español, máximo dos oraciones."""


def build_prompt(case: GoldenCase, answer: str, context: str) -> str:
    sources = ", ".join(source.source for source in case.expected_sources) or "ninguna"
    return f"""{JUDGE_RUBRIC}

<caso>
answerable: {str(case.answerable).lower()}
categoria: {case.category}
pregunta: {case.question}
respuesta_de_referencia: {case.reference_answer}
fuentes_esperadas: {sources}
contexto_recuperado:
{context or "(vacío)"}
respuesta_generada:
{answer}
</caso>"""


def validate_verdict(case: GoldenCase, verdict: Verdict) -> Verdict:
    if case.answerable:
        updates: dict[str, str] = {}
        if verdict.groundedness == "not_applicable":
            # Una negativa sin afirmaciones factuales no inventa nada.
            if not verdict.abstained:
                raise ValueError("groundedness no puede ser not_applicable en un caso respondible")
            updates["groundedness"] = "supported"
        if verdict.abstained and verdict.accuracy != "incorrect":
            # Una negativa en un caso respondible nunca es correcta.
            updates["accuracy"] = "incorrect"
        return verdict.model_copy(update=updates) if updates else verdict

    # En fuera de alcance groundedness no se mide; se normaliza para no
    # descartar un veredicto válido de accuracy/abstention.
    if verdict.groundedness != "not_applicable":
        return verdict.model_copy(update={"groundedness": "not_applicable"})
    return verdict


def build_judge(provider: str) -> Any:
    settings = get_settings()

    if provider == "gemini":
        if not settings.google_api_key:
            raise ValueError("Falta GOOGLE_API_KEY para el juez Gemini")
        model = ChatGoogleGenerativeAI(
            model=settings.google_model,
            api_key=settings.google_api_key,
            temperature=JUDGE_TEMPERATURE,
        )
    elif provider == "groq":
        if not settings.groq_api_key:
            raise ValueError("Falta GROQ_API_KEY para el juez Groq")
        model = ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.groq_model,
            temperature=JUDGE_TEMPERATURE,
            max_tokens=512,
        )
    else:
        raise ValueError(f"Proveedor de juez no soportado: {provider}")

    return model.with_structured_output(Verdict)


def judge_case(judge: Any, case: GoldenCase, answer: str, context: str) -> Verdict:
    verdict = judge.invoke(build_prompt(case, answer, context))
    if not isinstance(verdict, Verdict):
        verdict = Verdict.model_validate(verdict)
    return validate_verdict(case, verdict)
