# Evaluación RAG con LLM-as-judge

Evaluación offline y reproducible de la calidad del chatbot: accuracy contra una respuesta de referencia y groundedness contra el contexto recuperado. Se ejecuta manualmente; no forma parte de CI, de la API ni de la UI.

## 1. Alcance

- 30 casos dorados: 25 respondibles y 5 fuera de alcance.
- Pipeline real de recuperación y generación sobre el índice FAISS existente.
- Juez de otro proveedor, temperatura 0, rúbrica cerrada y salida estructurada.
- Reporte por caso y métricas agregadas con numerador y denominador.
- Sin reindexar, sin scraping y sin agregar dependencias.

Fuera de alcance: RAGAS/DeepEval, evaluación en CI, telemetría de producción, cambios de retrieval/chunking/prompting, latencia, costo y seguridad.

## 2. Requisitos

- Python 3.13 (el proyecto usa 3.12 en CI; la evaluación local usa 3.13).
- `.env` con `GROQ_API_KEY` y `GOOGLE_API_KEY`.
- Índice persistente en `vector_store/huggingface/index.faiss` e `index.pkl`.
- No se debe borrar ni regenerar el índice durante la evaluación.

### Modelos

La configuración local de `.env` y las corridas de evaluación usan:

| Rol | Proveedor | Modelo | Temperatura |
|---|---|---|---|
| Generador | Groq | `openai/gpt-oss-120b` (baseline vigente; `.env` define `qwen/qwen3.8-27b`) | 0.1 |
| Juez | Gemini | `gemini-3.5-flash-lite` | 0.0 |

El default original del código para Groq (`qwen/qwen3-32b`) devolvió 404 en la cuenta usada. El default `gemini-2.5-flash-lite` tiene un límite gratuito de 20 requests por día por modelo, insuficiente para 30 casos. Los modelos efectivos son los que registra cada reporte en `run.generator` y `run.judge`.

El juez en `evals/judge.py` configura `max_retries=0` en los clientes LangChain (`ChatGoogleGenerativeAI` y `ChatGroq`) para evitar reintentos anidados y aplica un retry/backoff explícito de hasta **3 intentos totales** (1 inicial + 2 reintentos) con espera exponencial `1s` / `2s` más jitter y respeto del encabezado `Retry-After` ante errores transitorios (`429`, `5xx`, `TimeoutError`, `ValidationError` o salida `None`). Si agota los intentos o recibe un error no reintentable, registra el fallo en `judge_error` sin silenciarlo.

## 3. Uso

Desde la raíz del repositorio:

```powershell
# Crear entorno e instalar dependencias existentes
uv venv --python 3.13 .venv
uv pip install --python .venv -r requirements.txt

# Smoke: un solo caso
.venv\Scripts\python.exe -m evals.runner --limit 1

# Caso específico
.venv\Scripts\python.exe -m evals.runner --case CAT-01

# Suite completa
.venv\Scripts\python.exe -m evals.runner

# Salida explícita
.venv\Scripts\python.exe -m evals.runner --out evals\reports\mi-reporte.json

# Diagnóstico de un reporte
.venv\Scripts\python.exe -m evals.diagnose evals\baselines\2026-12-08.json --out-md docs\diagnostico-baseline-2026-12-08.md
```

El reporte por defecto se escribe en `evals/reports/<fecha-hora>.json`. Esa carpeta está ignorada por git. Los baseline aprobados se guardan en `evals/baselines/`.

Opciones:

- `--generator {groq,gemini}`: default `groq`.
- `--judge {groq,gemini}`: default `gemini`.
- `--limit N`: ejecuta los primeros N casos.
- `--case ID`: ejecuta un solo caso.
- `--out PATH`: ruta del reporte.

El generador y el juez deben usar proveedores distintos. El runner aborta si son iguales, si falta el índice o si falta una API key.

## 4. Conjunto dorado

Archivo: `evals/golden_set.json`, versión `3.0`, congelado el `2026-12-08`.

Esquema:

```json
{
  "version": "3.0",
  "frozen_at": "2026-12-08",
  "cases": [
    {
      "id": "CAT-01",
      "category": "material",
      "answerable": true,
      "question": "¿Con qué tela está tapizada la Butaca Mendoza?",
      "reference_answer": "Está tapizada en bouclé Dusty Rose.",
      "expected_sources": [
        {"source": "catalogo.md", "page": null}
      ]
    }
  ]
}
```

Reglas:

- 30 casos, 25 respondibles y 5 fuera de alcance; IDs y preguntas únicos.
- Cada caso respondible tiene al menos una fuente esperada.
- Cada caso fuera de alcance tiene `expected_sources: []` y una negativa de referencia.
- `page` es la página del visor PDF, 1-based. No es el número impreso del catálogo. En Markdown es `null`.
- Para PDFs y Markdown, `source` es el nombre de archivo (`catalogo.md`, `politica-de-envios.pdf`).
- Para web, `source` es la URL exacta sin barra final.
- El runner normaliza paths absolutos a basename antes de comparar.
- El test de fuentes verifica que cada archivo exista en `corpus/` y que cada URL esté en `app/config/config.py`.

El validador Pydantic rechaza cantidades incorrectas, IDs duplicados, preguntas duplicadas, casos fuera de alcance con fuentes y respondibles sin fuentes.

## 5. Métricas

| Métrica | Numerador | Denominador | Regla |
|---|---|---:|---|
| Retrieval hit rate | casos respondibles con fuente/página esperada entre los documentos recuperados | 25 | no usa juez |
| Exact retrieval pass rate | casos respondibles cuyo `context` truncado contiene todos los grupos de evidencia requeridos (`evals/exact_retrieval_criteria.json`) | 25 | determinista, no usa juez |
| Evidence recall | promedio de proporción de grupos de evidencia satisfechos por caso sobre `context` truncado | 25 | determinista, no usa juez |
| Accuracy | veredictos `correct` | 25 | `partial` se reporta aparte y no suma |
| Groundedness | veredictos `supported` | 25 | `partial` se reporta aparte |
| Hallucination rate | veredictos `unsupported` | 25 | `partial` no cuenta como hallucination |
| Abstention accuracy | negativa correcta fuera de alcance (`abstained` y `accuracy=correct`) | 5 | solo se reporta; no bloquea la entrega |

Reglas de errores:

- `judge_error`: veredicto ausente o inválido. Cuenta como no aprobado en accuracy/groundedness/abstention y se informa aparte. Nunca se cuenta como hallucination.
- `generation_error`: fallo al recuperar o generar. Se informa aparte y no se omite.
- Un veredicto `partial` nunca se cuenta como aprobado.
- Una negativa en un caso respondible se normaliza a `accuracy=incorrect`, aunque el juez devuelva otro valor.
- Si el juez devuelve `groundedness=not_applicable` en un caso respondible con negativa (`abstained=true`), se normaliza a `supported`: una negativa sin afirmaciones no inventa nada.
- Si el juez devuelve `groundedness` distinto de `not_applicable` en un caso fuera de alcance, se normaliza a `not_applicable`: esa dimensión no se mide ahí.

## 6. Reporte

Cada reporte contiene:

- `run`: fecha, duración, commit git, estado dirty, hashes del índice y del golden set, proveedor/modelo/temperatura de generador y juez, versiones de paquetes y Python.
- `summary`: las métricas agregadas con numerador, denominador y valor (`retrieval_hit_rate`, `exact_retrieval_pass_rate`, `evidence_recall`, `accuracy`, `groundedness`, `hallucination_rate`, `abstention_accuracy`), conteos de `partial`, `answerable_abstentions`, `judge_errors`, `generation_errors` y desglose por veredicto.
- `cases`: por caso, pregunta, referencia, fuentes esperadas, fuentes recuperadas, contexto exacto enviado al generador, respuesta generada, `retrieval_hit`, `exact_retrieval_pass`, `evidence_recall`, `missing_evidence_groups`, veredicto y errores.

El contexto guardado es el contexto truncado que realmente vio el generador (`max_context_length=12000`).

## 7. Baseline vigente

Archivo: `evals/baselines/2026-12-08-v3.json`.

| Métrica | Resultado |
|---|---:|
| Retrieval hit rate | 25/25 = 100% |
| Exact retrieval pass rate | 24/25 = 96% |
| Evidence recall | 0.9733 (97.3%) |
| Accuracy | 24/25 = 96% |
| Groundedness | 24/25 = 96% |
| Hallucination rate | 1/25 = 4% |
| Abstention accuracy | 5/5 = 100% |
| Partial accuracy | 0 |
| Answerable abstentions | 0 |
| Judge errors | 0 |
| Generation errors | 0 |

Desglose sobre los 30 casos:
- **Respondibles (25):** 24 `correct` y 1 `incorrect` (`WEB-04`); 24 `supported` y 1 `unsupported` (`WEB-04`, única alucinación = 4%); `answerable_abstentions = 0`; `WEB-03` falló `exact_retrieval_pass` por truncamiento de contexto pero respondió `correct`/`supported`.
- **Fuera de alcance (5):** 5/5 `abstained` + `correct` (`OOS-01`..`OOS-05`).

La baseline se generó el `2026-12-08` (inicio `13:49:46Z`, duración `722.73 s`), commit limpio `8da473b` (`git.dirty = false`), índice `80ff3baa...` / `fe829480...`, golden set v3.0 (`sha256: 9a342d3e...`) y `exact_retrieval_criteria` v2.0. Generador `openai/gpt-oss-120b` (Groq) y juez `gemini-3.5-flash-lite` (Gemini).

El corpus v3 elimina `manual-de-marca.md`, retira la Lista de Precios de `catalogo.md` y mueve el contacto a `corpus/contacto.md`. Se retiraron `MAR-01..05` y `WEB-01`; se agregaron `CAT-10` y `CON-01..05`; `MAR-06` y `MAR-07` se conservaron con el PDF de sustentabilidad. La comparación directa contra v2 no aplica.

**Históricos:**
- `evals/baselines/2026-12-08.json` (v2.0): `retrieval_hit_rate 25/25 (100%)`, `exact_retrieval_pass_rate 24/25 (96%)`, `accuracy 24/25 (96%)`, `groundedness 24/25 (96%)`, `hallucination_rate 1/25 (4%)`, `abstention_accuracy 4/5 (80%)`, `generation_errors 1` (`OOS-05`).
- `evals/baselines/2026-12-07.json` (histórico pre-remediación): `retrieval_hit_rate 25/25 (100%)`, `exact_retrieval_pass_rate 11/25 (44%)`, `accuracy 14/25 (56%)`, `groundedness 23/25 (92%)`, `hallucination_rate 1/25 (4%)`, `abstention_accuracy 3/5 (60%)`, `answerable_abstentions 6`, `judge_errors 1` (`CAT-03`), árbol sucio (`3873d52`). *Nota de corrección histórica:* el único caso `unsupported` de `2026-12-07.json` fue **`CAT-04`**, no `OOS-04` (en ese reporte `OOS-04` quedó como `not_applicable` en groundedness).
- `evals/baselines/2026-12-02.json` (histórico inicial).

Umbrales de referencia: retrieval ≥80%, exact retrieval ≥80%, accuracy ≥80%, groundedness ≥85%, hallucination ≤10%, abstention ≥4/5.

## 8. Calibración pendiente

Falta la calibración contra etiquetas humanas (esta tarea quedó **explícitamente fuera del alcance** del plan de 6 fases en `docs/correcciones.md` y permanece pendiente como trabajo posterior al cierre):

1. Tomar 20 respuestas del baseline, cubriendo todas las categorías.
2. Etiquetar manualmente `accuracy` y `groundedness` con la misma rúbrica.
3. Calcular acuerdo global (ambos labels coinciden / 20) y acuerdo por dimensión.
4. Si el acuerdo global es menor a 85%, ajustar rúbrica y repetir.
5. Registrar fecha, modelo juez y resultado en `evals/calibration/`.
6. Repetir después de cada cambio de rúbrica o modelo juez.

## 9. Limitaciones

- 30 casos y una sola ejecución: señal direccional, no afirmaciones estadísticas.
- Una negativa en un caso respondible cuenta siempre como `accuracy=incorrect`. En groundedness, solo se normaliza a `supported` una negativa **sin afirmaciones factuales**; si el juez la evalúa como `partial` o `unsupported`, se conserva ese veredicto.
- Generador con temperatura 0.1: no determinista. Comparar contra baseline y repetir ante anomalías.
- Juez LLM: puede tener sesgos; la calibración humana sigue pendiente posterior al cierre.
- Índice congelado: si cambia el corpus o el sitio, el baseline deja de ser comparable. Revisar el golden set y regenerar baseline.
- `retrieval_hit_rate` se mide por fuente (y página en PDF); `exact_retrieval_pass_rate` y `evidence_recall` (`evals/exact_retrieval_criteria.json`) complementan la medición validando de forma determinista que la evidencia exacta esté en el contexto truncado.
- El índice actual usa chunking consciente de estructura (`MarkdownHeaderTextSplitter` hasta `1400/150` caracteres en Markdown y `900/200` en PDF/Web) y recuperación híbrida FAISS + BM25 (RRF, `k=14`).
- Los `source` locales se normalizan a basename desde la ingesta (`Normalizer`) y los loaders, evitando paths absolutos en `index.pkl`, API y UI.
- El juez gratuito de Gemini tiene límites diarios; el modelo `gemini-3.5-flash-lite` se eligió por 500 RPD frente a 20 RPD de `gemini-2.5-flash-lite`.
- No se evalúan latencia, costo ni seguridad.

## 10. Tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

La suite existente y los tests de evaluación deben pasar. Los tests de evaluación no llaman APIs: validan golden set, métricas, normalización de fuentes y reglas del veredicto.
