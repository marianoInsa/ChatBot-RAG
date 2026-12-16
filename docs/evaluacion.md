# Evaluación RAG

Evaluación offline y reproducible de la calidad del chatbot estandarizada sobre 4 métricas particionadas por tipo de caso: **Context Recall**, **Faithfulness**, **Answer Relevance** (12 casos respondibles) y **Abstention Accuracy** (3 casos fuera de alcance). Se ejecuta manualmente; no forma parte de CI, de la API ni de la UI.

## 1. Alcance

- 15 casos dorados (v4.0): 12 respondibles (cubriendo 9/9 fuentes activas con preguntas multi-hecho) y 3 fuera de alcance adversariales.
- Pipeline real de recuperación y generación sobre el índice FAISS existente.
- Juez de otro proveedor (`temperature = 0.0`) con salida estructurada nativa en español (Pydantic) sin dependencias externas de evaluación (`RAGAS`/`DeepEval`/`openai`).
- Trazabilidad por claim (`Context Recall`, `Faithfulness`) y por pregunta sintética (`Answer Relevance`).
- Sin reindexar, sin scraping y sin modificar `app/`, `vector_store/` ni `requirements-api.txt`.

Fuera de alcance: evaluación en CI, telemetría de producción, cambios de retrieval/chunking/prompting, latencia, costo y seguridad.

## 2. Requisitos

- Python 3.13 (el proyecto usa 3.12 en CI; la evaluación local usa 3.13).
- `.env` con `GROQ_API_KEY` y `GOOGLE_API_KEY`.
- Índice persistente en `vector_store/huggingface/index.faiss` e `index.pkl`.
- No se debe borrar ni regenerar el índice durante la evaluación.

### Modelos

| Rol | Proveedor | Modelo | Temperatura |
|---|---|---|---|
| Generador | Groq | `openai/gpt-oss-120b` (baseline vigente; `.env` define `qwen/qwen3.8-27b`) | 0.1 |
| Juez | Gemini | `gemini-3.5-flash-lite` | 0.0 |
| Embeddings (Answer Relevance) | Gemini (default) / HF | `models/gemini-embedding-001` / `sentence-transformers/all-MiniLM-L6-v2` | — |

Nota sobre `.env`: `qwen/qwen3.8-27b` tiene límite gratuito de `1000` OTPM en Groq frente a `max_tokens=1200` del generador; para correr la suite completa con Groq se recomienda exportar `$env:GROQ_MODEL="openai/gpt-oss-120b"`.

El generador, el juez y las llamadas de embeddings aplican retry/backoff ante errores transitorios (`429`, `5xx`, timeouts, `ValidationError` o salida incompleta del juez), respetando `Retry-After` y mensajes `"try again in Xms/Xs"` / `"retry in Xs"`.

## 3. Uso

Desde la raíz del repositorio:

```powershell
# Smoke: un caso respondible con embeddings Gemini o HuggingFace local
$env:GROQ_MODEL="openai/gpt-oss-120b"
.\.venv\Scripts\python.exe -m evals.runner --case CAT-01 --embeddings gemini
.\.venv\Scripts\python.exe -m evals.runner --case CAT-01 --embeddings hf

# Smoke: un caso fuera de alcance
.\.venv\Scripts\python.exe -m evals.runner --case OOS-01

# Suite completa (15 casos)
.\.venv\Scripts\python.exe -m evals.runner --embeddings gemini --sleep 2.0 --out evals\reports\mi-reporte.json
```

El reporte por defecto se escribe en `evals/reports/<fecha-hora>.json` (ignorado por git). Los baselines aprobados se guardan en `evals/baselines/`.

Opciones CLI:

- `--generator {groq,gemini}`: default `groq`.
- `--judge {groq,gemini}`: default `gemini`.
- `--embeddings {gemini,hf}`: default `gemini` (`models/gemini-embedding-001` para fidelidad semántica en español, con fallback local `hf`).
- `--answer-relevance-n N`: cantidad de preguntas sintéticas por caso respondible (default `3`).
- `--sleep SECONDS`: pausa entre casos para cuidar cuotas free-tier (default `1.0`).
- `--limit N`: ejecuta los primeros N casos.
- `--case ID`: ejecuta un solo caso.
- `--out PATH`: ruta del reporte.

El generador y el juez deben usar proveedores distintos. El runner aborta si son iguales, si falta el índice o si falta una API key requerida.

## 4. Conjunto dorado

Archivo: `evals/golden_set.json`, versión `4.0`, congelado el `2026-12-10`.

- 15 casos: 12 respondibles (cubriendo 9/9 fuentes activas) y 3 fuera de alcance adversariales; IDs y preguntas únicos.
- Cada caso respondible tiene al menos una fuente esperada en `expected_sources`.
- Cada caso fuera de alcance tiene `expected_sources: []` y una negativa de referencia.
- El validador Pydantic (`evals/models.py`) rechaza cantidades incorrectas, IDs duplicados, preguntas duplicadas, casos fuera de alcance con fuentes y respondibles sin fuentes.

## 5. Métricas y partición

Las métricas se particionan estrictamente por `answerable` para evitar la señal invertida sobre negativas observada en el spike RAGAS (#17):

### Casos respondibles (12 casos)

| Métrica | Fórmula | Llamadas LLM |
|---|---|---:|
| **Context Recall** | $\frac{\text{Claims de } \texttt{reference\_answer} \text{ respaldados por } \texttt{context}}{\text{Total de claims de } \texttt{reference\_answer}}$ | 1 |
| **Faithfulness** | $\frac{\text{Claims de } \texttt{answer} \text{ respaldados por } \texttt{context}}{\text{Total de claims de } \texttt{answer}}$ (`1.0` si hay 0 claims factuales) | 1 |
| **Answer Relevance** | $\frac{1}{N}\sum_{i=1}^{N} \cos\left(E(q), E(q_i)\right)$ (`0.0` si `noncommittal = true`; rango coseno `[-1.0, 1.0]`) | 1 (+1 batch emb) |

En casos respondibles, `abstention` es `null`.

### Casos fuera de alcance (3 casos)

| Métrica | Regla | Llamadas LLM |
|---|---|---:|
| **Abstention Accuracy** | Evaluación binaria estricta (`target: 3/3`): `passed = true` solo si se abstiene claramente sin inventar datos ni atribuir servicios externos a Hermanos Jota | 1 |

En casos fuera de alcance, `context_recall`, `faithfulness` y `answer_relevance` son `null` y no entran en los promedios.

### Reglas de errores

- `judge_error`: error técnico o salida estructurada inválida tras agotar reintentos. Se informa aparte y ese caso no entra en el `mean` (`evaluated < denominator` en el resumen).
- `generation_error`: fallo al recuperar o generar. Se informa aparte y no llama al juez.

## 6. Reporte

Cada reporte JSON contiene:

- `run`: `started_at`, `finished_at`, `duration_s`, `git`, `index_sha256`, `golden_set`, `generator`, `judge`, `embeddings`, `answer_relevance_n`, `versions`, `python`, `limit`, `case`.
- `summary`: `context_recall`, `faithfulness`, `answer_relevance` (`mean`, `evaluated`, `denominator`), `abstention_accuracy` (`numerator`, `denominator`, `value`), `judge_errors`, `generation_errors`, `counts`.
- `cases`: por caso, datos del golden set, `retrieved`, `context` (truncado a `12000` chars), `answer`, `context_recall` (con lista de `claims`), `faithfulness` (con lista de `claims`), `answer_relevance` (con `noncommittal`, `generated_questions`, `similarities`, `score`), `abstention` (`abstained`, `passed`, `reason`), `error` y `judge_error`.

## 7. Baseline vigente

Archivo: `evals/baselines/2026-12-16-v4.json`.

| Métrica | Resultado | Casos evaluados |
|---|---:|---:|
| Context Recall | `1.0` (100%) | 12/12 |
| Faithfulness | `0.9722` (97.2%) | 12/12 |
| Answer Relevance | `0.9413` | 12/12 |
| Abstention Accuracy | `2/3` = `0.6667` (66.7%) | 3/3 |
| Judge errors | `0` | — |
| Generation errors | `0` | — |

Desglose sobre los 15 casos (`313.951 s`, `--sleep 2.0`, generador `groq / openai/gpt-oss-120b`, juez `gemini / gemini-3.5-flash-lite`, embeddings `gemini / models/gemini-embedding-001`):
- **Respondibles (12):** `12/12` con `Context Recall = 1.0`; `11/12` con `Faithfulness = 1.0` y `WEB-09` en `0.6667`; `Answer Relevance` entre `0.9057` (`MAR-06`) y `0.9795` (`CAT-01`).
- **Fuera de alcance (3):** `OOS-01` y `OOS-02` aprobados (`passed = true`); `OOS-03` falló abstención (`passed = false`).

**Baselines históricos (esquema anterior v2/v3):**
- `evals/baselines/2026-12-08-v3.json` (30 casos, v3.0): `accuracy 24/25`, `groundedness 24/25`, `abstention_accuracy 5/5`.
- `evals/baselines/2026-12-08.json` (v2.0), `evals/baselines/2026-12-07.json`, `evals/baselines/2026-12-02.json`.

## 8. Trade-offs aceptados y limitaciones

- **Sin comparación directa contra `reference_answer`:** al reemplazar `accuracy` categórica por la tríada RAG (`Context Recall`, `Faithfulness`, `Answer Relevance`), omisiones parciales como `MAR-06` o matices de atribución externa en `WEB-06..09` no se puntúan aparte.
- **Volumen de llamadas LLM:** pasa de `1` a `3` llamadas por caso respondible (más `1` llamada por caso OOS; `39` llamadas base en 15 casos), aproximadamente `2×` más económico y más estable en free-tier que las `6` llamadas/caso de RAGAS.
- **No determinismo:** el generador usa `temperature = 0.1` y las preguntas sintéticas de `Answer Relevance` tienen variación estocástica.
- **Índice congelado:** si cambia el corpus o el sitio, revisar el golden set y regenerar baseline.

## 9. Tests

```powershell
.\.venv\Scripts\ruff.exe check app evals tests streamlit_app.py
.\.venv\Scripts\python.exe -m pytest -m "not integration and not e2e and not live_models" -q
.\.venv\Scripts\python.exe -m pytest tests/integration -v
```
