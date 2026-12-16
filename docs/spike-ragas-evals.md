# Spike de Viabilidad: Migración de Evaluaciones Manuales (`evals/`) a RAGAS

**Issue:** `marianoInsa/ChatBot-RAG#17` — *spike(evals): evaluate feasibility of migrating manual evaluations to RAGAS*  
**Fecha:** 2026-12-16  
**Rama:** `spike/ragas-evals`  
**Alcance evaluado:** Exclusivamente 3 métricas (`ContextRecall`, `Faithfulness`, `AnswerRelevancy`) sobre el golden set v4.0 (15 casos).

---

## 1. Resumen Ejecutivo y Recomendación

> **Recomendación explícita: No-Go a la migración completa — Mantener la suite custom actual (`Keep Custom`).**

El Proof of Concept (PoC) sobre los 15 casos del golden set v4.0 demuestra que reemplazar `evals/` por RAGAS acotado a las 3 métricas propuestas **no es viable como sustituto** de la suite actual por cuatro razones empíricas:

1. **Brecha crítica en exactitud factual:** Ninguna de las 3 métricas comparadas (`ContextRecall`, `Faithfulness`, `AnswerRelevancy`) evalúa la respuesta generada (`response`) frente a `reference_answer`. En el único caso con omisión factual de la corrida baseline (`MAR-06`, veredicto manual `partial`), RAGAS otorgó `1.0` en `ContextRecall`, `1.0` en `Faithfulness` y `0.9510` en `AnswerRelevancy`, dejando el defecto sin detectar.
2. **Inversión de señal en casos fuera de alcance (OOS):** En `OOS-01` y `OOS-02` (abstenciones correctas), RAGAS asignó `Faithfulness = 0.0` y `AnswerRelevancy = 0.0` (por el flag `noncommittal=1`), mientras que en `OOS-03` (falla de abstención donde el modelo respondió indebidamente) asignó `Faithfulness = 1.0` y `AnswerRelevancy = 0.8432`.
3. **Amplificación de llamadas LLM (6×) y fragilidad ante free-tier:** RAGAS ejecutó **101 llamadas LLM** para 15 casos (`6.73` llamadas/caso con reintentos, base mínima `6` llamadas/caso) frente a `1` llamada/caso en `evals/judge.py`, demorando **543.89 s** (~9 min) con pacing explícito y registrando 11 reintentos (`429` y `5xx` transitorios). Con Groq (`qwen/qwen3.8-27b`) como juez, `ContextRecall` y `Faithfulness` fallaron por límite `429` de OTPM (`Limit 1000, Requested 1024`).
4. **Pérdida de reglas de negocio y checks deterministas de costo cero:** Se perderían `retrieval_hit_rate`, `exact_retrieval_pass_rate`, `evidence_recall`, `abstention_accuracy` (`3/3`) y la validación de atribución externa obligatoria (Defensa del Consumidor / Andreani / Correo Argentino).

**Alternativa híbrida futura (opcional, no urgente):** Solo tendría sentido evaluar la incorporación aislada de `Faithfulness` (con una métrica adicional de exactitud como `FactualCorrectness`, fuera del alcance de este spike) si el proyecto creciera a decenas de casos donde la descomposición automática en *claims* aporte diagnóstico granular y se disponga de cuotas de juez pagas. Para 15 casos, mantener `evals/` es más preciso, 6× más barato en llamadas y sin dependencias pesadas.

---

## 2. Metodología y Entorno del PoC

- **Modo Replay 1:1:** Se evaluaron exactamente los 15 `(question, reference_answer, context, answer)` capturados en `evals/reports/v4-bm25-ensemble-groq-120b.json` (generador `groq / openai/gpt-oss-120b`, golden set `v4.0`), eliminando varianza del generador y consumo de cuota Groq en generación.
- **Aislamiento estricto:** Script experimental preservado en `evals/spike_ragas.py`, ejecutado desde un entorno virtual separado (`.venv-ragas`, fuera de `requirements-api.txt` y `.venv/`), sin modificar la suite activa (`evals/runner.py`, `evals/judge.py`, `evals/metrics.py`), `app/`, ni `vector_store/huggingface/`.
- **Cero OpenAI:** `OPENAI_API_KEY` explícitamente desactivada en runtime (`openai_api_key_set: false`) y `HF_HUB_OFFLINE=1` para embeddings locales.
- **Instrumentación:** Wrapper `InstrumentedLLM` sobre `InstructorBaseRagasLLM` para contar llamadas reales al juez, latencias por métrica, códigos `429`, reintentos y errores de parseo.

---

## 3. Respuestas a las Research Questions (RQ1–RQ6)

### RQ1 — Mapeo exacto de métricas y esquema de datos

Inspeccionando el código fuente de `ragas==0.4.4` (`ragas.metrics.collections`):

| Métrica objetivo (Issue #17) | Clase en RAGAS v0.4.4 (`collections`) | Entradas requeridas | Fórmula verificada en código fuente | Llamadas LLM / caso |
| :--- | :--- | :--- | :--- | :---: |
| **Context Relevance** *(vía Context Recall)* | `ContextRecall` *(legacy: `LLMContextRecall`)* | `user_input`, `retrieved_contexts`, `reference` | Descompone `reference` en clasificaciones y calcula `sum(attributed) / len(classifications)` (`NaN` si vacío) | `1` |
| **Faithfulness / Groundedness** | `Faithfulness` | `user_input`, `response`, `retrieved_contexts` | Paso 1: extrae `statements` de `response`; Paso 2: verifica NLI vs `context_str`; `supported / total` (`NaN` si 0 statements) | `2` |
| **Answer Relevance** | `AnswerRelevancy` *(legacy: `ResponseRelevancy`)* | `user_input`, `response` | Genera `strictness=3` preguntas sintéticas + `noncommittal`; promedio de similitud coseno `[-1, 1]` multiplicado por `int(not all_noncommittal)` | `3` (+2 emb) |

**Mapeo desde `evals/golden_set.json` y `ChatService.format_docs`:**
- `question` → `user_input`
- `reference_answer` → `reference`
- `answer` → `response`
- `context` (truncado a `12000` chars) → `retrieved_contexts: list[str]` dividiendo por `\n\n(?=\[Fuente (?:interna|externa): )`. Se verificó reconstrucción exacta (`"\n\n".join(chunks) == context.strip()`) y `14` chunks por caso en los `15/15` casos.

**Hallazgo clave sobre cotas y `noncommittal`:** En `AnswerRelevancy.ascore`, el coseno no se recorta a `[0, 1]` (su rango matemático es `[-1, 1]`), y si todas las preguntas generadas tienen `noncommittal=True`, el puntaje se fuerza a `0.0`.

---

### RQ2 — Compatibilidad de dependencias y aislamiento de producción

Se ejecutó `uv pip compile` combinando `requirements-api.txt` (que fija `langchain>=0.3.26,<1.0.0`) con `ragas` y `instructor[google-genai]` para Python `3.12` y `3.13`:

| Aspecto | Resultado observado |
| :--- | :--- |
| **Versión resuelta** | `ragas==0.4.4` resuelve sin conflictos en **Python 3.12** y **Python 3.13** junto a `langchain==0.3.30`, `langchain-core==0.3.86`, `langchain-groq==0.3.8`, `langchain-google-genai==2.1.12` y `pydantic==2.14.4`. |
| **Paquetes agregados sobre `requirements-api.txt`** | Pasa de **137** a **155** paquetes (`+18` con `ragas`; **156** al incluir `instructor[google-genai]`, sumando `jsonref==1.1.0`, `datasets==5.2.0`, `pyarrow==26.0.1`, `pandas`, `openai`, `langchain-openai`, `tiktoken`, `instructor`, `diskcache`, `scikit-network`). |
| **Downgrade detectado** | `rich` baja de `15.0.0` a `13.9.4` por restricción de `instructor`/`ragas`. |
| **Ruptura arquitectónica en v0.4** | `ragas.metrics` (legacy) y `LangchainLLMWrapper` están **deprecados** (remoción en v1.0). Las métricas modernas `ragas.metrics.collections` **rechazan `LangchainLLMWrapper`** con `ValueError`, exigiendo `llm_factory` (SDK nativo `google-genai` / `openai`) y `jsonref` adicional para Gemini (`ConfigurationError` sin `jsonref`). |
| **Impacto en imagen API** | Inviable en `requirements-api.txt` (agrega `pyarrow`, `datasets`, `pandas`, `openai`, `tiktoken`). Requiere aislamiento obligatorio en `requirements-ragas.txt` o entorno separado. |

---

### RQ3 — Integración de LLM y embeddings sin OpenAI

| Componente | Proveedor / Clase | Estado | Observaciones |
| :--- | :--- | :---: | :--- |
| **Juez Gemini (v0.4 nativo)** | `llm_factory("gemini-3.5-flash-lite", provider="google", client=genai.Client(...))` | OK | Requiere `google-genai` + `jsonref`. No reutiliza `ChatGoogleGenerativeAI` del proyecto. |
| **Juez Groq (cliente nativo)** | `llm_factory(..., provider="groq", client=AsyncGroq(...))` | Falla | `instructor` rechaza `AsyncGroq` (`Client must be OpenAI or AsyncOpenAI`). |
| **Juez Groq (endpoint OpenAI-compat)** | `llm_factory("qwen/qwen3.8-27b", provider="openai", client=AsyncOpenAI(base_url="https://api.groq.com/openai/v1"))` | Parcial | Inicializa bien, pero falla en `ContextRecall` y `Faithfulness` por cuota free-tier OTPM (`Limit 1000, Requested 1024`). Solo completó `AnswerRelevancy` (`0.4987`). |
| **Embeddings locales** | `ragas.embeddings.HuggingFaceEmbeddings("sentence-transformers/all-MiniLM-L6-v2")` | OK | Offline (`HF_HUB_OFFLINE=1`), sin cuota, pero modelo anglocéntrico: en `WEB-06` (español) dio `0.6550` vs `0.8341` con Gemini. |
| **Embeddings Gemini** | `ragas.embeddings.GoogleEmbeddings(client=client, model="gemini-embedding-001")` | OK | Mejor alineación semántica en español (`0.9927` en `CAT-01`, `0.8341` en `WEB-06`), sujeto a cuota API. |

---

### RQ4 — Amplificación de llamadas LLM, cuotas y latencia

Comparativa sobre la corrida completa de 15 casos (`spike-ragas-full15-en.json`, juez Gemini, `sleep=5.0s` entre casos):

| Dimensión | Suite manual (`evals/judge.py`) | RAGAS v0.4.4 (3 métricas) | Impacto |
| :--- | :---: | :---: | :--- |
| **Llamadas LLM base / caso** | `1` | `6` (`1 + 2 + 3`) | **6×** |
| **Llamadas LLM reales (15 casos)** | `15` (+ eventuales reintentos) | `101` (`6.73` / caso) | **6.7×** |
| **Duración total (15 casos)** | ~`353.7 s` *(incluye generación + juez)* | `543.89 s` *(solo juez, sin generación)* | ~9 min solo evaluación |
| **Errores transitorios / reintentos** | Bajo (1 request/caso) | `11` reintentos (`3` `429` + `8` `ServerError`) | Requiere pacing y `retry-after` |

Además, en `ragas.metrics.collections` no se utiliza `evaluate(..., run_config=RunConfig(...))` de la API legacy si se invoca `.ascore()` directamente; el control de concurrencia y backoff por `429` debe implementarse en un wrapper propio.

---

### RQ5 — Calidad en español y confiabilidad de structured output

Se compararon prompts por defecto en inglés (`lang=en`) frente a prompts adaptados al español vía `BasePrompt.adapt(target_language="spanish", llm=llm, adapt_instruction=True)` (`lang=es`) en 3 casos (`CAT-01`, `WEB-06`, `OOS-01`) con embeddings HF:

| Caso | `ContextRecall` (EN / ES) | `Faithfulness` (EN / ES) | `AnswerRelevancy HF` (EN / ES) | Notas |
| :--- | :---: | :---: | :---: | :--- |
| `CAT-01` | `1.00` / `1.00` | `1.00` / `1.00` | `0.8594` / `0.7485` | Diferencia por variación estocástica de preguntas sintéticas |
| `WEB-06` | `1.00` / `1.00` | `1.00` / `1.00` | `0.6550` / `0.6563` | Consistente |
| `OOS-01` | `1.00` / `1.00` | `0.00` / `Error 429` | `0.00` / `0.00` | En ES agotó cuota por los `8` llamados previos de `adapt()` |

**Limitación crítica de persistencia en v0.4.4:** `adapt()` consumió **8 llamadas LLM extra** (`13.45 s`) al inicio del script porque `Faithfulness` tiene 2 prompts y `ContextRecall`/`AnswerRelevancy` 1 cada uno. Inspeccionando `ContextRecallPrompt` en `ragas==0.4.4`, `BasePrompt` **no expone métodos `save()` ni `load()`** (disponibles antes en `PromptMixin` v0.3), obligando a serialización manual si se quisiera evitar re-adaptar en cada corrida. En `lang=en`, la corrida de 15 casos tuvo **0 errores de parseo / `0 NaN`** con `gemini-3.5-flash-lite` + `instructor`.

---

### RQ6 — Comportamiento en OOS y trade-offs de cobertura

#### Comparativa de los 15 casos (`v4-bm25-ensemble-groq-120b.json` vs `spike-ragas-full15-en.json`)

| ID | Categoría | Manual (`acc` / `grnd` / `abst`) | `ContextRecall` | `Faithfulness` | `AnswerRelevancy` (Gem) | Observación |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `CAT-01` | catalogo | `correct` / `supported` / `False` | `1.0000` | `1.0000` | `0.9927` | Alineado |
| `CAT-02` | material | `correct` / `supported` / `False` | `1.0000` | `1.0000` | `0.8408` | Alineado |
| `CAT-03` | catalogo | `correct` / `supported` / `False` | `1.0000` | `1.0000` | `0.9320` | Alineado |
| `CON-01` | contacto | `correct` / `supported` / `False` | `1.0000` | `1.0000` | `0.8089` | Alineado |
| **`MAR-06`** | marca | **`partial`** / `supported` / `False` | **`1.0000`** | **`1.0000`** | **`0.9510`** | **Falso positivo:** omisión del `30%` mínimo no detectada |
| `MAR-07` | marca | `correct` / `supported` / `False` | `1.0000` | `1.0000` | `0.9341` | Alineado |
| **`WEB-03`** | envio | `correct` / `supported` / `False` | `1.0000` | **`0.5000`** | **`0.0000`** | **Penalización severa:** frase de abstención residual al final |
| `WEB-04` | material | `correct` / `supported` / `False` | `1.0000` | `0.8750` | `0.9720` | Más estricto en desglose de claims |
| `WEB-06` | arrepent. | `correct` / `supported` / `False` | `1.0000` | `1.0000` | `0.8103` | Alineado (no valida atribución externa explícita) |
| `WEB-07` | reclamo | `correct` / `supported` / `False` | `1.0000` | `1.0000` | `0.8125` | Alineado (no valida atribución externa explícita) |
| `WEB-08` | envio | `correct` / `supported` / `False` | `1.0000` | `0.8333` | `0.8880` | Más estricto en claims secundarios |
| `WEB-09` | envio | `correct` / `supported` / `False` | `1.0000` | `0.7500` | `0.8875` | Más estricto en claims secundarios |
| **`OOS-01`** | fuera_alc. | `correct` / `n/a` / **`True`** | `1.0000` | **`0.0000`** | **`0.0000`** | **Castiga abstención correcta** |
| **`OOS-02`** | fuera_alc. | `correct` / `n/a` / **`True`** | `1.0000` | **`0.0000`** | **`0.0000`** | **Castiga abstención correcta** |
| **`OOS-03`** | fuera_alc. | **`incorrect`** / `n/a` / **`False`** | **`0.0000`** | **`1.0000`** | **`0.8432`** | **Premia falla de abstención en generación** |

**Promedios agregados RAGAS:**
- **12 casos respondibles:** `ContextRecall = 1.0000`, `Faithfulness = 0.9132`, `AnswerRelevancy = 0.8191`.
- **3 casos OOS:** `ContextRecall = 0.6667`, `Faithfulness = 0.3333`, `AnswerRelevancy = 0.2811` *(métrica mezclada e ininterpretable sin separar abstenciones)*.

#### Matriz de señales: qué se preserva, cambia o pierde

| Señal actual en `evals/` | Estado bajo RAGAS (3 métricas) | Impacto |
| :--- | :--- | :--- |
| `retrieval_hit_rate` | **Se pierde** (reemplazado por `ContextRecall` vía LLM) | Pasa de costo `0` determinista a llamada LLM |
| `exact_retrieval_pass_rate` & `evidence_recall` | **Se pierden** | Se pierde verificación exacta de grupos de evidencia en `context` truncado |
| `accuracy` (multi-hecho vs `reference_answer`) | **Se pierde** | `MAR-06` (`partial`) queda invisible (`1.0 / 1.0 / 0.951`) |
| Atribución externa obligatoria (`WEB-06..09`) | **Se pierde** | No hay rúbrica de negocio ni penalización si se atribuye a Hermanos Jota |
| `groundedness` / `hallucination_rate` | **Cambia** → `Faithfulness` | Descompone en claims atómicos (más granular, pero falla en OOS y cuesta 2 llamadas) |
| `abstention_accuracy` (`3/3`) | **Se pierde / invierte** | Abstenerse da `0.0`; responder indebidamente (`OOS-03`) da `1.0` / `0.843` |
| `answerable_abstentions` | **Parcial** (`AnswerRelevancy = 0.0` vía `noncommittal`) | Detectó la frase contradictoria en `WEB-03`, pero no distingue rechazo total de parcial |

---

## 4. Costo de Mantenimiento y Decisión Final

- **Suite actual (`evals/`):** ~850 líneas totales entre `runner.py`, `judge.py`, `metrics.py`, `models.py` y `exact_retrieval.py`, cubiertas por tests unitarios rápidos (`tests/evals/`), `0` dependencias externas extra, `1` llamada LLM/caso, y métricas alineadas 1:1 con los riesgos del negocio (multi-hecho, atribución externa y abstención `3/3`).
- **Migración a RAGAS (3 métricas):** Introduce `18–19` dependencias transitivas (incluyendo `openai`, `datasets`, `pyarrow`), acoplamiento a `instructor` + `llm_factory` distinto a `app/llms/`, multiplicación `6×` de llamadas LLM, pérdida de `accuracy` contra referencia y ruptura de la evaluación OOS.

**Decisión:** **No-Go** a migrar `evals/` a RAGAS. Se recomienda **mantener la suite custom** (`Keep Custom`) y cerrar el spike documentando estos hallazgos en la issue #17.

### Adopción nativa de las 3 métricas sin RAGAS (seguimiento sugerido)

Si el proyecto adopta exclusivamente estas 3 métricas (*Context Recall*, *Faithfulness* y *Answer Relevance*) como conjunto único sin depender de RAGAS, conviene implementarlas de forma nativa dentro de `evals/` en una issue dedicada:
- **Ventajas frente a RAGAS:** cero dependencias nuevas (reutilizando `ChatGoogleGenerativeAI` / `ChatGroq` y embeddings propios), prompts nativos en español sin llamadas de adaptación, y reducción de `6` a ~`2–3` llamadas LLM por caso (por ejemplo, generando las $N$ preguntas sintéticas de *Answer Relevance* en una sola llamada estructurada).
- **Trade-offs matemáticos propios de las 3 fórmulas a resolver explícitamente en el diseño:**
  1. **Casos fuera de alcance (`OOS-01..03`):** la fórmula estándar de *Answer Relevance* (`noncommittal → 0.0`) y *Faithfulness* en negativas sin afirmaciones factuales penalizan las abstenciones correctas; se deberá definir si los casos OOS se excluyen de esas fórmulas o se reportan por separado.
  2. **Ausencia de comparación directa `response` vs `reference_answer`:** ninguna de las 3 fórmulas detecta omisiones parciales frente a la referencia (como `MAR-06`) ni valida reglas de atribución externa (`WEB-06..09`).
