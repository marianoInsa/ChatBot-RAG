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

La configuración local de `.env` define:

| Rol | Proveedor | Modelo | Temperatura |
|---|---|---|---|
| Generador | Groq | `qwen/qwen3.8-27b` | 0.1 |
| Juez | Gemini | `gemini-3.5-flash-lite` | 0.0 |

El default original del código para Groq (`qwen/qwen3-32b`) devolvió 404 en la cuenta usada. El default `gemini-2.5-flash-lite` tiene un límite gratuito de 20 requests por día por modelo, insuficiente para 30 casos. Los modelos efectivos son los que registra cada reporte en `run.generator` y `run.judge`. Los defaults del código no se modificaron.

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

Archivo: `evals/golden_set.json`, versión `2.0`, congelado el `2026-12-07`.

Esquema:

```json
{
  "version": "2.0",
  "frozen_at": "2026-12-07",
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
- `summary`: las cinco métricas con numerador, denominador y valor; conteos de `partial`, `answerable_abstentions`, `judge_errors`, `generation_errors` y desglose por veredicto.
- `cases`: por caso, pregunta, referencia, fuentes esperadas, fuentes recuperadas, contexto exacto enviado al generador, respuesta generada, `retrieval_hit`, veredicto y errores.

El contexto guardado es el contexto truncado que realmente vio el generador (`max_context_length=8000`).

## 7. Baseline vigente

Archivo: `evals/baselines/2026-12-07.json`.

| Métrica | Resultado |
|---|---:|
| Retrieval hit rate | 25/25 = 100% |
| Accuracy | 14/25 = 56% |
| Groundedness | 23/25 = 92% |
| Hallucination rate | 1/25 = 4% |
| Abstention accuracy | 3/5 = 60% |
| Partial accuracy | 2 |
| Answerable abstentions | 6 |
| Judge errors | 1 |
| Generation errors | 0 |

Desglose: 14 `correct`, 2 `partial` (CAT-01, MAR-02) y 8 `incorrect`. Groundedness: 23 `supported`, 0 `partial` y 1 `unsupported` (OOS-04). Las 6 abstenciones en casos respondibles son CAT-06, CAT-08, MAR-07, WEB-01, WEB-03 y WEB-04. Hay 1 error del juez (CAT-03). OOS-01 y OOS-04 respondieron sin abstenerse; OOS-04 además sin respaldo.

La baseline se generó el `2026-12-07` (inicio `20:33:02Z`, duración 489.665 s), commit `3873d52`, con el árbol sucio por el fix de Groq y documentos de plan; no afecta el índice ni el golden set. La baseline `2026-12-02` queda como histórico.

**Brecha documentada:** accuracy 56% queda por debajo del 80%. La causa principal es el chunking de 400 caracteres: separa nombre de producto y tabla de especificaciones, aunque el retrieval acierte la fuente. Los embeddings actuales (`all-MiniLM-L6-v2`) están orientados a inglés. No se cambian umbrales ni casos para hacerla pasar.

Umbrales de referencia: retrieval ≥80%, accuracy ≥80%, groundedness ≥85%, hallucination ≤10%, abstention ≥4/5. El 3/5 de abstention se reporta, no bloquea.

## 8. Calibración pendiente

Falta la calibración contra etiquetas humanas:

1. Tomar 20 respuestas del baseline, cubriendo todas las categorías.
2. Etiquetar manualmente `accuracy` y `groundedness` con la misma rúbrica.
3. Calcular acuerdo global (ambos labels coinciden / 20) y acuerdo por dimensión.
4. Si el acuerdo global es menor a 85%, ajustar rúbrica y repetir.
5. Registrar fecha, modelo juez y resultado en `evals/calibration/`.
6. Repetir después de cada cambio de rúbrica o modelo juez.

## 9. Limitaciones

- 30 casos y una sola ejecución: señal direccional, no afirmaciones estadísticas.
- Una negativa en un caso respondible cuenta siempre como `accuracy=incorrect`. En groundedness, solo se normaliza a `supported` una negativa **sin afirmaciones factuales**; si el juez la evalúa como `partial` o `unsupported`, se conserva ese veredicto. Las 6 negativas del baseline quedaron como `supported` (`answerable_abstentions`) y son la causa principal de la accuracy de 56%.
- Generador con temperatura 0.1: no determinista. Comparar contra baseline y repetir ante anomalías.
- Juez LLM: puede tener sesgos; la calibración humana es obligatoria.
- Índice congelado: si cambia el corpus o el sitio, el baseline deja de ser comparable. Revisar el golden set y regenerar baseline.
- El retrieval hit se mide por fuente; en Markdown, cualquier chunk del archivo cuenta. Puede dar 100% aunque el fragmento exacto no esté en el contexto.
- El chunking de 400/200 separa nombre de producto y tabla. Una prueba de 1200/200 en memoria no mejoró y no se aplicó.
- Los `source` locales en el índice son paths absolutos de la máquina que lo construyó; se normalizan a basename.
- El juez gratuito de Gemini tiene límites diarios; el modelo `gemini-3.5-flash-lite` se eligió por 500 RPD frente a 20 RPD de `gemini-2.5-flash-lite`.
- No se evalúan latencia, costo ni seguridad.

## 10. Tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

La suite existente y los tests de evaluación deben pasar. Los tests de evaluación no llaman APIs: validan golden set, métricas, normalización de fuentes y reglas del veredicto.
