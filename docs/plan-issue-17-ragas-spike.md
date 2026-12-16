# Plan de Ejecución — Issue #17: Spike de Viabilidad de RAGAS

**Issue:** `marianoInsa/ChatBot-RAG#17`  
**Rama:** `spike/ragas-evals`  
**Entregable principal:** [spike-ragas-evals.md](spike-ragas-evals.md)  
**Script PoC experimental:** [`evals/spike_ragas.py`](../evals/spike_ragas.py) *(requiere entorno aislado con `ragas==0.4.4` e `instructor[google-genai]`, fuera de `requirements-api.txt`)*

---

## Checklist de Fases

| Fase | Descripción | Estado | Evidencia |
| :--- | :--- | :---: | :--- |
| 0 | Crear rama `spike/ragas-evals`, verificar baseline y auditar dependencias (`uv pip compile` Py 3.12/3.13) | Hecho | `ruff` limpio, `329 passed`, `ragas==0.4.4` agrega 18–19 paquetes (`+jsonref`) sobre `requirements-api.txt` |
| 1 | Inspeccionar implementación de `ContextRecall`, `Faithfulness`, `AnswerRelevancy` y validar split de 14 chunks | Hecho | Confirmado `6` llamadas/caso, `noncommittal` → `0.0`, `15/15` reconstrucción exacta de chunks |
| 2 | Implementar PoC aislado sin OpenAI (`OPENAI_API_KEY` unset, `HF_HUB_OFFLINE=1`, `InstrumentedLLM`) | Hecho | Validados `llm_factory` Gemini, Groq OpenAI-compat, `HuggingFaceEmbeddings` y `GoogleEmbeddings` |
| 3 | Correr smoke EN/ES (`3` casos), prueba Groq (`CAT-01`) y corrida completa `15/15` | Hecho | `101` llamadas en 15 casos (`543.89 s`, `0` errores finales); Groq falló por `429` OTPM (`1000`); `adapt()` costó `8` llamadas |
| 4 | Analizar `OOS-01..03`, `MAR-06`, `WEB-03` y matriz de trade-offs de cobertura | Hecho | Documentado falso positivo en `MAR-06` y señal invertida en `OOS-01..03` |
| 5 | Redactar informe con recomendación explícita (**No-Go / Keep Custom**) y verificar compuertas | Hecho | `docs/spike-ragas-evals.md` creado; `ruff`, `pytest` y `git diff` verificados |

---

## Evidencia de Verificación Final

- **Lint:** `.\.venv\Scripts\ruff.exe check app evals tests streamlit_app.py` → `All checks passed!`
- **Tests unitarios:** `.\.venv\Scripts\python.exe -m pytest -m "not integration and not e2e and not live_models" -q` → `329 passed, 21 deselected`
- **Aislamiento:** `git diff --stat -- app/ requirements-api.txt vector_store/ evals/` → sin modificaciones (los reportes experimentales `evals/reports/spike-ragas-*.json` están ignorados por `.gitignore`).
