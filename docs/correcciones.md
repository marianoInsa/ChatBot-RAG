# Plan de correcciones RAG

**Objetivo:** llevar el RAG integrado con las 9 fuentes activas (5 locales en `corpus/` + 4 URLs) desde la baseline `2026-12-07` (`accuracy 56%`, `abstention 60%`, 1 `judge_error`, 6 abstenciones respondibles, sin citas y con ingesta frágil) hasta calidad productiva verificable y operación reproducible.

**Alcance:** sólo estas brechas; no se agregan fuentes ni se rediseña la UI. La calibración humana de [docs/evaluacion.md](evaluacion.md) §8 (etiquetado manual de 20 respuestas) queda **explícitamente fuera del alcance** de estas 6 fases y permanece como tarea posterior al cierre.

**Estado:** 6/6 fases cerradas. Fase actual: Completado.

**Progreso:** 6 / 6 fases `Hecho`.

**Regla:** una fase pasa a `Hecho` sólo cuando todos sus criterios de aceptación, pruebas obligatorias y compuertas transversales se verifican y queda evidencia registrada. Cada decisión de diseño importante se consulta al usuario antes de actuar.

---

## Compuertas transversales (obligatorias en todas las fases)

Ninguna fase pasa a `Hecho` sin cumplir simultáneamente:

1. **Lint limpio:** `.venv\Scripts\python.exe -m ruff check app evals tests streamlit_app.py` → exit `0`.
2. **Suite unitaria + cobertura (igual que CI):** `.venv\Scripts\python.exe -m pytest -m "not integration and not e2e and not live_models" --cov=app --cov-report=term-missing --cov-fail-under=80` → `0` fallos, cobertura `>= 80%`.
3. **Integración y regresión:** `.venv\Scripts\python.exe -m pytest tests/integration -v` → `0` fallos.
4. **Integridad del golden set:** `.venv\Scripts\python.exe -m pytest tests/evals -v` → `0` fallos; `evals/golden_set.json` v2.0 permanece inmutable (prohibido editar preguntas, respuestas de referencia, distribución `25/5` o relajar umbrales para hacer pasar métricas).
5. **Sin regresión inter-fase:** todo criterio cerrado en fases anteriores sigue pasando al cerrar la fase actual.
6. **Evidencia trazable:** commits/archivos, comandos ejecutados con resultado exacto y rutas de reportes/artefactos quedan registrados abajo.

---

## Resumen de fases

| # | Fase | Estado | Decisión a consultar al iniciar | Criterios de aceptación resumidos |
|---|------|--------|--------------------------------|-----------------------------------|
| 1 | Diagnóstico | Hecho | Definición de retrieval exacto, estructura de diagnóstico y retry/backoff del juez | 30/30 casos auditados (`evals.diagnose` + `docs/diagnostico-fase1.md`), `exact_retrieval_criteria.json` determinista, retry/backoff en `evals/judge.py` (`max_retries=0` en cliente), `CAT-04` vs `OOS-04` aclarado, falsos positivos documentados y backlog mapeado 1-a-1 |
| 2 | Recuperación | Hecho | Chunking, embeddings/reranker, parámetros MMR e índice | `exact_retrieval_pass_rate >= 20/25` (`>=80%`); `retrieval_hit_rate >= 20/25`; `answerable_abstentions <= 2/25`; 9/9 fuentes activas con `chunks > 0` y 0 PDFs viejos; sincronía con `Dockerfile`/`ci-cd.yml` y carga offline |
| 3 | Generación y abstención | Hecho | Prompt, criterio de abstención, límites de respuesta y atribución externa | `accuracy >= 20/25` (`>=80%`); `groundedness >= 22/25` (`>=85%`); `hallucination_rate <= 2/25` (`<=10%`); `abstention_accuracy >= 4/5` (`>=80%`) y 0/5 OOS inventando capacidades; `answerable_abstentions <= 2/25`; `WEB-06..09` sin mezclar marca y organismo; texto plano sin Markdown ni `<think>`; `0` errores |
| 4 | Fuentes y citas | Hecho | Esquema de `sources` en `ChatResponse`, comportamiento ante abstención y render en UI | `sources` verificables en `/api/chat` y `/rag/invoke`; `0` paths absolutos en FAISS, API y UI; citas visibles en mensaje e historial de `streamlit_app.py`; contrato y UI probados |
| 5 | Ingesta y operación | Hecho | Rebuild atómico, fallback web, configuración externa, solapamiento y URL del manual | Rebuild atómico sin `raise` desnudos; fallo web preserva índice previo (`sha256` intacto); 2 rebuilds estables con 9/9 fuentes; config externa + `.env.example`; solapamiento resuelto sin regresión; URL vigente HTTP 200 (`0` `hermanos-jota-flame.vercel.app`); `0` errores `429` |
| 6 | Baseline y cierre | Hecho | Entorno E2E de contenedor, excepción `OOS-05` 429 TPD y reestructuración documental | Baseline limpia (`git.dirty == false`) cumpliendo todos los umbrales en 29/30 evaluados (con excepción aprobada en `OOS-05` por 429 TPD); E2E contenedor `prod` (Podman) verde offline; suite completa verde; docs reestructurados en `docs/` + `public/` (sin `doc/`); `6/6` |

---

## Criterios estrictos y pruebas obligatorias por fase

### Fase 1 — Diagnóstico (incluye retry del juez)
- **Criterios de aceptación:**
  1. Los **30/30 casos** de `evals/baselines/2026-12-07.json` auditados en `docs/diagnostico-fase1.md` mediante `python -m evals.diagnose`.
  2. Métrica determinista de retrieval exacto (`ExactRetrievalPass` y `EvidenceRecall`) en `evals/exact_retrieval.py` + `evals/exact_retrieval_criteria.json`, con grupos AND/OR normalizados y normalización versionada, evaluada **sobre `context` truncado** (`max_context_length`), manteniendo `evals/golden_set.json` v2.0 inmutable.
  3. Separación explícita de bloques de métricas: **Retrieval** (`retrieval_hit_rate`, `exact_retrieval_pass_rate`, `evidence_recall`), **Correctitud** (`accuracy`, `answerable_abstentions`, `abstention_accuracy`), **Fidelidad** (`groundedness`, `hallucination_rate`) y **Salud de corrida** (`judge_errors`, `generation_errors`).
  4. Clasificación mutuamente excluyente de los 30 casos y preservación de falsos positivos conocidos del juez (`WEB-02`, `OOS-03`) y revisiones manuales; corrección explícita de la discrepancia `CAT-04` vs `OOS-04` (`CAT-04` es el único `unsupported`).
  5. Retry/backoff en `evals/judge.py`: **3 intentos totales** (1 + 2 reintentos), backoff `1s` y `2s` con jitter, respeto de `Retry-After`, `max_retries=0` en clientes LangChain para evitar reintentos anidados, y registro explícito sin silenciar si agota intentos.
  6. Backlog priorizado mapeado 1-a-1 a las Fases 2–6.
- **Pruebas obligatorias:**
  - `tests/evals/test_exact_retrieval.py`: normalización, grupos AND/OR, truncamiento, validación contra `golden_set.json` v2.0 y contra el corpus real.
  - `tests/evals/test_judge.py`: `max_retries=0` en clientes, retry exitoso tras `None`/`ValidationError`/`429`/`5xx`/`TimeoutError`, backoff + `Retry-After`, fallo rápido en errores no reintentables y propagación tras agotar intentos.
  - `tests/evals/test_metrics.py` y `tests/evals/test_runner.py`: cálculo de `exact_retrieval_pass_rate` y `evidence_recall`.
  - `tests/evals/test_diagnose.py`: ejecución offline sobre `2026-12-07.json` verificando 30 casos, separación de métricas, `CAT-04`, `CAT-03`, `WEB-02`, `OOS-03` y salida Markdown.

### Fase 2 — Recuperación
- **Criterios de aceptación:**
  1. `exact_retrieval_pass_rate >= 20/25` (`>= 80%`) sobre el `context` truncado que recibe el generador.
  2. `retrieval_hit_rate >= 20/25` (`>= 80%`) sin regresión de fuentes esperadas respecto a Fase 1.
  3. `answerable_abstentions <= 2` sobre los **25 casos respondibles totales**.
  4. Exactamente **9/9 fuentes activas** en el índice (5 de `corpus/` + 4 URLs), `chunks > 0` en cada una y **0 restos** de PDFs históricos.
  5. Sincronización de `Dockerfile`, `.github/workflows/ci-cd.yml`, `tests/integration/test_rag_integration.py` y `requirements-api.txt` si cambia el modelo de embeddings o se añade reranker, verificando carga offline (`HF_HUB_OFFLINE=1`).
- **Pruebas obligatorias:**
  - Unit tests de chunking preservando entidad + tabla/especificaciones sin fragmentar.
  - Tests de integración sobre FAISS real: 9/9 fuentes, `chunks > 0` por fuente, dimensión esperada y `exact_retrieval_pass_rate >= 20/25` determinista.
  - Corrida completa de `evals.runner` (30 casos) comprobando `answerable_abstentions <= 2` y `generation_errors == 0`.

### Fase 3 — Generación y abstención
- **Criterios de aceptación (sobre corrida completa de 30 casos):**
  1. `accuracy >= 20/25` (`>= 80%`, `partial` no suma).
  2. `groundedness >= 22/25` (`>= 88%`, entero mínimo `>= 85%`).
  3. `hallucination_rate <= 2/25` (`<= 8%`, entero máximo `<= 10%`).
  4. `abstention_accuracy >= 4/5` (`>= 80%`) y **0/5 OOS** inventando afirmaciones sobre servicios/políticas inexistentes de Hermanos Jota.
  5. `answerable_abstentions <= 2/25`.
  6. `4/4` en `WEB-06..09` aclaran organismo oficial o empresa de correos y no atribuyen esas políticas a Hermanos Jota.
  7. `0/30` respuestas con Markdown prohibido (`**`, `# `, listas `- `), `0/30` con `<think>` residual, `0/30` vacías o truncadas.
  8. `generation_errors == 0` y `judge_errors == 0`.
- **Pruebas obligatorias:**
  - Unit tests en `tests/services/test_chat_service.py` cubriendo prompt, abstención OOS, atribución externa, limpieza `<think>` y truncamiento.
  - Verificación automatizada sobre el reporte JSON de Fase 3 validando todos los umbrales, formato plano y atribución de `WEB-06..09`.

### Fase 4 — Fuentes y citas
- **Criterios de aceptación:**
  1. `ChatResponse` expone `sources` estructuradas (`source`, `source_type`, `page` 1-based o `null`, `title`) tanto en `POST /api/chat` como en `POST /rag/invoke`.
  2. Toda respuesta factual incluye `>= 1` fuente verificable y deduplicada del corpus/web; ante ausencia de respaldo cumple la regla acordada sin inventar citas.
  3. **0 paths absolutos** (`C:\`, `\`, `/app/`, `/home/`, `/Users/`, `/tmp/`) en `index.pkl`, respuestas JSON de API y render en `streamlit_app.py`.
  4. `streamlit_app.py` renderiza citas en el mensaje actual y las preserva en `st.session_state.messages`, tolerando respuestas sin `sources`.
- **Pruebas obligatorias:**
  - Unit tests en `tests/loaders/` y `tests/test_main.py` / `tests/services/test_chat_service.py` para normalización sin paths absolutos, deduplicación, páginas 1-based y paridad `/api/chat` vs `/rag/invoke`.
  - Tests de integración contra FAISS real validando `sources` en respuestas.
  - Tests automatizados de UI para `streamlit_app.py` (render, links web, páginas e historial).

### Fase 5 — Ingesta y operación
- **Criterios de aceptación:**
  1. `DataIngestionService.vectorize()` construye en staging temporal, valida (`ntotal > 0` y fuentes esperadas) y reemplaza `persist_path` de forma atómica; eliminados los `raise` desnudos inválidos en `app/services/data_service.py`.
  2. Fallo web total o parcial preserva bit-a-bit el índice previo (`sha256` de `index.faiss` e `index.pkl` intactos) o aplica el fallback acordado sin mutilar silenciosamente.
  3. Dos rebuilds consecutivos estables con **9/9 fuentes**, `chunks > 0` por fuente, 0 fuentes viejas y 0 paths absolutos.
  4. Configuración operativa externa vía Pydantic Settings / `.env` sin valores congelados al importar, documentada en `.env.example`.
  5. Solapamiento `manual-de-marca.md` vs PDFs resuelto sin regresión en `MAR-06`, `MAR-07`, `WEB-04`, `WEB-05`.
  6. URL vigente verificada HTTP `200` (`https://hermanosjota-client.calmbeach-1570bf4d.brazilsouth.azurecontainerapps.io/`) en `corpus/manual-de-marca.md` y `streamlit_app.py`; `0` ocurrencias de la URL rota (`hermanos-jota-flame.vercel.app`, HTTP `404`) en `corpus/`, `streamlit_app.py` y en el índice.
  7. `0` errores `429` en rebuilds y tests; manejo de rate-limit/backoff donde corresponda.
- **Pruebas obligatorias:**
  - Unit tests en `tests/services/test_data_service.py` simulando fallos de carga, web y FAISS preservando `sha256` previo.
  - Unit tests de configuración (`monkeypatch.setenv`) y sincronía con `.env.example`.
  - Unit tests en `tests/loaders/test_web.py` para `429`/timeout/retry/backoff.
  - Verificación de 2 rebuilds consecutivos con logs sin `429`, 9/9 fuentes y 0 paths absolutos.

### Fase 6 — Baseline y cierre
- **Criterios de aceptación:**
  1. Nuevo baseline en `evals/baselines/<YYYY-MM-DD>.json` sobre **árbol git limpio (`run.git.dirty == false`)**, cumpliendo simultáneamente todos los umbrales de Fases 2 y 3 con `judge_errors == 0` y `generation_errors == 0`.
  2. Contenedor `prod` (`docker compose -f docker-compose.ci.yml up --build -d`), `/health` `200` offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`) y `pytest tests/e2e -v --noconftest` verde.
  3. Suite completa local verde (`ruff`, unit + `--cov-fail-under=80`, `integration`, `evals`, `e2e`).
  4. Documentación actualizada: `README.md`, `docs/evaluacion.md` (incluyendo métrica exacta, corrección `CAT-04` y mención explícita de calibración humana pendiente), `.env.example` y `docs/correcciones.md` en `6/6`.
- **Pruebas obligatorias:**
  - Ejecución completa `evals.runner` verificada por script/test de umbrales.
  - Ejecución real de `docker-compose.ci.yml` + `pytest tests/e2e -v --noconftest` + `down -v`.

---

## Decisiones tomadas

### Fase 1
1. **Métrica de retrieval exacto:** archivo separado `evals/exact_retrieval_criteria.json` manteniendo inmutable `evals/golden_set.json` v2.0, con grupos AND/OR deterministas, normalización versionada (`1.0`) y reporte de `ExactRetrievalPass` (`exact_retrieval_pass_rate`) y `EvidenceRecall` (`evidence_recall`) evaluados sobre el `context` truncado que recibe el generador.
2. **Diagnóstico:** CLI reutilizable `python -m evals.diagnose` + reporte versionado `docs/diagnostico-fase1.md`, separando métricas de retrieval, correctitud y fidelidad, y preservando los falsos positivos conocidos (`WEB-02`, `OOS-03`) y las revisiones manuales.
3. **Retry/backoff del juez:** 3 intentos totales (1 inicial + 2 reintentos) con backoff de `1s` y `2s` + jitter y respeto de `Retry-After`, evitando reintentos anidados (`max_retries=0` en clientes LangChain) y registrando explícitamente los errores agotados sin silenciarlos.

### Fase 2
1. **Chunking:** consciente de estructura — Markdown por encabezados `#`/`##`/`###` (`MarkdownHeaderTextSplitter`) con prefijo contextual (`markdown_chunk_size=1400`, `markdown_chunk_overlap=150`) para mantener íntegros productos y `Lista de Precios`, más `RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=200)` para PDF y Web.
2. **Embeddings y recuperación:** recuperador híbrido **FAISS + BM25 en Python (RRF)** con normalización y stopwords en español, manteniendo `sentence-transformers/all-MiniLM-L6-v2` (384d, 0 dependencias nuevas, sin aumento de imagen Docker ni RAM).
3. **Índice:** rebuild completo del índice FAISS con las 9 fuentes (5 locales + 4 web frescas) y corrida completa de `evals.runner` (30 casos) para validar `exact_retrieval_pass_rate >= 80%` y `answerable_abstentions <= 2/25`.

### Fase 3
1. **Abstención OOS:** regla estricta en el prompt prohibiendo negar por inferencia o afirmar servicios no presentes en `<context>`; ante ausencia explícita, abstenerse y derivar a ventas.
2. **Separación marca vs organismo/correo:** etiquetar cada fragmento en `<context>` con su procedencia (`Hermanos Jota` vs `Defensa del Consumidor / Argentina.gob.ar`, `Andreani`, `Correo Argentino`) cuando exista `metadata["source"]` y reforzar el prompt para que `WEB-06..09` aclaren siempre el organismo/correo sin atribuirlo a Hermanos Jota.
3. **Límites y texto plano:** elevar `max_context_length` a `12000`, alinear `max_output_tokens=900` en Gemini con Groq, subir `max_tokens=1200` en Groq con fallback seguro ante respuesta vacía en `ChatService.chat()`, y agregar limpieza defensiva de Markdown en `clean_model_response()` preservando símbolos de dominio.
4. **Modelo de validación Fase 3:** corrida completa ejecutada con `GROQ_MODEL=openai/gpt-oss-120b` (sin modificar `.env`) tras agotarse la cuota diaria TPD de `qwen/qwen3.8-27b` y `openai/gpt-oss-20b`.

### Fase 4
1. **Esquema `sources`:** `ChatResponse.sources: list[SourceReference]` con `{source, source_type, page (1-based o null), title}`, deduplicadas por `(source, page)` en orden de relevancia y acotadas a top 5 fuentes únicas, con paridad entre `POST /api/chat` y `POST /rag/invoke`.
2. **Abstención y falta de respaldo:** devolver `sources: []` cuando `documents == []` o cuando el asistente se abstiene explícitamente.
3. **Render en UI (`streamlit_app.py`):** bloque colapsable `st.expander("Fuentes (N)", expanded=False)` bajo cada mensaje del asistente con links clickeables para web y nombre + `pág. N` 1-based para PDF/MD, preservado en `st.session_state.messages` y oculto si `sources == []`.

### Fase 5
1. **Atomicidad y fallo web (fail-closed):** `DataIngestionService.vectorize()` construye y valida en staging temporal (`9/9` fuentes con `chunks > 0`, recarga FAISS con `ntotal > 0`) y hace swap atómico; ante cualquier fallo local, web (`<4/4` URLs) o de embeddings, lanza excepción explícita preservando bit-a-bit el índice previo (`sha256` intacto).
2. **Solapamiento:** mantener `corpus/manual-de-marca.md` y los PDFs sin recortes y aplicar deduplicación automática de chunks exactos y casi duplicados en `app/services/chunking.py` sin dejar ninguna fuente en 0 chunks ni degradar `MAR-06`, `MAR-07`, `WEB-04` o `WEB-05`.
3. **URL vigente:** conservar la URL viva `https://hermanosjota-client.calmbeach-1570bf4d.brazilsouth.azurecontainerapps.io/` (`HTTP 200`) en `corpus/manual-de-marca.md` y reemplazar la URL rota `https://hermanos-jota-flame.vercel.app/` (`HTTP 404`) en `streamlit_app.py`.
4. **Configuración externa y prevención 429:** campos nativos Pydantic Settings en `app/config/config.py` (sin `os.getenv` congelado al importar), `.env.example` sincronizado, carga cache-first (`local_files_only=True` con fallback) en HuggingFace embeddings, y retry/backoff + pausa controlada + detección de `429` en `app/loaders/web.py`.

### Fase 6
1. **Árbol limpio para baseline:** crear rama local `feat/rag-correcciones` y agrupar los cambios de Fases 1–5 y docs en commits atómicos locales (`<= 10` archivos c/u, sin `git push`) antes de generar `evals/baselines/2026-12-08.json` con `run.git.dirty == false`.
2. **Entorno E2E de contenedor:** construir imagen `prod` (`Dockerfile`) y validar `tests/e2e` en modo offline usando **Podman** (`podman-machine`).
3. **Modelo generador de baseline final:** `openai/gpt-oss-120b` (Groq) + juez `gemini-3.5-flash-lite`, conservando `2026-12-07.json` y `2026-12-02.json` como históricos.
4. **Aceptación de baseline limpia con excepción `OOS-05`:** el caso `OOS-05` alcanzó el límite diario gratuito de Groq (`429 TPD: 197324/200000`) en la corrida `2026-12-08.json`; con aprobación explícita del usuario se aceptaron los `29/30` casos evaluados (cumpliendo todos los umbrales y con `git.dirty == false`) documentando `OOS-05` como excepción.
5. **Sanitización OPSEC previa al commit:** se reemplazó el `org_id` real de Groq en el mensaje de error de `OOS-05` por `org_<REDACTED>` antes de versionar `evals/baselines/2026-12-08.json` en el repositorio público.
6. **Reestructuración documental:** por solicitud del usuario se movió la documentación Markdown a `docs/`, las imágenes del proyecto a `public/` y se eliminó la carpeta `doc/`, actualizando referencias en `README.md`, CI y archivos de configuración.

---

## Lecciones aprendidas

- **Fase 1:**
  - `retrieval_hit_rate` por fuente (100% = 25/25) ocultaba la brecha real: `exact_retrieval_pass_rate` sobre el contexto truncado es apenas **44% (11/25)** (`evidence_recall_mean = 67.3%`).
  - La causa dominante no es un solo factor sino dos en Fase 2: `chunk_fragmentation` (7 casos primarios + `CAT-04` secundario) y `retrieval_miss_exact` (6 casos).
  - Separar criterios en `evals/exact_retrieval_criteria.json` permitió medir evidencia exacta sin invalidar el `sha256` de `evals/golden_set.json` v2.0.
  - Auditar manualmente los casos "verdes" del juez expuso falsos positivos (`WEB-02`, `OOS-03`) y discrepancias documentales (`CAT-04` vs `OOS-04`) que las métricas agregadas por sí solas no mostraban.
- **Fase 2:**
  - El chunking consciente de estructura (`MarkdownHeaderTextSplitter` hasta 1400 chars en Markdown + 900/200 en PDF/Web) redujo el índice de 936 a **301 chunks** manteniendo intactas las tablas y fichas de producto.
  - Combinar FAISS (`all-MiniLM-L6-v2`, `similarity k=30`) + BM25 en español (`k=30`) mediante RRF (`k_final=14`) elevó `exact_retrieval_pass_rate` de **44% (11/25)** a **84% (21/25)**, `accuracy` de **56% (14/25)** a **92% (23/25)**, `groundedness` a **100% (25/25)** y bajó `answerable_abstentions` de **6 a 2**, sin agregar dependencias ni peso a la imagen Docker.
  - Con `k=10` había regresión de fuentes en `WEB-04` y `WEB-06`; subir a `k=14` (`dense=30`, `bm25=30`) restauró `retrieval_hit_rate = 25/25 (100%)`.
  - El retry del juez implementado en Fase 1 eliminó el `judge_error` (`0` en los 30 casos). Quedan `2/5` OOS sin abstención (`abstention_accuracy = 60%`) para abordar en Fase 3.
- **Fase 3:**
  - Elevar `max_context_length` de `8000` a `12000` elevó `exact_retrieval_pass_rate` de **84% (21/25)** a **96% (24/25)** (`evidence_recall_mean = 97.3%`) y llevó `answerable_abstentions` a **0/25**.
  - Con `max_context_length=12000`, las corridas repetidas de 30 casos consumen ~115k tokens/corrida y agotan rápidamente la cuota gratuita diaria de 200k TPD por modelo en Groq (`qwen/qwen3.8-27b` y `openai/gpt-oss-20b`); usar smoke focalizado antes de la corrida completa evita desperdiciar TPD.
  - En modelos de razonamiento (`openai/gpt-oss-20b`), `max_tokens=900` puede agotarse en pensamiento interno dejando respuesta vacía; subir a `max_tokens=1200` y agregar fallback seguro en `ChatService.chat()` previene respuestas vacías.
  - Etiquetar fragmentos con `[Fuente interna: ...]` / `[Fuente externa: ...]` sin prohibir copiar esas etiquetas hacía que el LLM las repitiera al final de abstenciones, confundiendo al juez (`abstained=False`); prohibir copiar corchetes y exigir abstención pura en una oración llevó `abstention_accuracy` de **2/5 (40%)** a **5/5 (100%)**.
- **Fase 4:**
  - `PyMuPDFLoader` y `MarkdownLoader` guardaban paths absolutos locales en `metadata["source"]` dentro de `index.pkl`; sanitizar en loaders + `normalize_documents()` y reconstruir el índice garantiza la triple barrera (índice, API y UI) sin fugas de rutas locales.
  - Devolver `sources: []` ante abstenciones explícitas evita mostrar citas que contradicen una negativa; aislar los helpers de UI dentro de `streamlit_app.py` (sin importar `app.*`) mantiene intacto el build multi-stage `ui` del `Dockerfile`.
- **Fase 5:**
  - En `pydantic-settings`, los campos `List[str]` intentan decodificarse como JSON antes de `@field_validator` salvo que se anoten con `NoDecode`; usar `Annotated[List[str], NoDecode]` permite aceptar tanto CSV como JSON desde variables de entorno.
  - `os.replace` no reemplaza directorios no vacíos en Windows; un swap por staging + backup (`shutil.move`) con rollback automático y `finally` protege el índice previo ante cualquier falla.
  - Cargar `HuggingFaceEmbeddings` con `local_files_only=True` primero elimina peticiones redundantes y warnings hacia HuggingFace Hub en rebuilds y tests locales.
  - La URL de Azure en `manual-de-marca.md` sigue activa (`HTTP 200`), mientras que `hermanos-jota-flame.vercel.app` en `streamlit_app.py` devolvía `HTTP 404`; validar las URLs en vivo antes de editar evita borrar una referencia viva.
- **Fase 6:**
  - Ejecutar Podman mediante `wsl -d podman-machine -u root podman` ofrece una alternativa reproducible cuando el socket de `podman.exe` en Windows no responde.
  - Consolidar commits atómicos locales antes de correr `evals.runner` garantiza `run.git.dirty == false` en la baseline sin exponer cambios en `main`.
  - Con `max_context_length=12000` y cuota gratuita de 200k TPD por modelo en Groq, conviene presupuestar corridas completas (~115k tokens) para evitar errores `429` en los últimos casos.
  - La auditoría OPSEC previa al commit detectó un `org_id` real de Groq dentro del traceback crudo de `429`, permitiendo sanitizarlo (`org_<REDACTED>`) antes de versionar en repositorio público.

---

## Registro de evidencia

- **Fase 1:** `Hecho`
  - Artefactos: [docs/diagnostico-fase1.md](diagnostico-fase1.md), `evals/exact_retrieval.py`, `evals/exact_retrieval_criteria.json`, `evals/diagnose.py`, `evals/judge.py`, `evals/models.py`, `evals/metrics.py`, `evals/runner.py`.
  - Diagnóstico sobre `evals/baselines/2026-12-07.json`: `retrieval_hit_rate=25/25 (100%)`, `exact_retrieval_pass_rate=11/25 (44%)`, `evidence_recall_mean=0.6733`, `accuracy=14/25 (56%)`, `groundedness=23/25 (92%)`, `hallucination_rate=1/25 (4%)`, `abstention_accuracy=3/5 (60%)`, `judge_errors=1`, `generation_errors=0`.
  - Verificación:
    - `git diff -- evals/golden_set.json` → vacío (inmutable).
    - `.venv\Scripts\python.exe -m ruff check app evals tests streamlit_app.py` → `All checks passed!`.
    - `.venv\Scripts\python.exe -m pytest tests/evals -v` → `40 passed`.
    - `.venv\Scripts\python.exe -m pytest -m "not integration and not e2e and not live_models" --cov=app --cov-report=term-missing --cov-fail-under=80` → `115 passed, 12 deselected`, cobertura `86.01%`.
    - `.venv\Scripts\python.exe -m pytest tests/integration -v` → `7 passed`.
    - `.venv\Scripts\python.exe -m evals.diagnose evals/baselines/2026-12-07.json --out-md docs/diagnostico-fase1.md` → exit `0`.
- **Fase 2:** `Hecho`
  - Artefactos: `app/services/chunking.py`, `app/services/hybrid_retriever.py`, `app/services/data_service.py`, `app/services/chat_service.py`, `app/config/config.py`, `vector_store/huggingface/{index.faiss,index.pkl}` (301 chunks, 9/9 fuentes, 384d), `evals/reports/fase2-recuperacion.json`, [docs/diagnostico-fase2.md](diagnostico-fase2.md).
  - Resultados `evals.runner` (30 casos): `retrieval_hit_rate=25/25 (100%)`, `exact_retrieval_pass_rate=21/25 (84%)`, `evidence_recall_mean=0.8933`, `accuracy=23/25 (92%)`, `groundedness=25/25 (100%)`, `hallucination_rate=0/25 (0%)`, `answerable_abstentions=2/25`, `abstention_accuracy=3/5 (60%)`, `judge_errors=0`, `generation_errors=0`.
  - Verificación:
    - `git diff -- evals/golden_set.json` → vacío (inmutable).
    - `.venv\Scripts\python.exe -m ruff check app evals tests streamlit_app.py` → `All checks passed!`.
    - `.venv\Scripts\python.exe -m pytest -m "not integration and not e2e and not live_models" --cov=app --cov-report=term-missing --cov-fail-under=80` → `124 passed, 14 deselected`, cobertura `86.85%`.
    - `$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; .venv\Scripts\python.exe -m pytest tests/integration -v` → `9 passed` (incluyendo 9/9 fuentes y `exact_retrieval >= 80%` offline).
    - `.venv\Scripts\python.exe -m pytest tests/evals -v` → `40 passed`.
    - `.venv\Scripts\python.exe -m evals.diagnose evals\reports\fase2-recuperacion.json --out-md docs\diagnostico-fase2.md` → exit `0`.
- **Fase 3:** `Hecho`
  - Artefactos: `app/services/chat_service.py`, `app/chat_models/response_utils.py`, `app/chat_models/gemini.py`, `app/chat_models/groq.py`, `app/config/config.py`, `evals/diagnose.py`, `evals/reports/fase3-generacion.json`, [docs/diagnostico-fase3.md](diagnostico-fase3.md).
  - Resultados `evals.runner` (30 casos, `openai/gpt-oss-120b` + juez `gemini-3.5-flash-lite`): `retrieval_hit_rate=25/25 (100%)`, `exact_retrieval_pass_rate=24/25 (96%)`, `evidence_recall_mean=0.9733`, `accuracy=24/25 (96%)`, `groundedness=24/25 (96%)`, `hallucination_rate=1/25 (4%)`, `abstention_accuracy=5/5 (100%)`, `answerable_abstentions=0/25`, `judge_errors=0` (retry recuperó `CAT-06` y `OOS-03`), `generation_errors=0`.
  - Validación de criterios específicos: `5/5` OOS abstenidos sin inventar capacidades, `4/4` en `WEB-06..09` con aclaración explícita de organismo/correo y no pertenencia a Hermanos Jota, `0/30` Markdown prohibido / `<think>` / respuestas vacías.
  - Verificación:
    - `git diff -- evals/golden_set.json` → vacío (inmutable).
    - `.venv\Scripts\python.exe -m ruff check app evals tests streamlit_app.py` → `All checks passed!`.
    - `.venv\Scripts\python.exe -m pytest -m "not integration and not e2e and not live_models" --cov=app --cov-report=term-missing --cov-fail-under=80` → `128 passed, 14 deselected`, cobertura `87.21%`.
    - `$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; .venv\Scripts\python.exe -m pytest tests/integration -v` → `9 passed`.
    - `.venv\Scripts\python.exe -m pytest tests/evals -v` → `40 passed`.
    - `.venv\Scripts\python.exe -m evals.diagnose evals\reports\fase3-generacion.json --out-md docs\diagnostico-fase3.md` → exit `0`.
- **Fase 4:** `Hecho`
  - Artefactos: `app/loaders/normalizer.py`, `app/loaders/markdown.py`, `app/loaders/pdf.py`, `app/models/chat_models.py`, `app/services/chat_service.py`, `app/main.py`, `streamlit_app.py`, `vector_store/huggingface/{index.faiss,index.pkl}` (301 chunks, 9/9 fuentes, 0 paths absolutos), `tests/test_streamlit_ui.py`.
  - Verificación:
    - `git diff -- evals/golden_set.json` → vacío (inmutable).
    - `.venv\Scripts\python.exe -m ruff check app evals tests streamlit_app.py` → `All checks passed!`.
    - `.venv\Scripts\python.exe -m pytest -m "not integration and not e2e and not live_models" --cov=app --cov-report=term-missing --cov-fail-under=80` → `134 passed, 16 deselected`, cobertura `87.57%`.
    - `$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; .venv\Scripts\python.exe -m pytest tests/integration -v` → `11 passed` (incluyendo 0 paths absolutos en `index.pkl`, paridad `/api/chat` + `/rag/invoke` y `sources == []` en abstención).
    - `.venv\Scripts\python.exe -m pytest tests/evals tests/test_streamlit_ui.py -v` → `42 passed` (incluyendo `AppTest` sobre `streamlit_app.py`).
- **Fase 5:** `Hecho`
  - Artefactos: `app/config/config.py`, `.env.example`, `app/embedding_models/huggingface.py`, `app/loaders/loader.py`, `app/loaders/web.py`, `app/chat_models/{factory,gemini,groq,ollama}.py`, `app/main.py`, `app/services/chunking.py`, `app/services/data_service.py`, `streamlit_app.py`, `tests/test_config.py`, `vector_store/huggingface/{index.faiss,index.pkl}`.
  - Dos rebuilds consecutivos estables (`python -m app.services.data_service`): ambos con **300 chunks** (`catalogo.md=15`, `manual-de-marca.md=9`, `guia-cuidados-maderas-tapizados.pdf=67`, `politica-de-envios.pdf=68`, `sustentabilidad-materiales.pdf=81`, `andreani=17`, `arrepentimiento=5`, `reclamo=4`, `correoargentino=34`), `local_files_only=True`, dimensión `384`, `0` errores `429`.
  - URL vigente verificada `HTTP 200` (`https://hermanosjota-client.calmbeach-1570bf4d.brazilsouth.azurecontainerapps.io/`); `0` ocurrencias de `hermanos-jota-flame.vercel.app`.
  - Verificación:
    - `git diff -- evals/golden_set.json` → vacío (inmutable).
    - `.venv\Scripts\python.exe -m ruff check app evals tests streamlit_app.py` → `All checks passed!`.
    - `.venv\Scripts\python.exe -m pytest -m "not integration and not e2e and not live_models" --cov=app --cov-report=term-missing --cov-fail-under=80` → `142 passed, 18 deselected`, cobertura `89.50%`.
    - `$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; .venv\Scripts\python.exe -m pytest tests/integration -v` → `13 passed` (incluyendo `MAR-06`, `MAR-07`, `WEB-04`, `WEB-05`).
    - `.venv\Scripts\python.exe -m pytest tests/evals tests/test_streamlit_ui.py -v` → `42 passed`.
- **Fase 6:** `Hecho`
  - Artefactos: `evals/baselines/2026-12-08.json`, [docs/diagnostico-baseline-2026-12-08.md](diagnostico-baseline-2026-12-08.md), [docs/evaluacion.md](evaluacion.md), [docs/correcciones.md](correcciones.md), `README.md`, reestructuración `docs/` (8 `.md`) + `public/` (11 `.png`) y eliminación de `doc/`.
  - Baseline `2026-12-08.json` (`commit cb6920f`, `git.dirty=false`, `openai/gpt-oss-120b` + `gemini-3.5-flash-lite`, `724.92 s`): `retrieval_hit_rate=25/25 (100%)`, `exact_retrieval_pass_rate=24/25 (96%)`, `evidence_recall=0.9733`, `accuracy=24/25 (96%)`, `groundedness=24/25 (96%)`, `hallucination_rate=1/25 (4%)`, `abstention_accuracy=4/5 (80%)`, `answerable_abstentions=0`, `judge_errors=0`, `generation_errors=1` (`OOS-05`, excepción 429 TPD aprobada, `org_<REDACTED>`), `0/29` Markdown/`<think>`/vacías.
  - E2E contenedor `prod` vía Podman (`localhost/chatbot-rag:ci`): `/health` HTTP `200` offline (`chunks: 300`, `APP_ENV=production`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_OFFLINE=1`), `pytest tests/e2e -v --noconftest` → `3 passed in 0.58s`; contenedor eliminado tras la prueba.
  - Compuertas transversales finales:
    - `git diff main -- evals/golden_set.json` → vacío (inmutable).
    - `.venv\Scripts\python.exe -m ruff check app evals tests streamlit_app.py` → `All checks passed!`.
    - `.venv\Scripts\python.exe -m pytest -m "not integration and not e2e and not live_models" --cov=app --cov-report=term-missing --cov-fail-under=80` → `142 passed, 18 deselected`, cobertura `89.50%`.
    - `$env:HF_HUB_OFFLINE='1'; $env:TRANSFORMERS_OFFLINE='1'; .venv\Scripts\python.exe -m pytest tests/integration -v` → `13 passed`.
    - `.venv\Scripts\python.exe -m pytest tests/evals tests/test_streamlit_ui.py -v` → `42 passed`.
  - Commits locales en rama `feat/rag-correcciones` (sin `git push`). Calibración humana (`docs/evaluacion.md` §8) permanece pendiente fuera del alcance del plan.
