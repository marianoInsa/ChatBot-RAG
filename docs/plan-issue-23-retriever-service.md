# Plan de Desarrollo — Issue #23: Centralizar Retrieval en `RetrieverService` y Desacoplar `ChatService`

**Issue:** [marianoInsa/ChatBot-RAG#23](https://github.com/marianoInsa/ChatBot-RAG/issues/23)  
**Rama propuesta:** `refactor/retriever-service` (desde `main`)  
**PR:** Se abrirá al finalizar la Fase 5 con `Closes #23`.  
**Metodología:** TDD estricto (`RED → GREEN → REFACTOR`), commits atómicos Conventional Commits (`<= 10` archivos) y auditoría OPSEC previa a commit/push.

---

## Baseline Pre-Refactor (verificada en `main` el 2026-12-15)

- **Ruff** (`ruff check app evals tests streamlit_app.py`): `All checks passed!`
- **Tests base dirigidos** (`test_hybrid_search_service.py`, `test_chat_service.py`, `test_main.py`): `57 passed`
- **Paridad de retrieval sobre golden set (índice FAISS real `vector_store/huggingface`)**:
  - `cases = 15`
  - `total_docs = 210`
  - `sha256 = 325056bbf40527289887b872d8a6ed4fef62ecfdaac784b653d405763a3bc6f7`
- **Restricción:** No reconstruir ni modificar `vector_store/huggingface/{index.faiss,index.pkl}`.

---

## Reglas de TDD Estricto (Anti-Trampas)

- **Ley de Hierro:** Ninguna línea de código de producción se escribe antes de observar un test en `RED` fallando por el motivo esperado (`ModuleNotFoundError`, `AttributeError`, `TypeError` o `AssertionError` de comportamiento faltante, nunca errores de sintaxis).
- **Cero trampas en GREEN:** Si un test falla, se corrige la implementación; jamás se debilita o adapta una aserción para forzar verde.
- **Comportamiento real sobre mocks:** `BM25Retriever`, `EnsembleRetriever` y el preprocesamiento español se prueban con `Document` reales e instancias reales (solo spy `wraps=` para comprobar hits/misses de caché sin anular lógica real).
- **Expectativas independientes:** Los valores esperados se derivan manualmente (literales), nunca llamando helpers del código bajo prueba.
- **Chequeo de mutación:** Al cerrar cada fase, validar que cambios en bordes (`<=` vs `<`, truncado `hybrid_k`, caché BM25, fallback denso, `warmup()`) rompan al menos un test.
- **Paridad inmutable:** Comprobar al final el mismo `sha256` sobre el golden set real sin alterar `vector_store/`.

---

## Diseño Objetivo (Alto Nivel)

### 1. `app/services/retriever_service.py` (reemplaza `app/services/hybrid_search_service.py`)

- Clase `RetrieverService` dueña de todo el pipeline de retrieval: FAISS MMR denso, BM25 español con NLTK + caché thread-safe (`WeakKeyDictionary` + `threading.Lock`), fusión RRF mediante `EnsembleRetriever`, fallback automático a denso cuando el docstore está vacío o mockeado, y truncado final a `hybrid_k` solo cuando la fusión híbrida está activa.
- Factory `RetrieverService.from_settings(vector_store, settings=None)` con validación estricta (rechaza `bool`, `MagicMock`, `NaN`/`Inf` y rangos inválidos) replicando el patrón de `ChunkingService` (#20):
  - `vector_store` no `None`.
  - `mmr_k` (`int > 0`, default `20`), `mmr_fetch_k` (`int >= mmr_k`, default `50`), `mmr_lambda_mult` (`0.0 <= float <= 1.0` finito, default `0.5`).
  - `hybrid_k` (`int > 0`, default `14`), `hybrid_bm25_k` (`int > 0`, default `30`), `hybrid_rrf_k` (`int > 0`, default `60`).
  - `weights` (tupla de 2 números finitos `>= 0` con suma `> 0`, default `(0.5, 0.5)`).
  - En `from_settings`: tipos no numéricos/`bool`/`MagicMock` caen a defaults; valores numéricos explícitamente fuera de rango lanzan `ValueError`.
- Interfaz pública: `warmup() -> None`, `retrieve(query: str) -> list[Document]` y propiedades de solo lectura (`vector_store`, `mmr_k`, `mmr_fetch_k`, `mmr_lambda_mult`, `hybrid_k`, `hybrid_bm25_k`, `hybrid_rrf_k`, `weights`, `is_hybrid`).
- Construcción lazy protegida con lock por instancia: `__init__` valida sin efectos secundarios; `warmup()` inicializa de forma idempotente el retriever y la caché BM25 en el arranque.

### 2. `app/services/chat_service.py`

- `ChatService.__init__(self, vector_store, chat_model, retriever_service: RetrieverService | None = None)` retrocompatible (si es `None`, construye `RetrieverService.from_settings(vector_store, self.settings)`).
- `ChatService.retrieve(query)` delega directamente en `self.retriever_service.retrieve(query)`.
- Se eliminan `_build_retriever()`, imports de `hybrid_search_service`, `EnsembleRetriever`, `BaseRetriever` y lecturas de settings `mmr_*`/`hybrid_*`.

### 3. `app/main.py`

- `lifespan` instancia `retriever_service = RetrieverService.from_settings(vector_store, current_settings)` y llama a `retriever_service.warmup()` (limpiando ambos a `None` ante error).
- `_resolve_retriever_service(vs)` reutiliza la instancia compartida si `retriever_service.vector_store is vs` (evitando trabajo repetido por request) y retorna `None` si un test inyecta otro `vector_store` sin ejecutar `lifespan`.
- Propagación de `retriever_service` en `_execute_single_provider_chat`, `_execute_auto_chat` y `rag_chain`.

---

## Resumen de Fases

| Fase | Descripción | Estado | Commit |
| :--- | :--- | :--- | :--- |
| 0 | Crear rama `refactor/retriever-service` y commitear plan en `/docs` | Hecho | `0491b26` |
| 1 | Crear `RetrieverService` — configuración, `from_settings()`, validación y propiedades read-only | Hecho | `81e4ae1` |
| 2 | Implementar pipeline completo de retrieval en `RetrieverService` (preprocesamiento ES, caché BM25 thread-safe, MMR + RRF, fallback denso, `warmup()` y truncado `hybrid_k`) | Hecho | `d1a9701` |
| 3 | Desacoplar `ChatService` mediante DI de `RetrieverService` manteniendo retrocompatibilidad | Hecho | `14a19a9` |
| 4 | Simplificar `lifespan` y reutilizar `RetrieverService` en `app/main.py`, eliminar `hybrid_search_service.py` y migrar tests | Hecho | `84eba3e` |
| 5 | Actualizar `README.md`, verificar paridad de retrieval, ejecutar compuertas finales, push y abrir PR | Hecho | *(en curso)* |

---

## Checklist por Fase

### Fase 0 — Preparación
- [x] Verificar `main` limpio y crear rama `refactor/retriever-service`.
- [x] Verificar `docs/plan-issue-23-retriever-service.md` en `/docs`.
- [x] Commit atómico inicial del plan (`docs: add strict-TDD plan for issue #23`).

### Fase 1 — `RetrieverService`: Configuración, `from_settings()`, Validación y Propiedades Read-Only
- [x] **RED**: Escribir tests en `tests/services/test_retriever_service.py` para `RetrieverService(...)`, `from_settings()`, rechazo de `vector_store=None`, rechazo de `bool`/`MagicMock`/`NaN`/`Inf` y rangos inválidos (`mmr_k <= 0`, `mmr_fetch_k < mmr_k`, `mmr_lambda_mult` fuera de `[0, 1]`, `hybrid_k <= 0`, `hybrid_bm25_k <= 0`, `hybrid_rrf_k <= 0`, `weights` inválidos), y propiedades de solo lectura. Verificar fallo esperado (`ModuleNotFoundError`).
- [x] **GREEN**: Implementar constructor, `from_settings()`, validación estricta y propiedades read-only en `app/services/retriever_service.py` (sin construcción de retrievers en `__init__`).
- [x] **REFACTOR**: Revisar helpers de validación para evitar duplicación y mantener funciones pequeñas.
- [x] **Verificar**:
  - `.venv\Scripts\python.exe -m pytest tests/services/test_retriever_service.py -v`
  - `.venv\Scripts\python.exe -m ruff check app evals tests streamlit_app.py`
- [x] Actualizar plan y commitear (`feat(services): add RetrieverService config validation and properties`).

### Fase 2 — Pipeline Completo de Retrieval en `RetrieverService`
- [x] **RED**: Agregar tests en `tests/services/test_retriever_service.py` cubriendo:
  - Preprocesamiento español (`preprocess_es`: stopwords + Snowball stemming).
  - Extracción de `Document` del docstore de FAISS e ignorar mocks.
  - Caché thread-safe de `BM25Retriever` por instancia de `vector_store`, `doc_count` y `bm25_k` (usando spy `wraps=` para validar hit/miss real).
  - Ensamblado híbrido MMR + BM25 vía `EnsembleRetriever` (pesos y `c=hybrid_rrf_k`) y deduplicación de resultados.
  - Fallback automático a dense-only cuando el docstore está vacío o es un mock (`is_hybrid is False`, sin truncar por `hybrid_k`).
  - Truncado exacto a `hybrid_k` únicamente cuando el retrieval híbrido está activo (`is_hybrid is True`).
  - `warmup()` idempotente y lazy init protegido con lock en `retrieve(query)`.
  Verificar fallo esperado (`AttributeError`).
- [x] **GREEN**: Implementar el pipeline completo en `app/services/retriever_service.py`.
- [x] **REFACTOR**: Verificar encapsulación, docstrings concisos y limpieza sin duplicación.
- [x] **Verificar**:
  - `.venv\Scripts\python.exe -m pytest tests/services/test_retriever_service.py -v`
  - `.venv\Scripts\python.exe -m ruff check app evals tests streamlit_app.py`
- [x] Actualizar plan y commitear (`feat(services): implement hybrid retrieval pipeline in RetrieverService`).

### Fase 3 — Desacoplar `ChatService` mediante DI de `RetrieverService`
- [x] **RED**: Actualizar/agregar tests en `tests/services/test_chat_service.py` para verificar:
  - Inyección explícita de `retriever_service` en `ChatService(vector_store, chat_model, retriever_service=...)` delegando `retrieve(query)` sin construir otro retriever.
  - Retrocompatibilidad de `ChatService(vector_store, chat_model)` creando `RetrieverService.from_settings(vector_store, self.settings)` por defecto.
  - Eliminación de dependencias directas de retrieval en `ChatService` (delegación limpia manteniendo compatibilidad con mock vector stores y truncado `hybrid_k`).
  Verificar fallo esperado (`TypeError` / `AssertionError`).
- [x] **GREEN**: Refactorizar `app/services/chat_service.py` eliminando `_build_retriever()`, imports de `hybrid_search_service`, `EnsembleRetriever`, `BaseRetriever` y lecturas de settings `mmr_*`/`hybrid_*`.
- [x] **REFACTOR**: Limpiar imports y confirmar que `ChatService` solo gestiona historial, formato de contexto, prompts, atribución de fuentes y generación LLM.
- [x] **Verificar**:
  - `.venv\Scripts\python.exe -m pytest tests/services/test_chat_service.py tests/services/test_retriever_service.py -v`
  - `.venv\Scripts\python.exe -m ruff check app evals tests streamlit_app.py`
- [x] Actualizar plan y commitear (`refactor(services): decouple ChatService from retrieval internals`).

### Fase 4 — Simplificar `app/main.py`, Eliminar `hybrid_search_service.py` y Migrar Tests
- [x] **RED**: Actualizar/agregar tests en `tests/test_main.py` para verificar:
  - `lifespan` inicializa `retriever_service` vía `RetrieverService.from_settings(...)` y ejecuta `retriever_service.warmup()`.
  - Ante error en `lifespan`, tanto `vector_store` como `retriever_service` quedan en `None`.
  - `_resolve_retriever_service(vs)` reutiliza la instancia compartida cuando `retriever_service.vector_store is vs` y cae a `None` si un test reemplaza `vector_store` sin pasar por `lifespan`.
  - `/api/chat` (modo simple y `auto`) y `rag_chain` pasan `retriever_service` a `ChatService`.
  Verificar fallo esperado.
- [x] **GREEN**:
  - Actualizar `app/main.py` reemplazando imports directos de `hybrid_search_service` por `RetrieverService`, inicializando y calentando en `lifespan`, y reutilizando `_resolve_retriever_service(vs)` por request.
  - Eliminar `app/services/hybrid_search_service.py` y `tests/services/test_hybrid_search_service.py`.
- [x] **REFACTOR**: Verificar cero referencias residuales con `git grep -n "hybrid_search_service"`.
- [x] **Verificar**:
  - `.venv\Scripts\python.exe -m pytest tests/test_main.py tests/services/test_chat_service.py tests/services/test_retriever_service.py -v`
  - `.venv\Scripts\python.exe -m ruff check app evals tests streamlit_app.py`
- [x] Actualizar plan y commitear (`refactor(api): reuse warmed RetrieverService in FastAPI lifespan and remove hybrid_search_service`).

### Fase 5 — Documentación, Paridad, Compuertas Finales y PR
- [x] Actualizar `README.md` (sección `app/services` y arquitectura) reemplazando `hybrid_search_service` por `RetrieverService`.
- [x] Ejecutar verificación de paridad de retrieval sobre el golden set real y confirmar coincidencia exacta con baseline:
  - Comando: `.venv\Scripts\python.exe -c "import hashlib, json; from unittest.mock import MagicMock; from app.embedding_models.huggingface import get_huggingface_embeddings; from app.services.data_service import DataIngestionService; from app.services.chat_service import ChatService; from evals.models import load_golden_set; vs = DataIngestionService(get_huggingface_embeddings()).load_vector_store(); svc = ChatService(vs, MagicMock()); golden = load_golden_set(); payload = {c.id: [(d.metadata.get('source'), d.metadata.get('page'), d.page_content) for d in svc.retrieve(c.question)] for c in golden.cases}; raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode('utf-8'); print('cases=', len(payload), 'total_docs=', sum(len(v) for v in payload.values()), 'sha256=', hashlib.sha256(raw).hexdigest())"`
  - Esperado: `cases= 15 total_docs= 210 sha256= 325056bbf40527289887b872d8a6ed4fef62ecfdaac784b653d405763a3bc6f7`
- [x] Ejecutar todas las compuertas finales:
  - `.venv\Scripts\python.exe -m ruff check app evals tests streamlit_app.py`
  - `.venv\Scripts\python.exe -m pytest -m "not integration and not e2e and not live_models" --cov=app --cov-report=term-missing --cov-fail-under=80`
  - `.venv\Scripts\python.exe -m pytest tests/integration -v`
- [x] Verificar `vector_store/` sin cambios (`git status --short vector_store/`) y auditoría OPSEC previa al push.
- [x] Actualizar plan con evidencia final, commitear, pushear rama `refactor/retriever-service` y abrir PR vinculada a `#23` (`Closes #23`).

---

## Registro de Progreso y Evidencia

- **Fase 0:** Rama `refactor/retriever-service` creada desde `main` y plan registrado en `docs/plan-issue-23-retriever-service.md` (`0491b26`).
- **Fase 1:** `RetrieverService` creado en `app/services/retriever_service.py` (`81e4ae1`) con `from_settings()`, validación estricta y propiedades de solo lectura. RED verificado (`52 failed`, `ModuleNotFoundError`) → GREEN verificado (`pytest tests/services/test_retriever_service.py -v`: `52 passed`, `ruff check`: `All checks passed!`).
- **Fase 2:** Pipeline completo de retrieval implementado en `RetrieverService` (`d1a9701`) en dos incrementos TDD: 2A (preprocesamiento español, extracción docstore, fallback denso sin truncar: `4 failed` → `56 passed`) y 2B (caché BM25 thread-safe, fusión RRF `EnsembleRetriever`, truncado `hybrid_k` y `warmup()` idempotente/concurrente: `5 failed` → `61 passed`, `ruff check`: `All checks passed!`).
- **Fase 3:** `ChatService` desacoplado de la lógica de retrieval (`14a19a9`) mediante inyección opcional de `RetrieverService` (con fallback a `RetrieverService.from_settings` por defecto). RED (`2 failed`: `TypeError`/`AttributeError`) → GREEN (`93 passed` en `test_chat_service.py` + `test_retriever_service.py`, `ruff check`: `All checks passed!`).
- **Fase 4:** `app/main.py` simplificado (`84eba3e`) para inicializar y calentar `RetrieverService` en `lifespan` y reutilizarlo por request mediante `_resolve_retriever_service(vs)`, eliminando `app/services/hybrid_search_service.py` y `tests/services/test_hybrid_search_service.py` (cero referencias residuales). RED (`4 failed`) → GREEN (`119 passed` en `test_main.py` + `test_chat_service.py` + `test_retriever_service.py`, `ruff check`: `All checks passed!`).
- **Fase 5:** `README.md` actualizado para `app/services`; compuertas finales aprobadas: paridad exacta de retrieval (`cases= 15 total_docs= 210 sha256= 325056bbf40527289887b872d8a6ed4fef62ecfdaac784b653d405763a3bc6f7`), `ruff check` (`All checks passed!`), unit suite (`291 passed`, `92.77%` cobertura global; `retriever_service.py` `99%`, `chat_service.py` `88%`, `main.py` `89%`), e integración FAISS real (`15 passed`). `vector_store/` intacto.
