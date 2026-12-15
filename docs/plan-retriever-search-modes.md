# Plan de Desarrollo — Modos de Búsqueda Independientes en `RetrieverService` (`dense`, `lexical`, `hybrid`)

**Issue / PR asociada:** [marianoInsa/ChatBot-RAG#23](https://github.com/marianoInsa/ChatBot-RAG/issues/23) · [PR #24](https://github.com/marianoInsa/ChatBot-RAG/pull/24)  
**Rama:** `refactor/retriever-service`  
**Metodología:** TDD estricto (`RED → GREEN → REFACTOR`), commits atómicos Conventional Commits (`<= 10` archivos) y auditoría OPSEC previa a commit/push.

---

## Baseline Pre-Cambio (verificada en `refactor/retriever-service`)

- **Ruff** (`ruff check app evals tests streamlit_app.py`): `All checks passed!`
- **Suite unitaria**: `291 passed, 20 deselected`, `92.77%` cobertura global (`retriever_service.py`: `99%`).
- **Integración FAISS real** (`tests/integration`): `15 passed`
- **Paridad de retrieval sobre golden set (`vector_store/huggingface`)**:
  - `cases = 15`, `total_docs = 210`
  - `sha256 = 325056bbf40527289887b872d8a6ed4fef62ecfdaac784b653d405763a3bc6f7`
- **Restricción:** No reconstruir ni modificar `vector_store/huggingface/{index.faiss,index.pkl}`.

---

## Reglas de TDD Estricto (Anti-Trampas)

- **Ley de Hierro:** Ninguna línea de código de producción se escribe antes de observar un test en `RED` fallando por el motivo esperado.
- **Cero trampas en GREEN:** Si un test falla, se corrige la implementación; jamás se debilita una aserción para forzar verde.
- **Comportamiento real sobre mocks:** `BM25Retriever`, `EnsembleRetriever` y el preprocesamiento español se prueban con `Document` reales e instancias reales (solo spy `wraps=` para validar llamadas/caché).
- **Aislamiento verificado:** Cada modalidad (`dense`, `lexical`, `hybrid`) tiene tests explícitos demostrando que no construye ni invoca componentes ajenos cuando se ejecuta de forma aislada.

---

## Diseño Objetivo

- **`Settings.retrieval_mode`** (`app/config/config.py` + `.env.example`): `Literal["dense", "lexical", "hybrid"] = "hybrid"`, leído por `RetrieverService.from_settings()`.
- **`RetrieverService`** (`app/services/retriever_service.py`):
  - `SearchMode = Literal["dense", "lexical", "hybrid"]` con validación estricta en `default_mode` y parámetro `mode`.
  - Tres slots lazy independientes (`_dense_retriever`, `_lexical_retriever` + `_lexical_initialized`, `_hybrid_retriever`) protegidos por `self._retriever_lock` con helpers `_ensure_*_unlocked()` (sin re-adquirir el lock para evitar deadlocks).
  - Métodos dedicados: `retrieve_dense(query)`, `retrieve_lexical(query)` (retorna `[]` con docstore vacío/mock sin fallback denso), `retrieve_hybrid(query)` (reutiliza slots denso/léxico, fusiona con RRF y trunca a `hybrid_k`, con fallback denso si docstore vacío/mock).
  - `retrieve(query, *, mode=None)` y `warmup(*, mode=None)` despachan al modo explícito o `default_mode`.
- **`ChatService.retrieve(query, *, mode=None)`** (`app/services/chat_service.py`): propaga `mode` opcional manteniendo compatibilidad total con llamadores existentes.

---

## Resumen de Fases

| Fase | Descripción | Estado | Commit |
| :--- | :--- | :--- | :--- |
| 0 | Crear plan de progreso en `/docs` | Hecho | `e17c558` |
| 1 | Agregar `Settings.retrieval_mode`, `.env.example` y validación de `SearchMode` en `RetrieverService` | Hecho | `30e9f3c` |
| 2 | Implementar slots independientes (sin deadlock) y `retrieve_dense`, `retrieve_lexical`, `retrieve_hybrid` | Hecho | `975556c` |
| 3 | Agregar dispatcher `retrieve(query, mode=...)`, `warmup(mode=...)` selectivo y `ChatService.retrieve(..., mode=...)` | Hecho | `27543f2` |
| 4 | Actualizar `README.md`, verificar paridad/3 modos en FAISS real, compuertas finales, push y actualizar PR #24 | Hecho | *(en curso)* |

---

## Checklist por Fase

### Fase 0 — Plan en `/docs`
- [x] Verificar rama `refactor/retriever-service` limpia.
- [x] Crear `docs/plan-retriever-search-modes.md`.
- [x] Commit atómico del plan (`docs: add strict-TDD plan for independent retrieval search modes`).

### Fase 1 — `Settings.retrieval_mode` y Validación de `SearchMode`
- [x] **RED**: Tests en `tests/test_config.py` (`RETRIEVAL_MODE` override, `.env.example`, rechazo de valor inválido) y en `tests/services/test_retriever_service.py` (`default_mode` default/custom/read-only, `from_settings` con `retrieval_mode`, rechazo de valores inválidos).
- [x] **GREEN**: Agregar `retrieval_mode` en `app/config/config.py`, `RETRIEVAL_MODE=hybrid` en `.env.example`, y `SearchMode` / `default_mode` / `_validate_search_mode` en `app/services/retriever_service.py`.
- [x] **Verificar**: `pytest tests/test_config.py tests/services/test_retriever_service.py -v` y `ruff check`.
- [x] Actualizar plan y commitear.

### Fase 2 — Slots Independientes y `retrieve_dense` / `retrieve_lexical` / `retrieve_hybrid`
- [x] **RED**: Tests en `tests/services/test_retriever_service.py` para aislamiento de `retrieve_dense`, aislamiento + stemming español + `[]` en docstore vacío/mock de `retrieve_lexical`, y reutilización de slots + RRF + `hybrid_k` en `retrieve_hybrid`.
- [x] **GREEN**: Implementar los 3 slots lazy con helpers `_ensure_*_unlocked()` y los 3 métodos públicos en `RetrieverService`.
- [x] **Verificar**: `pytest tests/services/test_retriever_service.py -v` y `ruff check`.
- [x] Actualizar plan y commitear.

### Fase 3 — Dispatcher `retrieve(query, mode=...)`, `warmup(mode=...)` Selectivo y `ChatService`
- [x] **RED**: Tests en `tests/services/test_retriever_service.py` (`retrieve(..., mode=...)`, rechazo de `mode` inválido, `warmup(mode=...)` selectivo, concurrencia multi-hilo sin deadlocks mezclando los 3 modos) y en `tests/services/test_chat_service.py` (`ChatService.retrieve(..., mode=...)` y retrocompatibilidad).
- [x] **GREEN**: Implementar `mode` en `RetrieverService.retrieve()`, `RetrieverService.warmup()` y `ChatService.retrieve()`.
- [x] **Verificar**: `pytest tests/services/test_retriever_service.py tests/services/test_chat_service.py tests/test_main.py tests/test_config.py -v` y `ruff check`.
- [x] Actualizar plan y commitear.

### Fase 4 — Documentación, Paridad, Compuertas Finales y Actualización de PR #24
- [x] Actualizar `README.md` (`app/services`) documentando los 3 modos de búsqueda y `RETRIEVAL_MODE`.
- [x] Verificar paridad exacta del golden set (`sha256=325056bbf40527289887b872d8a6ed4fef62ecfdaac784b653d405763a3bc6f7`) y ejecución de los 3 modos (`dense`, `lexical`, `hybrid`) sobre `vector_store/huggingface`.
- [x] Ejecutar `ruff check`, suite unitaria completa (`>= 80%` cobertura) e integración (`tests/integration`).
- [x] Verificar `vector_store/` intacto y auditoría OPSEC.
- [x] Actualizar plan con evidencia final, commitear, pushear y actualizar descripción de PR #24.

---

## Registro de Progreso y Evidencia

- **Fase 0:** Plan de desarrollo registrado en `docs/plan-retriever-search-modes.md` (`e17c558`) sobre `refactor/retriever-service`.
- **Fase 1:** `Settings.retrieval_mode` (`Literal["dense", "lexical", "hybrid"] = "hybrid"`), `.env.example` (`RETRIEVAL_MODE=hybrid`) y validación estricta de `SearchMode`/`default_mode` en `RetrieverService` (`30e9f3c`). RED (`14 failed`) → GREEN (`70 passed` en `test_config.py` + `test_retriever_service.py`, `ruff check`: `All checks passed!`).
- **Fase 2:** Slots independientes (`_dense_retriever`, `_lexical_retriever` + `_lexical_initialized`, `_hybrid_retriever`) sin re-adquirir lock (`975556c`), más `retrieve_dense()`, `retrieve_lexical()` y `retrieve_hybrid()` implementados. RED (`5 failed`: `AttributeError`) → GREEN (`72 passed` en `test_retriever_service.py`, `ruff check`: `All checks passed!`).
- **Fase 3:** Dispatcher `retrieve(query, mode=...)`, `warmup(mode=...)` selectivo, concurrencia multi-hilo sin deadlocks y pass-through opcional en `ChatService.retrieve(..., mode=...)` (`27543f2`). RED (`5 failed`) → GREEN (`138 passed` en `test_retriever_service.py` + `test_chat_service.py` + `test_main.py` + `test_config.py`, `ruff check`: `All checks passed!`).
- **Fase 4:** `README.md` actualizado con los 3 modos y `RETRIEVAL_MODE`; paridad golden set exacta (`cases=15`, `total_docs=210`, `sha256=325056bbf40527289887b872d8a6ed4fef62ecfdaac784b653d405763a3bc6f7`) y ejecución de los 3 modos sobre FAISS real (`dense=20`, `lexical=30`, `hybrid=14`); `ruff check` (`All checks passed!`), suite unitaria (`308 passed, 20 deselected`, `93.08%` cobertura global; `retriever_service.py` `99%`), integración (`15 passed`), `vector_store/` intacto.
