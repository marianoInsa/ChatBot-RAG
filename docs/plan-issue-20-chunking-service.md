# Plan de Desarrollo — Issue #20: Desacoplar `ChunkingService` de `DataIngestionService`

**Issue:** [marianoInsa/ChatBot-RAG#20](https://github.com/marianoInsa/ChatBot-RAG/issues/20)  
**Rama:** `refactor/chunking-service` (desde `main`)  
**PR:** Se abrirá al finalizar la Fase 5 con `Closes #20`.  
**Metodología:** TDD estricto (`RED → GREEN → REFACTOR`), commits atómicos Conventional Commits (`<= 10` archivos) y auditoría OPSEC previa a commit/push.

---

## Baseline Pre-Refactor (verificada en `main`)

- **Ruff:** `All checks passed!`
- **Tests base** (`test_chunking.py`, `test_data_service.py`, `test_loader.py`): `23 passed`
- **Paridad de corpus local** (`include_web=False`):
  - `docs = 52`
  - `chunks = 228`
  - `sha256 = cb50a9c8e0576fd57dd819ded8f15cc82871684c0384f4fe2007167ec9c3aa16`
- **Restricción:** No reconstruir ni modificar `vector_store/huggingface/{index.faiss,index.pkl}`.

---

## Resumen de Fases

| Fase | Descripción | Estado | Commit |
| :--- | :--- | :--- | :--- |
| 0 | Crear rama `refactor/chunking-service` y plan en `/docs` | Hecho | `9f06f71` |
| 1 | Exportar `SUPPORTED_LOCAL_EXTENSIONS` en `app/loaders/loader.py` | Hecho | `3a3ea02` |
| 2 | Crear `ChunkingService` (configuración, validación, propiedades read-only, splitters y `chunk_documents`) | Hecho | `ce15fff` |
| 3 | Implementar `deduplicate_chunks` en `ChunkingService` y corregir edge cases | Hecho | `ce34418` |
| 4 | Desacoplar `DataIngestionService`, corregir persistencia FAISS y eliminar `chunking.py` | Hecho | `2437057` |
| 5 | Actualizar `README.md`, validar compuertas finales, push y abrir PR | Hecho | *(en curso)* |

---

## Checklist por Fase

### Fase 0 — Preparación
- [x] Verificar `main` limpio y crear rama `refactor/chunking-service`.
- [x] Crear `docs/plan-issue-20-chunking-service.md`.
- [x] Commit atómico inicial del plan (`9f06f71`).

### Fase 1 — `SUPPORTED_LOCAL_EXTENSIONS` compartido
- [x] RED: Tests en `tests/loaders/test_loader.py` para `SUPPORTED_LOCAL_EXTENSIONS` y carga case-insensitive.
- [x] GREEN: Exportar `SUPPORTED_LOCAL_EXTENSIONS = frozenset({".pdf", ".md"})` en `app/loaders/loader.py`.
- [x] Verificar tests (`10 passed`) y `ruff check` (`All checks passed!`).
- [x] Actualizar plan y commitear.

### Fase 2 — `ChunkingService` (Config, Validación y Splitting)
- [x] RED: Tests en `tests/services/test_chunking_service.py` para `from_settings`, validación de invariantes, rechazo de `bool`/mocks y propiedades read-only (`28 failed` por `ModuleNotFoundError`).
- [x] GREEN: Implementar constructor, `from_settings`, propiedades y splitters instanciados una sola vez (`28 passed`).
- [x] RED: Tests de splitting Markdown/PDF/Web, entradas vacías, Markdown sin encabezados y reutilización de splitters (`6 failed` por `AttributeError`).
- [x] GREEN: Implementar `chunk_documents` y `_split_markdown_document`.
- [x] Verificar tests (`34 passed`) y `ruff check` (`All checks passed!`), actualizar plan y commitear.

### Fase 3 — Deduplicación y Edge Cases en `ChunkingService`
- [x] RED: Tests para deduplicación con fuente duplicado + chunk whitespace, contención (`>= 0.92`), entradas vacías, tokenización única sin re-tokenizar duplicados exactos y validación de threshold (`11 failed`).
- [x] GREEN: Implementar `deduplicate_chunks`, `_normalize_for_dedup` y `_dedup_tokens` y conectar `chunk_documents`.
- [x] Verificar paridad exacta de corpus local (`docs=52 chunks=228 sha256=cb50a9c8e0576fd57dd819ded8f15cc82871684c0384f4fe2007167ec9c3aa16`).
- [x] Actualizar plan y commitear.

### Fase 4 — Desacoplar `DataIngestionService` y Eliminar `chunking.py`
- [x] RED: Tests en `tests/services/test_data_service.py` para DI de `ChunkingService`, lazy init en `load_vector_store()`, directorio vacío/incompleto, rollback de `_swap_directory_atomic`, errores de `vectorize()`, carga única de FAISS y `_expected_sources` con `SUPPORTED_LOCAL_EXTENSIONS` (`6 failed`).
- [x] GREEN: Refactorizar `app/services/data_service.py` (eliminar `RecursiveCharacterTextSplitter` y attrs de chunking, agregar propiedad lazy `chunking_service`, `_has_persisted_index`, verificar post-swap y reutilizar `verified_store`).
- [x] Eliminar `app/services/chunking.py` y `tests/services/test_chunking.py` y verificar cero referencias residuales (`2437057`).
- [x] Verificar tests (`67 passed`) y `ruff check` (`All checks passed!`).

### Fase 5 — Documentación, Compuertas Finales y PR
- [x] Actualizar `README.md` (`app/services`).
- [x] Ejecutar paridad de corpus local (`docs=52 chunks=228 sha256=cb50a9c8e0576fd57dd819ded8f15cc82871684c0384f4fe2007167ec9c3aa16`), `ruff check` (`All checks passed!`), unit tests (`229 passed`, `91.76%` cobertura) y `tests/integration` (`15 passed`).
- [x] Verificar `vector_store/` sin cambios y auditoría OPSEC.
- [x] Actualizar plan con evidencia final, commitear, pushear rama y abrir PR vinculada a `#20`.

---

## Registro de Progreso y Evidencia

- **Fase 0:** Rama `refactor/chunking-service` creada desde `main` y plan inicial registrado en `docs/plan-issue-20-chunking-service.md` (`9f06f71`).
- **Fase 1:** `SUPPORTED_LOCAL_EXTENSIONS` exportado en `app/loaders/loader.py` (`3a3ea02`). RED verificado (`ImportError` en `test_exporta_extensiones_locales_soportadas`), GREEN verificado (`pytest tests/loaders/test_loader.py -v`: `10 passed`, `ruff check`: `All checks passed!`).
- **Fase 2:** `ChunkingService` creado en `app/services/chunking_service.py` (`ce15fff`) con `from_settings`, validación estricta (rechazando `bool`/mocks/NaN/rangos inválidos), propiedades read-only, splitters instanciados una sola vez y `chunk_documents`. RED→GREEN verificado en dos incrementos (`pytest tests/services/test_chunking_service.py -v`: `34 passed`, `ruff check`: `All checks passed!`).
- **Fase 3:** `deduplicate_chunks` implementado en `ChunkingService` (`ce34418`) corrigiendo conteo pre-filtrado de vacíos, tokenización única y protección de último chunk sin reinsertar duplicados exactos. RED (`11 failed`) → GREEN (`45 passed`, `ruff check`: `All checks passed!`), paridad exacta confirmada (`docs=52 chunks=228 sha256=cb50a9c8e0576fd57dd819ded8f15cc82871684c0384f4fe2007167ec9c3aa16`).
- **Fase 4:** `DataIngestionService` desacoplado (`2437057`) con propiedad lazy `chunking_service`, `_has_persisted_index`, verificación post-swap con carga única de FAISS, `SUPPORTED_LOCAL_EXTENSIONS` compartido, y eliminación de `app/services/chunking.py` y `tests/services/test_chunking.py`. RED (`6 failed`) → GREEN (`67 passed` en `test_data_service.py` + `test_chunking_service.py`, `ruff check`: `All checks passed!`).
- **Fase 5:** `README.md` actualizado para `app/services`; compuertas finales aprobadas: paridad corpus (`docs=52 chunks=228 sha256=cb50a9c8e0576fd57dd819ded8f15cc82871684c0384f4fe2007167ec9c3aa16`), `ruff check` (`All checks passed!`), unit suite (`229 passed`, `91.76%` cobertura global; `chunking_service.py` `98%`, `data_service.py` `90%`), e integración FAISS real (`15 passed`).
