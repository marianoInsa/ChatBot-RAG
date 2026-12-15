# Plan de Desarrollo — Issue #21: Extraer `RateLimitService`, Corregir Cuota Compartida y Proteger Rutas LangServe

**Issue:** [marianoInsa/ChatBot-RAG#21](https://github.com/marianoInsa/ChatBot-RAG/issues/21)  
**Rama:** `fix/rate-limit-service` (desde `main`)  
**PR:** Se abrirá al finalizar la Fase 5 con `Closes #21`.  
**Metodología:** TDD estricto (`RED → GREEN → REFACTOR`), commits atómicos Conventional Commits (`<= 10` archivos) y auditoría OPSEC previa a commit/push.

---

## Baseline Pre-Refactor (verificada en `main` el 2026-12-15)

- **Ruff** (`ruff check app evals tests streamlit_app.py`): `All checks passed!`
- **Tests base dirigidos** (`test_rate_limiter.py`, `test_config.py`, `test_main.py`): `33 passed`
- **Restricción:** No reconstruir ni modificar `vector_store/huggingface/{index.faiss,index.pkl}`.

---

## Reglas de TDD Estricto (Anti-Trampas)

- **Ley de Hierro:** Ninguna línea de código de producción se escribe antes de observar un test en `RED` fallando por el motivo esperado (`ModuleNotFoundError`, `AttributeError`, `ValidationError` ausente o `AssertionError` de comportamiento faltante, nunca errores de sintaxis).
- **Cero trampas en GREEN:** Si un test falla, se corrige la implementación; jamás se debilita o adapta una aserción para forzar verde.
- **Comportamiento real sobre mocks:** `InMemoryRateLimiter`, `RateLimitService` y `Settings` se prueban con instancias reales y `FakeClock` determinista (sin mockear el limiter dentro de tests de política).
- **Regresión observable antes de arreglar:** El bug de agotamiento de cuota compartida (cliente abusivo consumiendo cuota global con requests rechazadas) se reproduce en `RED` y se valida tanto en `RateLimitService` como vía HTTP en `POST /api/chat`.
- **Chequeo de mutación:** Al cerrar cada fase, validar que revertir invariantes clave (orden cliente→global, `ge=1`, truncado a 128 chars, flag `rate_limit_enabled`, eviction de expirados, `dependencies` en `add_routes`) rompa al menos un test.

---

## Diseño Objetivo (Alto Nivel)

### 1. `app/config/config.py`
- Declarar `Field(default=..., ge=1)` en `rate_limit_window_seconds`, `rate_limit_public_requests`, `rate_limit_service_requests`, `rate_limit_service_client_requests` y `rate_limit_max_clients` para fallar rápido al arranque ante configuraciones inválidas.

### 2. `app/services/rate_limit_service.py` (reemplaza `app/services/rate_limiter.py`)
- Migrar `InMemoryRateLimiter` preservando su algoritmo de ventana deslizante y añadiendo comentarios `shortcut:` sobre estado por proceso y escaneo lineal de eviction (< 10.000 clientes).
- Implementar `RateLimitService` agnóstico de FastAPI (sin importar `fastapi` ni lanzar `HTTPException`): retorna `int | None` (`retry_after` o `None`).
- En tráfico S2S autenticado, evaluar **primero** `service:client:<clean_id>` y **segundo** `service:global` para evitar que un cliente abusivo agote la cuota compartida.
- Fijar `max_clients` una sola vez en construcción y pasar `window_seconds` por llamada sin mutar estado compartido fuera del lock.

### 3. `app/main.py` y rutas LangServe (`/rag/*`)
- Reemplazar `rate_limiter` por `rate_limit_service = RateLimitService(max_clients=settings.rate_limit_max_clients)`.
- Eliminar política inline, los tres bloques duplicados `HTTPException(429)` y los helpers defensivos `_int_setting`/`_bool_setting`/`_str_setting` (junto con `_CLIENT_ID_SANITIZE_RE`), conservando `_extract_client_ip` en `main.py` y un único punto de respuesta `429` + `Retry-After`.
- Proteger todas las rutas LangServe mediante `dependencies=[Depends(_enforce_public_rate_limit)]` en `add_routes` (compartiendo cuota `public:<ip>` con `/api/chat`), manteniendo LangServe y registrando junto a `add_routes` el comentario con la recomendación de remoción futura.

### 4. Infraestructura y documentación
- Fijar `apiMaxReplicas = 1` en `infra/main.bicep` y `infra/deploy.ps1`.
- Documentar `RateLimitService` y el trade-off de réplica única en `README.md`.

---

## Resumen de Fases

| Fase | Descripción | Estado | Commit |
| :--- | :--- | :--- | :--- |
| 0 | Crear rama `fix/rate-limit-service` y plan en `/docs` | Hecho | `6210c26` |
| 1 | Validar configuración `rate_limit_*` al arranque (`ge=1`) | Hecho | `e9cdddd` |
| 2 | Crear `app/services/rate_limit_service.py` (`InMemoryRateLimiter` + `RateLimitService`) | Hecho | `92b40ad` |
| 3 | Simplificar `app/main.py`, proteger `/rag/*`, eliminar `rate_limiter.py` y migrar tests | Hecho | `02ae850` |
| 4 | Fijar `apiMaxReplicas = 1` en infra y actualizar `README.md` | Hecho | `f783ec3` |
| 5 | Compuertas finales, auditoría OPSEC, actualizar evidencia y abrir PR | Hecho | *(listo para push/PR)* |

---

## Checklist por Fase

### Fase 0 — Preparación
- [x] Verificar `main` limpio y crear rama `fix/rate-limit-service`.
- [x] Crear `docs/plan-issue-21-rate-limit-service.md`.
- [x] Commit atómico inicial del plan (`docs: add strict-TDD plan for issue #21`).

### Fase 1 — Validación de Configuración al Arranque
- [x] **RED**: Tests parametrizados en `tests/test_config.py` para rechazo (`ValidationError`) con `0` y `-1`, y aceptación de `1` en las 5 variables `RATE_LIMIT_*`. Verificar fallo esperado (`10 failed, 4 passed`: `DID NOT RAISE ValidationError`).
- [x] **GREEN**: Agregar `Field(default=..., ge=1)` en `app/config/config.py`.
- [x] **Verificar**: `pytest tests/test_config.py -v` (`14 passed`) y `ruff check app evals tests streamlit_app.py` (`All checks passed!`).
- [x] Actualizar plan y commitear (`fix(config): validate positive rate-limit settings at startup`).

### Fase 2 — `app/services/rate_limit_service.py`
- [x] **RED (2A)**: Migrar algoritmo en `tests/services/test_rate_limit_service.py` + eviction de buckets expirados + `limit <= 0` / `reset()`. Verificar `ModuleNotFoundError`.
- [x] **GREEN (2A)**: Implementar `InMemoryRateLimiter` en `app/services/rate_limit_service.py` con comentarios `shortcut:` (`6 passed`).
- [x] **RED (2B)**: Tests de política en `tests/services/test_rate_limit_service.py` (regresión cliente abusivo vs cuota global, `rate_limit_enabled=False`, sanitización/truncado a 128 chars, cuota pública por IP/ventana, no mutación de `max_clients`, módulo agnóstico de FastAPI). Verificar fallo esperado (`ImportError`).
- [x] **GREEN (2B)**: Implementar `RateLimitService`.
- [x] **Verificar**: `pytest tests/services/test_rate_limit_service.py -v` (`12 passed`) y `ruff check app evals tests streamlit_app.py` (`All checks passed!`).
- [x] Actualizar plan y commitear (`feat(services): add framework-agnostic RateLimitService fixing shared-quota bug`).

### Fase 3 — Integración en `app/main.py`, Protección LangServe y Limpieza
- [x] **RED**: Tests HTTP en `tests/test_main.py` demostrando que cliente abusivo no agota cuota global para otro cliente y que `/rag/invoke` y `/rag/batch` aplican el límite público con `429` + `Retry-After`. Verificar fallo esperado (`2 failed`: `429 != 200` y `200 != 429`).
- [x] **GREEN**:
  - Refactorizar `app/main.py` usando `rate_limit_service`, un único bloque `429` + `Retry-After`, eliminando helpers defensivos, protegiendo `add_routes` con `dependencies=[Depends(_enforce_public_rate_limit)]` y agregando comentario de remoción futura.
  - Migrar `tests/test_main.py` y `tests/integration/test_rag_integration.py` (incluyendo test `429` en `/rag/invoke` y `Settings.model_copy` en test de Ollama).
  - Eliminar `app/services/rate_limiter.py` y `tests/services/test_rate_limiter.py`.
- [x] **Verificar**: `git grep -n "rate_limiter" app/` sin referencias, tests unitarios (`54 passed`), integración (`16 passed`) y `ruff check` (`All checks passed!`).
- [x] Actualizar plan y commitear (`fix(api): delegate rate limiting to RateLimitService and protect LangServe routes`).

### Fase 4 — Infraestructura (Réplica Única) y `README.md`
- [x] Fijar `apiMaxReplicas = 1` en `infra/main.bicep` y `infra/deploy.ps1`.
- [x] Documentar `RateLimitService` y trade-off de réplica única en `README.md`.
- [x] Actualizar plan y commitear (`chore(infra): pin API max replicas to 1 and document rate-limit trade-off`).

### Fase 5 — Compuertas Finales, Auditoría OPSEC y PR
- [x] Ejecutar `ruff check app evals tests streamlit_app.py` (`All checks passed!`).
- [x] Ejecutar suite unitaria (`pytest -m "not integration and not e2e and not live_models" --cov=app --cov-report=term-missing --cov-fail-under=80` → `329 passed, 21 deselected`, `93.52%` cobertura global).
- [x] Ejecutar suite de integración (`pytest tests/integration -v` → `16 passed`).
- [x] Verificar cero referencias residuales a `rate_limiter` en `app/`, `vector_store/` intacto y auditoría OPSEC sobre `git diff main...HEAD` (repo `PUBLIC`, sin secretos ni identificadores sensibles).
- [x] Actualizar plan con evidencia final, commitear y solicitar confirmación para push/PR (`Closes #21`).

---

## Registro de Progreso y Evidencia

- **Fase 0:** Rama `fix/rate-limit-service` creada desde `main` y plan inicial registrado en `docs/plan-issue-21-rate-limit-service.md` (`6210c26`).
- **Fase 1:** Validación `Field(default=..., ge=1)` agregada en `app/config/config.py` (`e9cdddd`) para `rate_limit_window_seconds`, `rate_limit_public_requests`, `rate_limit_service_requests`, `rate_limit_service_client_requests` y `rate_limit_max_clients`. RED verificado (`10 failed, 4 passed`: `DID NOT RAISE ValidationError`) → GREEN (`14 passed`, `ruff check`: `All checks passed!`).
- **Fase 2:** `app/services/rate_limit_service.py` creado (`92b40ad`) en dos incrementos TDD: 2A (`InMemoryRateLimiter` + comentarios `shortcut:` + eviction de expirados: `ModuleNotFoundError` → `6 passed`) y 2B (`RateLimitService` agnóstico de FastAPI con orden cliente→global, `rate_limit_enabled`, sanitización/truncado a 128 chars y `max_clients` fijo en construcción: `ImportError` → `12 passed`, `ruff check`: `All checks passed!`).
- **Fase 3:** `app/main.py` refactorizado (`02ae850`) para delegar el control de tasa en `RateLimitService`, proteger `/rag/*` vía `dependencies=[Depends(_enforce_public_rate_limit)]` con comentario de remoción futura, y eliminar `app/services/rate_limiter.py` y `tests/services/test_rate_limiter.py`. RED verificado en `tests/test_main.py` (`2 failed`: `429 != 200` y `200 != 429`) → GREEN (`54 passed` en `test_main.py` + `test_rate_limit_service.py` + `test_config.py`, `16 passed` en `tests/integration/test_rag_integration.py`, `ruff check`: `All checks passed!`, cero referencias residuales en `app/`).
- **Fase 4:** `infra/main.bicep` y `infra/deploy.ps1` fijados a `apiMaxReplicas = 1` / `$ApiMaxReplicas = 1`, y `README.md` actualizado con `RateLimitService` y el trade-off de réplica única (`f783ec3`).
- **Fase 5:** Compuertas finales aprobadas: `ruff check` (`All checks passed!`), suite unitaria (`329 passed, 21 deselected`, `93.52%` cobertura global; `rate_limit_service.py` `100%`, `config.py` `99%`, `main.py` `88%`), integración FAISS real (`16 passed`), cero referencias residuales a `rate_limiter` en `app/`, `vector_store/` intacto y auditoría OPSEC limpia sobre repo `PUBLIC`. Pendiente confirmación del usuario para push y apertura de PR (`Closes #21`).
