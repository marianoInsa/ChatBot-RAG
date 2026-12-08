# Plan CI/CD — ChatBot-RAG

Plan de implementación por fases para llevar el pipeline de **ChatBot-RAG** al estándar de `HermanosJota` y `Bienal-Chaco-DS-TPI-2024`.

## Flujo Objetivo

`PR / push main / schedule semanal / workflow_dispatch(image_tag)` -> `Semgrep SAST (SARIF)` + `Ruff Lint & Unit Tests` + `Integration & API Regression (FAISS real)` -> `Docker Compose CI & HTTP E2E` -> `Publish GHCR (sha-7 + latest)` -> `Deploy Azure Container Apps (OIDC)` -> `HTTPS Smoke Test` -> `Auto-Rollback` + `GITHUB_STEP_SUMMARY`.

*(La evaluación RAG offline en `evals/` permanece manual; no se ejecuta en CI).*

## Decisiones Aprobadas

| ID | Tema | Decisión |
| :--- | :--- | :--- |
| D-01 | Cómputo Azure | Azure Container Apps (ACA) Consumption + Bicep + OIDC (`0.5–1.0 vCPU / 1–2 GiB`) |
| D-02 | Registry | GHCR público (`ghcr.io/<owner>/chatbot-rag`) con `GITHUB_TOKEN` |
| D-03 | UI Streamlit | Producción en Streamlit Community Cloud; sin imagen UI en GHCR |
| D-04 | Dependencias y HF | Split `requirements.txt` (UI), `requirements-api.txt` (API), `requirements-dev.txt` (dev/CI) + `all-MiniLM-L6-v2` pre-cacheado en `HF_HOME` |
| D-05 | E2E en CI | `docker-compose.ci.yml` (`api:prod`) + suite HTTP con `pytest`/`httpx` (sin Playwright) |
| D-06 | Seguridad y lint | Remediación baseline en Fase 0 + Ruff + Semgrep bloqueante (`--severity ERROR --error`) |
| D-07 | Commits atómicos | Husky v9 + commitlint + límite de 10 archivos staged |

## Estado de Fases

| Fase | Descripción | Estado |
| :--- | :--- | :--- |
| Prep | Rama `feat/ci-cd-pipeline` + Husky v9 + commitlint | Completada |
| Fase 0 | Lazy HF embeddings, `/health`, `CORS_ORIGINS`, HTTP 500 sanitizado, split requirements, Ruff | Completada |
| Fase 1 | Dockerfile multi-stage no-root + `.dockerignore` + `docker-compose.ci.yml` | Completada |
| Fase 2 | Testing 4 niveles (Unit, Integration FAISS, Regression API, Container HTTP E2E) | Completada |
| Fase 3 | `.semgrepignore`, `.github/workflows/ci-cd.yml` y Branch Protection en `main` | Completada |
| Fase 4 | Publicación en GHCR e infraestructura Bicep + OIDC en Azure | Completada |
| Fase 5 | CD automático, Smoke Test HTTPS, rollback automático/manual y actualización `README.md` | Completada |

## Registro de Progreso

- `[2026-12-05]` Rama `feat/ci-cd-pipeline` creada desde `main`. Decisiones `D-01` a `D-07` aprobadas.
- `[2026-12-05]` Prep completada: Husky v9 + commitlint + límite atómico de 10 archivos configurados (`8c4b761`).
- `[2026-12-05]` Fase 0 completada: lazy HF embeddings, `GET /health` (`200`/`503`), `CORS_ORIGINS`, 500 sanitizado, split `requirements*.txt`, `ruff.toml` (`0` errores) y `pytest` unitario (`56 passed` en `11.27s`, `83.46%` cobertura, `0` warnings).
- `[2026-12-05]` Fase 1 completada: `Dockerfile` multi-stage `python:3.12-slim` (`chatbot-rag:ci` 2.17 GB, `uid=100(appuser)`, sin `.env`/`pytest`, `HF_HOME` offline pre-cacheado) + `docker-compose.ci.yml` saludable en `/health` (`chunks: 78`).
- `[2026-12-05]` Fase 2 completada: `60` unit tests (`10.74s`, `84.81%` cov), `7` integration/regression tests contra FAISS real (`3/3` corridas en verde), `3` E2E HTTP contra `docker-compose.ci.yml` (`3/3` corridas en verde + prueba negativa exit `1`).
- `[2026-12-05]` Fase 3 (local): `.semgrepignore` + `.github/workflows/ci-cd.yml` (reemplaza `main.yml`). Semgrep OSS (`125` reglas, `66` archivos): `0` hallazgos `ERROR`; YAML y Ruff en verde. Pendiente push/PR y Branch Protection en `main`.
- `[2026-12-05]` Fase 3 completada: PR #8 pasó los 4 jobs CI (`Semgrep SAST`, `Lint & Unit Tests`, `Integration & API Regression`, `Docker Compose CI & HTTP E2E`) y SARIF aceptado en GitHub Code Scanning.
- `[2026-12-05]` Fase 4 completada: `infra/main.bicep` + `infra/deploy.ps1` + `publish-ghcr` (PR #9); imagen `sha-eee5a02` publicada en GHCR, infraestructura ACA + OIDC aprovisionada, GitHub Environment `Production` configurado y `/health` productivo en `200`.
- `[2026-12-05]` Fase 5 completada: `deploy-azure` (OIDC, `az containerapp update`, Smoke Test HTTPS, rollback automático y manual por `image_tag`) y `README.md` actualizados.
- `[2026-12-05]` Hardening modelos LLM: defaults actualizados a `openai/gpt-oss-20b` (Groq) y `gemini-flash-lite-latest` (Gemini), `streamlit_app.py` con manejo seguro de `HTTPError` y job `LLM Provider Smoke` obligatorio antes de `main`.
