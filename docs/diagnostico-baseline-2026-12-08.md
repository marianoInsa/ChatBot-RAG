# Diagnóstico Fase 1 — Baseline RAG

**Fuente analizada:** `evals/baselines/2026-12-08.json`  
**Commit:** `cb6920f8e0c2590204b8c5fc0002ce19414076fd` (`dirty=False`)  
**Criterios exactos:** v1.0 (normalización v1.0)

## 1. Métricas separadas

### Retrieval (determinista, sobre contexto truncado)
| Métrica | Resultado |
|---|---:|
| Retrieval hit rate (por fuente) | 25/25 (100.0%) |
| Exact retrieval pass rate | 24/25 (96.0%) |
| Evidence recall promedio | 97.3% |
| Contextos truncados | 15/30 |

### Correctitud (LLM-as-judge)
| Métrica | Resultado |
|---|---:|
| Accuracy (`correct`) | 24/25 (96.0%) |
| Accuracy `partial` / `incorrect` | 0 / 1 |
| Abstenciones respondibles | 0/25 |
| Abstention accuracy (OOS) | 4/5 (80.0%) |

### Fidelidad (LLM-as-judge)
| Métrica | Resultado |
|---|---:|
| Groundedness (`supported`) | 24/25 (96.0%) |
| Hallucination rate (`unsupported`) | 1/25 (4.0%) |

### Salud de corrida
- `judge_errors`: **0**
- `generation_errors`: **1**
- Casos totales auditados: **30**

## 2. Causas agrupadas y backlog priorizado

| Prioridad | Causa primaria | Cantidad | Casos | Fase dueña | Descripción |
|---|---|---:|---|---|---|
| P0 | `generation_error` | 1 | OOS-05 | Fase 3 / Operación | Error en tiempo de ejecución al recuperar o invocar al generador. |
| P0 | `generation_hallucination_or_cross_entity` | 1 | WEB-04 | Fase 2 + Fase 3 | El modelo mezcla atributos de otro mueble o afirma datos no respaldados por el contexto. |
| P1 | `context_truncation` | 1 | WEB-03 | Fase 2 (Recuperación) | El contexto alcanza max_context_length y recorta evidencia antes de llegar al generador. |

## 3. Auditoría manual preservada y discrepancias


## 4. Detalle de los 30 casos

| ID | Ans | Hit fuente | Exact pass | Recall | Accuracy | Groundedness | Abstained | Causa primaria | Flags |
|---|---|---|---|---:|---|---|---|---|---|
| CAT-01 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| CAT-02 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| CAT-03 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| CAT-04 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| CAT-05 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| CAT-06 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| CAT-07 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| CAT-08 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| CAT-09 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| MAR-01 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| MAR-02 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| MAR-03 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| MAR-04 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| MAR-05 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| MAR-06 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| MAR-07 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| WEB-01 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| WEB-02 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| WEB-03 | True | True | False | 0.33 | correct | supported | False | `context_truncation` | context_truncation |
| WEB-04 | True | True | True | 1.00 | incorrect | unsupported | False | `generation_hallucination_or_cross_entity` | context_truncation |
| WEB-05 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| WEB-06 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| WEB-07 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| WEB-08 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| WEB-09 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| OOS-01 | False | - | - | - | correct | not_applicable | True | `ok` | context_truncation |
| OOS-02 | False | - | - | - | correct | not_applicable | True | `ok` | context_truncation |
| OOS-03 | False | - | - | - | correct | not_applicable | True | `ok` | context_truncation |
| OOS-04 | False | - | - | - | correct | not_applicable | True | `ok` | - |
| OOS-05 | False | - | - | - | - | - | - | `generation_error` | - |
