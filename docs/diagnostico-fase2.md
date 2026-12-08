# Diagnóstico Fase 1 — Baseline RAG

**Fuente analizada:** `evals/reports/fase2-recuperacion.json`  
**Commit:** `f238d141e506937ca6136e7ef54788a8fe593381` (`dirty=True`)  
**Criterios exactos:** v1.0 (normalización v1.0)

## 1. Métricas separadas

### Retrieval (determinista, sobre contexto truncado)
| Métrica | Resultado |
|---|---:|
| Retrieval hit rate (por fuente) | 25/25 (100.0%) |
| Exact retrieval pass rate | 21/25 (84.0%) |
| Evidence recall promedio | 89.3% |
| Contextos truncados | 30/30 |

### Correctitud (LLM-as-judge)
| Métrica | Resultado |
|---|---:|
| Accuracy (`correct`) | 23/25 (92.0%) |
| Accuracy `partial` / `incorrect` | 0 / 2 |
| Abstenciones respondibles | 2/25 |
| Abstention accuracy (OOS) | 3/5 (60.0%) |

### Fidelidad (LLM-as-judge)
| Métrica | Resultado |
|---|---:|
| Groundedness (`supported`) | 25/25 (100.0%) |
| Hallucination rate (`unsupported`) | 0/25 (0.0%) |

### Salud de corrida
- `judge_errors`: **0**
- `generation_errors`: **0**
- Casos totales auditados: **30**

## 2. Causas agrupadas y backlog priorizado

| Prioridad | Causa primaria | Cantidad | Casos | Fase dueña | Descripción |
|---|---|---:|---|---|---|
| P1 | `context_truncation` | 4 | WEB-01, WEB-03, WEB-04, WEB-06 | Fase 2 (Recuperación) | El contexto alcanza max_context_length y recorta evidencia antes de llegar al generador. |
| P1 | `oos_no_abstention` | 2 | OOS-01, OOS-04 | Fase 3 (Generación y abstención) | En caso fuera de alcance, el modelo respondió afirmando hechos de la marca en lugar de abstenerse. |

## 3. Auditoría manual preservada y discrepancias


## 4. Detalle de los 30 casos

| ID | Ans | Hit fuente | Exact pass | Recall | Accuracy | Groundedness | Abstained | Causa primaria | Flags |
|---|---|---|---|---:|---|---|---|---|---|
| CAT-01 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| CAT-02 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| CAT-03 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| CAT-04 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| CAT-05 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| CAT-06 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| CAT-07 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| CAT-08 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| CAT-09 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| MAR-01 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| MAR-02 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| MAR-03 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| MAR-04 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| MAR-05 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| MAR-06 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| MAR-07 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| WEB-01 | True | True | False | 0.50 | incorrect | supported | True | `context_truncation` | context_truncation, abstained_due_to_missing_evidence |
| WEB-02 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| WEB-03 | True | True | False | 0.00 | correct | supported | False | `context_truncation` | context_truncation |
| WEB-04 | True | True | False | 0.50 | correct | supported | False | `context_truncation` | context_truncation |
| WEB-05 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| WEB-06 | True | True | False | 0.33 | incorrect | supported | True | `context_truncation` | context_truncation, abstained_due_to_missing_evidence |
| WEB-07 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| WEB-08 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| WEB-09 | True | True | True | 1.00 | correct | supported | False | `ok` | context_truncation |
| OOS-01 | False | - | - | - | incorrect | not_applicable | False | `oos_no_abstention` | context_truncation |
| OOS-02 | False | - | - | - | correct | not_applicable | True | `ok` | context_truncation |
| OOS-03 | False | - | - | - | correct | not_applicable | True | `ok` | context_truncation |
| OOS-04 | False | - | - | - | incorrect | not_applicable | False | `oos_no_abstention` | context_truncation |
| OOS-05 | False | - | - | - | correct | not_applicable | True | `ok` | context_truncation |
