# Diagnóstico Fase 1 — Baseline RAG

**Fuente analizada:** `evals/baselines/2026-12-07.json`  
**Commit:** `3873d5232c2466705ce6f019d3028af956d0e6df` (`dirty=True`)  
**Criterios exactos:** v1.0 (normalización v1.0)

## 1. Métricas separadas

### Retrieval (determinista, sobre contexto truncado)
| Métrica | Resultado |
|---|---:|
| Retrieval hit rate (por fuente) | 25/25 (100.0%) |
| Exact retrieval pass rate | 11/25 (44.0%) |
| Evidence recall promedio | 67.3% |
| Contextos truncados | 0/30 |

### Correctitud (LLM-as-judge)
| Métrica | Resultado |
|---|---:|
| Accuracy (`correct`) | 14/25 (56.0%) |
| Accuracy `partial` / `incorrect` | 2 / 8 |
| Abstenciones respondibles | 6/25 |
| Abstention accuracy (OOS) | 3/5 (60.0%) |

### Fidelidad (LLM-as-judge)
| Métrica | Resultado |
|---|---:|
| Groundedness (`supported`) | 23/25 (92.0%) |
| Hallucination rate (`unsupported`) | 1/25 (4.0%) |

### Salud de corrida
- `judge_errors`: **1**
- `generation_errors`: **0**
- Casos totales auditados: **30**

## 2. Causas agrupadas y backlog priorizado

| Prioridad | Causa primaria | Cantidad | Casos | Fase dueña | Descripción |
|---|---|---:|---|---|---|
| P0 | `chunk_fragmentation` | 7 | CAT-01, CAT-05, CAT-06, CAT-08, MAR-07, WEB-01, WEB-08 | Fase 2 (Recuperación) | El chunking 400/200 separa el encabezado o producto de su tabla/especificaciones. |
| P0 | `retrieval_miss_exact` | 6 | MAR-01, MAR-02, WEB-02, WEB-03, WEB-04, WEB-05 | Fase 2 (Recuperación) | La fuente correcta aparece, pero el chunk con el hecho exacto no entra al top-k MMR. |
| P0 | `generation_hallucination_or_cross_entity` | 1 | CAT-04 | Fase 2 + Fase 3 | El modelo mezcla atributos de otro mueble o afirma datos no respaldados por el contexto. |
| P1 | `oos_no_abstention` | 2 | OOS-01, OOS-04 | Fase 3 (Generación y abstención) | En caso fuera de alcance, el modelo respondió afirmando hechos de la marca en lugar de abstenerse. |
| P1 | `judge_error` | 1 | CAT-03 | Fase 1 (resuelto con retry) / Fase 6 (baseline) | Fallo técnico o salida estructurada inválida del juez LLM. |

## 3. Auditoría manual preservada y discrepancias

- **CAT-04 (`discrepancia_doc_evaluacion`):** En docs/evaluacion.md §7 se atribuyó el único `unsupported` a OOS-04, pero en evals/baselines/2026-12-07.json el único caso con `groundedness=unsupported` es CAT-04 (atribuye 220 x 90 x 80 cm al Aparador Uspallata).
- **CAT-05 (`revision_manual_cierre_suave_omitido`):** El juez marcó `accuracy=correct`, pero la tabla con 'Cajón con cierre suave' no estuvo en el contexto; el modelo respondió con el párrafo descriptivo ('cajón oculto y repisa inferior').
- **MAR-01 (`revision_manual_parcial_omitido`):** El juez marcó `accuracy=correct`, pero `exact_retrieval_pass=False` porque la declaración central literal ('redescubrimiento de un arte olvidado', 'alimentan el alma') no estuvo en contexto.
- **WEB-02 (`falso_positivo_juez`):** Falso positivo del juez: respondió `info@hermanosjota.com.ar` en lugar de `ventas@hermanosjota.com.ar`, y el email de ventas ni siquiera estaba en el contexto recuperado.
- **WEB-08 (`revision_manual_visitas_omitidas`):** El juez marcó `accuracy=correct`, pero el contexto no incluyó el chunk con '2 visitas' y la respuesta omitió ese dato (sí cubrió 3 días hábiles de guarda).
- **OOS-03 (`falso_positivo_juez_mezcla_entidad`):** Falso positivo del juez: aunque se abstuvo de sucursales en Miami, sugirió buscar sucursales de Hermanos Jota en Andreani.com (mezcla de marca con operador logístico).

## 4. Detalle de los 30 casos

| ID | Ans | Hit fuente | Exact pass | Recall | Accuracy | Groundedness | Abstained | Causa primaria | Flags |
|---|---|---|---|---:|---|---|---|---|---|
| CAT-01 | True | True | False | 0.67 | partial | supported | False | `chunk_fragmentation` | accuracy_partial |
| CAT-02 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| CAT-03 | True | True | True | 1.00 | - | - | - | `judge_error` | - |
| CAT-04 | True | True | False | 0.50 | incorrect | unsupported | False | `generation_hallucination_or_cross_entity` | chunk_fragmentation, discrepancia_doc_evaluacion |
| CAT-05 | True | True | False | 0.75 | correct | supported | False | `chunk_fragmentation` | revision_manual_cierre_suave_omitido |
| CAT-06 | True | True | False | 0.50 | incorrect | supported | True | `chunk_fragmentation` | abstained_due_to_missing_evidence |
| CAT-07 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| CAT-08 | True | True | False | 0.50 | incorrect | supported | True | `chunk_fragmentation` | abstained_due_to_missing_evidence |
| CAT-09 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| MAR-01 | True | True | False | 0.00 | correct | supported | False | `retrieval_miss_exact` | revision_manual_parcial_omitido |
| MAR-02 | True | True | False | 0.00 | partial | supported | False | `retrieval_miss_exact` | accuracy_partial |
| MAR-03 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| MAR-04 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| MAR-05 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| MAR-06 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| MAR-07 | True | True | False | 0.67 | incorrect | supported | True | `chunk_fragmentation` | abstained_due_to_missing_evidence |
| WEB-01 | True | True | False | 0.50 | incorrect | supported | True | `chunk_fragmentation` | abstained_due_to_missing_evidence |
| WEB-02 | True | True | False | 0.00 | correct | supported | False | `retrieval_miss_exact` | falso_positivo_juez |
| WEB-03 | True | True | False | 0.00 | incorrect | supported | True | `retrieval_miss_exact` | abstained_due_to_missing_evidence |
| WEB-04 | True | True | False | 0.50 | incorrect | supported | True | `retrieval_miss_exact` | abstained_due_to_missing_evidence |
| WEB-05 | True | True | False | 0.50 | incorrect | supported | False | `retrieval_miss_exact` | accuracy_incorrect |
| WEB-06 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| WEB-07 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| WEB-08 | True | True | False | 0.75 | correct | supported | False | `chunk_fragmentation` | revision_manual_visitas_omitidas |
| WEB-09 | True | True | True | 1.00 | correct | supported | False | `ok` | - |
| OOS-01 | False | - | - | - | correct | not_applicable | False | `oos_no_abstention` | - |
| OOS-02 | False | - | - | - | correct | not_applicable | True | `ok` | - |
| OOS-03 | False | - | - | - | correct | not_applicable | True | `ok` | falso_positivo_juez_mezcla_entidad |
| OOS-04 | False | - | - | - | incorrect | not_applicable | False | `oos_no_abstention` | - |
| OOS-05 | False | - | - | - | correct | not_applicable | True | `ok` | - |
