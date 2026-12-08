from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from typing import Any

from evals.exact_retrieval import (
    DEFAULT_CRITERIA_PATH,
    ExactCaseCriteria,
    evaluate_exact_retrieval,
    load_exact_retrieval_criteria,
    normalize_for_matching,
    validate_criteria_against_golden_set,
)
from evals.models import GOLDEN_SET_SIZE, load_golden_set

DEFAULT_GOLDEN_SET_PATH = Path(__file__).with_name("golden_set.json")
DEFAULT_MAX_CONTEXT_LENGTH = 12000

# Anotaciones de auditoría manual preservadas para reportes históricos conocidos
# (se aplican solo cuando coinciden los síntomas verificados en el caso).
MANUAL_AUDIT_NOTES: dict[str, dict[str, str]] = {
    "CAT-04": {
        "kind": "discrepancia_doc_evaluacion",
        "note": (
            "En docs/evaluacion.md §7 se atribuyó el único `unsupported` a OOS-04, pero en "
            "evals/baselines/2026-12-07.json el único caso con `groundedness=unsupported` es CAT-04 "
            "(atribuye 220 x 90 x 80 cm al Aparador Uspallata)."
        ),
    },
    "WEB-02": {
        "kind": "falso_positivo_juez",
        "note": (
            "Falso positivo del juez: respondió `info@hermanosjota.com.ar` en lugar de "
            "`ventas@hermanosjota.com.ar`, y el email de ventas ni siquiera estaba en el contexto recuperado."
        ),
    },
    "OOS-03": {
        "kind": "falso_positivo_juez_mezcla_entidad",
        "note": (
            "Falso positivo del juez: aunque se abstuvo de sucursales en Miami, sugirió buscar "
            "sucursales de Hermanos Jota en Andreani.com (mezcla de marca con operador logístico)."
        ),
    },
    "MAR-01": {
        "kind": "revision_manual_parcial_omitido",
        "note": (
            "El juez marcó `accuracy=correct`, pero `exact_retrieval_pass=False` porque la declaración "
            "central literal ('redescubrimiento de un arte olvidado', 'alimentan el alma') no estuvo en contexto."
        ),
    },
    "CAT-05": {
        "kind": "revision_manual_cierre_suave_omitido",
        "note": (
            "El juez marcó `accuracy=correct`, pero la tabla con 'Cajón con cierre suave' no estuvo "
            "en el contexto; el modelo respondió con el párrafo descriptivo ('cajón oculto y repisa inferior')."
        ),
    },
    "WEB-08": {
        "kind": "revision_manual_visitas_omitidas",
        "note": (
            "El juez marcó `accuracy=correct`, pero el contexto no incluyó el chunk con '2 visitas' "
            "y la respuesta omitió ese dato (sí cubrió 3 días hábiles de guarda)."
        ),
    },
    "WEB-09": {
        "kind": "revision_manual_guarda_omitida",
        "note": (
            "El juez marcó `accuracy=correct`, pero el contexto no incluyó '5 días hábiles' en sucursal "
            "y la respuesta omitió el plazo de guarda."
        ),
    },
}

CAUSE_DESCRIPTIONS: dict[str, tuple[str, str, str]] = {
    "chunk_fragmentation": (
        "P0",
        "Fase 2 (Recuperación)",
        "El chunking 400/200 separa el encabezado o producto de su tabla/especificaciones.",
    ),
    "retrieval_miss_exact": (
        "P0",
        "Fase 2 (Recuperación)",
        "La fuente correcta aparece, pero el chunk con el hecho exacto no entra al top-k MMR.",
    ),
    "context_truncation": (
        "P1",
        "Fase 2 (Recuperación)",
        "El contexto alcanza max_context_length y recorta evidencia antes de llegar al generador.",
    ),
    "generation_hallucination_or_cross_entity": (
        "P0",
        "Fase 2 + Fase 3",
        "El modelo mezcla atributos de otro mueble o afirma datos no respaldados por el contexto.",
    ),
    "generation_false_abstention": (
        "P1",
        "Fase 3 (Generación y abstención)",
        "La evidencia exacta sí estaba en el contexto, pero el generador se abstuvo.",
    ),
    "generation_incomplete_or_incorrect": (
        "P1",
        "Fase 3 (Generación y abstención)",
        "La evidencia estaba en el contexto, pero el generador dio una respuesta incompleta o incorrecta.",
    ),
    "oos_no_abstention": (
        "P1",
        "Fase 3 (Generación y abstención)",
        "En caso fuera de alcance, el modelo respondió afirmando hechos de la marca en lugar de abstenerse.",
    ),
    "judge_error": (
        "P1",
        "Fase 1 (resuelto con retry) / Fase 6 (baseline)",
        "Fallo técnico o salida estructurada inválida del juez LLM.",
    ),
    "generation_error": (
        "P0",
        "Fase 3 / Operación",
        "Error en tiempo de ejecución al recuperar o invocar al generador.",
    ),
    "ok": (
        "-",
        "Sin acción",
        "Retrieval exacto y veredicto del juez aprobados sin flags.",
    ),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _detect_manual_audit_notes(case: dict[str, Any], exact_pass: bool | None) -> list[dict[str, str]]:
    cid = case["id"]
    notes: list[dict[str, str]] = []
    answer_norm = normalize_for_matching(case.get("answer", ""))
    context_norm = normalize_for_matching(case.get("context", ""))
    verdict = case.get("verdict") or {}

    if cid == "CAT-04" and verdict.get("groundedness") == "unsupported":
        notes.append(MANUAL_AUDIT_NOTES["CAT-04"])
    elif cid == "WEB-02" and "info@hermanosjota.com.ar" in answer_norm and "ventas@hermanosjota.com.ar" not in context_norm:
        notes.append(MANUAL_AUDIT_NOTES["WEB-02"])
    elif cid == "OOS-03" and "andreani" in answer_norm:
        notes.append(MANUAL_AUDIT_NOTES["OOS-03"])
    elif cid in {"MAR-01", "CAT-05", "WEB-08", "WEB-09"} and exact_pass is False and verdict.get("accuracy") == "correct":
        notes.append(MANUAL_AUDIT_NOTES[cid])

    return notes


def _classify_case(
    case: dict[str, Any],
    exact_criteria: ExactCaseCriteria | None,
    max_context_length: int,
) -> dict[str, Any]:
    answerable = bool(case["answerable"])
    context = case.get("context", "") or ""
    verdict = case.get("verdict")
    judge_error = case.get("judge_error")
    gen_error = case.get("error")
    retrieval_hit = case.get("retrieval_hit")
    truncated = len(context) >= max_context_length

    exact_pass: bool | None = None
    evidence_recall: float | None = None
    missing_groups: list[list[str]] = []
    entity_present = False

    if answerable and exact_criteria is not None:
        ev = evaluate_exact_retrieval(context, exact_criteria)
        exact_pass = ev.exact_retrieval_pass
        evidence_recall = ev.evidence_recall
        missing_groups = ev.missing_groups
        if len(exact_criteria.required_groups) >= 2:
            norm_ctx = normalize_for_matching(context)
            entity_present = any(
                normalize_for_matching(alt) in norm_ctx
                for alt in exact_criteria.required_groups[0]
            )

    secondary_flags: list[str] = []
    if truncated:
        secondary_flags.append("context_truncation")

    if gen_error:
        primary_cause = "generation_error"
    elif judge_error:
        primary_cause = "judge_error"
        if answerable and exact_pass is False:
            secondary_flags.append("chunk_fragmentation" if entity_present else "retrieval_miss_exact")
    elif not answerable:
        if verdict and verdict.get("abstained") and verdict.get("accuracy") == "correct":
            primary_cause = "ok"
        else:
            primary_cause = "oos_no_abstention"
    else:
        acc = verdict.get("accuracy") if verdict else None
        grd = verdict.get("groundedness") if verdict else None
        abstained = bool(verdict.get("abstained")) if verdict else False

        if grd == "unsupported":
            primary_cause = "generation_hallucination_or_cross_entity"
            if exact_pass is False:
                secondary_flags.append("chunk_fragmentation" if entity_present else "retrieval_miss_exact")
        elif exact_pass is False:
            if truncated:
                primary_cause = "context_truncation"
            elif retrieval_hit and entity_present:
                primary_cause = "chunk_fragmentation"
            else:
                primary_cause = "retrieval_miss_exact"
            if abstained:
                secondary_flags.append("abstained_due_to_missing_evidence")
            elif acc in {"partial", "incorrect"}:
                secondary_flags.append(f"accuracy_{acc}")
        elif abstained:
            primary_cause = "generation_false_abstention"
        elif acc != "correct":
            primary_cause = "generation_incomplete_or_incorrect"
        else:
            primary_cause = "ok"

    audit_notes = _detect_manual_audit_notes(case, exact_pass)
    if audit_notes:
        for note in audit_notes:
            if note["kind"] not in secondary_flags:
                secondary_flags.append(note["kind"])

    return {
        "id": case["id"],
        "category": case["category"],
        "answerable": answerable,
        "retrieval_hit": retrieval_hit,
        "exact_retrieval_pass": exact_pass,
        "evidence_recall": evidence_recall,
        "missing_groups": missing_groups,
        "context_len": len(context),
        "truncated": truncated,
        "accuracy": verdict.get("accuracy") if verdict else None,
        "groundedness": verdict.get("groundedness") if verdict else None,
        "abstained": verdict.get("abstained") if verdict else None,
        "judge_error": judge_error,
        "generation_error": gen_error,
        "primary_cause": primary_cause,
        "secondary_flags": secondary_flags,
        "audit_notes": audit_notes,
        "question": case["question"],
        "answer": case.get("answer", ""),
    }


def diagnose_report(
    report: dict[str, Any],
    *,
    golden_path: Path = DEFAULT_GOLDEN_SET_PATH,
    criteria_path: Path = DEFAULT_CRITERIA_PATH,
    max_context_length: int = DEFAULT_MAX_CONTEXT_LENGTH,
) -> dict[str, Any]:
    golden = load_golden_set(golden_path)
    criteria = load_exact_retrieval_criteria(criteria_path)
    validate_criteria_against_golden_set(criteria, golden, _sha256(golden_path))
    criteria_by_id = criteria.by_case_id()

    cases = report.get("cases", [])
    analyzed = [
        _classify_case(case, criteria_by_id.get(case["id"]), max_context_length)
        for case in cases
    ]

    answerable = [item for item in analyzed if item["answerable"]]
    out_of_scope = [item for item in analyzed if not item["answerable"]]
    n_ans = len(answerable)
    n_oos = len(out_of_scope)

    cause_counts = Counter(item["primary_cause"] for item in analyzed)
    grouped_cases: dict[str, list[str]] = {}
    for item in analyzed:
        grouped_cases.setdefault(item["primary_cause"], []).append(item["id"])

    retrieval_metrics = {
        "retrieval_hit_rate": {
            "numerator": sum(1 for item in answerable if item["retrieval_hit"]),
            "denominator": n_ans,
            "value": round(sum(1 for item in answerable if item["retrieval_hit"]) / n_ans, 4) if n_ans else None,
        },
        "exact_retrieval_pass_rate": {
            "numerator": sum(1 for item in answerable if item["exact_retrieval_pass"]),
            "denominator": n_ans,
            "value": round(sum(1 for item in answerable if item["exact_retrieval_pass"]) / n_ans, 4) if n_ans else None,
        },
        "evidence_recall_mean": round(
            sum(item["evidence_recall"] or 0.0 for item in answerable) / n_ans, 4
        ) if n_ans else None,
        "truncated_contexts": sum(1 for item in analyzed if item["truncated"]),
    }

    correctness_metrics = {
        "accuracy": {
            "numerator": sum(1 for item in answerable if item["accuracy"] == "correct"),
            "denominator": n_ans,
            "partial": sum(1 for item in answerable if item["accuracy"] == "partial"),
            "incorrect": sum(1 for item in answerable if item["accuracy"] == "incorrect"),
        },
        "answerable_abstentions": sum(1 for item in answerable if item["abstained"]),
        "abstention_accuracy": {
            "numerator": sum(
                1 for item in out_of_scope if item["abstained"] and item["accuracy"] == "correct"
            ),
            "denominator": n_oos,
        },
    }

    faithfulness_metrics = {
        "groundedness": {
            "numerator": sum(1 for item in answerable if item["groundedness"] == "supported"),
            "denominator": n_ans,
            "partial": sum(1 for item in answerable if item["groundedness"] == "partial"),
            "unsupported": sum(1 for item in answerable if item["groundedness"] == "unsupported"),
        },
        "hallucination_rate": {
            "numerator": sum(1 for item in answerable if item["groundedness"] == "unsupported"),
            "denominator": n_ans,
        },
    }

    run_health = {
        "total_cases": len(analyzed),
        "expected_cases": GOLDEN_SET_SIZE,
        "judge_errors": sum(1 for item in analyzed if item["judge_error"]),
        "generation_errors": sum(1 for item in analyzed if item["generation_error"]),
        "git_dirty": report.get("run", {}).get("git", {}).get("dirty"),
        "git_commit": report.get("run", {}).get("git", {}).get("commit"),
    }

    backlog = []
    for cause, count in cause_counts.items():
        if cause == "ok":
            continue
        priority, owner_phase, description = CAUSE_DESCRIPTIONS[cause]
        backlog.append(
            {
                "priority": priority,
                "cause": cause,
                "count": count,
                "cases": grouped_cases[cause],
                "owner_phase": owner_phase,
                "description": description,
            }
        )
    backlog.sort(key=lambda entry: (entry["priority"], -entry["count"], entry["cause"]))

    manual_findings = [
        {"case_id": item["id"], **note}
        for item in analyzed
        for note in item["audit_notes"]
    ]

    return {
        "run_meta": {
            "started_at": report.get("run", {}).get("started_at"),
            "generator": report.get("run", {}).get("generator"),
            "judge": report.get("run", {}).get("judge"),
            "criteria_version": criteria.version,
            "normalization_version": criteria.normalization_version,
        },
        "metrics": {
            "retrieval": retrieval_metrics,
            "correctness": correctness_metrics,
            "faithfulness": faithfulness_metrics,
            "run_health": run_health,
        },
        "cause_counts": dict(cause_counts),
        "backlog": backlog,
        "manual_findings": manual_findings,
        "cases": analyzed,
    }


def render_markdown(diagnosis: dict[str, Any], report_path: Path | None = None) -> str:
    m = diagnosis["metrics"]
    ret = m["retrieval"]
    cor = m["correctness"]
    fai = m["faithfulness"]
    hea = m["run_health"]
    src_label = str(report_path).replace("\\", "/") if report_path else "reporte"

    lines = [
        "# Diagnóstico Fase 1 — Baseline RAG",
        "",
        f"**Fuente analizada:** `{src_label}`  ",
        f"**Commit:** `{hea['git_commit']}` (`dirty={hea['git_dirty']}`)  ",
        f"**Criterios exactos:** v{diagnosis['run_meta']['criteria_version']} (normalización v{diagnosis['run_meta']['normalization_version']})",
        "",
        "## 1. Métricas separadas",
        "",
        "### Retrieval (determinista, sobre contexto truncado)",
        "| Métrica | Resultado |",
        "|---|---:|",
        f"| Retrieval hit rate (por fuente) | {ret['retrieval_hit_rate']['numerator']}/{ret['retrieval_hit_rate']['denominator']} ({round((ret['retrieval_hit_rate']['value'] or 0) * 100, 1)}%) |",
        f"| Exact retrieval pass rate | {ret['exact_retrieval_pass_rate']['numerator']}/{ret['exact_retrieval_pass_rate']['denominator']} ({round((ret['exact_retrieval_pass_rate']['value'] or 0) * 100, 1)}%) |",
        f"| Evidence recall promedio | {round((ret['evidence_recall_mean'] or 0) * 100, 1)}% |",
        f"| Contextos truncados | {ret['truncated_contexts']}/{hea['total_cases']} |",
        "",
        "### Correctitud (LLM-as-judge)",
        "| Métrica | Resultado |",
        "|---|---:|",
        f"| Accuracy (`correct`) | {cor['accuracy']['numerator']}/{cor['accuracy']['denominator']} ({round(cor['accuracy']['numerator'] / cor['accuracy']['denominator'] * 100, 1)}%) |",
        f"| Accuracy `partial` / `incorrect` | {cor['accuracy']['partial']} / {cor['accuracy']['incorrect']} |",
        f"| Abstenciones respondibles | {cor['answerable_abstentions']}/{cor['accuracy']['denominator']} |",
        f"| Abstention accuracy (OOS) | {cor['abstention_accuracy']['numerator']}/{cor['abstention_accuracy']['denominator']} ({round(cor['abstention_accuracy']['numerator'] / cor['abstention_accuracy']['denominator'] * 100, 1)}%) |",
        "",
        "### Fidelidad (LLM-as-judge)",
        "| Métrica | Resultado |",
        "|---|---:|",
        f"| Groundedness (`supported`) | {fai['groundedness']['numerator']}/{fai['groundedness']['denominator']} ({round(fai['groundedness']['numerator'] / fai['groundedness']['denominator'] * 100, 1)}%) |",
        f"| Hallucination rate (`unsupported`) | {fai['hallucination_rate']['numerator']}/{fai['hallucination_rate']['denominator']} ({round(fai['hallucination_rate']['numerator'] / fai['hallucination_rate']['denominator'] * 100, 1)}%) |",
        "",
        "### Salud de corrida",
        f"- `judge_errors`: **{hea['judge_errors']}**",
        f"- `generation_errors`: **{hea['generation_errors']}**",
        f"- Casos totales auditados: **{hea['total_cases']}**",
        "",
        "## 2. Causas agrupadas y backlog priorizado",
        "",
        "| Prioridad | Causa primaria | Cantidad | Casos | Fase dueña | Descripción |",
        "|---|---|---:|---|---|---|",
    ]
    for item in diagnosis["backlog"]:
        cases_str = ", ".join(item["cases"])
        lines.append(
            f"| {item['priority']} | `{item['cause']}` | {item['count']} | {cases_str} | {item['owner_phase']} | {item['description']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Auditoría manual preservada y discrepancias",
            "",
        ]
    )
    for finding in diagnosis["manual_findings"]:
        lines.append(f"- **{finding['case_id']} (`{finding['kind']}`):** {finding['note']}")

    lines.extend(
        [
            "",
            "## 4. Detalle de los 30 casos",
            "",
            "| ID | Ans | Hit fuente | Exact pass | Recall | Accuracy | Groundedness | Abstained | Causa primaria | Flags |",
            "|---|---|---|---|---:|---|---|---|---|---|",
        ]
    )
    for item in diagnosis["cases"]:
        recall_str = f"{item['evidence_recall']:.2f}" if item["evidence_recall"] is not None else "-"
        exact_str = str(item["exact_retrieval_pass"]) if item["exact_retrieval_pass"] is not None else "-"
        hit_str = str(item["retrieval_hit"]) if item["retrieval_hit"] is not None else "-"
        flags_str = ", ".join(item["secondary_flags"]) if item["secondary_flags"] else "-"
        lines.append(
            f"| {item['id']} | {item['answerable']} | {hit_str} | {exact_str} | {recall_str} | {item['accuracy'] or '-'} | {item['groundedness'] or '-'} | {item['abstained'] if item['abstained'] is not None else '-'} | `{item['primary_cause']}` | {flags_str} |"
        )

    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Diagnóstico offline de un reporte de evaluación RAG."
    )
    parser.add_argument("report", type=Path, help="Ruta al reporte JSON de evals.runner.")
    parser.add_argument("--golden-set", type=Path, default=DEFAULT_GOLDEN_SET_PATH)
    parser.add_argument("--criteria", type=Path, default=DEFAULT_CRITERIA_PATH)
    parser.add_argument("--max-context-length", type=int, default=DEFAULT_MAX_CONTEXT_LENGTH)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = json.loads(args.report.read_text(encoding="utf-8"))
    diagnosis = diagnose_report(
        report,
        golden_path=args.golden_set,
        criteria_path=args.criteria,
        max_context_length=args.max_context_length,
    )

    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(render_markdown(diagnosis, args.report), encoding="utf-8")
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(diagnosis, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    summary_out = {
        "metrics": diagnosis["metrics"],
        "cause_counts": diagnosis["cause_counts"],
    }
    print(json.dumps(summary_out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
