import json
from pathlib import Path

from evals.diagnose import diagnose_report, render_markdown


def test_diagnose_baseline_2026_12_07_audita_30_casos_y_separa_metricas():
    repo_root = Path(__file__).resolve().parents[2]
    baseline_path = repo_root / "evals" / "baselines" / "2026-12-07.json"
    report = json.loads(baseline_path.read_text(encoding="utf-8"))

    diagnosis = diagnose_report(report)

    assert diagnosis["metrics"]["run_health"]["total_cases"] == 30
    assert diagnosis["metrics"]["retrieval"]["retrieval_hit_rate"]["numerator"] == 25
    # El baseline es histórico: se audita con los criterios vigentes. Con los
    # criterios v1 suman 11; con v2 suman 8; con v3 (12 casos) suman 3.
    assert diagnosis["metrics"]["retrieval"]["exact_retrieval_pass_rate"]["numerator"] in {3, 8, 11}
    assert diagnosis["metrics"]["correctness"]["accuracy"]["numerator"] == 14
    assert diagnosis["metrics"]["faithfulness"]["groundedness"]["numerator"] == 23
    assert diagnosis["metrics"]["run_health"]["judge_errors"] == 1

    by_id = {case["id"]: case for case in diagnosis["cases"]}
    assert by_id["CAT-03"]["primary_cause"] == "judge_error"
    assert by_id["CAT-04"]["primary_cause"] == "generation_hallucination_or_cross_entity"
    assert "discrepancia_doc_evaluacion" in by_id["CAT-04"]["secondary_flags"]
    assert by_id["OOS-04"]["groundedness"] == "not_applicable"
    assert by_id["OOS-04"]["primary_cause"] == "oos_no_abstention"

    findings = {(f["case_id"], f["kind"]) for f in diagnosis["manual_findings"]}
    assert ("WEB-02", "falso_positivo_juez") in findings
    assert ("OOS-03", "falso_positivo_juez_mezcla_entidad") in findings
    assert ("CAT-04", "discrepancia_doc_evaluacion") in findings

    markdown = render_markdown(diagnosis, baseline_path)
    assert "## 1. Métricas separadas" in markdown
    assert "## 2. Causas agrupadas y backlog priorizado" in markdown
    assert "## 3. Auditoría manual preservada y discrepancias" in markdown
    assert "## 4. Detalle de los 30 casos" in markdown
    assert "Fase 2 (Recuperación)" in markdown
