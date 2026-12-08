import hashlib
from pathlib import Path

import pymupdf
import pytest

from evals.exact_retrieval import (
    ExactCaseCriteria,
    evaluate_exact_retrieval,
    load_exact_retrieval_criteria,
    normalize_for_matching,
    validate_criteria_against_golden_set,
)
from evals.models import load_golden_set


def test_normalize_for_matching_unifica_acentos_signos_y_espacios():
    raw = "  Sofá\u00a0Patagonia — 180 × 45 × 75 cm   #87A96B  36,6%  $250.000  "
    normalized = normalize_for_matching(raw)
    assert normalized == "sofa patagonia - 180 x 45 x 75 cm #87a96b 36,6% $250.000"


def test_evaluate_exact_retrieval_pasa_cuando_todos_los_grupos_coinciden():
    criteria = ExactCaseCriteria(
        case_id="CAT-04",
        required_groups=[
            ["Aparador Uspallata"],
            ["180 x 45 x 75 cm", "180 × 45 × 75 cm"],
        ],
    )
    result = evaluate_exact_retrieval(
        "El Aparador Uspallata mide 180 × 45 × 75 cm y pesa 68 kg.",
        criteria,
    )
    assert result.exact_retrieval_pass is True
    assert result.evidence_recall == 1.0
    assert result.matched_groups == 2
    assert result.total_groups == 2
    assert result.missing_groups == []


def test_evaluate_exact_retrieval_falla_si_solo_esta_la_entidad_o_se_trunca():
    criteria = ExactCaseCriteria(
        case_id="WEB-01",
        required_groups=[
            ["Escritorio Costa"],
            ["$250.000"],
        ],
    )
    only_entity = evaluate_exact_retrieval(
        "## 11. Escritorio Costa\nEscritorio compacto de bambú.",
        criteria,
    )
    assert only_entity.exact_retrieval_pass is False
    assert only_entity.evidence_recall == 0.5
    assert only_entity.missing_groups == [["$250.000"]]

    full_text = "## 11. Escritorio Costa\n" + ("x" * 200) + "\n| 5 | Escritorio Costa | $250.000 |"
    truncated = evaluate_exact_retrieval(full_text[:100], criteria)
    assert truncated.exact_retrieval_pass is False
    assert truncated.evidence_recall == 0.5


def test_exact_retrieval_criteria_cubre_exactamente_los_25_casos_respondibles():
    golden_path = Path(__file__).resolve().parents[2] / "evals" / "golden_set.json"
    golden = load_golden_set(golden_path)
    golden_sha = hashlib.sha256(golden_path.read_bytes()).hexdigest()
    criteria = load_exact_retrieval_criteria()

    validate_criteria_against_golden_set(criteria, golden, golden_sha)
    assert len(criteria.cases) == 25


def test_exact_retrieval_criteria_locales_coinciden_con_corpus_real():
    repo_root = Path(__file__).resolve().parents[2]
    corpus_dir = repo_root / "corpus"
    golden = load_golden_set()
    criteria_by_id = load_exact_retrieval_criteria().by_case_id()

    local_texts: dict[str, str] = {}
    for md_file in corpus_dir.glob("*.md"):
        local_texts[md_file.name] = md_file.read_text(encoding="utf-8")
    for pdf_file in corpus_dir.glob("*.pdf"):
        doc = pymupdf.open(pdf_file)
        local_texts[pdf_file.name] = "\n".join(page.get_text() for page in doc)

    for case in golden.cases:
        if not case.answerable:
            continue
        local_sources = [
            src.source
            for src in case.expected_sources
            if not src.source.startswith(("http://", "https://"))
        ]
        if not local_sources:
            continue
        combined = "\n".join(local_texts[src] for src in local_sources)
        evaluation = evaluate_exact_retrieval(combined, criteria_by_id[case.id])
        assert evaluation.exact_retrieval_pass is True, (
            f"{case.id} no coincide con corpus local: faltan {evaluation.missing_groups}"
        )


def test_exact_case_criteria_rechaza_grupos_vacios():
    with pytest.raises(ValueError, match="required_groups"):
        ExactCaseCriteria(case_id="X", required_groups=[])
    with pytest.raises(ValueError, match="al menos una alternativa"):
        ExactCaseCriteria(case_id="X", required_groups=[[""]])
