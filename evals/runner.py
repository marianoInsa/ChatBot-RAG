from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from langchain_core.documents import Document

from evals.exact_retrieval import (
    DEFAULT_CRITERIA_PATH,
    ExactCaseCriteria,
    evaluate_exact_retrieval,
    load_exact_retrieval_criteria,
    validate_criteria_against_golden_set,
)
from evals.judge import (
    JUDGE_TEMPERATURE,
    _compute_retry_delay,
    _is_retryable_error,
    build_judge,
    judge_case,
)
from evals.metrics import compute_summary, normalize_source, retrieval_hit
from evals.models import (
    CaseResult,
    ExpectedSource,
    GoldenCase,
    load_golden_set,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(REPO_ROOT / ".env")

GOLDEN_SET_PATH = Path(__file__).with_name("golden_set.json")
DEFAULT_REPORTS_DIR = Path(__file__).with_name("reports")
INDEX_FILES = ("index.faiss", "index.pkl")


def retrieved_sources(documents: list[Document]) -> list[ExpectedSource]:
    sources = []
    for document in documents:
        source = document.metadata.get("source") or "unknown"
        page = document.metadata.get("page")
        sources.append(
            ExpectedSource(
                source=normalize_source(source),
                page=page + 1 if isinstance(page, int) else None,
            )
        )
    return sources


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_metadata() -> dict[str, Any]:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=REPO_ROOT,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
        return {"commit": commit, "dirty": dirty}
    except Exception as exc:
        return {"commit": None, "dirty": None, "error": f"{type(exc).__name__}: {exc}"}


def _versions() -> dict[str, str | None]:
    packages = [
        "langchain",
        "langchain-core",
        "langchain-groq",
        "langchain-google-genai",
        "faiss-cpu",
        "sentence-transformers",
        "pydantic",
    ]
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _provider_model(provider: str) -> str:
    from app.config.config import get_settings

    settings = get_settings()
    models = {
        "groq": settings.groq_model,
        "gemini": settings.google_model,
    }
    if provider not in models:
        raise ValueError(f"Proveedor no soportado: {provider}")
    return models[provider]


def _ensure_index() -> Path:
    from app.config.config import get_settings

    index_dir = get_settings().persist_path_huggingface
    missing = [name for name in INDEX_FILES if not (index_dir / name).exists()]
    if missing:
        raise FileNotFoundError(
            f"Índice incompleto en {index_dir}: faltan {missing}. "
            "La evaluación no reindexa ni hace scraping."
        )
    return index_dir


def _call_generator_with_retry(
    service: Any,
    question: str,
    *,
    max_attempts: int = 3,
    backoff_seconds: tuple[float, ...] = (2.0, 5.0),
    sleep_fn: Callable[[float], None] = time.sleep,
    jitter_fn: Callable[[float, float], float] = random.uniform,
) -> Any:
    for attempt in range(1, max_attempts + 1):
        try:
            return service.chat(question)
        except Exception as exc:
            if not _is_retryable_error(exc) or attempt >= max_attempts:
                raise
            delay = _compute_retry_delay(exc, attempt, backoff_seconds, jitter_fn)
            sleep_fn(delay)
    raise RuntimeError("Estado inesperado en _call_generator_with_retry")


def _run_case(
    service: Any,
    judge: Any,
    case: GoldenCase,
    exact_criteria: ExactCaseCriteria | None = None,
    *,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> CaseResult:
    try:
        trace = _call_generator_with_retry(service, case.question, sleep_fn=sleep_fn)
    except Exception as exc:
        return CaseResult(
            case_id=case.id,
            answerable=case.answerable,
            error=f"{type(exc).__name__}: {exc}",
        )

    retrieved = retrieved_sources(trace.documents)
    hit = retrieval_hit(case.expected_sources, retrieved) if case.answerable else None
    exact_pass: bool | None = None
    recall: float | None = None
    missing_groups: list[list[str]] = []
    if case.answerable and exact_criteria is not None:
        exact_eval = evaluate_exact_retrieval(trace.context, exact_criteria)
        exact_pass = exact_eval.exact_retrieval_pass
        recall = exact_eval.evidence_recall
        missing_groups = exact_eval.missing_groups

    try:
        verdict = judge_case(judge, case, trace.response, trace.context)
        judge_error = None
    except Exception as exc:
        verdict = None
        judge_error = f"{type(exc).__name__}: {exc}"

    return CaseResult(
        case_id=case.id,
        answerable=case.answerable,
        retrieval_hit=hit,
        exact_retrieval_pass=exact_pass,
        evidence_recall=recall,
        missing_evidence_groups=missing_groups,
        answer=trace.response,
        context=trace.context,
        retrieved=retrieved,
        verdict=verdict,
        judge_error=judge_error,
    )


def _select_cases(golden_cases: list[GoldenCase], case_id: str | None, limit: int | None) -> list[GoldenCase]:
    selected = golden_cases
    if case_id:
        selected = [case for case in selected if case.id == case_id]
        if not selected:
            raise SystemExit(f"No existe el caso: {case_id}")
    if limit is not None:
        selected = selected[:limit]
    if not selected:
        raise SystemExit("No hay casos para ejecutar")
    return selected


def _case_report(case: GoldenCase, result: CaseResult) -> dict[str, Any]:
    report = case.model_dump()
    report.update(
        {
            "retrieved": [source.model_dump() for source in result.retrieved],
            "context": result.context,
            "answer": result.answer,
            "retrieval_hit": result.retrieval_hit,
            "exact_retrieval_pass": result.exact_retrieval_pass,
            "evidence_recall": result.evidence_recall,
            "missing_evidence_groups": result.missing_evidence_groups,
            "verdict": result.verdict.model_dump() if result.verdict else None,
            "error": result.error,
            "judge_error": result.judge_error,
        }
    )
    return report


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.generator == args.judge:
        raise SystemExit("El generador y el juez deben usar proveedores distintos")

    from app.llms.factory import get_chat_model
    from app.embedding_models.huggingface import get_huggingface_embeddings
    from app.services.chat_service import ChatService
    from app.services.data_service import DataIngestionService

    golden = load_golden_set()
    golden_sha256 = _sha256(GOLDEN_SET_PATH)
    exact_criteria_set = load_exact_retrieval_criteria()
    validate_criteria_against_golden_set(exact_criteria_set, golden, golden_sha256)
    criteria_by_id = exact_criteria_set.by_case_id()
    cases = _select_cases(golden.cases, args.case, args.limit)

    generator = get_chat_model(args.generator)
    if generator is None:
        raise SystemExit(f"No se pudo inicializar el generador: {args.generator}")
    judge = build_judge(args.judge)

    index_dir = _ensure_index()
    vector_store = DataIngestionService(get_huggingface_embeddings()).load_vector_store()
    service = ChatService(vector_store, generator)

    started = datetime.now(timezone.utc)
    results = []
    for position, case in enumerate(cases, start=1):
        print(f"[{position}/{len(cases)}] {case.id} {case.question}", file=sys.stderr)
        results.append(
            _run_case(
                service,
                judge,
                case,
                exact_criteria=criteria_by_id.get(case.id),
            )
        )
    finished = datetime.now(timezone.utc)

    summary = compute_summary(results)
    report = {
        "run": {
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "duration_s": round((finished - started).total_seconds(), 3),
            "git": _git_metadata(),
            "index_sha256": {
                name: _sha256(index_dir / name) for name in INDEX_FILES
            },
            "golden_set": {
                "version": golden.version,
                "frozen_at": golden.frozen_at.isoformat(),
                "sha256": golden_sha256,
            },
            "exact_retrieval_criteria": {
                "version": exact_criteria_set.version,
                "normalization_version": exact_criteria_set.normalization_version,
                "sha256": _sha256(DEFAULT_CRITERIA_PATH),
            },
            "generator": {
                "provider": args.generator,
                "model": _provider_model(args.generator),
                "temperature": getattr(generator, "temperature", None),
            },
            "judge": {
                "provider": args.judge,
                "model": _provider_model(args.judge),
                "temperature": JUDGE_TEMPERATURE,
            },
            "versions": _versions(),
            "python": platform.python_version(),
            "limit": args.limit,
            "case": args.case,
        },
        "summary": summary,
        "cases": [_case_report(case, result) for case, result in zip(cases, results)],
    }

    output = Path(args.out) if args.out else DEFAULT_REPORTS_DIR / f"{started:%Y%m%d-%H%M%S}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Reporte: {output}")
    return report


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("debe ser mayor que cero")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evalúa el pipeline RAG con un juez LLM.",
    )
    parser.add_argument("--generator", choices=["groq", "gemini"], default="groq")
    parser.add_argument("--judge", choices=["groq", "gemini"], default="gemini")
    parser.add_argument("--limit", type=_positive_int, default=None)
    parser.add_argument("--case", default=None)
    parser.add_argument("--out", default=None)
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
