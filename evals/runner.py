from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import subprocess
import sys
import time
from typing import Any, Callable

from dotenv import load_dotenv
from langchain_core.documents import Document

from evals.judge import (
    DEFAULT_ANSWER_RELEVANCE_N,
    JUDGE_TEMPERATURE,
    _compute_retry_delay,
    _is_retryable_error,
    build_judge,
)
from evals.metrics import compute_summary, normalize_source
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
    metrics_data: dict[str, Any] = {
        "context_recall": None,
        "faithfulness": None,
        "answer_relevance": None,
        "abstention": None,
    }
    judge_error: str | None = None
    try:
        evaluated = judge.evaluate_case(case, trace.response, trace.context)
        metrics_data.update(evaluated)
    except Exception as exc:
        judge_error = f"{type(exc).__name__}: {exc}"

    return CaseResult(
        case_id=case.id,
        answerable=case.answerable,
        answer=trace.response,
        context=trace.context,
        retrieved=retrieved,
        context_recall=metrics_data["context_recall"],
        faithfulness=metrics_data["faithfulness"],
        answer_relevance=metrics_data["answer_relevance"],
        abstention=metrics_data["abstention"],
        judge_error=judge_error,
    )


def _select_cases(
    golden_cases: list[GoldenCase],
    case_id: str | None,
    limit: int | None,
) -> list[GoldenCase]:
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
            "context_recall": (
                result.context_recall.model_dump() if result.context_recall else None
            ),
            "faithfulness": (
                result.faithfulness.model_dump() if result.faithfulness else None
            ),
            "answer_relevance": (
                result.answer_relevance.model_dump()
                if result.answer_relevance
                else None
            ),
            "abstention": result.abstention.model_dump() if result.abstention else None,
            "error": result.error,
            "judge_error": result.judge_error,
        }
    )
    return report


def run(args: argparse.Namespace) -> dict[str, Any]:
    if args.generator == args.judge:
        raise SystemExit("El generador y el juez deben usar proveedores distintos")

    from app.embedding_models.huggingface import get_huggingface_embeddings
    from app.llms.factory import get_chat_model
    from app.services.chat_service import ChatService
    from app.services.data_service import DataIngestionService

    golden = load_golden_set()
    golden_sha256 = _sha256(GOLDEN_SET_PATH)
    cases = _select_cases(golden.cases, args.case, args.limit)

    generator = get_chat_model(args.generator)
    if generator is None:
        raise SystemExit(f"No se pudo inicializar el generador: {args.generator}")
    judge, embeddings_model_name = build_judge(
        args.judge,
        args.embeddings,
        n_questions=args.answer_relevance_n,
    )

    index_dir = _ensure_index()
    vector_store = DataIngestionService(
        get_huggingface_embeddings()
    ).load_vector_store()
    service = ChatService(vector_store, generator)

    started = datetime.now(timezone.utc)
    results = []
    for position, case in enumerate(cases, start=1):
        print(f"[{position}/{len(cases)}] {case.id} {case.question}", file=sys.stderr)
        results.append(_run_case(service, judge, case))
        if position < len(cases) and args.sleep > 0:
            time.sleep(args.sleep)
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
            "embeddings": {
                "provider": args.embeddings,
                "model": embeddings_model_name,
            },
            "answer_relevance_n": args.answer_relevance_n,
            "versions": _versions(),
            "python": platform.python_version(),
            "limit": args.limit,
            "case": args.case,
        },
        "summary": summary,
        "cases": [_case_report(case, result) for case, result in zip(cases, results)],
    }

    output = (
        Path(args.out)
        if args.out
        else DEFAULT_REPORTS_DIR / f"{started:%Y%m%d-%H%M%S}.json"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Reporte: {output}")
    return report


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("debe ser mayor que cero")
    return number


def _non_negative_float(value: str) -> float:
    number = float(value)
    if number < 0:
        raise argparse.ArgumentTypeError("no puede ser negativo")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Evalúa el pipeline RAG con Context Recall, Faithfulness, "
            "Answer Relevance y Abstention Accuracy."
        ),
    )
    parser.add_argument("--generator", choices=["groq", "gemini"], default="groq")
    parser.add_argument("--judge", choices=["groq", "gemini"], default="gemini")
    parser.add_argument("--embeddings", choices=["gemini", "hf"], default="gemini")
    parser.add_argument(
        "--answer-relevance-n",
        type=_positive_int,
        default=DEFAULT_ANSWER_RELEVANCE_N,
    )
    parser.add_argument("--sleep", type=_non_negative_float, default=1.0)
    parser.add_argument("--limit", type=_positive_int, default=None)
    parser.add_argument("--case", default=None)
    parser.add_argument("--out", default=None)
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
