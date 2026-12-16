"""Standalone experimental PoC for Issue #17 (RAGAS feasibility spike).

Runs offline replay evaluations over a saved report using RAGAS v0.4.4
(ContextRecall, Faithfulness, AnswerRelevancy) without OpenAI dependencies.
Requires an isolated virtual environment with `ragas` and `instructor[google-genai]`,
intentionally excluded from `requirements-api.txt` and `evals/runner.py`.
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any

from dotenv import load_dotenv
from google import genai
from openai import AsyncOpenAI
from ragas.embeddings import GoogleEmbeddings, HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.llms.base import InstructorBaseRagasLLM
from ragas.metrics.collections import AnswerRelevancy, ContextRecall, Faithfulness

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_REPORT = REPO_ROOT / "evals" / "reports" / "v4-bm25-ensemble-groq-120b.json"
CHUNK_SPLIT_RE = re.compile(r"\n\n(?=\[Fuente (?:interna|externa): )")


class InstrumentedLLM(InstructorBaseRagasLLM):
    """Proxy around InstructorBaseRagasLLM that counts calls, latencies, and retries."""

    def __init__(self, inner: InstructorBaseRagasLLM, max_retries: int = 4, base_backoff: float = 15.0):
        self._inner = inner
        self.max_retries = max_retries
        self.base_backoff = base_backoff
        self.total_calls = 0
        self.retry_count = 0
        self.rate_limit_hits = 0
        self.error_count = 0
        self.call_log: list[dict[str, Any]] = []
        self._current_tag = "init"

    def set_tag(self, tag: str) -> None:
        self._current_tag = tag

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def _is_retryable(self, exc: Exception) -> bool:
        msg = str(exc).lower()
        return any(
            marker in msg
            for marker in ("429", "rate", "resource_exhausted", "quota", "timeout", "503", "502", "500")
        )

    def generate(self, prompt: str, response_model: Any) -> Any:
        return asyncio.get_event_loop().run_until_complete(self.agenerate(prompt, response_model))

    async def agenerate(self, prompt: str, response_model: Any) -> Any:
        last_exc: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            t0 = time.perf_counter()
            self.total_calls += 1
            try:
                res = await self._inner.agenerate(prompt, response_model)
                dt = time.perf_counter() - t0
                self.call_log.append(
                    {
                        "tag": self._current_tag,
                        "model_cls": getattr(response_model, "__name__", str(response_model)),
                        "attempt": attempt,
                        "ok": True,
                        "latency_s": round(dt, 3),
                    }
                )
                return res
            except Exception as exc:
                dt = time.perf_counter() - t0
                last_exc = exc
                msg = str(exc)
                is_rl = "429" in msg or "resource_exhausted" in msg.lower() or "rate" in msg.lower()
                if is_rl:
                    self.rate_limit_hits += 1
                self.call_log.append(
                    {
                        "tag": self._current_tag,
                        "model_cls": getattr(response_model, "__name__", str(response_model)),
                        "attempt": attempt,
                        "ok": False,
                        "rate_limited": is_rl,
                        "error": f"{type(exc).__name__}: {msg[:240]}",
                        "latency_s": round(dt, 3),
                    }
                )
                if not self._is_retryable(exc) or attempt >= self.max_retries:
                    self.error_count += 1
                    raise
                self.retry_count += 1
                match = re.search(r"retry(?:\s+in|\s+after)?\s+(\d+(?:\.\d+)?)\s*s", msg, re.IGNORECASE)
                delay = (float(match.group(1)) + 1.5) if match else (self.base_backoff * attempt)
                delay = min(max(delay, 5.0), 65.0)
                await asyncio.sleep(delay)
        raise last_exc  # pragma: no cover


def build_judge(provider: str) -> tuple[InstrumentedLLM, str, genai.Client | None]:
    if provider == "gemini":
        model_name = os.environ["GOOGLE_MODEL"]
        client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
        raw_llm = llm_factory(model_name, provider="google", client=client, temperature=0.0)
        return InstrumentedLLM(raw_llm), model_name, client
    if provider == "groq":
        model_name = os.environ["GROQ_MODEL"]
        client = AsyncOpenAI(
            api_key=os.environ["GROQ_API_KEY"],
            base_url="https://api.groq.com/openai/v1",
        )
        raw_llm = llm_factory(model_name, provider="openai", client=client, temperature=0.0)
        return InstrumentedLLM(raw_llm), model_name, None
    raise ValueError(f"Unsupported judge: {provider}")


def build_embeddings(kind: str, google_client: genai.Client | None) -> tuple[Any, str]:
    if kind == "hf":
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
        return HuggingFaceEmbeddings(model=model_name), model_name
    if kind == "gemini":
        model_name = "gemini-embedding-001"
        client = google_client or genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
        return GoogleEmbeddings(client=client, model=model_name), model_name
    raise ValueError(f"Unsupported embeddings: {kind}")


def split_context(context: str) -> list[str]:
    stripped = context.strip()
    if not stripped:
        return []
    return [chunk for chunk in CHUNK_SPLIT_RE.split(stripped) if chunk.strip()]


def clean_score(value: float | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    return round(float(value), 6)


async def adapt_spanish(
    llm: InstrumentedLLM,
    cr: ContextRecall,
    fa: Faithfulness,
    ar: AnswerRelevancy,
) -> dict[str, Any]:
    llm.set_tag("adapt_spanish")
    t0 = time.perf_counter()
    calls_before = llm.total_calls
    cr.prompt = await cr.prompt.adapt(target_language="spanish", llm=llm, adapt_instruction=True)
    fa.statement_generator_prompt = await fa.statement_generator_prompt.adapt(
        target_language="spanish", llm=llm, adapt_instruction=True
    )
    fa.nli_statement_prompt = await fa.nli_statement_prompt.adapt(
        target_language="spanish", llm=llm, adapt_instruction=True
    )
    ar.prompt = await ar.prompt.adapt(target_language="spanish", llm=llm, adapt_instruction=True)
    return {
        "llm_calls": llm.total_calls - calls_before,
        "latency_s": round(time.perf_counter() - t0, 3),
        "cr_instruction": getattr(cr.prompt, "instruction", "")[:240],
        "fa_stmt_instruction": getattr(fa.statement_generator_prompt, "instruction", "")[:240],
        "fa_nli_instruction": getattr(fa.nli_statement_prompt, "instruction", "")[:240],
        "ar_instruction": getattr(ar.prompt, "instruction", "")[:240],
    }


async def eval_case(
    case: dict[str, Any],
    llm: InstrumentedLLM,
    cr: ContextRecall,
    fa: Faithfulness,
    ar_metrics: dict[str, AnswerRelevancy],
) -> dict[str, Any]:
    contexts = split_context(case["context"])
    user_input = case["question"]
    reference = case["reference_answer"]
    response = case["answer"]

    scores: dict[str, float | None] = {}
    errors: dict[str, str] = {}
    latencies: dict[str, float] = {}
    calls: dict[str, int] = {}

    async def run_one(name: str, coro: Any) -> None:
        llm.set_tag(f"{case['id']}:{name}")
        c0 = llm.total_calls
        t0 = time.perf_counter()
        try:
            res = await coro
            val = getattr(res, "value", res)
            scores[name] = clean_score(val)
            if scores[name] is None:
                errors[name] = "NaN"
        except Exception as exc:
            scores[name] = None
            errors[name] = f"{type(exc).__name__}: {str(exc)[:240]}"
        latencies[name] = round(time.perf_counter() - t0, 3)
        calls[name] = llm.total_calls - c0

    await run_one("context_recall", cr.ascore(user_input=user_input, retrieved_contexts=contexts, reference=reference))
    await run_one("faithfulness", fa.ascore(user_input=user_input, response=response, retrieved_contexts=contexts))
    for emb_key, ar_metric in ar_metrics.items():
        await run_one(f"answer_relevancy_{emb_key}", ar_metric.ascore(user_input=user_input, response=response))

    return {
        "id": case["id"],
        "category": case["category"],
        "answerable": case["answerable"],
        "chunks_count": len(contexts),
        "manual_verdict": case.get("verdict"),
        "ragas_scores": scores,
        "errors": errors,
        "latencies_s": latencies,
        "llm_calls": calls,
        "total_llm_calls": sum(calls.values()),
    }


async def run_spike(args: argparse.Namespace) -> None:
    load_dotenv(REPO_ROOT / ".env")
    os.environ.pop("OPENAI_API_KEY", None)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    report = json.loads(Path(args.source).read_text(encoding="utf-8"))
    cases = report["cases"]
    if args.cases != "all":
        wanted = {c.strip() for c in args.cases.split(",") if c.strip()}
        cases = [c for c in cases if c["id"] in wanted]
        if not cases:
            raise SystemExit(f"No matching cases for {args.cases}")

    llm, judge_model, google_client = build_judge(args.judge)
    emb_keys = ["hf", "gemini"] if args.embeddings == "both" else [args.embeddings]
    ar_metrics: dict[str, AnswerRelevancy] = {}
    emb_models: dict[str, str] = {}
    for ek in emb_keys:
        emb_obj, emb_name = build_embeddings(ek, google_client)
        emb_models[ek] = emb_name
        ar_metrics[ek] = AnswerRelevancy(llm=llm, embeddings=emb_obj, strictness=3)

    cr = ContextRecall(llm=llm)
    fa = Faithfulness(llm=llm)

    adaptation_info = None
    if args.lang == "es":
        first_key = emb_keys[0]
        adaptation_info = await adapt_spanish(llm, cr, fa, ar_metrics[first_key])
        for ek in emb_keys[1:]:
            ar_metrics[ek].prompt = ar_metrics[first_key].prompt

    started = datetime.now(timezone.utc)
    results = []
    for idx, case in enumerate(cases, start=1):
        print(f"[{idx}/{len(cases)}] Evaluating {case['id']} ({args.judge}, lang={args.lang})...")
        res = await eval_case(case, llm, cr, fa, ar_metrics)
        results.append(res)
        print(f"  -> scores={res['ragas_scores']} calls={res['total_llm_calls']} errors={res['errors']}")
        if idx < len(cases) and args.sleep > 0:
            await asyncio.sleep(args.sleep)
    finished = datetime.now(timezone.utc)

    out_data = {
        "meta": {
            "started_at": started.isoformat(),
            "finished_at": finished.isoformat(),
            "duration_s": round((finished - started).total_seconds(), 3),
            "judge_provider": args.judge,
            "judge_model": judge_model,
            "embeddings": emb_models,
            "lang": args.lang,
            "openai_api_key_set": bool(os.environ.get("OPENAI_API_KEY")),
            "total_llm_calls": llm.total_calls,
            "retry_count": llm.retry_count,
            "rate_limit_hits": llm.rate_limit_hits,
            "error_count": llm.error_count,
            "adaptation": adaptation_info,
        },
        "results": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {out_path} (total_llm_calls={llm.total_calls}, retries={llm.retry_count}, 429s={llm.rate_limit_hits})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Experimental PoC for Issue #17 (RAGAS spike).")
    parser.add_argument("--source", default=str(DEFAULT_SOURCE_REPORT))
    parser.add_argument("--cases", default="CAT-01,WEB-06,OOS-01")
    parser.add_argument("--judge", choices=["gemini", "groq"], default="gemini")
    parser.add_argument("--embeddings", choices=["hf", "gemini", "both"], default="both")
    parser.add_argument("--lang", choices=["en", "es"], default="en")
    parser.add_argument("--sleep", type=float, default=1.0)
    parser.add_argument("--out", required=True)
    asyncio.run(run_spike(parser.parse_args()))


if __name__ == "__main__":
    main()
