from pathlib import PurePosixPath

from evals.models import CaseResult, ExpectedSource


def normalize_source(source: str) -> str:
    value = source.strip().replace("\\", "/")
    if value.lower().startswith(("http://", "https://")):
        return value.rstrip("/")
    return PurePosixPath(value).name


def _source_matches(expected: ExpectedSource, retrieved: ExpectedSource) -> bool:
    if normalize_source(expected.source) != normalize_source(retrieved.source):
        return False
    if expected.page is None:
        return True
    return retrieved.page == expected.page


def retrieval_hit(
    expected_sources: list[ExpectedSource],
    retrieved: list[ExpectedSource],
) -> bool:
    return any(
        _source_matches(expected, candidate)
        for expected in expected_sources
        for candidate in retrieved
    )


def _ratio(numerator: int, denominator: int) -> dict[str, int | float | None]:
    return {
        "numerator": numerator,
        "denominator": denominator,
        "value": numerator / denominator if denominator else None,
    }


def compute_summary(results: list[CaseResult]) -> dict:
    answerable = [result for result in results if result.answerable]
    out_of_scope = [result for result in results if not result.answerable]
    verdicts = [result.verdict for result in answerable]

    correct = sum(1 for verdict in verdicts if verdict and verdict.accuracy == "correct")
    partial_accuracy = sum(1 for verdict in verdicts if verdict and verdict.accuracy == "partial")
    incorrect = sum(1 for verdict in verdicts if verdict and verdict.accuracy == "incorrect")
    supported = sum(1 for verdict in verdicts if verdict and verdict.groundedness == "supported")
    partial_groundedness = sum(
        1 for verdict in verdicts if verdict and verdict.groundedness == "partial"
    )
    unsupported = sum(
        1 for verdict in verdicts if verdict and verdict.groundedness == "unsupported"
    )
    abstained_correct = sum(
        1
        for result in out_of_scope
        if result.verdict
        and result.verdict.abstained
        and result.verdict.accuracy == "correct"
    )
    answerable_abstentions = sum(
        1 for verdict in verdicts if verdict and verdict.abstained
    )
    exact_passes = sum(
        1 for result in answerable if result.exact_retrieval_pass is True
    )
    recall_mean = (
        round(
            sum(result.evidence_recall or 0.0 for result in answerable)
            / len(answerable),
            4,
        )
        if answerable
        else None
    )

    return {
        "retrieval_hit_rate": _ratio(
            sum(1 for result in answerable if result.retrieval_hit),
            len(answerable),
        ),
        "exact_retrieval_pass_rate": _ratio(exact_passes, len(answerable)),
        "evidence_recall": {
            "mean": recall_mean,
            "denominator": len(answerable),
        },
        "accuracy": _ratio(correct, len(answerable)),
        "groundedness": _ratio(supported, len(answerable)),
        "hallucination_rate": _ratio(unsupported, len(answerable)),
        "abstention_accuracy": _ratio(abstained_correct, len(out_of_scope)),
        "answerable_abstentions": answerable_abstentions,
        "partial": {
            "accuracy": partial_accuracy,
            "groundedness": partial_groundedness,
        },
        "judge_errors": sum(1 for result in results if result.judge_error),
        "generation_errors": sum(1 for result in results if result.error),
        "counts": {
            "answerable": len(answerable),
            "out_of_scope": len(out_of_scope),
            "total": len(results),
            "accuracy": {
                "correct": correct,
                "partial": partial_accuracy,
                "incorrect": incorrect,
            },
            "groundedness": {
                "supported": supported,
                "partial": partial_groundedness,
                "unsupported": unsupported,
            },
        },
    }
