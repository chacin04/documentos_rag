import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from app.config import Settings, get_settings
from app.services import embeddings, vector_store

logger = logging.getLogger(__name__)

TEST_CASES_PATH = Path(__file__).parent / "test_cases.json"


@dataclass
class EvalResult:
    question_id: int
    question: str
    category: str
    retrieval_relevance: float
    sources_found: int
    top_score: float
    passed: bool
    details: str


@dataclass
class EvalReport:
    total_questions: int
    passed: int
    failed: int
    avg_retrieval_relevance: float
    avg_top_score: float
    results: list[EvalResult] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total_questions if self.total_questions > 0 else 0


def load_test_cases() -> list[dict]:
    """Load test cases from JSON file"""
    with open(TEST_CASES_PATH) as f:
        return json.load(f)


async def evaluate_retrieval(
    test_cases: list[dict] | None = None,
    settings: Settings | None = None,
) -> EvalReport:
    """Evaluate RAG retrieval quality on test cases"""
    if settings is None:
        settings = get_settings()
    if test_cases is None:
        test_cases = load_test_cases()

    results = []
    for case in test_cases:
        result = await _evaluate_single(case, settings)
        results.append(result)

    passed = sum(1 for r in results if r.passed)
    failed = len(results) - passed

    relevance_scores = [r.retrieval_relevance for r in results if r.retrieval_relevance > 0]
    top_scores = [r.top_score for r in results if r.top_score > 0]

    return EvalReport(
        total_questions=len(results),
        passed=passed,
        failed=failed,
        avg_retrieval_relevance=(
            sum(relevance_scores) / len(relevance_scores) if relevance_scores else 0
        ),
        avg_top_score=sum(top_scores) / len(top_scores) if top_scores else 0,
        results=results,
    )


async def _evaluate_single(test_case: dict, settings: Settings) -> EvalResult:
    """Evaluate a single test case"""
    question = test_case["question"]
    category = test_case.get("category", "unknown")

    try:
        query_embedding = await embeddings.get_query_embedding(question, settings)
        retrieved = vector_store.search(query_embedding, top_k=settings.retrieval_top_k)

        if not retrieved:
            return EvalResult(
                question_id=test_case["id"],
                question=question,
                category=category,
                retrieval_relevance=0.0,
                sources_found=0,
                top_score=0.0,
                passed=False,
                details="No documents retrieved",
            )

        scores = [r.get("score", 0) for r in retrieved]
        avg_relevance = sum(scores) / len(scores)
        top_score = max(scores)

        if category == "unanswerable":
            passed = top_score < 0.7
            details = f"Unanswerable question - top score {top_score:.2f} (should be low)"
        else:
            passed = top_score >= 0.5
            details = f"Top score: {top_score:.2f}, Avg relevance: {avg_relevance:.2f}"

        return EvalResult(
            question_id=test_case["id"],
            question=question,
            category=category,
            retrieval_relevance=round(avg_relevance, 4),
            sources_found=len(retrieved),
            top_score=round(top_score, 4),
            passed=passed,
            details=details,
        )

    except Exception as e:
        logger.error(f"Evaluation error for question {test_case['id']}: {e}")
        return EvalResult(
            question_id=test_case["id"],
            question=question,
            category=category,
            retrieval_relevance=0.0,
            sources_found=0,
            top_score=0.0,
            passed=False,
            details=f"Error: {str(e)}",
        )


def format_report(report: EvalReport) -> str:
    """Format evaluation report as readable string"""
    lines = [
        "=" * 60,
        "RAG EVALUATION REPORT",
        "=" * 60,
        f"Total Questions: {report.total_questions}",
        f"Passed: {report.passed}",
        f"Failed: {report.failed}",
        f"Pass Rate: {report.pass_rate:.1%}",
        f"Avg Retrieval Relevance: {report.avg_retrieval_relevance:.4f}",
        f"Avg Top Score: {report.avg_top_score:.4f}",
        "-" * 60,
        "DETAILED RESULTS:",
        "-" * 60,
    ]

    for r in report.results:
        status = "PASS" if r.passed else "FAIL"
        lines.append(f"[{status}] Q{r.question_id} ({r.category})")
        lines.append(f"  Question: {r.question}")
        lines.append(f"  Sources: {r.sources_found}, Top Score: {r.top_score:.4f}")
        lines.append(f"  Details: {r.details}")
        lines.append("")

    lines.append("=" * 60)
    return "\n".join(lines)


async def run_evaluation():
    """Run full evaluation and print report"""
    report = await evaluate_retrieval()
    print(format_report(report))
    return report
