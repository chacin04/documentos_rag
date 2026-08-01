
from evaluation.rag_evaluator import EvalReport, load_test_cases


def test_load_test_cases():
    """Test that test cases load correctly"""
    cases = load_test_cases()
    assert len(cases) == 5
    assert all("id" in c for c in cases)
    assert all("question" in c for c in cases)
    assert all("category" in c for c in cases)


def test_eval_report_pass_rate():
    """Test EvalReport pass rate calculation"""
    report = EvalReport(
        total_questions=5,
        passed=3,
        failed=2,
        avg_retrieval_relevance=0.75,
        avg_top_score=0.85,
    )
    assert report.pass_rate == 0.6


def test_eval_report_zero_questions():
    """Test EvalReport with zero questions"""
    report = EvalReport(
        total_questions=0,
        passed=0,
        failed=0,
        avg_retrieval_relevance=0.0,
        avg_top_score=0.0,
    )
    assert report.pass_rate == 0
