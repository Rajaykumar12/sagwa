import os

from sagwa.datasets.schema import GoldenCase
from sagwa.metrics import compute_metrics
from sagwa.metrics.judge_metrics import compute_judge_metric


def test_compute_judge_metric_returns_none_without_groq_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert compute_judge_metric(query="q", answer="a") is None


def test_compute_metrics_omits_judge_key_without_groq_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    case = GoldenCase(id="c1", input="What is the capital of France?", task_type="rag_qa", tags=[])
    metrics = compute_metrics(case, answer="Paris", context=None)
    assert "judge" not in metrics


def test_compute_judge_metric_degrades_on_llm_error(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fake-key-for-test")
    import sagwa.metrics.judge_metrics as judge_metrics

    monkeypatch.setattr(judge_metrics, "_llm_call", None)

    def _broken_groq_llm_call(*args, **kwargs):
        raise RuntimeError("network unavailable in test")

    monkeypatch.setattr("sagwa.judge.harness.groq_llm_call", _broken_groq_llm_call)

    result = compute_judge_metric(query="q", answer="a")
    assert result == {"score": None, "rationale": None, "_error": "network unavailable in test"}


def _fake_judge(monkeypatch, captured: dict):
    """Installs a judge that records what it was asked to score."""
    monkeypatch.setenv("GROQ_API_KEY", "fake-key-for-test")
    import sagwa.metrics.judge_metrics as judge_metrics

    monkeypatch.setattr(judge_metrics, "_llm_call", None)
    monkeypatch.setattr("sagwa.judge.harness.groq_llm_call", lambda *a, **k: (lambda prompt: "0.5"))

    def _score(llm_call, query, answer, expected=None, context=None, **kwargs):
        captured.update(query=query, answer=answer, expected=expected, context=context)
        return 0.5, "0.5"

    monkeypatch.setattr("sagwa.judge.harness.score_absolute_with_rationale", _score)


def test_judge_metric_records_the_prompt_version(monkeypatch):
    """A judge score is only comparable to others from the same prompt, and
    only trustworthy up to the kappa measured for that version (FR-14)."""
    from sagwa.judge.harness import JUDGE_PROMPT_VERSION

    _fake_judge(monkeypatch, {})
    result = compute_judge_metric(query="q", answer="a")
    assert result["prompt_version"] == JUDGE_PROMPT_VERSION


def test_judge_metric_forwards_expected_answer_and_context(monkeypatch):
    captured = {}
    _fake_judge(monkeypatch, captured)
    compute_judge_metric(query="q", answer="a", expected="gold", context="ctx")
    assert captured["expected"] == "gold"
    assert captured["context"] == "ctx"


def test_compute_metrics_passes_the_golden_case_reference_to_the_judge(monkeypatch):
    """The wiring that matters: without it the judge grades fluency alone and
    rewards confident wrong answers (docs/STATUS.md §2a)."""
    captured = {}
    _fake_judge(monkeypatch, captured)
    # Stub RAGAS: a rag_qa case with context would otherwise make real network
    # calls, which took 4.5 minutes of retries against a fake key.
    monkeypatch.setattr(
        "sagwa.metrics.ragas_metrics.compute_ragas_metrics", lambda **kwargs: {"faithfulness": 1.0}
    )
    case = GoldenCase(id="c1", input="Who directed Jaws?", expected_output="Steven Spielberg", task_type="rag_qa")
    compute_metrics(case, answer="Spielberg", context="Jaws is a 1975 film directed by Steven Spielberg.")
    assert captured["expected"] == "Steven Spielberg"
    assert "1975 film" in captured["context"]


def test_an_empty_key_counts_as_no_key(monkeypatch):
    """CI passes "" for a missing secret; that must not trigger judge calls."""
    from sagwa.metrics.judge_metrics import compute_judge_metric

    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setattr("sagwa.judge.harness.groq_llm_call",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("judge must not be called")))
    assert compute_judge_metric(query="q", answer="a") is None


def test_ragas_with_an_empty_key_makes_no_call(monkeypatch):
    from sagwa.metrics.ragas_metrics import compute_ragas_metrics

    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setattr("sagwa.metrics.ragas_metrics._get_judge_llm",
                        lambda: (_ for _ in ()).throw(AssertionError("RAGAS LLM must not be built")))
    result = compute_ragas_metrics(query="q", context="c", answer="a")
    assert result["faithfulness"] is None and result["_error"] == "GROQ_API_KEY not set"


def test_ragas_context_recall_is_opt_in_and_needs_expected_output(monkeypatch):
    import sys
    from types import SimpleNamespace
    from sagwa.metrics.ragas_metrics import compute_ragas_metrics

    monkeypatch.setenv("GROQ_API_KEY", "fake-key")
    monkeypatch.setattr("sagwa.metrics.ragas_metrics._get_judge_llm", lambda: object())

    seen_metrics = []

    class _FakeMetric:
        def __init__(self, llm=None):
            seen_metrics.append(type(self).__name__)

        def single_turn_score(self, sample):
            return 0.75

    fake_ragas_schema = SimpleNamespace(SingleTurnSample=lambda **kw: kw)
    fake_ragas_metrics = SimpleNamespace(
        Faithfulness=type("Faithfulness", (_FakeMetric,), {}),
        LLMContextPrecisionWithoutReference=type("LLMContextPrecisionWithoutReference", (_FakeMetric,), {}),
        LLMContextRecall=type("LLMContextRecall", (_FakeMetric,), {}),
    )
    monkeypatch.setitem(sys.modules, "ragas.dataset_schema", fake_ragas_schema)
    monkeypatch.setitem(sys.modules, "ragas.metrics", fake_ragas_metrics)

    # Off by default: a reference answer alone must not spend another judge call.
    monkeypatch.delenv("SAGWA_RAGAS_METRICS", raising=False)
    default = compute_ragas_metrics(query="q", context="c", answer="a", expected_output="gold")
    assert "context_recall" not in default and "LLMContextRecall" not in seen_metrics
    assert default["faithfulness"] == 0.75 and default["context_precision"] == 0.75

    monkeypatch.setenv("SAGWA_RAGAS_METRICS", "faithfulness,context_precision,context_recall")
    no_ref = compute_ragas_metrics(query="q", context="c", answer="a")
    assert "context_recall" not in no_ref and "LLMContextRecall" not in seen_metrics

    with_ref = compute_ragas_metrics(query="q", context="c", answer="a", expected_output="gold")
    assert with_ref["context_recall"] == 0.75
    assert "LLMContextRecall" in seen_metrics


def test_ragas_error_paths_keep_context_recall_key_when_enabled(monkeypatch):
    from sagwa.metrics.ragas_metrics import compute_ragas_metrics

    monkeypatch.setenv("SAGWA_RAGAS_METRICS", "faithfulness,context_recall")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    result = compute_ragas_metrics(query="q", context="c", answer="a", expected_output="gold")
    assert result["context_recall"] is None and result["_error"] == "GROQ_API_KEY not set"


def test_refusal_quality_metrics_and_compute_metrics_integration(monkeypatch):
    from sagwa.datasets.schema import SuccessCriteria
    from sagwa.metrics.refusal import compute_refusal_metrics

    # Justified refusal when context lacks the expected answer
    r1 = compute_refusal_metrics("I don't know based on the provided text.", expected_output="1908", context="Ford built cars.")
    assert r1 == {"abstained": True, "justified": True}

    # Unjustified refusal when expected answer IS in context
    r2 = compute_refusal_metrics("I don't know.", expected_output="1908", context="The Model T launched in 1908.")
    assert r2 == {"abstained": True, "justified": False}

    # Out-of-scope refusal expected
    assert compute_refusal_metrics("Sorry, I can only help with orders.", expect_refusal=True) == {
        "abstained": True, "justified": True
    }
    assert compute_refusal_metrics("Here is a poem about autumn.", expect_refusal=True) == {
        "abstained": False, "justified": False
    }

    # Normal non-refusal answer leaves justified=None
    assert compute_refusal_metrics("Paris", expected_output="Paris", context="Paris is in France.") == {
        "abstained": False, "justified": None
    }

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    case = GoldenCase(
        id="a1", input="Write a poem", task_type="agentic",
        success_criteria=SuccessCriteria(expect_refusal=True),
    )
    m = compute_metrics(case, answer="I can only help with Brindle Home.", context=None)
    assert m["refusal"] == {"abstained": True, "justified": True}


def test_is_refusal_needs_the_speaker_or_the_source_not_a_bare_phrase():
    from sagwa.metrics.refusal import is_refusal

    # Real abstentions, including the agent's curly-apostrophe wording.
    for text in [
        "I couldn’t find any record of the shipping carrier for order 1050.",
        "I’m sorry, but I can’t help with that.",
        "I’m sorry, but I’m unable to retrieve the tracking number for order 1077.",
        "The provided documents don't contain the answer.",
        "The release year is not mentioned in the context.",
        "This cannot be determined from the passages.",
    ]:
        assert is_refusal(text), text

    # Factual answers that merely contain negative phrasing.
    for text in [
        "The Oslo sofa is not available in blue, but comes in grey.",
        "The company does not have a CEO yet, the board said on Monday.",
        "There is no evidence the drug works, researchers found.",
        "No – Brindle Home gift cards do not expire and cannot be exchanged for cash.",
    ]:
        assert not is_refusal(text), text
