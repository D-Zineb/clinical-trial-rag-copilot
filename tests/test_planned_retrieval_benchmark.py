"""Offline regression coverage for application planner evaluation."""
import json
from types import SimpleNamespace

import pytest

from clinical_trial_rag_copilot.eval import retrieval_benchmark as benchmark
from clinical_trial_rag_copilot.eval.run import main as run_evaluation
from clinical_trial_rag_copilot.retrieval.query_plan import QueryPlanner, fallback_plan


def test_planned_retriever_uses_application_planner(monkeypatch):
    client = SimpleNamespace(model="test-model")
    store = object()
    monkeypatch.setattr(benchmark, "get_llm_client", lambda: client)
    monkeypatch.setattr(benchmark, "HybridRetriever", lambda **kwargs: SimpleNamespace(**kwargs))
    retriever, metadata = benchmark.build_planned_retriever(store)
    assert retriever.vector_store is store
    assert isinstance(retriever.query_planner, QueryPlanner)
    assert retriever.query_planner.llm is client
    assert metadata["model"] == "test-model"


def test_planned_retriever_rejects_unconfigured_llm(monkeypatch):
    monkeypatch.setattr(benchmark, "get_llm_client", benchmark.LocalClinicalSynthesizer)
    with pytest.raises(ValueError, match="requires a configured cloud LLM"):
        benchmark.build_planned_retriever(object())


@pytest.mark.parametrize("planned", [False, True])
def test_cli_routes_methods_and_preserves_fallback_plans(monkeypatch, tmp_path, planned):
    calls = []
    plan = fallback_plan("trial question", "Simulated failed LLM call")

    class Retriever:
        db = SimpleNamespace(is_connected=True, close=lambda: None)

        def __init__(self, **kwargs):
            self.planned = kwargs.get("planned", False)

        def retrieve(self, query, top_k):
            calls.append(self.planned)
            return SimpleNamespace(fused_ncts=["NCT12345678"], fused_pmids=[],
                                   vector_evidence=[], query_plan=plan)

    store = SimpleNamespace(load=lambda: None, search=lambda *a, **k: [],
                            embedding_provider=SimpleNamespace(model=SimpleNamespace(model_name="test")))
    chunk = SimpleNamespace(doc_id="NCT12345678", text="trial question",
                            model_dump=lambda: {"doc_id": "NCT12345678"})
    monkeypatch.setattr(benchmark, "load_dataset", lambda name: [])
    monkeypatch.setattr(benchmark, "build_all_chunks", lambda *a: [chunk])
    monkeypatch.setattr(benchmark, "get_vector_store", lambda: store)
    monkeypatch.setattr(benchmark, "HybridRetriever", Retriever)

    def build_planned(store):
        assert planned, "Fallback-only evaluation must not initialize a cloud client"
        return Retriever(planned=True), {"model": "test"}

    monkeypatch.setattr(benchmark, "build_planned_retriever", build_planned)
    cases = tmp_path / "cases.jsonl"
    cases.write_text(json.dumps(dict(id="q1", kind="trial", category="lookup",
                                    query="trial question", target_id="NCT12345678")))
    methods = ["hybrid", "hybrid_planned"] if planned else ["hybrid"]
    assert run_evaluation(["--cases", str(cases), "--output-root", str(tmp_path / "runs"),
                           "--gate-method", methods[-1], "--methods", *methods]) == 0
    result_path = next((tmp_path / "runs").glob("*/retrieval_metrics.json"))
    result = json.loads(result_path.read_text())
    assert calls == ([False, True] if planned else [False])
    assert result["planner_configuration"] == ({"model": "test"} if planned else None)
    rows = [r for r in result["per_query"] if r["method"] == methods[-1]]
    assert len(rows) == 4
    assert all(r["query_plan"]["source"] == "fallback" for r in rows)
    assert all("Simulated failed LLM call" in r["query_plan"]["warnings"] for r in rows)
    assert all(r["hit"] == 1 for r in rows)
