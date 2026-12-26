"""Optional benchmark evidence uses only fixture IDs in query and rank order."""

from __future__ import annotations

import json
import sys
from functools import partial
from pathlib import Path

import pytest

from mnemos import benchmark


@pytest.mark.parametrize("store_type", ["memory", "sqlite"])
@pytest.mark.parametrize("retriever", ["baseline", "engine"])
def test_query_evidence_is_opt_in_and_matches_ranked_results(
    tmp_path: Path, store_type: str, retriever: str
) -> None:
    docs = [
        benchmark.BenchmarkDocument("b", "Backups use PostgreSQL.", (), scope_id="private"),
        benchmark.BenchmarkDocument("a", "Forests contain cedar trees.", (), scope_id="private"),
    ]
    queries = [
        benchmark.BenchmarkQuery("PostgreSQL backups", {"a"}, scope_id="private"),
        benchmark.BenchmarkQuery("cedar trees", {"b", "a"}, scope_id="private"),
        benchmark.BenchmarkQuery("query beyond limit", {"a"}, scope_id="private"),
    ]

    run = partial(
        benchmark.run_retrieval_benchmark,
        store_type=store_type,
        sqlite_path=tmp_path / "evidence.sqlite",
        retriever=retriever,
        top_k=2,
        documents=docs,
        queries=queries,
        query_limit=2,
        engine_relevance_floor=0.0,
    )

    ordinary = run()
    assert "query_evidence" not in ordinary
    report = run(include_query_evidence=True)
    assert report["query_evidence"] == [
        {"relevant_document_ids": ["a"], "returned_document_ids": [["b"], ["a"]]},
        {"relevant_document_ids": ["a", "b"], "returned_document_ids": [["a"], ["b"]]},
    ]
    assert report["mrr"] == ordinary["mrr"] == 0.75
    assert report["recall_at_k"] == ordinary["recall_at_k"] == 1.0


def test_evidence_preserves_duplicate_observations_at_one_rank() -> None:
    report = benchmark.run_retrieval_benchmark(
        store_type="memory",
        retriever="engine",
        top_k=2,
        documents=[
            benchmark.BenchmarkDocument(key, "The database uses PostgreSQL.", ())
            for key in ("first", "second")
        ],
        queries=[benchmark.BenchmarkQuery("PostgreSQL", {"first"})],
        include_query_evidence=True,
    )
    assert report["query_evidence"] == [
        {"relevant_document_ids": ["first"], "returned_document_ids": [["first", "second"]]}
    ]


def test_cli_query_evidence(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        ["mnemos-benchmark", "--stores", "memory", "--query-limit", "1", "--query-evidence"],
    )
    benchmark.main()
    results = json.loads(capsys.readouterr().out)["results"]
    assert {r["retriever"] for r in results} == {"baseline", "engine"}
    assert all(len(r["query_evidence"]) == 1 for r in results)
