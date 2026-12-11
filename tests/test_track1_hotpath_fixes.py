"""Regression tests for Track-1 hot-path and provenance fixes."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from mnemos.config import MnemosConfig, ModuleConfig, SleepConfig, SpreadingConfig
from mnemos.contracts import CaptureEvent
from mnemos.engine import MnemosEngine
from mnemos.judgment import MockJudge
from mnemos.memory_service import LocalMemoryService
from mnemos.retrieval_config import RetrievalConfig
from mnemos.scopes import ScopeContext, ScopeRegistry
from mnemos.types import MemoryChunk
from mnemos.utils.embeddings import SimpleEmbeddingProvider
from mnemos.utils.llm import MockLLMProvider
from mnemos.utils.storage import SQLiteStore


def test_startup_hydration_does_not_call_get_all(tmp_path: Path) -> None:
    path = tmp_path / "bounded.sqlite"
    seed = SQLiteStore(str(path))
    try:
        for i in range(6):
            seed.store(
                MemoryChunk(
                    id=f"c{i}",
                    content=f"fact number {i}",
                    embedding=[1.0, float(i) * 0.1],
                    metadata={"scope": "project", "scope_id": "p1"},
                )
            )
    finally:
        seed.close()

    class CountingStore(SQLiteStore):
        def __init__(self, db_path: str) -> None:
            super().__init__(db_path)
            self.get_all_calls = 0

        def get_all(self) -> list[MemoryChunk]:
            self.get_all_calls += 1
            return super().get_all()

    store = CountingStore(str(path))
    try:
        config = MnemosConfig(
            modules=ModuleConfig(spreading=True),
            spreading=SpreadingConfig(startup_hydration_limit=2, startup_auto_connect=False),
        )
        engine = MnemosEngine(
            config=config,
            embedder=SimpleEmbeddingProvider(dim=2),
            store=store,
        )
        assert store.get_all_calls == 0
        assert len(engine.spreading_activation.get_all_nodes()) == 2
    finally:
        store.close()


@pytest.mark.asyncio
async def test_retrieve_uses_batched_get_many_and_supports_read_only_mode(tmp_path: Path) -> None:
    path = tmp_path / "batch_retrieve.sqlite"

    class TrackingStore(SQLiteStore):
        def __init__(self, db_path: str) -> None:
            super().__init__(db_path)
            self.get_calls = 0
            self.get_many_calls = 0
            self.mark_calls = 0

        def get(self, chunk_id: str) -> MemoryChunk | None:
            self.get_calls += 1
            return super().get(chunk_id)

        def get_many(self, chunk_ids):
            self.get_many_calls += 1
            return super().get_many(chunk_ids)

        def mark_retrieved_many(self, chunk_ids, *, retrieved_at=None) -> int:
            self.mark_calls += 1
            return super().mark_retrieved_many(chunk_ids, retrieved_at=retrieved_at)

    store = TrackingStore(str(path))
    try:
        embedder = SimpleEmbeddingProvider(dim=16)
        for idx, text in enumerate(
            [
                "PostgreSQL backups run nightly on production.",
                "PostgreSQL replication uses streaming WAL archiving.",
                "PostgreSQL schema migrations run before deploy.",
            ]
        ):
            store.store(
                MemoryChunk(
                    id=f"pg-{idx}",
                    content=text,
                    embedding=embedder.embed(text),
                    metadata={"scope": "project", "scope_id": "p1"},
                )
            )

        # Default mode: one mark_retrieved_many + one batched get_many (zero N+1 get()).
        engine = MnemosEngine(
            config=MnemosConfig(retrieval=RetrievalConfig(relevance_floor=0.0)),
            llm=MockLLMProvider(),
            embedder=embedder,
            store=store,
        )
        results = await engine.retrieve(
            "PostgreSQL backups", top_k=3, current_scope="project", scope_id="p1"
        )
        assert len(results) == 3
        assert store.mark_calls == 1
        assert store.get_many_calls == 1
        assert store.get_calls == 0
        assert all(chunk.access_count == 1 for chunk in results)

        # Read-only mode: zero storage writes and zero reload queries.
        ro_results = await engine.retrieve(
            "PostgreSQL backups",
            top_k=3,
            current_scope="project",
            scope_id="p1",
            record_access=False,
        )
        assert len(ro_results) == 3
        assert store.mark_calls == 1
        assert store.get_many_calls == 1
        assert store.get_calls == 0
        assert all(chunk.access_count == 1 for chunk in ro_results)
    finally:
        store.close()


@pytest.mark.asyncio
async def test_source_bound_extraction_preserves_span_provenance_in_fact_metadata(
    tmp_path: Path,
) -> None:
    registry = ScopeRegistry(profiles=["prof"])
    project = registry.register_project(tmp_path, user_profile_id="prof", enabled=True)
    context = ScopeContext(
        user_profile_id="prof",
        project_id=project.id,
        host="manual",
        session_id="sess-1",
    )
    judge = MockJudge(
        {
            "continues:*": 0.05,
            "kind:r0": "continuing_requirement",
            "revises:r0": 0.9,
            "valence": 2.0,
            "arousal": 1.0,
            "complexity": 2.0,
        }
    )
    store = SQLiteStore(str(tmp_path / "provenance.sqlite"))
    try:
        config = MnemosConfig(
            modules=ModuleConfig(sleep=True),
            sleep=SleepConfig(extraction_mode="judged"),
        )
        engine = MnemosEngine(
            config=config,
            llm=MockLLMProvider(),
            embedder=SimpleEmbeddingProvider(dim=16),
            store=store,
            scope_registry=registry,
            require_scope_context=True,
            judge=judge,
        )
        service = LocalMemoryService(engine, registry)
        event_text = "Always store SQLite backups outside the git checkout."
        ack = service.capture(
            CaptureEvent(
                event_id="evt-prov-1",
                context=context,
                scope="project",
                occurred_at=datetime(2026, 12, 10, tzinfo=timezone.utc),
                role="user",
                content=event_text,
                source_kind="manual",
            )
        )
        job = store.get_job(ack["job_id"])
        assert job is not None
        leased = store.claim_jobs(owner="worker", limit=1)
        assert len(leased) == 1
        await service.process_job(leased[0])

        chunks = store.get_all()
        assert len(chunks) == 1
        prov = chunks[0].metadata.get("source_provenance")
        assert isinstance(prov, dict)
        assert prov["source_id"] == ack["event_id"]
        assert prov["source_kind"] == "continuing_requirement"
        assert prov["source_start"] == 0
        assert prov["source_end"] == len(event_text)
        assert prov["revises_existing_requirement"] is True
        assert (
            isinstance(prov["source_content_sha256"], str)
            and len(prov["source_content_sha256"]) == 64
        )
    finally:
        store.close()
