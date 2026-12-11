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
async def test_retrieve_uses_batched_get_many_and_supports_read_only_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "batch_retrieve.sqlite"

    class TrackingStore(SQLiteStore):
        def __init__(self, db_path: str) -> None:
            super().__init__(db_path)
            self.get_many_calls = 0
            self.mark_calls = 0

        def get_many(self, chunk_ids):
            self.get_many_calls += 1
            return super().get_many(chunk_ids)

        def mark_retrieved_many(self, chunk_ids, *, retrieved_at=None) -> int:
            self.mark_calls += 1
            return super().mark_retrieved_many(chunk_ids, retrieved_at=retrieved_at)

    get_calls = 0
    original_get = SQLiteStore.get

    def counting_get(self, chunk_id: str) -> MemoryChunk | None:
        nonlocal get_calls
        get_calls += 1
        return original_get(self, chunk_id)

    monkeypatch.setattr(SQLiteStore, "get", counting_get)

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
        assert get_calls == 0
        assert all(chunk.access_count == 1 for chunk in results)

        # Read-only mode: zero storage writes, still validates via one batched get_many.
        ro_results = await engine.retrieve(
            "PostgreSQL backups",
            top_k=3,
            current_scope="project",
            scope_id="p1",
            record_access=False,
        )
        assert len(ro_results) == 3
        assert store.mark_calls == 1
        assert store.get_many_calls == 2
        assert get_calls == 0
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

        # Explicit correction must clear obsolete extractive provenance.
        fact_id = chunks[0].id
        corr_ack = service.capture(
            CaptureEvent(
                event_id="evt-corr-1",
                context=context,
                scope="project",
                occurred_at=datetime(2026, 12, 10, 1, 0, tzinfo=timezone.utc),
                role="user",
                content="Store SQLite backups in /var/backups/mnemos.",
                source_kind="manual",
            ),
            explicit=True,
            correction={"target_fact_id": fact_id, "expected_version": 1},
        )
        assert corr_ack["job_id"]
        corr_leased = store.claim_jobs(owner="worker", limit=1)
        assert len(corr_leased) == 1
        await service.process_job(corr_leased[0])

        corrected = store.get(fact_id)
        assert corrected is not None
        assert corrected.version == 2
        assert "source_provenance" not in corrected.metadata
    finally:
        store.close()


@pytest.mark.asyncio
async def test_read_only_retrieve_still_drops_concurrently_deleted_fact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import mnemos.engine as engine_module

    store = SQLiteStore(str(tmp_path / "ro_delete.sqlite"))
    try:
        embedder = SimpleEmbeddingProvider(dim=16)
        text = "Deploy target uses container orchestration."
        store.store(
            MemoryChunk(
                id="ephemeral",
                content=text,
                embedding=embedder.embed(text),
                metadata={"scope": "project", "scope_id": "p1"},
            )
        )
        engine = MnemosEngine(
            config=MnemosConfig(retrieval=RetrievalConfig(relevance_floor=0.0)),
            llm=MockLLMProvider(),
            embedder=embedder,
            store=store,
        )
        original_pack = engine_module.pack_context

        def delete_during_pack(*args, **kwargs):
            packed = original_pack(*args, **kwargs)
            store.delete("ephemeral")
            return packed

        monkeypatch.setattr(engine_module, "pack_context", delete_during_pack)
        results = await engine.retrieve(
            "container orchestration",
            top_k=1,
            current_scope="project",
            scope_id="p1",
            record_access=False,
        )
        assert results == []
    finally:
        store.close()


@pytest.mark.asyncio
async def test_sqlite_get_many_respects_overridden_get_in_subclass(tmp_path: Path) -> None:
    class RedactingStore(SQLiteStore):
        def get(self, chunk_id: str) -> MemoryChunk | None:
            if chunk_id == "restricted":
                return None
            return super().get(chunk_id)

    store = RedactingStore(str(tmp_path / "redacting.sqlite"))
    try:
        embedder = SimpleEmbeddingProvider(dim=16)
        for cid, text in (
            ("allowed", "Redis caches sessions safely."),
            ("restricted", "Redis caches restricted token."),
        ):
            store.store(
                MemoryChunk(
                    id=cid,
                    content=text,
                    embedding=embedder.embed(text),
                    metadata={"scope": "project", "scope_id": "p1"},
                )
            )
        assert list(store.get_many(["allowed", "restricted"])) == ["allowed"]
        engine = MnemosEngine(
            config=MnemosConfig(retrieval=RetrievalConfig(relevance_floor=0.0)),
            llm=MockLLMProvider(),
            embedder=embedder,
            store=store,
        )
        results = await engine.retrieve(
            "Redis caches", top_k=5, current_scope="project", scope_id="p1"
        )
        assert [chunk.id for chunk in results] == ["allowed"]
    finally:
        store.close()


def test_unmanaged_bounded_hydration_preserves_reciprocal_edges_on_refresh() -> None:
    from mnemos.utils.storage import InMemoryStore

    store = InMemoryStore()
    for cid, vec in (("a", [1.0, 0.0]), ("b", [0.0, 1.0]), ("c", [0.7, 0.7])):
        store.store(
            MemoryChunk(
                id=cid,
                content=f"fact {cid}",
                embedding=vec,
                metadata={"scope": "project", "scope_id": "p1"},
            )
        )
    engine = MnemosEngine(
        config=MnemosConfig(
            modules=ModuleConfig(spreading=True),
            spreading=SpreadingConfig(
                startup_hydration_limit=2,
                startup_auto_connect=True,
                auto_connect_threshold=0.8,
            ),
        ),
        embedder=SimpleEmbeddingProvider(dim=2),
        store=store,
    )
    dup = MemoryChunk(
        id="c_dup",
        content="fact c duplicate",
        embedding=[0.7, 0.7],
        metadata={"scope": "project", "scope_id": "p1"},
    )
    store.store(dup)
    engine.refresh_graph_chunk(dup)
    node_c = engine.spreading_activation.get_node("c")
    node_dup = engine.spreading_activation.get_node("c_dup")
    assert node_c is not None and node_dup is not None
    assert "c_dup" in node_c.neighbors
    assert "c" in node_dup.neighbors


def test_stale_graph_preferences_batch_cannot_certify_corrected_facts(tmp_path: Path) -> None:
    store = SQLiteStore(str(tmp_path / "stale_graph.sqlite"))
    try:
        engine = MnemosEngine(
            config=MnemosConfig(
                modules=ModuleConfig(spreading=True),
                spreading=SpreadingConfig(auto_connect_threshold=0.5, startup_auto_connect=False),
            ),
            embedder=SimpleEmbeddingProvider(dim=2),
            store=store,
        )
        a = MemoryChunk(
            id="a",
            content="alpha",
            embedding=[1.0, 0.0],
            metadata={"scope": "project", "scope_id": "p1"},
        )
        b = MemoryChunk(
            id="b",
            content="beta",
            embedding=[1.0, 0.0],
            metadata={"scope": "project", "scope_id": "p1"},
        )
        store.store(a)
        store.store(b)
        stale_identities = store.graph_snapshot_identities(store.get_all())
        # Concurrent correction changes b's vector to orthogonal before batch commit.
        b_revised = b.reconsolidate("beta orthogonal")
        b_revised.embedding = [0.0, 1.0]
        store.store(b_revised)

        store.replace_graph_preferences_batch(
            {"a": {"b": 1.0}, "b": {"a": 1.0}},
            builder_version=engine.spreading_activation.EDGE_BUILDER_VERSION,
            expected_identities=stale_identities,
        )
        status = store.graph_derivation_status()
        assert status["ready"] is False
        assert store.get_graph_edges() == {}
    finally:
        store.close()


def test_benchmark_gate_rejects_foreign_scope_results_even_with_mrr_lift() -> None:
    from mnemos.benchmark import evaluate_production_replacement_gate

    gate = evaluate_production_replacement_gate(
        [
            {
                "dataset": "cross-project-scope-v1",
                "store_type": "sqlite",
                "baseline": {"mrr": 0.714, "latency_p95_ms": 1.0, "foreign_scope_results": 2},
                "engine": {"mrr": 0.857, "latency_p95_ms": 1.2, "foreign_scope_results": 1},
            }
        ]
    )
    assert gate["passed"] is False
    assert gate["details"][0]["foreign_scope_results"] == 1
    assert gate["details"][0]["passed"] is False


def test_sqlite_get_many_and_mark_retrieved_many_handle_over_1000_ids(tmp_path: Path) -> None:
    store = SQLiteStore(str(tmp_path / "many_ids.sqlite"))
    try:
        ids = [f"chunk-{idx:04d}" for idx in range(1100)]
        for cid in ids[:5]:
            store.store(MemoryChunk(id=cid, content=f"content {cid}"))
        loaded = store.get_many(ids)
        assert set(loaded) == set(ids[:5])
        updated = store.mark_retrieved_many(ids)
        assert updated == 5
        assert store.get_graph_edges(ids) == {}
        assert store.get_graph_preferences(ids) == {}
    finally:
        store.close()


@pytest.mark.asyncio
async def test_sqlite_get_many_respects_overridden_get_even_when_get_many_calls_super(
    tmp_path: Path,
) -> None:
    class RedactingForwardingStore(SQLiteStore):
        def get(self, chunk_id: str) -> MemoryChunk | None:
            if chunk_id == "restricted":
                return None
            return super().get(chunk_id)

        def get_many(self, chunk_ids):
            return super().get_many(chunk_ids)

    store = RedactingForwardingStore(str(tmp_path / "redacting_fwd.sqlite"))
    try:
        embedder = SimpleEmbeddingProvider(dim=16)
        for cid, text in (
            ("allowed", "Redis caches sessions safely."),
            ("restricted", "Redis caches restricted token."),
        ):
            store.store(
                MemoryChunk(
                    id=cid,
                    content=text,
                    embedding=embedder.embed(text),
                    metadata={"scope": "project", "scope_id": "p1"},
                )
            )
        assert list(store.get_many(["allowed", "restricted"])) == ["allowed"]
        engine = MnemosEngine(
            config=MnemosConfig(retrieval=RetrievalConfig(relevance_floor=0.0)),
            llm=MockLLMProvider(),
            embedder=embedder,
            store=store,
        )
        results = await engine.retrieve(
            "Redis caches", top_k=5, current_scope="project", scope_id="p1"
        )
        assert [chunk.id for chunk in results] == ["allowed"]
    finally:
        store.close()


def test_delete_chunk_everywhere_cannot_certify_stale_edges_after_concurrent_correction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = SQLiteStore(str(tmp_path / "delete_race.sqlite"))
    try:
        engine = MnemosEngine(
            config=MnemosConfig(
                modules=ModuleConfig(spreading=True),
                spreading=SpreadingConfig(auto_connect_threshold=0.5, startup_auto_connect=False),
            ),
            embedder=SimpleEmbeddingProvider(dim=2),
            store=store,
        )
        for cid in ("a", "b", "c"):
            chunk = MemoryChunk(
                id=cid,
                content=f"fact {cid}",
                embedding=[1.0, 0.0],
                metadata={"scope": "project", "scope_id": "p1"},
            )
            store.store(chunk)
            engine.refresh_graph_chunk(chunk)

        original_derive = engine.spreading_activation.derive_authoritative_node

        def mutate_b_during_delete(source_id: str, *, deleted_id: str | None = None):
            affected = original_derive(source_id, deleted_id=deleted_id)
            b_now = store.get("b")
            assert b_now is not None
            b_revised = b_now.reconsolidate("fact b orthogonal")
            b_revised.embedding = [0.0, 1.0]
            store.store(b_revised)
            return affected

        monkeypatch.setattr(
            engine.spreading_activation, "derive_authoritative_node", mutate_b_during_delete
        )
        engine._delete_chunk_everywhere("c")
        status = store.graph_derivation_status()
        assert status["ready"] is False
    finally:
        store.close()


def test_replace_graph_neighbors_preserves_primary_error_under_raise_rollback(
    tmp_path: Path,
) -> None:
    import sqlite3

    store = SQLiteStore(str(tmp_path / "raise_rollback.sqlite"))
    try:
        for cid in ("source", "target"):
            store.store(MemoryChunk(id=cid, content=cid, embedding=[1.0, 0.0]))
        store._conn.execute("""CREATE TEMP TRIGGER abort_graph_insert BEFORE INSERT ON memory_edges
               BEGIN SELECT RAISE(ROLLBACK, 'primary rollback failure'); END""")
        store._conn.commit()
        with pytest.raises(sqlite3.IntegrityError, match="primary rollback failure"):
            store.replace_graph_neighbors("source", {"target": 0.9})
    finally:
        store.close()
