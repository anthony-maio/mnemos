"""
mnemos/utils/storage.py — Storage backends for the Mnemos memory system.

Storage backends handle persistence of MemoryChunks. The interface is
intentionally simple and synchronous — async wrappers are used at the
module level where needed.

Backends:
- MemoryStore (abstract): defines the interface
- InMemoryStore: dict-based, cosine similarity search (development default)
- SQLiteStore: persistent storage using Python's built-in sqlite3

The InMemoryStore is analogous to the hippocampus — fast, temporary,
in-process working memory. The SQLiteStore is analogous to neocortical
long-term storage — persistent and restart-safe.

All backends implement the same interface, so you can swap them transparently.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import sqlite3
import struct
import threading
from uuid import uuid4
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, cast

from ..types import (
    CognitiveState,
    EpisodicEvent,
    MemoryChunk,
    ReconsolidationJob,
    RetrievalFeedbackEvent,
)
from ..jobs import DurableJob, FactEvidence, FactRevision, JobStatus
from ..source_review import ReviewResolutionReference, SourceReviewReference
from ..memory_safety import MemoryWriteFirewall
from ..observability import log_event
from ..retrieval import assertion_status
from ..errors import (
    EventIdentityConflict,
    VersionConflict,
    RelatedForgetPreviewIncomplete,
    RelatedForgetPreviewStale,
    RelatedForgetSelectionConflict,
    RelatedForgetSelectionInvalid,
    RelatedForgetSourceSelectionRequired,
)
from .embeddings import cosine_similarity


class ConflictCanonicalCollisionError(ValueError):
    """A conflict proposal tried to relabel an existing non-conflict fact."""


class CorrectionCanonicalCollisionError(RuntimeError):
    """A versioned correction would replace its target with another fact ID."""


def normalize_memory_text(text: str) -> str:
    """Normalize text for exact-dedupe and canonical-key generation."""
    return " ".join(text.strip().lower().split())


def compute_canonical_key(
    content: str,
    scope: str,
    scope_id: str | None,
    user_profile_id: str | None = None,
) -> str:
    """Hash content, scope, and optional profile into a canonical identity.

    Canonical content deliberately preserves case.  Existing callers that omit
    a profile retain the legacy key shape and remain readable.
    """
    normalized = " ".join(content.strip().split())
    scope_token = scope.strip().lower()
    scope_id_token = "" if scope_id is None else scope_id.strip()
    if user_profile_id is None:
        # Preserve the legacy no-profile key format for existing databases.
        payload_text = f"{scope_token}|{scope_id_token.lower()}|{normalized.lower()}"
    else:
        # Profile identities and scope IDs are opaque and case-sensitive.  A
        # structured payload avoids delimiter collisions between identities.
        payload_text = json.dumps(
            [user_profile_id.strip(), scope_token, scope_id_token, normalized],
            ensure_ascii=False,
            separators=(",", ":"),
        )
    payload = payload_text.encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_event_fingerprint(
    *,
    role: str,
    content: str,
    scope: str,
    scope_id: str | None,
    source: str,
    hook_event: str | None,
    occurred_at: datetime | None = None,
    interaction_id: str | None = None,
    user_profile_id: str | None = None,
) -> str:
    normalized = normalize_memory_text(content)
    scope_token = scope.strip().lower()
    scope_id_token = "" if scope_id is None else scope_id.strip().lower()
    source_token = source.strip().lower()
    event_token = "" if hook_event is None else hook_event.strip().lower()
    occurrence_token = ""
    if source_token != "claude_hook":
        if interaction_id is not None:
            occurrence_token = f"id:{interaction_id}"
        elif occurred_at is not None:
            occurrence_token = occurred_at.isoformat()
    if user_profile_id is not None or (
        source_token != "claude_hook" and interaction_id is not None
    ):
        # New identities are opaque. Keep their case and field boundaries;
        # retain the historical format only for callers without these selectors.
        payload = json.dumps(
            [
                user_profile_id,
                role.strip().lower(),
                scope_token,
                scope_id,
                source_token,
                event_token,
                occurrence_token,
                normalized,
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()
    payload = (
        f"{role.strip().lower()}|{scope_token}|{scope_id_token}|"
        f"{source_token}|{event_token}|{occurrence_token}|{normalized}"
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _chunk_scope(chunk: MemoryChunk) -> tuple[str, str | None]:
    scope_raw = chunk.metadata.get("scope")
    scope = str(scope_raw).strip().lower() if isinstance(scope_raw, str) else "global"
    if scope not in {"project", "workspace", "global"}:
        scope = "global"
    if scope == "global":
        return scope, None
    scope_id_raw = chunk.metadata.get("scope_id")
    if isinstance(scope_id_raw, str) and scope_id_raw.strip():
        return scope, scope_id_raw.strip()
    return scope, "default"


def _reject_conflict_canonical_collision(existing: MemoryChunk, incoming: MemoryChunk) -> None:
    if (
        incoming.metadata.get("assertion_status") == "conflict"
        and existing.metadata.get("assertion_status") != "conflict"
    ):
        raise ConflictCanonicalCollisionError(
            "conflict proposal collides with a non-conflict canonical fact"
        )


def _merge_canonical_metadata(existing: MemoryChunk, incoming: MemoryChunk) -> dict[str, Any]:
    metadata = {**existing.metadata, **incoming.metadata}
    if (
        incoming.metadata.get("source") == "captured_passthrough"
        and existing.metadata.get("source") != "captured_passthrough"
    ):
        # Raw repetition cannot replace an accepted assertion's provenance.
        metadata = dict(existing.metadata)
    if "captured_passthrough" in (existing.metadata.get("source"), incoming.metadata.get("source")):
        for key in ("source_event_ids", "source_roles"):
            prior = existing.metadata.get(key, [])
            current = incoming.metadata.get(key, [])
            if isinstance(prior, list) and isinstance(current, list):
                values = prior + current
                if all(isinstance(value, str) for value in values):
                    metadata[key] = list(dict.fromkeys(values))
    return metadata


def _source_identity_key(event: EpisodicEvent) -> str | None:
    """Build a case-sensitive identity for an externally supplied event ID."""
    metadata = event.metadata
    raw_id = metadata.get("source_event_id") or metadata.get("event_id")
    if raw_id is None or not str(raw_id):
        return None
    host = metadata.get("host") or metadata.get("source_host") or event.source
    profile = metadata.get("user_profile_id") or ""
    session = metadata.get("session_id") or ""
    return json.dumps(
        [str(host), str(profile), str(session), str(raw_id)],
        ensure_ascii=False,
        separators=(",", ":"),
    )


class MemoryStore(ABC):
    """
    Abstract base class for memory storage backends.

    All methods are synchronous. For async contexts, run in a thread pool
    using asyncio.get_event_loop().run_in_executor().
    """

    @abstractmethod
    def store(self, chunk: MemoryChunk) -> None:
        """
        Persist a MemoryChunk (insert or overwrite by id).

        Args:
            chunk: The MemoryChunk to store.
        """
        ...

    @abstractmethod
    def retrieve(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filter_fn: Callable[[MemoryChunk], bool] | None = None,
    ) -> list[MemoryChunk]:
        """
        Retrieve the top-k most similar chunks by cosine similarity.

        Args:
            query_embedding: The query vector to search against.
            top_k: Maximum number of results to return.
            filter_fn: Optional predicate; only chunks where filter_fn(chunk) is True
                       are considered.

        Returns:
            List of MemoryChunks sorted by descending similarity, then ascending
            ID for exact ties, up to top_k. Empty query vectors and nonpositive
            limits return no results.
        """
        ...

    @abstractmethod
    def update(self, chunk_id: str, chunk: MemoryChunk) -> bool:
        """
        Update an existing chunk by id.

        Args:
            chunk_id: The ID of the chunk to update.
            chunk: The new chunk data (replaces existing).

        Returns:
            True if a chunk with this id existed and was updated, False otherwise.
        """
        ...

    @abstractmethod
    def delete(self, chunk_id: str) -> bool:
        """
        Delete a chunk by id.

        Args:
            chunk_id: The ID of the chunk to delete.

        Returns:
            True if the chunk existed and was deleted, False otherwise.
        """
        ...

    @abstractmethod
    def get_all(self) -> list[MemoryChunk]:
        """
        Return all stored chunks (unordered).

        Returns:
            List of all MemoryChunks in the store.
        """
        ...

    @abstractmethod
    def get_stats(self) -> dict[str, Any]:
        """
        Return storage statistics.

        Returns:
            Dict with at minimum: 'total_chunks', 'total_bytes' (if applicable).
        """
        ...

    def get(self, chunk_id: str) -> MemoryChunk | None:
        """
        Retrieve a specific chunk by ID.

        Default implementation scans all chunks — backends may override for O(1) lookup.

        Args:
            chunk_id: The ID to look up.

        Returns:
            The MemoryChunk if found, None otherwise.
        """
        for chunk in self.get_all():
            if chunk.id == chunk_id:
                return chunk
        return None

    def get_many(self, chunk_ids: Iterable[str]) -> dict[str, MemoryChunk]:
        """Retrieve multiple chunks by ID in one lookup where supported."""
        results: dict[str, MemoryChunk] = {}
        for chunk_id in chunk_ids:
            if chunk_id in results:
                continue
            chunk = self.get(chunk_id)
            if chunk is not None:
                results[chunk_id] = chunk
        return results

    def list_chunks(
        self,
        *,
        limit: int = 100,
        after_id: str = "",
        filter_fn: Callable[[MemoryChunk], bool] | None = None,
    ) -> list[MemoryChunk]:
        chunks = sorted(self.get_all(), key=lambda chunk: chunk.id)
        return [
            chunk
            for chunk in chunks
            if chunk.id > after_id and (filter_fn is None or filter_fn(chunk))
        ][: max(0, limit)]

    def list_legacy_chunks(self, *, limit: int = 100, after_id: str = "") -> list[MemoryChunk]:
        """List unassigned legacy facts for explicit, read-only review.

        A chunk is legacy only when neither its storage column nor either
        supported metadata spelling declares a profile.  The profile checks
        happen before pagination so profiled facts cannot consume the page.
        """

        def is_unassigned(chunk: MemoryChunk) -> bool:
            profile = chunk.metadata.get("user_profile_id")
            legacy_profile = chunk.metadata.get("profile_id")
            return all(
                value is None or not str(value).strip() for value in (profile, legacy_profile)
            )

        return self.list_chunks(
            limit=limit,
            after_id=after_id,
            filter_fn=is_unassigned,
        )

    def get_graph_edges(self, chunk_ids: list[str] | None = None) -> dict[str, dict[str, float]]:
        """Return persisted graph edges keyed by source chunk ID."""
        return {}

    def get_graph_preferences(
        self, source_ids: list[str] | None = None, *, completed_only: bool = False
    ) -> dict[str, dict[str, float]]:
        """Return persisted directed graph preferences keyed by source ID."""
        return {}

    def replace_graph_preferences(self, source_id: str, preferences: dict[str, float]) -> None:
        """Replace one source's directed top-k graph preferences."""
        return None

    def replace_graph_preferences_batch(
        self,
        updates: dict[str, dict[str, float]],
        *,
        builder_version: str,
        expected_identities: Mapping[str, tuple[int, str]] | None = None,
    ) -> None:
        del builder_version, expected_identities
        for source_id, preferences in updates.items():
            self.replace_graph_preferences(source_id, preferences)

    def graph_derivation_status(self) -> dict[str, Any]:
        return {"ready": True, "pending_count": 0, "cursor": None, "managed_preferences": False}

    def project_graph_edges(self) -> None:
        """Project reciprocal preferences into traversable graph edges."""
        return None

    def replace_graph_neighbors(self, chunk_id: str, neighbors: dict[str, float]) -> None:
        """Replace the outgoing graph-neighbor set for a chunk."""
        return None

    def set_graph_rebuild_cursor(self, cursor: str | None) -> None:
        raise NotImplementedError("This backend does not support durable graph rebuilding")

    def forget_fact(self, fact_id: str, *, expected_version: int) -> bool:
        raise NotImplementedError("This backend does not support durable forget suppression")

    def preview_related_forget(
        self,
        *,
        fact_id: str,
        expected_version: int,
        user_profile_id: str,
        project_id: str,
        limit: int = 100,
    ) -> dict[str, Any]:
        raise NotImplementedError("This storage backend does not support related forget previews")

    def forget_related(
        self,
        *,
        fact_id: str,
        expected_version: int,
        user_profile_id: str,
        project_id: str,
        preview_digest: str,
        selected_fact_ids: list[str],
        selected_source_event_ids: list[str],
        limit: int = 100,
    ) -> dict[str, Any]:
        raise NotImplementedError("This storage backend does not support related forget")

    def store_feedback_event(self, event: RetrievalFeedbackEvent) -> None:
        """Persist one retrieval-feedback event."""
        raise NotImplementedError("This storage backend does not support feedback events.")

    def list_feedback_events(
        self,
        *,
        event_type: str | None = None,
        user_profile_id: str | None = None,
        scope: str | None = None,
        scope_id: str | None = None,
    ) -> list[RetrievalFeedbackEvent]:
        """List stored retrieval-feedback events with optional filters."""
        return []

    def upsert_canonical(self, chunk: MemoryChunk) -> MemoryChunk:
        """Store or merge a chunk using its canonical key when available."""
        self.store(chunk)
        return chunk

    def append_episodic_event(self, event: EpisodicEvent) -> EpisodicEvent:
        """Persist one episodic event, returning the canonical stored record."""
        raise NotImplementedError("This storage backend does not support episodic events.")

    def get_episodic_event(self, event_id: str) -> EpisodicEvent | None:
        for event in self.list_episodic_events():
            if event.id == event_id:
                return event
        return None

    def capture_event_and_job(
        self,
        event: EpisodicEvent,
        job: DurableJob,
        *,
        suppression_source_ids: tuple[str, ...] = (),
    ) -> EpisodicEvent | None:
        """Return None when durable suppression prevents accepting a capture.

        SQLite overrides this non-atomic fallback to enforce suppression in the
        write transaction. Backends implementing durable capture must accept
        verified source aliases and provide the same transactional guarantee.
        """
        stored = self.append_episodic_event(event)
        self.enqueue_job(job)
        return stored

    def list_episodic_events(
        self,
        *,
        status: str | None = None,
        scope: str | None = None,
        scope_id: str | None = None,
        user_profile_id: str | None = None,
        session_id: str | None = None,
        before: datetime | None = None,
        newest_first: bool = False,
        limit: int = 0,
    ) -> list[EpisodicEvent]:
        """List persisted episodic events with optional filters."""
        return []

    def enqueue_job(self, job: DurableJob) -> DurableJob:
        """Queue a durable maintenance job."""
        raise NotImplementedError("This storage backend does not support durable jobs.")

    def get_job(self, job_id: str) -> DurableJob | None:
        return next((job for job in self.list_jobs() if job.id == job_id), None)

    def claim_jobs(
        self,
        *,
        owner: str,
        limit: int = 1,
        lease_seconds: int = 300,
        job_id: str | None = None,
        now: datetime | None = None,
    ) -> list[DurableJob]:
        """Claim available jobs, recovering leases that have expired."""
        raise NotImplementedError("This storage backend does not support durable jobs.")

    def renew_job_lease(
        self,
        job_id: str,
        *,
        owner: str,
        lease_token: str | None,
        lease_seconds: int = 300,
        now: datetime | None = None,
    ) -> bool:
        """Extend a live ownership token without reviving an expired lease."""
        raise NotImplementedError("This storage backend does not support durable jobs.")

    def complete_job(
        self,
        job_id: str,
        *,
        owner: str,
        lease_token: str | None = None,
        result: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> bool:
        raise NotImplementedError("This storage backend does not support durable jobs.")

    def fail_job(
        self,
        job_id: str,
        *,
        owner: str,
        lease_token: str | None = None,
        error: str,
        now: datetime | None = None,
        failure_class: Literal["retry", "provider", "terminal"] = "retry",
    ) -> bool:
        raise NotImplementedError("This storage backend does not support durable jobs.")

    def commit_fact_and_job(
        self,
        job_id: str,
        *,
        owner: str,
        lease_token: str | None = None,
        chunk: MemoryChunk | None = None,
        chunks: list[MemoryChunk] | None = None,
        evidence: list[FactEvidence] | None = None,
        revision: FactRevision | None = None,
        revisions: list[FactRevision] | None = None,
        processed_event_ids: list[str] | None = None,
        expected_source_event: EpisodicEvent | None = None,
        review_references: list[SourceReviewReference] | None = None,
        review_resolution: ReviewResolutionReference | None = None,
        expected_version: int | None = None,
        expected_versions: dict[str, int] | None = None,
        result: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> bool:
        raise NotImplementedError("This storage backend does not support durable jobs.")

    def list_source_reviews(
        self, *, user_profile_id: str, scope: str, scope_id: str | None
    ) -> list[dict[str, Any]]:
        raise NotImplementedError("This storage backend does not support durable reviews.")

    def inspect_source_review(
        self,
        job_id: str,
        candidate_index: int,
        *,
        user_profile_id: str,
        scope: str,
        scope_id: str | None,
        firewall: MemoryWriteFirewall | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError("This storage backend does not support durable reviews.")

    def discard_source_review(
        self,
        job_id: str,
        candidate_index: int,
        *,
        user_profile_id: str,
        scope: str,
        scope_id: str | None,
    ) -> bool:
        raise NotImplementedError("This storage backend does not support durable reviews.")

    def retry_job(self, job_id: str, *, now: datetime | None = None) -> bool:
        raise NotImplementedError("This storage backend does not support durable jobs.")

    def list_jobs(
        self,
        *,
        status: str | None = None,
        limit: int = 0,
        user_profile_id: str | None = None,
        project_id: str | None = None,
        workspace_id: str | None = None,
    ) -> list[DurableJob]:
        raise NotImplementedError("This storage backend does not support durable jobs.")

    def list_fact_evidence(self, fact_id: str) -> list[FactEvidence]:
        raise NotImplementedError("This storage backend does not support fact evidence.")

    def job_summary(
        self,
        *,
        now: datetime,
        user_profile_id: str | None = None,
        project_id: str | None = None,
        workspace_id: str | None = None,
    ) -> dict[str, Any]:
        jobs = self.list_jobs()
        if user_profile_id is not None:
            jobs = [
                job
                for job in jobs
                if job.payload.get("context", {}).get("user_profile_id") == user_profile_id
                and job.payload.get("context", {}).get("project_id") == project_id
                and job.payload.get("context", {}).get("workspace_id") == workspace_id
            ]
        unfinished = [job for job in jobs if job.status != "completed"]
        pending = [job for job in jobs if job.status == "pending"]
        return {
            **{
                status: sum(job.status == status for job in jobs)
                for status in ("pending", "leased", "exhausted", "completed")
            },
            "retry_count": sum(max(0, job.attempt_count - 1) for job in jobs),
            "oldest_unfinished_seconds": max(
                ((now - job.created_at).total_seconds() for job in unfinished), default=0
            ),
            "oldest_pending_seconds": max(
                ((now - job.created_at).total_seconds() for job in pending), default=0
            ),
        }

    def list_fact_revisions(self, fact_id: str) -> list[FactRevision]:
        raise NotImplementedError("This storage backend does not support fact revisions.")

    def record_suppression(
        self,
        *,
        fact_id: str | None = None,
        canonical_key: str | None = None,
        source_event_id: str | None = None,
        reason: str,
    ) -> str:
        raise NotImplementedError("This storage backend does not support suppressions.")

    def is_suppressed(
        self,
        *,
        fact_id: str | None = None,
        canonical_key: str | None = None,
        source_event_id: str | None = None,
    ) -> bool:
        raise NotImplementedError("This storage backend does not support suppressions.")

    def suppression_blocks(
        self,
        *,
        canonical_keys: Iterable[str],
        occurred_at: datetime,
        explicit: bool,
        source_event_id: str | None = None,
    ) -> bool:
        raise NotImplementedError("This storage backend does not support suppressions.")

    def update_episodic_event(
        self,
        event_id: str,
        *,
        status: str,
        error: str | None = None,
    ) -> bool:
        """Update episodic event processing status."""
        return False

    def enqueue_reconsolidation_job(self, job: ReconsolidationJob) -> ReconsolidationJob:
        """Persist or refresh a reconsolidation job for a chunk."""
        raise NotImplementedError("This storage backend does not support reconsolidation jobs.")

    def list_reconsolidation_jobs(
        self,
        *,
        status: str | None = None,
        limit: int = 0,
    ) -> list[ReconsolidationJob]:
        """List durable reconsolidation jobs."""
        return []

    def update_reconsolidation_job(
        self,
        chunk_id: str,
        *,
        status: str,
        error: str | None = None,
    ) -> bool:
        """Update a reconsolidation job's status or failure reason."""
        return False

    def delete_reconsolidation_job(self, chunk_id: str) -> bool:
        """Remove a reconsolidation job after successful processing."""
        return False

    def mark_retrieved(
        self,
        chunk_id: str,
        *,
        retrieved_at: datetime | None = None,
        reconsolidation_due_at: datetime | None = None,
    ) -> bool:
        """Persist retrieval-time maintenance fields such as last_retrieved_at."""
        chunk = self.get(chunk_id)
        if chunk is None:
            return False
        touched_at = retrieved_at or datetime.now(timezone.utc)
        chunk.access_count += 1
        chunk.last_retrieved_at = touched_at
        chunk.reconsolidation_due_at = reconsolidation_due_at
        return self.update(chunk_id, chunk)

    def mark_retrieved_many(
        self, chunk_ids: list[str], *, retrieved_at: datetime | None = None
    ) -> int:
        """Record one retrieval for each distinct selected fact."""
        return sum(
            self.mark_retrieved(chunk_id, retrieved_at=retrieved_at)
            for chunk_id in dict.fromkeys(chunk_ids)
        )

    def rebuild_indexes(
        self,
        *,
        rebuild_fts: bool = True,
        rebuild_vec: bool = True,
    ) -> dict[str, Any]:
        """Explicit maintenance hook for search/vector index rebuilds."""
        return {
            "rebuild_fts": rebuild_fts,
            "rebuild_vec": rebuild_vec,
            "performed": False,
        }

    def clear(self) -> None:
        """Remove all chunks from the store. Used for testing and consolidation."""
        for chunk in list(self.get_all()):
            self.delete(chunk.id)

    def touch(
        self,
        chunk_id: str,
        *,
        access_count: int | None = None,
        updated_at: datetime | None = None,
    ) -> bool:
        """
        Persist an access-count/timestamp bump for a chunk.

        Default implementation falls back to get+update. Backends can override
        this with a more efficient payload/SQL-only mutation path.
        """
        chunk = self.get(chunk_id)
        if chunk is None:
            return False
        chunk.access_count = chunk.access_count + 1 if access_count is None else access_count
        chunk.updated_at = updated_at or datetime.now(timezone.utc)
        return self.update(chunk_id, chunk)


class InMemoryStore(MemoryStore):
    """
    In-memory storage backend using a dict and cosine similarity search.

    Thread-safe via a threading.Lock. Fast for development and testing.
    Data is lost when the process exits — pair with SQLiteStore for persistence.

    The cosine similarity search scans all chunks (O(N)) — suitable for up to
    ~100k chunks. For larger workloads, use a vector database backend.

    Args:
        name: Optional name for this store (used in stats output).
    """

    def __init__(self, name: str = "default") -> None:
        self.name = name
        self._store: dict[str, MemoryChunk] = {}
        self._feedback_events: list[RetrievalFeedbackEvent] = []
        self._episodic_events: dict[str, EpisodicEvent] = {}
        self._reconsolidation_jobs: dict[str, ReconsolidationJob] = {}
        self._lock = threading.Lock()

    def store(self, chunk: MemoryChunk) -> None:
        """Store or overwrite a chunk by ID."""
        with self._lock:
            self._store[chunk.id] = chunk

    def retrieve(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filter_fn: Callable[[MemoryChunk], bool] | None = None,
    ) -> list[MemoryChunk]:
        """
        Retrieve top-k chunks by cosine similarity.

        Chunks without embeddings are scored as 0.0 (unembedded content
        is not searchable but won't cause errors).
        """
        if top_k <= 0 or not query_embedding:
            return []
        with self._lock:
            candidates = list(self._store.values())

        if filter_fn is not None:
            candidates = [c for c in candidates if filter_fn(c)]

        scored: list[tuple[float, MemoryChunk]] = []
        for chunk in candidates:
            if chunk.embedding is not None and len(chunk.embedding) == len(query_embedding):
                sim = cosine_similarity(query_embedding, chunk.embedding)
            else:
                sim = 0.0
            scored.append((sim, chunk))

        scored.sort(key=lambda item: (-item[0], item[1].id))
        return [chunk for _, chunk in scored[:top_k]]

    def update(self, chunk_id: str, chunk: MemoryChunk) -> bool:
        """Update an existing chunk; returns False if not found."""
        with self._lock:
            if chunk_id not in self._store:
                return False
            self._store[chunk_id] = chunk
            return True

    def delete(self, chunk_id: str) -> bool:
        """Delete a chunk by ID; returns False if not found."""
        with self._lock:
            if chunk_id not in self._store:
                return False
            del self._store[chunk_id]
            return True

    def touch(
        self,
        chunk_id: str,
        *,
        access_count: int | None = None,
        updated_at: datetime | None = None,
    ) -> bool:
        """Update access_count and updated_at in-place without replacing the full chunk."""
        with self._lock:
            chunk = self._store.get(chunk_id)
            if chunk is None:
                return False
            chunk.access_count = chunk.access_count + 1 if access_count is None else access_count
            chunk.updated_at = updated_at or datetime.now(timezone.utc)
            return True

    def mark_retrieved(
        self,
        chunk_id: str,
        *,
        retrieved_at: datetime | None = None,
        reconsolidation_due_at: datetime | None = None,
    ) -> bool:
        with self._lock:
            chunk = self._store.get(chunk_id)
            if chunk is None:
                return False
            touched_at = retrieved_at or datetime.now(timezone.utc)
            chunk.access_count += 1
            chunk.last_retrieved_at = touched_at
            chunk.reconsolidation_due_at = reconsolidation_due_at
            return True

    def get(self, chunk_id: str) -> MemoryChunk | None:
        """O(1) lookup by ID."""
        with self._lock:
            return self._store.get(chunk_id)

    def get_all(self) -> list[MemoryChunk]:
        """Return a snapshot of all stored chunks."""
        with self._lock:
            return list(self._store.values())

    def get_stats(self) -> dict[str, Any]:
        """Return basic statistics about the store."""
        with self._lock:
            chunks = list(self._store.values())

        total = len(chunks)
        with_embedding = sum(1 for c in chunks if c.embedding is not None)
        avg_salience = sum(c.salience for c in chunks) / total if total > 0 else 0.0
        avg_access = sum(c.access_count for c in chunks) / total if total > 0 else 0.0

        return {
            "backend": "InMemoryStore",
            "name": self.name,
            "total_chunks": total,
            "chunks_with_embeddings": with_embedding,
            "average_salience": round(avg_salience, 4),
            "average_access_count": round(avg_access, 4),
        }

    def store_feedback_event(self, event: RetrievalFeedbackEvent) -> None:
        with self._lock:
            self._feedback_events.append(event)

    def list_feedback_events(
        self,
        *,
        event_type: str | None = None,
        user_profile_id: str | None = None,
        scope: str | None = None,
        scope_id: str | None = None,
    ) -> list[RetrievalFeedbackEvent]:
        with self._lock:
            events = list(self._feedback_events)

        if user_profile_id is not None:
            events = [event for event in events if event.user_profile_id == user_profile_id]
        if event_type is not None:
            events = [event for event in events if event.event_type == event_type]
        if scope is not None:
            events = [event for event in events if event.scope == scope]
        if scope_id is not None:
            events = [event for event in events if event.scope_id == scope_id]
        return events

    def upsert_canonical(self, chunk: MemoryChunk) -> MemoryChunk:
        scope, scope_id = _chunk_scope(chunk)
        profile = chunk.metadata.get("user_profile_id")
        profile_id = profile.strip() if isinstance(profile, str) and profile.strip() else None
        canonical_key = compute_canonical_key(chunk.content, scope, scope_id, profile_id)
        chunk.canonical_key = canonical_key
        if chunk.last_observed_at is None:
            chunk.last_observed_at = chunk.updated_at
        if chunk.observation_count <= 0:
            chunk.observation_count = 1

        with self._lock:
            existing = next(
                (
                    stored
                    for stored in self._store.values()
                    if stored.canonical_key == canonical_key
                ),
                None,
            )
            if existing is None:
                self._store[chunk.id] = chunk
                return chunk
            _reject_conflict_canonical_collision(existing, chunk)

            merged_duplicate_ids = list(existing.metadata.get("merged_duplicate_ids", []))
            if chunk.id != existing.id and chunk.id not in merged_duplicate_ids:
                merged_duplicate_ids.append(chunk.id)

            existing.metadata = _merge_canonical_metadata(existing, chunk)
            existing.metadata["merged_duplicate_ids"] = merged_duplicate_ids
            existing.content = chunk.content
            existing.embedding = chunk.embedding or existing.embedding
            existing.salience = max(existing.salience, chunk.salience)
            existing.canonical_key = canonical_key
            existing.updated_at = max(existing.updated_at, chunk.updated_at)
            existing.created_at = min(existing.created_at, chunk.created_at)
            existing.last_observed_at = max(
                existing.last_observed_at or existing.updated_at,
                chunk.last_observed_at or chunk.updated_at,
            )
            if chunk.id != existing.id:
                existing.observation_count += max(chunk.observation_count, 1)
            else:
                existing.observation_count = max(
                    existing.observation_count, chunk.observation_count
                )
            if chunk.surprisal_score is not None:
                existing.surprisal_score = chunk.surprisal_score
            if chunk.surprisal_status != "unknown":
                existing.surprisal_status = chunk.surprisal_status
            if chunk.cognitive_state is not None:
                existing.cognitive_state = chunk.cognitive_state
            if chunk.cognitive_state_status != "unknown":
                existing.cognitive_state_status = chunk.cognitive_state_status
            if chunk.last_retrieved_at is not None:
                existing.last_retrieved_at = chunk.last_retrieved_at
            if chunk.reconsolidation_due_at is not None:
                existing.reconsolidation_due_at = chunk.reconsolidation_due_at
            self._store[existing.id] = existing
            return existing

    def append_episodic_event(self, event: EpisodicEvent) -> EpisodicEvent:
        with self._lock:
            source_identity = _source_identity_key(event)
            if source_identity is not None:
                existing_by_source = next(
                    (
                        stored
                        for stored in self._episodic_events.values()
                        if _source_identity_key(stored) == source_identity
                    ),
                    None,
                )
                if existing_by_source is not None:
                    if (
                        existing_by_source.content != event.content
                        or existing_by_source.role != event.role
                        or existing_by_source.scope != event.scope
                        or existing_by_source.scope_id != event.scope_id
                    ):
                        raise EventIdentityConflict(
                            "Source event identity already has a different payload"
                        )
                    return existing_by_source
            existing = self._episodic_events.get(event.event_fingerprint)
            if existing is not None:
                return existing
            self._episodic_events[event.event_fingerprint] = event
            return event

    def get_episodic_event(self, event_id: str) -> EpisodicEvent | None:
        with self._lock:
            return next(
                (event for event in self._episodic_events.values() if event.id == event_id),
                None,
            )

    def list_episodic_events(
        self,
        *,
        status: str | None = None,
        scope: str | None = None,
        scope_id: str | None = None,
        user_profile_id: str | None = None,
        session_id: str | None = None,
        before: datetime | None = None,
        newest_first: bool = False,
        limit: int = 0,
    ) -> list[EpisodicEvent]:
        with self._lock:
            events = list(self._episodic_events.values())

        if status is not None:
            events = [event for event in events if event.status == status]
        if scope is not None:
            events = [event for event in events if event.scope == scope]
        if scope_id is not None:
            events = [event for event in events if event.scope_id == scope_id]
        if user_profile_id is not None:
            events = [
                event
                for event in events
                if event.metadata.get("user_profile_id") == user_profile_id
            ]
        if session_id is not None:
            events = [event for event in events if event.metadata.get("session_id") == session_id]
        if before is not None:
            events = [event for event in events if event.occurred_at < before]
        events.sort(key=lambda event: (event.occurred_at, event.id), reverse=newest_first)
        return events[:limit] if limit > 0 else events

    def update_episodic_event(
        self,
        event_id: str,
        *,
        status: str,
        error: str | None = None,
    ) -> bool:
        with self._lock:
            for fingerprint, event in self._episodic_events.items():
                if event.id != event_id:
                    continue
                self._episodic_events[fingerprint] = event.model_copy(
                    update={"status": status, "error": error}
                )
                return True
        return False

    def enqueue_reconsolidation_job(self, job: ReconsolidationJob) -> ReconsolidationJob:
        with self._lock:
            existing = self._reconsolidation_jobs.get(job.chunk_id)
            if existing is None:
                self._reconsolidation_jobs[job.chunk_id] = job
                return job
            updated = existing.model_copy(
                update={
                    "context": job.context,
                    "status": "pending",
                    "error": None,
                    "queued_at": job.queued_at,
                    "due_at": job.due_at,
                }
            )
            self._reconsolidation_jobs[job.chunk_id] = updated
            return updated

    def list_reconsolidation_jobs(
        self,
        *,
        status: str | None = None,
        limit: int = 0,
    ) -> list[ReconsolidationJob]:
        with self._lock:
            jobs = list(self._reconsolidation_jobs.values())
        if status is not None:
            jobs = [job for job in jobs if job.status == status]
        jobs.sort(key=lambda job: job.queued_at)
        return jobs[:limit] if limit > 0 else jobs

    def update_reconsolidation_job(
        self,
        chunk_id: str,
        *,
        status: str,
        error: str | None = None,
    ) -> bool:
        with self._lock:
            job = self._reconsolidation_jobs.get(chunk_id)
            if job is None:
                return False
            self._reconsolidation_jobs[chunk_id] = job.model_copy(
                update={
                    "status": status,
                    "error": error,
                    "attempt_count": job.attempt_count + 1,
                    "last_attempt_at": datetime.now(timezone.utc),
                }
            )
            return True

    def delete_reconsolidation_job(self, chunk_id: str) -> bool:
        with self._lock:
            if chunk_id not in self._reconsolidation_jobs:
                return False
            del self._reconsolidation_jobs[chunk_id]
            return True

    def clear(self) -> None:
        """Clear all chunks atomically."""
        with self._lock:
            self._store.clear()
            self._episodic_events.clear()
            self._reconsolidation_jobs.clear()


class SQLiteStore(MemoryStore):
    """
    Persistent storage backend using Python's built-in sqlite3 module.

    Embeddings are stored as JSON blobs (list of floats serialized to text).
    CognitiveState is stored as a JSON object. This is deliberately simple
    and portable — no external dependencies required.

    The database schema is automatically created on first use.
    Thread-safe via check_same_thread=False and a threading.Lock.

    Args:
        db_path: Path to the SQLite database file.
            Use ":memory:" for an in-memory SQLite database.
        name: Optional name for this store (used in stats output).
    """

    _CREATE_TABLE_SQL = """
        CREATE TABLE IF NOT EXISTS memory_chunks (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            embedding TEXT,
            metadata TEXT NOT NULL DEFAULT '{}',
            salience REAL NOT NULL DEFAULT 0.5,
            cognitive_state TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            access_count INTEGER NOT NULL DEFAULT 0,
            version INTEGER NOT NULL DEFAULT 1,
            canonical_key TEXT,
            user_profile_id TEXT,
            surprisal_score REAL,
            surprisal_status TEXT NOT NULL DEFAULT 'unknown',
            cognitive_state_status TEXT NOT NULL DEFAULT 'unknown',
            last_observed_at TEXT,
            observation_count INTEGER NOT NULL DEFAULT 1,
            last_retrieved_at TEXT,
            reconsolidation_due_at TEXT
        );
    """

    _CREATE_CHUNK_CANONICAL_INDEX_SQL = """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_memory_chunks_canonical_key
        ON memory_chunks(canonical_key)
        WHERE canonical_key IS NOT NULL;
    """

    _CREATE_META_TABLE_SQL = """
        CREATE TABLE IF NOT EXISTS mnemos_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
    """

    _CREATE_EDGES_TABLE_SQL = """
        CREATE TABLE IF NOT EXISTS memory_edges (
            source_id TEXT NOT NULL,
            target_id TEXT NOT NULL,
            weight REAL NOT NULL,
            edge_type TEXT NOT NULL DEFAULT 'SEMANTIC_SIMILAR',
            updated_at TEXT NOT NULL,
            PRIMARY KEY (source_id, target_id, edge_type),
            FOREIGN KEY (source_id) REFERENCES memory_chunks(id) ON DELETE CASCADE,
            FOREIGN KEY (target_id) REFERENCES memory_chunks(id) ON DELETE CASCADE
        );
    """

    _CREATE_EPISODIC_EVENTS_TABLE_SQL = """
        CREATE TABLE IF NOT EXISTS episodic_events (
            id TEXT PRIMARY KEY,
            event_fingerprint TEXT NOT NULL UNIQUE,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            normalized_content TEXT NOT NULL,
            scope TEXT NOT NULL,
            scope_id TEXT,
            source TEXT NOT NULL,
            hook_event TEXT,
            source_event_id TEXT,
            source_identity_key TEXT,
            user_profile_id TEXT,
            session_id TEXT,
            metadata TEXT NOT NULL DEFAULT '{}',
            status TEXT NOT NULL DEFAULT 'pending',
            error TEXT,
            created_at TEXT NOT NULL,
            occurred_at TEXT NOT NULL
        );
    """

    _CREATE_EPISODIC_EVENTS_STATUS_INDEX_SQL = """
        CREATE INDEX IF NOT EXISTS idx_episodic_events_status
        ON episodic_events(status, scope, scope_id, created_at ASC);
    """

    _CREATE_RECONSOLIDATION_TABLE_SQL = """
        CREATE TABLE IF NOT EXISTS reconsolidation_jobs (
            id TEXT PRIMARY KEY,
            chunk_id TEXT NOT NULL UNIQUE,
            context TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            error TEXT,
            attempt_count INTEGER NOT NULL DEFAULT 0,
            queued_at TEXT NOT NULL,
            due_at TEXT NOT NULL,
            last_attempt_at TEXT,
            FOREIGN KEY (chunk_id) REFERENCES memory_chunks(id) ON DELETE CASCADE
        );
    """

    _CREATE_RECONSOLIDATION_STATUS_INDEX_SQL = """
        CREATE INDEX IF NOT EXISTS idx_reconsolidation_jobs_status
        ON reconsolidation_jobs(status, due_at ASC, queued_at ASC);
    """

    _CREATE_FEEDBACK_TABLE_SQL = """
        CREATE TABLE IF NOT EXISTS retrieval_feedback_events (
            id TEXT PRIMARY KEY,
            event_type TEXT NOT NULL,
            query TEXT NOT NULL,
            scope TEXT NOT NULL,
            scope_id TEXT,
            chunk_ids TEXT NOT NULL DEFAULT '[]',
            notes TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );
    """

    _CREATE_FEEDBACK_TYPE_INDEX_SQL = """
        CREATE INDEX IF NOT EXISTS idx_retrieval_feedback_type
        ON retrieval_feedback_events(event_type, created_at DESC);
    """

    _CREATE_FEEDBACK_SCOPE_INDEX_SQL = """
        CREATE INDEX IF NOT EXISTS idx_retrieval_feedback_scope
        ON retrieval_feedback_events(scope, scope_id, created_at DESC);
    """

    _CREATE_EDGES_SOURCE_INDEX_SQL = """
        CREATE INDEX IF NOT EXISTS idx_memory_edges_source
        ON memory_edges(edge_type, source_id);
    """

    _CREATE_EDGES_TARGET_INDEX_SQL = """
        CREATE INDEX IF NOT EXISTS idx_memory_edges_target
        ON memory_edges(edge_type, target_id);
    """

    _CREATE_DURABLE_JOBS_SQL = """
        CREATE TABLE IF NOT EXISTS memory_jobs (
            id TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            payload TEXT NOT NULL DEFAULT '{}',
            status TEXT NOT NULL DEFAULT 'pending',
            attempt_count INTEGER NOT NULL DEFAULT 0,
            max_attempts INTEGER NOT NULL DEFAULT 5,
            available_at TEXT NOT NULL,
            lease_owner TEXT,
            lease_token TEXT,
            lease_until TEXT,
            last_error TEXT,
            result TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
    """

    _CREATE_FACT_EVIDENCE_SQL = """
        CREATE TABLE IF NOT EXISTS fact_evidence (
            evidence_id TEXT PRIMARY KEY,
            fact_id TEXT NOT NULL,
            source_event_id TEXT,
            excerpt TEXT NOT NULL,
            source_ref TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (fact_id) REFERENCES memory_chunks(id) ON DELETE CASCADE
        );
    """

    _CREATE_FACT_EVIDENCE_LOOKUP_INDEX_SQL = """
        CREATE INDEX IF NOT EXISTS idx_fact_evidence_fact_time
        ON fact_evidence(fact_id, created_at);
    """

    _CREATE_FACT_REVISIONS_SQL = """
        CREATE TABLE IF NOT EXISTS fact_revisions (
            revision_id TEXT PRIMARY KEY,
            fact_id TEXT NOT NULL,
            version INTEGER NOT NULL,
            content TEXT NOT NULL,
            reason TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY (fact_id) REFERENCES memory_chunks(id) ON DELETE CASCADE
        );
    """

    _CREATE_MEMORY_SUPPRESSIONS_SQL = """
        CREATE TABLE IF NOT EXISTS memory_suppressions (
            suppression_id TEXT PRIMARY KEY,
            fact_id TEXT,
            canonical_key TEXT,
            source_event_id TEXT,
            reason TEXT NOT NULL,
            created_at TEXT NOT NULL,
            superseded_at TEXT,
            superseded_by_event_id TEXT
        );
    """

    _CREATE_CHUNK_ACCESS_SQL = """
        CREATE TABLE IF NOT EXISTS memory_chunk_access (
            chunk_id TEXT PRIMARY KEY,
            access_count INTEGER NOT NULL DEFAULT 0,
            last_retrieved_at TEXT,
            reconsolidation_due_at TEXT,
            FOREIGN KEY (chunk_id) REFERENCES memory_chunks(id) ON DELETE CASCADE
        ) WITHOUT ROWID;
    """

    _CREATE_CHUNK_ACCESS_INSERT_TRIGGER_SQL = """
        CREATE TRIGGER IF NOT EXISTS memory_chunk_access_ai
        AFTER INSERT ON memory_chunks
        BEGIN
            INSERT INTO memory_chunk_access
                (chunk_id, access_count, last_retrieved_at, reconsolidation_due_at)
            VALUES
                (new.id, new.access_count, new.last_retrieved_at, new.reconsolidation_due_at);
        END;
    """

    _CREATE_JOB_INDEX_SQL = """
        CREATE INDEX IF NOT EXISTS idx_memory_jobs_available
        ON memory_jobs(status, available_at, lease_until, created_at);
    """

    _CREATE_EPISODIC_SCOPE_INDEX_SQL = """
        CREATE INDEX IF NOT EXISTS idx_episodic_events_scope_time
        ON episodic_events(user_profile_id, session_id, scope, scope_id, occurred_at);
    """

    _CREATE_FTS_SQL = """
        CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts
        USING fts5(content, content='memory_chunks', content_rowid='rowid');
    """

    _CREATE_FTS_INSERT_TRIGGER_SQL = """
        CREATE TRIGGER IF NOT EXISTS memory_chunks_ai
        AFTER INSERT ON memory_chunks
        BEGIN
            INSERT INTO memory_fts(rowid, content) VALUES (new.rowid, new.content);
        END;
    """

    _CREATE_FTS_DELETE_TRIGGER_SQL = """
        CREATE TRIGGER IF NOT EXISTS memory_chunks_ad
        AFTER DELETE ON memory_chunks
        BEGIN
            INSERT INTO memory_fts(memory_fts, rowid, content)
            VALUES ('delete', old.rowid, old.content);
        END;
    """

    _CREATE_FTS_UPDATE_TRIGGER_SQL = """
        CREATE TRIGGER IF NOT EXISTS memory_chunks_au
        AFTER UPDATE OF content ON memory_chunks
        WHEN old.content IS NOT new.content
        BEGIN
            INSERT INTO memory_fts(memory_fts, rowid, content)
            VALUES ('delete', old.rowid, old.content);
            INSERT INTO memory_fts(rowid, content) VALUES (new.rowid, new.content);
        END;
    """

    _SCHEMA_VERSION = "10"
    _CREATE_SCOPE_RANK_INDEX_SQL = """
        CREATE INDEX IF NOT EXISTS idx_memory_chunks_scope_rank ON memory_chunks(
            user_profile_id, json_extract(metadata, '$.scope'),
            json_extract(metadata, '$.scope_id'), json_extract(metadata, '$.workspace_id'),
            json_extract(metadata, '$.source'), id)
    """
    _CHUNK_SELECT_COLUMNS = """
        id, content, embedding, metadata, salience, cognitive_state,
        created_at, updated_at,
        COALESCE((SELECT access_count FROM memory_chunk_access
                  WHERE chunk_id=memory_chunks.id), memory_chunks.access_count) AS access_count,
        version, canonical_key, user_profile_id,
        surprisal_score, surprisal_status, cognitive_state_status, last_observed_at,
        observation_count,
        CASE WHEN EXISTS (SELECT 1 FROM memory_chunk_access
                          WHERE chunk_id=memory_chunks.id)
             THEN (SELECT last_retrieved_at FROM memory_chunk_access
                   WHERE chunk_id=memory_chunks.id)
             ELSE memory_chunks.last_retrieved_at END AS last_retrieved_at,
        CASE WHEN EXISTS (SELECT 1 FROM memory_chunk_access
                          WHERE chunk_id=memory_chunks.id)
             THEN (SELECT reconsolidation_due_at FROM memory_chunk_access
                   WHERE chunk_id=memory_chunks.id)
             ELSE memory_chunks.reconsolidation_due_at END AS reconsolidation_due_at
    """
    _CHUNK_SELECT_COLUMNS_QUALIFIED = """
        memory_chunks.id, memory_chunks.content, memory_chunks.embedding, memory_chunks.metadata,
        memory_chunks.salience, memory_chunks.cognitive_state,
        memory_chunks.created_at, memory_chunks.updated_at,
        COALESCE((SELECT access_count FROM memory_chunk_access
                  WHERE chunk_id=memory_chunks.id), memory_chunks.access_count) AS access_count,
        memory_chunks.version, memory_chunks.canonical_key, memory_chunks.user_profile_id,
        memory_chunks.surprisal_score, memory_chunks.surprisal_status,
        memory_chunks.cognitive_state_status, memory_chunks.last_observed_at,
        memory_chunks.observation_count,
        CASE WHEN EXISTS (SELECT 1 FROM memory_chunk_access
                          WHERE chunk_id=memory_chunks.id)
             THEN (SELECT last_retrieved_at FROM memory_chunk_access
                   WHERE chunk_id=memory_chunks.id)
             ELSE memory_chunks.last_retrieved_at END AS last_retrieved_at,
        CASE WHEN EXISTS (SELECT 1 FROM memory_chunk_access
                          WHERE chunk_id=memory_chunks.id)
             THEN (SELECT reconsolidation_due_at FROM memory_chunk_access
                   WHERE chunk_id=memory_chunks.id)
             ELSE memory_chunks.reconsolidation_due_at END AS reconsolidation_due_at
    """
    _GRAPH_EDGE_TYPE = "SEMANTIC_SIMILAR"
    _GRAPH_PREFERENCE_EDGE_TYPE = "SEMANTIC_PREFERENCE"
    _GRAPH_PREFERENCE_MARKER_KEY = "graph_preference_sources"
    _GRAPH_LEGACY_EDGE_KEY = "graph_legacy_edges"
    _SQLITE_IN_CHUNK_SIZE = 450

    @classmethod
    def _chunk_ids(cls, ids: list[str]) -> Iterator[list[str]]:
        for index in range(0, len(ids), cls._SQLITE_IN_CHUNK_SIZE):
            yield ids[index : index + cls._SQLITE_IN_CHUNK_SIZE]

    _SQLITE_VEC_DIM_KEY = "sqlite_vec_dim"

    def __init__(self, db_path: str = "mnemos_memory.db", name: str = "sqlite") -> None:
        self.db_path = db_path
        self.name = name
        self._lock = threading.RLock()
        self._transaction_active = False
        self._sqlite_vec_enabled = False
        self._sqlite_vec_dim: int | None = None
        self._sqlite_vec_module: Any | None = None
        self.migration_backup: str | None = None
        if str(db_path) != ":memory:":
            from ..service import _protect_private_path

            database_path = Path(db_path)
            if not database_path.exists():
                fd = os.open(database_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
                os.close(fd)
            _protect_private_path(database_path)
        self._conn = sqlite3.connect(
            db_path,
            check_same_thread=False,
        )
        try:
            self._backup_before_migration()
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=FULL;")
            if str(db_path) != ":memory:":
                for suffix in ("-wal", "-shm"):
                    auxiliary = Path(str(db_path) + suffix)
                    if auxiliary.exists():
                        _protect_private_path(auxiliary)
            self._load_sqlite_vec_extension()
            self._initialize_schema()
        except BaseException:
            self._conn.close()
            raise

    def _backup_before_migration(self) -> None:
        tables = {
            row[0]
            for row in self._conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        }
        existing = self._meta_value("schema_version") if "mnemos_meta" in tables else None
        if existing is not None and int(existing) > int(self._SCHEMA_VERSION):
            raise ValueError("Database schema is newer than this Mnemos version")
        if not tables or existing == self._SCHEMA_VERSION or str(self.db_path) == ":memory:":
            return
        from ..service import _protect_private_path

        backup_path = Path(
            str(self.db_path) + f".pre-schema-{self._SCHEMA_VERSION}-{uuid4().hex}.sqlite"
        )
        fd = os.open(backup_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        os.close(fd)
        _protect_private_path(backup_path)
        destination = sqlite3.connect(str(backup_path))
        try:
            self._conn.backup(destination)
            # Reading the schema marker verifies that the snapshot is readable
            # without requiring optional virtual-table extensions on this connection.
            destination.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()
        finally:
            destination.close()
        self.migration_backup = str(backup_path.resolve())

    def bind_embedding_identity(self, identity: dict[str, Any]) -> None:
        """Reject same-dimension model swaps instead of silently mixing vector spaces."""
        encoded = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        with self._lock:
            existing = self._meta_value("embedding_identity")
            if existing is not None and existing != encoded:
                raise ValueError(
                    "Embedding identity changed; build and activate a reindex generation"
                )
            if existing is None:
                count = self._conn.execute(
                    "SELECT COUNT(*) FROM memory_chunks WHERE embedding IS NOT NULL"
                ).fetchone()[0]
                if count:
                    raise ValueError(
                        "Existing embeddings have no verified identity; explicit reindex is required"
                    )
                self._conn.execute(
                    "INSERT INTO mnemos_meta(key,value) VALUES ('embedding_identity',?)", (encoded,)
                )
                self._conn.commit()

    def bind_graph_contract(self, contract: dict[str, Any]) -> None:
        """Invalidate incompatible derived edges and resume rebuilding in bounded batches."""
        with self._lock:
            encoded = json.dumps(
                {**contract, "embedding_identity": self._meta_value("embedding_identity")},
                sort_keys=True,
                separators=(",", ":"),
            )
            if self._meta_value("graph_contract") == encoded:
                status = self.graph_derivation_status()
                if status.get("ready") is True:
                    return
                if self._meta_value("graph_rebuild_after") is None:
                    self._conn.execute(
                        "INSERT INTO mnemos_meta(key,value) VALUES ('graph_rebuild_after','') "
                        "ON CONFLICT(key) DO UPDATE SET value=''"
                    )
                self._conn.commit()
                return
            self._conn.execute("DELETE FROM memory_edges")
            self._conn.executemany(
                "INSERT INTO mnemos_meta(key,value) VALUES (?,?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                [
                    ("graph_contract", encoded),
                    ("graph_rebuild_after", ""),
                    (self._GRAPH_LEGACY_EDGE_KEY, "0"),
                    (
                        self._GRAPH_PREFERENCE_MARKER_KEY,
                        json.dumps(
                            {
                                "version": contract.get("edge_builder_version"),
                                "sources": [],
                            },
                            sort_keys=True,
                        ),
                    ),
                ],
            )
            self._conn.commit()

    def graph_rebuild_cursor(self) -> str | None:
        with self._lock:
            return self._meta_value("graph_rebuild_after")

    def set_graph_rebuild_cursor(self, cursor: str | None) -> None:
        with self._lock:
            if cursor is None:
                self._conn.execute("DELETE FROM mnemos_meta WHERE key='graph_rebuild_after'")
            else:
                self._conn.execute(
                    "INSERT INTO mnemos_meta(key,value) VALUES ('graph_rebuild_after',?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (cursor,),
                )
            self._conn.commit()

    def _load_sqlite_vec_extension(self) -> None:
        try:
            import sqlite_vec
        except ImportError:
            return

        enable_extension = getattr(self._conn, "enable_load_extension", None)
        if not callable(enable_extension):
            return

        try:
            enable_extension(True)
            sqlite_vec.load(self._conn)
            enable_extension(False)
        except Exception:
            try:
                enable_extension(False)
            except Exception:
                pass
            return

        self._sqlite_vec_enabled = True
        self._sqlite_vec_module = sqlite_vec

    def _ensure_column(self, table: str, column: str, definition: str) -> None:
        columns = {
            str(row[1]) for row in self._conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in columns:
            self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def _ensure_chunk_columns(self) -> None:
        self._ensure_column("memory_chunks", "canonical_key", "TEXT")
        self._ensure_column("memory_chunks", "surprisal_score", "REAL")
        self._ensure_column(
            "memory_chunks",
            "surprisal_status",
            "TEXT NOT NULL DEFAULT 'unknown'",
        )
        self._ensure_column(
            "memory_chunks",
            "cognitive_state_status",
            "TEXT NOT NULL DEFAULT 'unknown'",
        )
        self._ensure_column("memory_chunks", "last_observed_at", "TEXT")
        self._ensure_column(
            "memory_chunks",
            "observation_count",
            "INTEGER NOT NULL DEFAULT 1",
        )
        self._ensure_column("memory_chunks", "last_retrieved_at", "TEXT")
        self._ensure_column("memory_chunks", "reconsolidation_due_at", "TEXT")

    def _apply_migrations(self) -> None:
        """Apply additive numbered migrations without rewriting existing data."""
        self._ensure_column("memory_chunks", "user_profile_id", "TEXT")
        self._ensure_column("retrieval_feedback_events", "user_profile_id", "TEXT")
        self._ensure_column("episodic_events", "source_event_id", "TEXT")
        self._ensure_column("episodic_events", "source_identity_key", "TEXT")
        self._ensure_column("episodic_events", "user_profile_id", "TEXT")
        self._ensure_column("episodic_events", "session_id", "TEXT")
        self._conn.execute("""UPDATE episodic_events
               SET source_identity_key = source || '|' || COALESCE(user_profile_id, '') || '|'
                   || COALESCE(session_id, '') || '|' || source_event_id
               WHERE source_event_id IS NOT NULL AND source_identity_key IS NULL""")
        self._conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_episodic_source_event "
            "ON episodic_events(source_identity_key) WHERE source_identity_key IS NOT NULL"
        )
        self._conn.execute(self._CREATE_DURABLE_JOBS_SQL)
        self._ensure_column("memory_jobs", "lease_token", "TEXT")
        self._ensure_column("memory_jobs", "provider_failures", "INTEGER NOT NULL DEFAULT 0")
        self._conn.execute(self._CREATE_FACT_EVIDENCE_SQL)
        self._conn.execute(self._CREATE_FACT_EVIDENCE_LOOKUP_INDEX_SQL)
        self._conn.execute(self._CREATE_FACT_REVISIONS_SQL)
        self._conn.execute(self._CREATE_MEMORY_SUPPRESSIONS_SQL)
        self._ensure_column("memory_suppressions", "superseded_at", "TEXT")
        self._ensure_column("memory_suppressions", "superseded_by_event_id", "TEXT")
        self._conn.execute("""CREATE TABLE IF NOT EXISTS source_review_records (
            job_id TEXT NOT NULL,
            candidate_index INTEGER NOT NULL,
            source_event_id TEXT NOT NULL,
            target_fact_id TEXT,
            user_profile_id TEXT NOT NULL,
            scope TEXT NOT NULL,
            scope_id TEXT,
            reference TEXT NOT NULL,
            state TEXT NOT NULL DEFAULT 'open',
            resolved_fact_id TEXT,
            resolved_version INTEGER,
            resolution_event_id TEXT,
            resolved_at TEXT,
            PRIMARY KEY (job_id, candidate_index),
            FOREIGN KEY (job_id) REFERENCES memory_jobs(id) ON DELETE CASCADE
        )""")
        self._ensure_column("source_review_records", "resolved_fact_id", "TEXT")
        self._ensure_column("source_review_records", "resolved_version", "INTEGER")
        self._ensure_column("source_review_records", "resolution_event_id", "TEXT")
        self._ensure_column("source_review_records", "resolved_at", "TEXT")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_review_source "
            "ON source_review_records(source_event_id, state)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_review_target "
            "ON source_review_records(target_fact_id, state)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_review_scope "
            "ON source_review_records(user_profile_id, scope, scope_id)"
        )
        self._conn.execute("DROP TRIGGER IF EXISTS review_source_deleted")
        self._conn.execute("DROP TRIGGER IF EXISTS review_target_deleted")
        self._conn.execute("DROP TRIGGER IF EXISTS review_source_suppressed")
        # Deletion alone only invalidates open reviews: retention prunes the
        # sources of resolved and discarded reviews, and must not rewrite those
        # outcomes. Forgetting a source also records a suppression, which the
        # suppression trigger below applies to resolved reviews.
        self._conn.execute("""CREATE TRIGGER IF NOT EXISTS review_source_deleted
            AFTER DELETE ON episodic_events BEGIN
            UPDATE source_review_records SET state='invalidated_source'
            WHERE source_event_id=OLD.id AND state='open'; END""")
        self._conn.execute("""CREATE TRIGGER IF NOT EXISTS review_target_deleted
            AFTER DELETE ON memory_chunks BEGIN
            UPDATE source_review_records SET state='invalidated_target'
            WHERE (target_fact_id=OLD.id OR resolved_fact_id=OLD.id)
              AND state IN ('open', 'resolved'); END""")
        self._conn.execute("""CREATE TRIGGER IF NOT EXISTS review_source_suppressed
            AFTER INSERT ON memory_suppressions BEGIN
            UPDATE source_review_records SET state='invalidated_source'
            WHERE (source_event_id=NEW.source_event_id OR resolution_event_id=NEW.source_event_id)
              AND state IN ('open', 'resolved', 'invalidated_target');
            UPDATE source_review_records SET state='invalidated_target'
            WHERE (target_fact_id=NEW.fact_id OR resolved_fact_id=NEW.fact_id)
              AND state IN ('open', 'resolved'); END""")
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_suppressions_fact_id "
            "ON memory_suppressions(fact_id, reason) WHERE fact_id IS NOT NULL"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_suppressions_key "
            "ON memory_suppressions(canonical_key) WHERE canonical_key IS NOT NULL"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_memory_suppressions_source "
            "ON memory_suppressions(source_event_id) WHERE source_event_id IS NOT NULL"
        )
        self._conn.execute(self._CREATE_CHUNK_ACCESS_SQL)
        if self._meta_value("migration_8") != "applied":
            self._conn.execute("""INSERT OR IGNORE INTO memory_chunk_access
                   (chunk_id, access_count, last_retrieved_at, reconsolidation_due_at)
                   SELECT id, access_count, last_retrieved_at, reconsolidation_due_at
                   FROM memory_chunks""")
            self._conn.execute(
                "INSERT INTO mnemos_meta(key, value) VALUES ('migration_8', 'applied') "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value"
            )
        self._conn.execute(self._CREATE_CHUNK_ACCESS_INSERT_TRIGGER_SQL)
        self._conn.execute(self._CREATE_JOB_INDEX_SQL)
        self._conn.execute(self._CREATE_EPISODIC_SCOPE_INDEX_SQL)
        self._conn.execute(
            "INSERT INTO mnemos_meta(key, value) VALUES ('migration_4', 'applied') "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value"
        )
        self._conn.execute("""CREATE INDEX IF NOT EXISTS idx_memory_chunks_scope
            ON memory_chunks(user_profile_id, json_extract(metadata, '$.scope'),
                             json_extract(metadata, '$.scope_id'))""")
        # Keep scope, membership and source-view predicates in the ranking index.
        # SQLite maintains expression values atomically with the authoritative
        # chunk, including writes from an already-open or older client.
        self._conn.execute(self._CREATE_SCOPE_RANK_INDEX_SQL)
        self._conn.execute(
            "INSERT OR IGNORE INTO mnemos_meta(key, value) VALUES ('migration_5', 'applied')"
        )

    def _initialize_schema(self) -> None:
        if self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='mnemos_meta'"
        ).fetchone():
            existing = self._meta_value("schema_version")
            if existing is not None and int(existing) > int(self._SCHEMA_VERSION):
                self._conn.close()
                raise ValueError("Database schema is newer than this Mnemos version")
        self._conn.execute("BEGIN")
        try:
            self._initialize_schema_in_transaction()
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise

    def _initialize_schema_in_transaction(self) -> None:
        self._conn.execute(self._CREATE_TABLE_SQL)
        self._ensure_chunk_columns()
        self._conn.execute(self._CREATE_CHUNK_CANONICAL_INDEX_SQL)
        self._conn.execute(self._CREATE_META_TABLE_SQL)
        self._conn.execute(self._CREATE_EDGES_TABLE_SQL)
        self._conn.execute(self._CREATE_EDGES_SOURCE_INDEX_SQL)
        self._conn.execute(self._CREATE_EDGES_TARGET_INDEX_SQL)
        self._conn.execute(self._CREATE_FEEDBACK_TABLE_SQL)
        self._conn.execute(self._CREATE_FEEDBACK_TYPE_INDEX_SQL)
        self._conn.execute(self._CREATE_FEEDBACK_SCOPE_INDEX_SQL)
        self._conn.execute(self._CREATE_EPISODIC_EVENTS_TABLE_SQL)
        self._conn.execute(self._CREATE_EPISODIC_EVENTS_STATUS_INDEX_SQL)
        self._conn.execute(self._CREATE_RECONSOLIDATION_TABLE_SQL)
        self._conn.execute(self._CREATE_RECONSOLIDATION_STATUS_INDEX_SQL)
        self._conn.execute(self._CREATE_FTS_SQL)
        self._conn.execute(self._CREATE_FTS_INSERT_TRIGGER_SQL)
        self._conn.execute(self._CREATE_FTS_DELETE_TRIGGER_SQL)
        # Replace the legacy trigger so access metadata does not reindex unchanged text.
        self._conn.execute("DROP TRIGGER IF EXISTS memory_chunks_au")
        self._conn.execute(self._CREATE_FTS_UPDATE_TRIGGER_SQL)
        self._apply_migrations()
        # A regular table gives scoped exact cosine queries inexpensive primary
        # key lookups. vec0 point reads repeatedly decode internal vector blocks.
        # This is derived data; the JSON vectors remain the portable authority.
        vector_values_existed = self._conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_vector_values'"
        ).fetchone()
        self._conn.execute("""CREATE TABLE IF NOT EXISTS memory_vector_values (
            rowid INTEGER PRIMARY KEY, embedding BLOB NOT NULL, dimension INTEGER NOT NULL
        )""")
        self._conn.execute("""CREATE TRIGGER IF NOT EXISTS memory_vector_values_delete
            AFTER DELETE ON memory_chunks BEGIN
                DELETE FROM memory_vector_values WHERE rowid=OLD.rowid;
            END""")
        if not vector_values_existed:
            self._rebuild_vector_values()
        self._conn.execute(
            """
            INSERT INTO mnemos_meta(key, value)
            VALUES ('schema_version', ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (self._SCHEMA_VERSION,),
        )
        if self._fts_needs_rebuild():
            self._conn.execute("INSERT INTO memory_fts(memory_fts) VALUES ('rebuild');")
        if self._sqlite_vec_enabled:
            existing_dim = self._meta_value(self._SQLITE_VEC_DIM_KEY)
            if existing_dim not in (None, ""):
                self._sqlite_vec_dim = int(str(existing_dim))
            elif self._vec_table_exists():
                sample = self._conn.execute(
                    "SELECT rowid FROM memory_vec ORDER BY rowid LIMIT 1"
                ).fetchone()
                if sample is not None:
                    self._sqlite_vec_dim = None
            else:
                first_embedding = self._conn.execute(
                    "SELECT embedding FROM memory_chunks WHERE embedding IS NOT NULL LIMIT 1"
                ).fetchone()
                if first_embedding is not None and first_embedding[0]:
                    embedding = json.loads(first_embedding[0])
                    if isinstance(embedding, list) and embedding:
                        self._sqlite_vec_dim = len(embedding)
            if self._sqlite_vec_dim is not None:
                self._ensure_vec_table(self._sqlite_vec_dim)

    def _fts_needs_rebuild(self) -> bool:
        chunk_count = self._conn.execute("SELECT COUNT(*) FROM memory_chunks").fetchone()[0]
        if chunk_count == 0:
            return False
        try:
            fts_count = self._conn.execute("SELECT COUNT(*) FROM memory_fts").fetchone()[0]
        except sqlite3.DatabaseError:
            return True
        return int(fts_count) != int(chunk_count)

    def _meta_value(self, key: str) -> str | None:
        row = self._conn.execute("SELECT value FROM mnemos_meta WHERE key = ?", (key,)).fetchone()
        return None if row is None else str(row[0])

    def _vec_table_exists(self) -> bool:
        return bool(
            self._conn.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'memory_vec'"
            ).fetchone()[0]
        )

    def _ensure_vec_table(self, dim: int) -> None:
        if not self._sqlite_vec_enabled:
            return
        if dim <= 0:
            raise ValueError("sqlite-vec dimension must be positive.")
        if self._sqlite_vec_dim is not None and self._sqlite_vec_dim != dim:
            raise ValueError(
                f"SQLite vector dimension mismatch: existing={self._sqlite_vec_dim}, attempted={dim}"
            )

        self._conn.execute(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS memory_vec USING vec0(embedding float[{dim}])"
        )
        self._conn.execute(
            """
            INSERT INTO mnemos_meta(key, value)
            VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (self._SQLITE_VEC_DIM_KEY, str(dim)),
        )
        self._sqlite_vec_dim = dim

    def _serialize_vec(self, embedding: list[float]) -> Any:
        if not self._sqlite_vec_enabled or self._sqlite_vec_module is None:
            raise RuntimeError("sqlite-vec is not enabled")
        return self._sqlite_vec_module.serialize_float32(embedding)

    def _rebuild_vec_index(self) -> None:
        self._rebuild_vector_values()
        if (
            not self._sqlite_vec_enabled
            or self._sqlite_vec_dim is None
            or not self._vec_table_exists()
        ):
            return

        self._conn.execute("DELETE FROM memory_vec")
        rows = self._conn.execute(
            "SELECT rowid, embedding FROM memory_chunks WHERE embedding IS NOT NULL"
        ).fetchall()
        payload = []
        for rowid, embedding_json in rows:
            if not embedding_json:
                continue
            embedding = json.loads(embedding_json)
            if not isinstance(embedding, list) or len(embedding) != self._sqlite_vec_dim:
                continue
            payload.append((int(rowid), self._serialize_vec([float(x) for x in embedding])))
        if payload:
            self._conn.executemany(
                "INSERT INTO memory_vec(rowid, embedding) VALUES (?, ?)",
                payload,
            )

    def _rebuild_vector_values(self) -> None:
        """Rebuild the portable binary cache inside the caller's transaction."""
        self._conn.execute("DELETE FROM memory_vector_values")
        rows = self._conn.execute(
            "SELECT rowid, embedding FROM memory_chunks WHERE embedding IS NOT NULL"
        )
        while batch := rows.fetchmany(100):
            payload = []
            for rowid, raw in batch:
                embedding = json.loads(raw)
                if isinstance(embedding, list) and embedding:
                    payload.append(
                        (int(rowid), struct.pack(f"<{len(embedding)}f", *embedding), len(embedding))
                    )
            self._conn.executemany(
                "INSERT INTO memory_vector_values(rowid, embedding, dimension) VALUES (?, ?, ?)",
                payload,
            )

    def _sync_vec_row(self, chunk_id: str, embedding: list[float] | None) -> None:
        row = self._conn.execute(
            "SELECT rowid FROM memory_chunks WHERE id = ?",
            (chunk_id,),
        ).fetchone()
        if row is None:
            return
        rowid = int(row[0])

        self._conn.execute("DELETE FROM memory_vector_values WHERE rowid=?", (rowid,))
        if embedding:
            self._conn.execute(
                "INSERT INTO memory_vector_values(rowid, embedding, dimension) VALUES (?, ?, ?)",
                (rowid, struct.pack(f"<{len(embedding)}f", *embedding), len(embedding)),
            )
        if not self._sqlite_vec_enabled:
            return

        if self._vec_table_exists():
            self._conn.execute("DELETE FROM memory_vec WHERE rowid = ?", (rowid,))

        if embedding is None:
            return

        dim = len(embedding)
        self._ensure_vec_table(dim)
        self._conn.execute(
            "INSERT INTO memory_vec(rowid, embedding) VALUES (?, ?)",
            (rowid, self._serialize_vec(embedding)),
        )

    @staticmethod
    def _parse_dt(value: str | None) -> datetime | None:
        if value in (None, ""):
            return None
        timestamp = str(value)
        if timestamp.endswith("Z"):
            timestamp = timestamp[:-1] + "+00:00"
        dt = datetime.fromisoformat(timestamp)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt

    def _chunk_to_row(self, chunk: MemoryChunk) -> tuple[Any, ...]:
        """Serialize a MemoryChunk to a database row tuple."""
        embedding_json = json.dumps(chunk.embedding) if chunk.embedding is not None else None
        cognitive_state_json = (
            chunk.cognitive_state.model_dump_json() if chunk.cognitive_state is not None else None
        )
        return (
            chunk.id,
            chunk.content,
            embedding_json,
            json.dumps(chunk.metadata),
            chunk.salience,
            cognitive_state_json,
            chunk.created_at.isoformat(),
            chunk.updated_at.isoformat(),
            chunk.access_count,
            chunk.version,
            chunk.canonical_key,
            (
                str(chunk.metadata.get("user_profile_id"))
                if chunk.metadata.get("user_profile_id") not in (None, "")
                else None
            ),
            chunk.surprisal_score,
            chunk.surprisal_status,
            chunk.cognitive_state_status,
            chunk.last_observed_at.isoformat() if chunk.last_observed_at is not None else None,
            chunk.observation_count,
            chunk.last_retrieved_at.isoformat() if chunk.last_retrieved_at is not None else None,
            (
                chunk.reconsolidation_due_at.isoformat()
                if chunk.reconsolidation_due_at is not None
                else None
            ),
        )

    def _row_to_chunk(self, row: tuple[Any, ...]) -> MemoryChunk:
        """Deserialize a database row into a MemoryChunk."""
        if len(row) == 19:
            (
                id_,
                content,
                embedding_json,
                metadata_json,
                salience,
                cognitive_state_json,
                created_at,
                updated_at,
                access_count,
                version,
                canonical_key,
                user_profile_id,
                surprisal_score,
                surprisal_status,
                cognitive_state_status,
                last_observed_at,
                observation_count,
                last_retrieved_at,
                reconsolidation_due_at,
            ) = row
        else:
            (
                id_,
                content,
                embedding_json,
                metadata_json,
                salience,
                cognitive_state_json,
                created_at,
                updated_at,
                access_count,
                version,
                canonical_key,
                surprisal_score,
                surprisal_status,
                cognitive_state_status,
                last_observed_at,
                observation_count,
                last_retrieved_at,
                reconsolidation_due_at,
            ) = row
            user_profile_id = None

        embedding = json.loads(embedding_json) if embedding_json else None
        metadata = json.loads(metadata_json) if metadata_json else {}
        if user_profile_id not in (None, ""):
            metadata.setdefault("user_profile_id", str(user_profile_id))
        cognitive_state = (
            CognitiveState.model_validate_json(cognitive_state_json)
            if cognitive_state_json
            else None
        )

        return MemoryChunk(
            id=id_,
            content=content,
            embedding=embedding,
            metadata=metadata,
            salience=salience,
            cognitive_state=cognitive_state,
            created_at=cast(datetime, self._parse_dt(str(created_at))),
            updated_at=cast(datetime, self._parse_dt(str(updated_at))),
            access_count=access_count,
            version=version,
            canonical_key=(str(canonical_key) if canonical_key not in (None, "") else None),
            surprisal_score=(float(surprisal_score) if surprisal_score not in (None, "") else None),
            surprisal_status=str(surprisal_status or "unknown"),
            cognitive_state_status=str(cognitive_state_status or "unknown"),
            last_observed_at=self._parse_dt(cast(str | None, last_observed_at)),
            observation_count=int(observation_count or 0),
            last_retrieved_at=self._parse_dt(cast(str | None, last_retrieved_at)),
            reconsolidation_due_at=self._parse_dt(cast(str | None, reconsolidation_due_at)),
        )

    def _feedback_event_to_row(self, event: RetrievalFeedbackEvent) -> tuple[Any, ...]:
        return (
            event.id,
            event.event_type,
            event.query,
            event.scope,
            event.scope_id,
            json.dumps(event.chunk_ids),
            event.notes,
            event.created_at.isoformat(),
            event.user_profile_id,
        )

    def _row_to_feedback_event(self, row: tuple[Any, ...]) -> RetrievalFeedbackEvent:
        (
            event_id,
            event_type,
            query,
            scope,
            scope_id,
            chunk_ids_json,
            notes,
            created_at,
            user_profile_id,
        ) = row

        chunk_ids = json.loads(chunk_ids_json) if chunk_ids_json else []
        created_dt = datetime.fromisoformat(created_at)
        if created_dt.tzinfo is None:
            created_dt = created_dt.replace(tzinfo=timezone.utc)

        return RetrievalFeedbackEvent(
            id=str(event_id),
            event_type=str(event_type),
            query=str(query),
            scope=str(scope),
            scope_id=(str(scope_id) if scope_id is not None else None),
            chunk_ids=[str(chunk_id) for chunk_id in chunk_ids],
            notes=str(notes),
            created_at=created_dt,
            user_profile_id=user_profile_id,
        )

    def _episodic_event_to_row(self, event: EpisodicEvent) -> tuple[Any, ...]:
        source_event_id = event.metadata.get("source_event_id") or event.metadata.get("event_id")
        profile_id = event.metadata.get("user_profile_id")
        session_id = event.metadata.get("session_id")
        source_identity_key = _source_identity_key(event)
        return (
            event.id,
            event.event_fingerprint,
            event.role,
            event.content,
            event.normalized_content,
            event.scope,
            event.scope_id,
            event.source,
            event.hook_event,
            source_event_id if isinstance(source_event_id, str) else None,
            source_identity_key,
            profile_id if isinstance(profile_id, str) else None,
            session_id if isinstance(session_id, str) else None,
            json.dumps(event.metadata),
            event.status,
            event.error,
            event.created_at.isoformat(),
            event.occurred_at.isoformat(),
        )

    def _row_to_episodic_event(self, row: tuple[Any, ...]) -> EpisodicEvent:
        (
            event_id,
            event_fingerprint,
            role,
            content,
            normalized_content,
            scope,
            scope_id,
            source,
            hook_event,
            source_event_id,
            source_identity_key,
            profile_id,
            session_id,
            metadata_json,
            status,
            error,
            created_at,
            occurred_at,
        ) = row
        metadata = json.loads(metadata_json) if metadata_json else {}
        if source_event_id is not None:
            metadata.setdefault("source_event_id", str(source_event_id))
        if profile_id is not None:
            metadata.setdefault("user_profile_id", str(profile_id))
        if session_id is not None:
            metadata.setdefault("session_id", str(session_id))
        return EpisodicEvent(
            id=str(event_id),
            event_fingerprint=str(event_fingerprint),
            role=str(role),
            content=str(content),
            normalized_content=str(normalized_content),
            scope=str(scope),
            scope_id=(str(scope_id) if scope_id is not None else None),
            source=str(source),
            hook_event=(str(hook_event) if hook_event is not None else None),
            metadata=metadata,
            status=str(status),
            error=(str(error) if error is not None else None),
            created_at=cast(datetime, self._parse_dt(str(created_at))),
            occurred_at=cast(datetime, self._parse_dt(str(occurred_at))),
        )

    def _reconsolidation_job_to_row(self, job: ReconsolidationJob) -> tuple[Any, ...]:
        return (
            job.id,
            job.chunk_id,
            job.context,
            job.status,
            job.error,
            job.attempt_count,
            job.queued_at.isoformat(),
            job.due_at.isoformat(),
            job.last_attempt_at.isoformat() if job.last_attempt_at is not None else None,
        )

    def _row_to_reconsolidation_job(self, row: tuple[Any, ...]) -> ReconsolidationJob:
        (
            job_id,
            chunk_id,
            context,
            status,
            error,
            attempt_count,
            queued_at,
            due_at,
            last_attempt_at,
        ) = row
        return ReconsolidationJob(
            id=str(job_id),
            chunk_id=str(chunk_id),
            context=str(context),
            status=str(status),
            error=(str(error) if error is not None else None),
            attempt_count=int(attempt_count or 0),
            queued_at=cast(datetime, self._parse_dt(str(queued_at))),
            due_at=cast(datetime, self._parse_dt(str(due_at))),
            last_attempt_at=self._parse_dt(cast(str | None, last_attempt_at)),
        )

    def _upsert_chunk_access(self, chunk: MemoryChunk) -> None:
        """Keep retrieval metadata in its narrow side table."""
        self._conn.execute(
            """INSERT INTO memory_chunk_access
               (chunk_id, access_count, last_retrieved_at, reconsolidation_due_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(chunk_id) DO UPDATE SET
                   access_count=excluded.access_count,
                   last_retrieved_at=excluded.last_retrieved_at,
                   reconsolidation_due_at=excluded.reconsolidation_due_at""",
            (
                chunk.id,
                chunk.access_count,
                chunk.last_retrieved_at.isoformat() if chunk.last_retrieved_at else None,
                chunk.reconsolidation_due_at.isoformat() if chunk.reconsolidation_due_at else None,
            ),
        )

    def store(self, chunk: MemoryChunk) -> None:
        """Insert or replace a chunk by ID."""
        row = self._chunk_to_row(chunk)
        with self._lock:
            prior_dimension = self._sqlite_vec_dim
            prior_row = self._conn.execute(
                "SELECT content, embedding, metadata FROM memory_chunks WHERE id=?",
                (chunk.id,),
            ).fetchone()
            graph_changed = bool(
                prior_row is not None
                and (
                    str(prior_row[0]) != chunk.content
                    or (json.loads(prior_row[1]) if prior_row[1] else None) != chunk.embedding
                    or (json.loads(prior_row[2]) if prior_row[2] else {}) != chunk.metadata
                )
            )
            graph_added = prior_row is None and chunk.embedding is not None
            self._conn.execute("SAVEPOINT mnemos_store_write")
            try:
                self._conn.execute(
                    """
                    INSERT INTO memory_chunks
                    (id, content, embedding, metadata, salience, cognitive_state,
                     created_at, updated_at, access_count, version, canonical_key,
                     user_profile_id, surprisal_score, surprisal_status, cognitive_state_status,
                     last_observed_at, observation_count, last_retrieved_at, reconsolidation_due_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        content=excluded.content,
                        embedding=excluded.embedding,
                        metadata=excluded.metadata,
                        salience=excluded.salience,
                        cognitive_state=excluded.cognitive_state,
                        created_at=excluded.created_at,
                        updated_at=excluded.updated_at,
                        access_count=excluded.access_count,
                        version=excluded.version,
                        canonical_key=excluded.canonical_key,
                        user_profile_id=excluded.user_profile_id,
                        surprisal_score=excluded.surprisal_score,
                        surprisal_status=excluded.surprisal_status,
                        cognitive_state_status=excluded.cognitive_state_status,
                        last_observed_at=excluded.last_observed_at,
                        observation_count=excluded.observation_count,
                        last_retrieved_at=excluded.last_retrieved_at,
                        reconsolidation_due_at=excluded.reconsolidation_due_at
                    """,
                    row,
                )
                self._upsert_chunk_access(chunk)
                self._sync_vec_row(chunk.id, chunk.embedding)
                if graph_changed:
                    self._invalidate_graph_derivation_locked({chunk.id})
                elif graph_added and self._meta_value("graph_contract") is not None:
                    self._conn.execute(
                        "INSERT INTO mnemos_meta(key,value) VALUES ('graph_rebuild_after','') "
                        "ON CONFLICT(key) DO UPDATE SET value=''"
                    )
                self._conn.execute("RELEASE SAVEPOINT mnemos_store_write")
            except Exception:
                self._conn.execute("ROLLBACK TO SAVEPOINT mnemos_store_write")
                self._conn.execute("RELEASE SAVEPOINT mnemos_store_write")
                self._sqlite_vec_dim = prior_dimension
                raise

    def upsert_canonical(self, chunk: MemoryChunk) -> MemoryChunk:
        scope, scope_id = _chunk_scope(chunk)
        profile = chunk.metadata.get("user_profile_id")
        profile_id = profile.strip() if isinstance(profile, str) and profile.strip() else None
        canonical_key = compute_canonical_key(chunk.content, scope, scope_id, profile_id)
        chunk.canonical_key = canonical_key
        if chunk.last_observed_at is None:
            chunk.last_observed_at = chunk.updated_at
        if chunk.observation_count <= 0:
            chunk.observation_count = 1

        with self._lock:
            existing_row = self._conn.execute(
                f"SELECT {self._CHUNK_SELECT_COLUMNS} FROM memory_chunks WHERE canonical_key = ?",
                (canonical_key,),
            ).fetchone()
            if existing_row is None:
                self.store(chunk)
                return chunk

            existing = self._row_to_chunk(existing_row)
            _reject_conflict_canonical_collision(existing, chunk)
            merged_duplicate_ids = list(existing.metadata.get("merged_duplicate_ids", []))
            if chunk.id != existing.id and chunk.id not in merged_duplicate_ids:
                merged_duplicate_ids.append(chunk.id)

            merged_metadata = _merge_canonical_metadata(existing, chunk)
            merged_metadata["merged_duplicate_ids"] = merged_duplicate_ids

            merged = existing.model_copy(
                update={
                    "content": chunk.content,
                    "embedding": chunk.embedding or existing.embedding,
                    "metadata": merged_metadata,
                    "salience": max(existing.salience, chunk.salience),
                    "updated_at": max(existing.updated_at, chunk.updated_at),
                    "created_at": min(existing.created_at, chunk.created_at),
                    "canonical_key": canonical_key,
                    "last_observed_at": max(
                        existing.last_observed_at or existing.updated_at,
                        chunk.last_observed_at or chunk.updated_at,
                    ),
                    "observation_count": (
                        existing.observation_count + max(chunk.observation_count, 1)
                        if chunk.id != existing.id
                        else max(existing.observation_count, chunk.observation_count)
                    ),
                    "surprisal_score": (
                        chunk.surprisal_score
                        if chunk.surprisal_score is not None
                        else existing.surprisal_score
                    ),
                    "surprisal_status": (
                        chunk.surprisal_status
                        if chunk.surprisal_status != "unknown"
                        else existing.surprisal_status
                    ),
                    "cognitive_state": (
                        chunk.cognitive_state
                        if chunk.cognitive_state is not None
                        else existing.cognitive_state
                    ),
                    "cognitive_state_status": (
                        chunk.cognitive_state_status
                        if chunk.cognitive_state_status != "unknown"
                        else existing.cognitive_state_status
                    ),
                    "last_retrieved_at": chunk.last_retrieved_at or existing.last_retrieved_at,
                    "reconsolidation_due_at": (
                        chunk.reconsolidation_due_at
                        if chunk.reconsolidation_due_at is not None
                        else existing.reconsolidation_due_at
                    ),
                }
            )
            self.store(merged)
            return merged

    def _absorb_captured_duplicate_locked(self, candidate: MemoryChunk) -> MemoryChunk:
        """Transfer unverified duplicate evidence inside a correction transaction."""
        scope, scope_id = _chunk_scope(candidate)
        key = compute_canonical_key(
            candidate.content, scope, scope_id, candidate.metadata.get("user_profile_id")
        )
        row = self._conn.execute(
            f"SELECT {self._CHUNK_SELECT_COLUMNS} FROM memory_chunks WHERE canonical_key=?",
            (key,),
        ).fetchone()
        if row is None:
            return candidate
        duplicate = self._row_to_chunk(row)
        if duplicate.id == candidate.id:
            return candidate
        if (
            candidate.metadata.get("assertion_status") != "asserted"
            or duplicate.metadata.get("source") != "captured_passthrough"
            or duplicate.metadata.get("assertion_status") != "unknown"
            or duplicate.version != 1
            or self.list_fact_revisions(duplicate.id)
            or self._conn.execute(
                "SELECT 1 FROM memory_jobs WHERE status != 'completed' "
                "AND json_extract(payload, '$.target_fact_id')=? LIMIT 1",
                (duplicate.id,),
            ).fetchone()
        ):
            return candidate
        metadata = _merge_canonical_metadata(duplicate, candidate)
        metadata["absorbed_captured_ids"] = list(
            dict.fromkeys(
                [
                    *candidate.metadata.get("absorbed_captured_ids", []),
                    *duplicate.metadata.get("absorbed_captured_ids", []),
                    *duplicate.metadata.get("merged_duplicate_ids", []),
                    duplicate.id,
                ]
            )
        )
        # Move evidence before deleting the raw row; its FK otherwise cascades.
        self._conn.execute(
            "UPDATE fact_evidence SET fact_id=? WHERE fact_id=?", (candidate.id, duplicate.id)
        )
        if self._sqlite_vec_enabled and self._vec_table_exists():
            self._conn.execute(
                "DELETE FROM memory_vec WHERE rowid IN (SELECT rowid FROM memory_chunks WHERE id=?)",
                (duplicate.id,),
            )
        self._invalidate_graph_derivation_locked({candidate.id, duplicate.id})
        self._conn.execute("DELETE FROM memory_chunks WHERE id=?", (duplicate.id,))
        return candidate.model_copy(
            update={
                "metadata": metadata,
                "observation_count": candidate.observation_count + duplicate.observation_count,
            }
        )

    @staticmethod
    def _scope_sql(filter_fn: Callable[[MemoryChunk], bool] | None) -> tuple[str, list[Any], bool]:
        """Compile engine-owned scope predicates before loading or ranking candidates."""
        if filter_fn is None:
            return "1", [], True
        spec = getattr(filter_fn, "_mnemos_scope_filter", None)
        if not isinstance(spec, dict):
            return "1", [], False
        clauses: list[str] = []
        bindings: list[Any] = []
        scoped = "user_profile_id" in spec
        profile_clause = "user_profile_id = ?" if scoped else "user_profile_id IS NULL"
        if scoped:
            bindings.append(spec["user_profile_id"])
        for scope in spec.get("allowed_scopes", ()):
            if scope == "global":
                clauses.append("json_extract(metadata, '$.scope') = 'global'")
            elif scope in {"project", "workspace"}:
                if scoped and scope == "project" and spec.get("member_workspace_id") is not None:
                    clauses.append(
                        "(json_extract(metadata, '$.scope') = 'project' AND "
                        "json_extract(metadata, '$.workspace_id') = ?)"
                    )
                    bindings.append(spec["member_workspace_id"])
                    continue
                if spec.get("all_profile_scopes") is True:
                    clauses.append("json_extract(metadata, '$.scope') = ?")
                    bindings.append(scope)
                    continue
                identity = spec.get(scope + "_id") if scoped else spec.get("scope_id")
                if identity is not None:
                    # Legacy embedded callers historically used an implicit default id.
                    identity_expr = "json_extract(metadata, '$.scope_id')"
                    if not scoped:
                        identity_expr = (
                            "COALESCE(NULLIF(trim(" + identity_expr + "), ''), 'default')"
                        )
                    clauses.append(
                        "(json_extract(metadata, '$.scope') = ? AND " + identity_expr + " = ?)"
                    )
                    bindings.extend([scope, identity])
        source_clause = ""
        source_view = spec.get("source_view")
        if source_view == "captured_evidence":
            source_clause = " AND json_extract(metadata, '$.source') = 'captured_passthrough'"
        elif source_view == "memory":
            source_clause = (
                " AND COALESCE(json_extract(metadata, '$.source'), '') " "!= 'captured_passthrough'"
            )
        return (
            profile_clause + " AND (" + (" OR ".join(clauses) or "0") + ")" + source_clause,
            bindings,
            True,
        )

    def retrieve(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        filter_fn: Callable[[MemoryChunk], bool] | None = None,
    ) -> list[MemoryChunk]:
        """Exact cosine top-k, with scope predicates applied in SQLite first.

        Native sqlite-vec scalar distance avoids the old L2 vec0 ranking mismatch.
        Without the extension, only authorized rows reach the Python fallback.
        Arbitrary caller predicates are an explicitly reported Python fallback.
        """
        if top_k <= 0 or not query_embedding:
            return []
        where, bindings, compiled = self._scope_sql(filter_fn)
        if compiled and self._sqlite_vec_enabled:
            with self._lock:
                distance = """COALESCE((SELECT 1.0 - vec_distance_cosine(embedding, ?)
                    FROM memory_vector_values WHERE rowid=memory_chunks.rowid
                    AND dimension=?), 0.0)"""
                vector_bindings = [self._serialize_vec(query_embedding), len(query_embedding)]
                rows = self._conn.execute(
                    "WITH ranked AS ("
                    f"SELECT rowid AS chunk_rowid, id, {distance} AS similarity "
                    "FROM memory_chunks INDEXED BY idx_memory_chunks_scope_rank "
                    f"WHERE {where} ORDER BY similarity DESC, id LIMIT ?) "
                    f"SELECT {self._CHUNK_SELECT_COLUMNS_QUALIFIED}, ranked.similarity "
                    "FROM ranked JOIN memory_chunks ON memory_chunks.rowid=ranked.chunk_rowid "
                    "ORDER BY ranked.similarity DESC, ranked.id",
                    [*vector_bindings, *bindings, top_k],
                ).fetchall()
            self.last_retrieval_backend = "sqlite_vec_scoped_exact_cosine"
            return [self._row_to_chunk(row[:-1]) for row in rows]
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {self._CHUNK_SELECT_COLUMNS} FROM memory_chunks WHERE {where}", bindings
            ).fetchall()
        candidates = [self._row_to_chunk(row) for row in rows]
        if filter_fn is not None:
            candidates = [chunk for chunk in candidates if filter_fn(chunk)]
        scored = [
            (
                (
                    cosine_similarity(query_embedding, chunk.embedding)
                    if chunk.embedding and len(chunk.embedding) == len(query_embedding)
                    else 0.0
                ),
                chunk,
            )
            for chunk in candidates
        ]
        scored.sort(key=lambda item: (-item[0], item[1].id))
        self.last_retrieval_backend = (
            "python_scoped_exact_cosine" if compiled else "python_custom_predicate_exact_cosine"
        )
        return [chunk for _, chunk in scored[:top_k]]

    def retrieve_lexical(
        self,
        query: str,
        top_k: int = 20,
        filter_fn: Callable[[MemoryChunk], bool] | None = None,
    ) -> list[MemoryChunk]:
        """Bounded FTS5 candidates; user text is never interpreted as FTS syntax."""
        tokens = re.findall(r"\w+", query, flags=re.UNICODE)[:64]
        if not tokens or top_k <= 0:
            return []
        match = " OR ".join('"' + token.replace('"', '""') + '"' for token in tokens)
        where, bindings, compiled = self._scope_sql(filter_fn)
        if not compiled:
            # An arbitrary predicate cannot safely be applied after a bounded SQL limit.
            return []
        columns = self._CHUNK_SELECT_COLUMNS_QUALIFIED
        with self._lock:
            # Unary plus keeps the integer rowid unchanged, but prevents SQLite
            # from turning IN into a separate FTS MATCH lookup per eligible row.
            # Scan MATCH once and check the indexed scope set before the limit.
            rows = self._conn.execute(
                "WITH ranked AS ("
                "SELECT memory_fts.rowid AS chunk_rowid, memory_chunks.id AS id, "
                "bm25(memory_fts) AS rank FROM memory_fts "
                "JOIN memory_chunks ON memory_chunks.rowid=memory_fts.rowid "
                "WHERE +memory_fts.rowid IN ("
                "SELECT rowid FROM memory_chunks INDEXED BY idx_memory_chunks_scope_rank "
                f"WHERE {where}) AND memory_fts MATCH ? "
                "ORDER BY rank, memory_chunks.id LIMIT ?) "
                f"SELECT {columns} FROM ranked "
                "JOIN memory_chunks ON memory_chunks.rowid=ranked.chunk_rowid "
                "ORDER BY ranked.rank, ranked.id",
                [*bindings, match, top_k],
            ).fetchall()
        return [self._row_to_chunk(row) for row in rows]

    def update(self, chunk_id: str, chunk: MemoryChunk) -> bool:
        """Update existing chunk; returns False if not found."""
        with self._lock:
            cursor = self._conn.execute("SELECT id FROM memory_chunks WHERE id = ?", (chunk_id,))
            if cursor.fetchone() is None:
                return False
        if chunk.id != chunk_id:
            chunk = chunk.model_copy(update={"id": chunk_id})
        self.store(chunk)
        return True

    def delete(self, chunk_id: str) -> bool:
        """Delete chunk by ID; returns False if not found."""
        with self._lock:
            if self._sqlite_vec_enabled and self._vec_table_exists():
                row = self._conn.execute(
                    "SELECT rowid FROM memory_chunks WHERE id = ?",
                    (chunk_id,),
                ).fetchone()
                if row is not None:
                    self._conn.execute("DELETE FROM memory_vec WHERE rowid = ?", (int(row[0]),))
            self._invalidate_graph_derivation_locked({chunk_id})
            cursor = self._conn.execute("DELETE FROM memory_chunks WHERE id = ?", (chunk_id,))
            self._conn.commit()
            return cursor.rowcount > 0

    @staticmethod
    def _job_to_row(job: DurableJob) -> tuple[Any, ...]:
        return (
            job.id,
            job.kind,
            json.dumps(job.payload),
            job.status,
            job.attempt_count,
            job.max_attempts,
            job.available_at.isoformat(),
            job.lease_owner,
            job.lease_token,
            job.lease_until.isoformat() if job.lease_until is not None else None,
            job.last_error,
            json.dumps(job.result) if job.result is not None else None,
            job.created_at.isoformat(),
            job.updated_at.isoformat(),
        )

    def _row_to_job(self, row: tuple[Any, ...]) -> DurableJob:
        (
            job_id,
            kind,
            payload,
            status,
            attempt_count,
            max_attempts,
            available_at,
            lease_owner,
            lease_token,
            lease_until,
            last_error,
            result,
            created_at,
            updated_at,
        ) = row
        return DurableJob(
            id=str(job_id),
            kind=str(kind),
            payload=json.loads(payload) if payload else {},
            status=cast(JobStatus, str(status)),
            attempt_count=int(attempt_count),
            max_attempts=int(max_attempts),
            available_at=cast(datetime, self._parse_dt(str(available_at))),
            lease_owner=str(lease_owner) if lease_owner is not None else None,
            lease_token=str(lease_token) if lease_token is not None else None,
            lease_until=self._parse_dt(cast(str | None, lease_until)),
            last_error=str(last_error) if last_error is not None else None,
            result=json.loads(result) if result else None,
            created_at=cast(datetime, self._parse_dt(str(created_at))),
            updated_at=cast(datetime, self._parse_dt(str(updated_at))),
        )

    def enqueue_job(self, job: DurableJob) -> DurableJob:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO memory_jobs
                (id, kind, payload, status, attempt_count, max_attempts, available_at,
                 lease_owner, lease_token, lease_until, last_error, result, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO NOTHING
                """,
                self._job_to_row(job),
            )
            self._conn.commit()
            row = self._conn.execute(
                """SELECT id, kind, payload, status, attempt_count, max_attempts, available_at,
                        lease_owner, lease_token, lease_until, last_error, result, created_at, updated_at
                 FROM memory_jobs WHERE id = ?""",
                (job.id,),
            ).fetchone()
        return self._row_to_job(cast(tuple[Any, ...], row))

    def claim_jobs(
        self,
        *,
        owner: str,
        limit: int = 1,
        lease_seconds: int = 300,
        job_id: str | None = None,
        now: datetime | None = None,
    ) -> list[DurableJob]:
        claimed_at = now or datetime.now(timezone.utc)
        lease_until = claimed_at + timedelta(seconds=max(1, lease_seconds))
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """UPDATE memory_jobs SET
                       status=CASE WHEN attempt_count >= max_attempts THEN 'exhausted' ELSE 'pending' END,
                       last_error='lease_expired',
                       lease_owner=NULL, lease_token=NULL, lease_until=NULL,
                       updated_at=? WHERE status='leased' AND lease_until <= ?""",
                    (claimed_at.isoformat(), claimed_at.isoformat()),
                )
                rows = self._conn.execute(
                    """SELECT id FROM memory_jobs
                       WHERE status='pending' AND attempt_count < max_attempts AND available_at <= ?
                         AND (? IS NULL OR id=?)
                       ORDER BY available_at ASC, created_at ASC LIMIT ?""",
                    (claimed_at.isoformat(), job_id, job_id, max(0, limit)),
                ).fetchall()
                ids = [str(row[0]) for row in rows]
                lease_tokens: dict[str, str] = {}
                for job_id in ids:
                    token = str(uuid4())
                    lease_tokens[job_id] = token
                    self._conn.execute(
                        """UPDATE memory_jobs SET status='leased', lease_owner=?, lease_token=?,
                           lease_until=?, attempt_count=attempt_count + 1, updated_at=? WHERE id=?""",
                        (owner, token, lease_until.isoformat(), claimed_at.isoformat(), job_id),
                    )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            if not ids:
                return []
            placeholders = ",".join("?" for _ in ids)
            claimed_rows = self._conn.execute(
                f"""SELECT id, kind, payload, status, attempt_count, max_attempts, available_at,
                    lease_owner, lease_token, lease_until, last_error, result, created_at, updated_at
                    FROM memory_jobs WHERE id IN ({placeholders})""",
                tuple(ids),
            ).fetchall()
        by_id = {str(row[0]): self._row_to_job(row) for row in claimed_rows}
        return [by_id[job_id] for job_id in ids]

    def renew_job_lease(
        self,
        job_id: str,
        *,
        owner: str,
        lease_token: str | None,
        lease_seconds: int = 300,
        now: datetime | None = None,
    ) -> bool:
        if lease_seconds <= 0:
            raise ValueError("Lease duration must be positive")
        renewed_at = now or datetime.now(timezone.utc)
        deadline = renewed_at + timedelta(seconds=lease_seconds)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = self._conn.execute(
                    """UPDATE memory_jobs SET lease_until=MAX(lease_until, ?), updated_at=?
                       WHERE id=? AND status='leased' AND lease_owner=? AND lease_token=?
                         AND lease_until > ?""",
                    (
                        deadline.isoformat(),
                        renewed_at.isoformat(),
                        job_id,
                        owner,
                        lease_token,
                        renewed_at.isoformat(),
                    ),
                )
                self._conn.commit()
                return cursor.rowcount > 0
            except Exception:
                self._conn.rollback()
                raise

    def complete_job(
        self,
        job_id: str,
        *,
        owner: str,
        lease_token: str | None = None,
        result: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> bool:
        completed_at = now or datetime.now(timezone.utc)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = self._conn.execute(
                    """UPDATE memory_jobs SET status='completed', result=?, lease_owner=NULL,
                       lease_token=NULL, lease_until=NULL, updated_at=?
                       WHERE id=? AND status='leased' AND lease_owner=? AND lease_token=?
                         AND lease_until > ?""",
                    (
                        json.dumps(result) if result is not None else None,
                        completed_at.isoformat(),
                        job_id,
                        owner,
                        lease_token,
                        completed_at.isoformat(),
                    ),
                )
                self._conn.commit()
                return cursor.rowcount > 0
            except Exception:
                self._conn.rollback()
                raise

    def fail_job(
        self,
        job_id: str,
        *,
        owner: str,
        lease_token: str | None = None,
        error: str,
        now: datetime | None = None,
        failure_class: Literal["retry", "provider", "terminal"] = "retry",
    ) -> bool:
        """Release a failed lease according to what kind of failure it was.

        ``retry`` spends one of the job's attempts with a short backoff.
        ``provider`` means the model or service was unavailable, which is not
        the job's fault: the attempt is refunded and the wait doubles from 15
        seconds up to 15 minutes, so an outage never exhausts queued work.
        ``terminal`` means the same input can never succeed, so the job stops.
        """
        failed_at = now or datetime.now(timezone.utc)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    """SELECT attempt_count, max_attempts, provider_failures FROM memory_jobs
                     WHERE id=? AND status='leased' AND lease_owner=? AND lease_token=?
                       AND lease_until > ?""",
                    (job_id, owner, lease_token, failed_at.isoformat()),
                ).fetchone()
                if row is None:
                    self._conn.rollback()
                    return False
                attempts = int(row[0])
                max_attempts = int(row[1])
                provider_failures = int(row[2])
                if failure_class == "terminal":
                    status, delay = "exhausted", 0
                elif failure_class == "provider":
                    status = "pending"
                    delay = min(900, 15 * 2 ** min(provider_failures, 6))
                    attempts = max(0, attempts - 1)
                    provider_failures += 1
                else:
                    status = "exhausted" if attempts >= max_attempts else "pending"
                    delay = min(3600, 2 ** min(attempts, 10))
                available_at = failed_at + timedelta(seconds=delay)
                self._conn.execute(
                    """UPDATE memory_jobs SET status=?, available_at=?, attempt_count=?,
                       provider_failures=?, lease_owner=NULL, lease_token=NULL,
                       lease_until=NULL, last_error=?, updated_at=? WHERE id=?""",
                    (
                        status,
                        available_at.isoformat(),
                        attempts,
                        provider_failures,
                        error,
                        failed_at.isoformat(),
                        job_id,
                    ),
                )
                self._conn.commit()
                return True
            except Exception:
                self._conn.rollback()
                raise

    def retry_job(self, job_id: str, *, now: datetime | None = None) -> bool:
        retried_at = now or datetime.now(timezone.utc)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = self._conn.execute(
                    """UPDATE memory_jobs SET status='pending', attempt_count=0,
                       available_at=?, lease_owner=NULL, lease_token=NULL, lease_until=NULL,
                       last_error=NULL, result=NULL, updated_at=?
                       WHERE id=? AND status='exhausted'""",
                    (retried_at.isoformat(), retried_at.isoformat(), job_id),
                )
                self._conn.commit()
                return cursor.rowcount > 0
            except Exception:
                self._conn.rollback()
                raise

    def commit_fact_and_job(
        self,
        job_id: str,
        *,
        owner: str,
        lease_token: str | None = None,
        chunk: MemoryChunk | None = None,
        chunks: list[MemoryChunk] | None = None,
        evidence: list[FactEvidence] | None = None,
        revision: FactRevision | None = None,
        revisions: list[FactRevision] | None = None,
        processed_event_ids: list[str] | None = None,
        expected_source_event: EpisodicEvent | None = None,
        review_references: list[SourceReviewReference] | None = None,
        review_resolution: ReviewResolutionReference | None = None,
        expected_version: int | None = None,
        expected_versions: dict[str, int] | None = None,
        result: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> bool:
        committed_at = now or datetime.now(timezone.utc)
        source_snapshot = (
            EpisodicEvent.model_validate(expected_source_event.model_dump(mode="python"))
            if expected_source_event is not None
            else None
        )
        fact_chunks = list(chunks or [])
        if chunk is not None:
            fact_chunks.insert(0, chunk)
        result_payload = dict(result or {})
        resolution = (
            ReviewResolutionReference.model_validate(review_resolution.model_dump())
            if review_resolution is not None
            else None
        )
        reviews = [
            SourceReviewReference.model_validate(item.model_dump())
            for item in review_references or []
        ]
        if len({item.candidate_index for item in reviews}) != len(reviews):
            raise ValueError("Review candidate indices must be unique within a job")
        if resolution is not None and reviews:
            raise ValueError("A job cannot insert and resolve reviews together")
        if resolution is not None and expected_source_event is None:
            raise ValueError("Review resolutions require an expected source event")
        if "review_count" in result_payload or "review_indices" in result_payload:
            raise ValueError("Review result summary is controlled by the transaction")
        if resolution is not None and "resolved_review" in result_payload:
            raise ValueError("Resolved review result summary is controlled by the transaction")
        if reviews and result_payload.get("decision") in {
            "no_durable_facts",
            "identity_pending",
            "suppressed",
            "surprisal_filtered",
            "length_noise_filtered",
        }:
            raise ValueError("Review outcomes cannot be reported as discarded or deferred")
        if result_payload.get("decision") == "review_pending" and not reviews:
            raise ValueError("Review-pending results require review references")
        if not fact_chunks:
            decision = result_payload.get("decision")
            if not processed_event_ids or decision not in {
                "no_durable_facts",
                "surprisal_filtered",
                "length_noise_filtered",
                "suppressed",
                "identity_pending",
                "review_pending",
            }:
                raise ValueError(
                    "A no-fact commit requires processed events and an explicit decision"
                )
        if result_payload.get("decision") == "identity_pending" and (
            fact_chunks
            or evidence
            or revisions
            or revision is not None
            or result_payload.get("fact_ids")
        ):
            raise ValueError("An identity-pending commit cannot contain durable facts")
        all_revisions = list(revisions or [])
        if revision is not None:
            all_revisions.insert(0, revision)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            self._transaction_active = True
            try:
                lease_row = self._conn.execute(
                    """SELECT kind, payload FROM memory_jobs
                       WHERE id=? AND status='leased' AND lease_owner=? AND lease_token=?
                         AND lease_until > ?""",
                    (job_id, owner, lease_token, committed_at.isoformat()),
                ).fetchone()
                if lease_row is None:
                    self._conn.rollback()
                    return False
                leased_payload = json.loads(lease_row[1] or "{}")
                if source_snapshot is not None:
                    leased_event_id = leased_payload.get("event_id")
                    if (
                        source_snapshot.id != leased_event_id
                        or source_snapshot.id not in (processed_event_ids or [])
                        or self.get_episodic_event(source_snapshot.id) != source_snapshot
                    ):
                        raise ValueError("Expected source event changed before atomic commit")
                resolution_review: SourceReviewReference | None = None
                if resolution is not None:
                    assert source_snapshot is not None
                    resolution_review, _ = self._validate_resolution_locked(
                        resolution,
                        source_snapshot=source_snapshot,
                        lease_kind=str(lease_row[0]),
                        leased_payload=leased_payload,
                        processed_event_ids=processed_event_ids,
                        fact_chunks=fact_chunks,
                        evidence=evidence,
                        expected_versions=expected_versions,
                    )
                for review in reviews:
                    if (
                        lease_row[0] != "extract"
                        or review.source_id != leased_payload.get("event_id")
                        or review.source_id not in (processed_event_ids or [])
                    ):
                        raise ValueError("Review must belong to the leased extraction source")
                    self._validate_review_locked(review)
                if (
                    lease_row[0] == "capture_only"
                    and result_payload.get("decision") != "identity_pending"
                ):
                    raise ValueError("Capture-only jobs require an identity-pending result")
                leased_event_id = leased_payload.get("event_id")
                leased_event_row = (
                    self._conn.execute(
                        "SELECT metadata FROM episodic_events WHERE id=?", (leased_event_id,)
                    ).fetchone()
                    if isinstance(leased_event_id, str)
                    else None
                )
                leased_event_status = (
                    json.loads(leased_event_row[0] or "{}").get("identity_status")
                    if leased_event_row is not None
                    else None
                )
                if (
                    leased_event_status == "provisional_unassociated"
                    and result_payload.get("decision") != "identity_pending"
                ):
                    raise ValueError("Provisional source events cannot commit durable facts")
                if result_payload.get("decision") == "identity_pending":
                    if lease_row[0] != "capture_only":
                        raise ValueError("Identity-pending results require a capture-only job")
                    if processed_event_ids != [leased_payload.get("event_id")]:
                        raise ValueError(
                            "Identity-pending results must process their capture event only"
                        )
                    for event_id in processed_event_ids or []:
                        event_row = self._conn.execute(
                            "SELECT metadata FROM episodic_events WHERE id=?", (event_id,)
                        ).fetchone()
                        if (
                            event_row is None
                            or json.loads(event_row[0] or "{}").get("identity_status")
                            != "provisional_unassociated"
                        ):
                            raise ValueError(
                                "Identity-pending results require provisional source events"
                            )

                if expected_version is not None:
                    current = self._conn.execute(
                        "SELECT version FROM memory_chunks WHERE id=?", (fact_chunks[0].id,)
                    ).fetchone()
                    if current is None or int(current[0]) != expected_version:
                        raise RuntimeError("Fact version changed before atomic commit")

                for target_id, version in (expected_versions or {}).items():
                    current = self._conn.execute(
                        "SELECT version FROM memory_chunks WHERE id=?", (target_id,)
                    ).fetchone()
                    if current is None or int(current[0]) != version:
                        raise RuntimeError("Fact version changed before atomic commit")

                accepted_by_input: dict[str, str] = {}
                accepted_chunks: list[MemoryChunk] = []
                suppressed_ids: set[str] = set()
                lease_kind = str(lease_row[0])
                source_id = leased_payload.get("event_id")
                source_row = (
                    self._conn.execute(
                        "SELECT role, content, occurred_at FROM episodic_events WHERE id=?",
                        (source_id,),
                    ).fetchone()
                    if isinstance(source_id, str)
                    else None
                )
                source_role = str(source_row[0]) if source_row is not None else ""
                source_is_assistant = source_role == "assistant"
                source_contains_forgotten_id = (
                    source_row is not None
                    and source_is_assistant
                    and self._contains_forgotten_id(str(source_row[1]))
                )
                # Forget ordering applies to every job kind. The leased source's
                # occurrence time decides whether it predates a forget.
                source_occurred_at = (
                    self._parse_dt(str(source_row[2])) if source_row is not None else None
                ) or committed_at
                source_blocked = self._source_suppressed_locked(
                    source_id if isinstance(source_id, str) else None
                )
                supersede_ids: list[str] = []
                for index, candidate in enumerate(fact_chunks):
                    if lease_kind == "extract" and (
                        source_contains_forgotten_id
                        or (source_is_assistant and self._contains_forgotten_id(candidate.content))
                    ):
                        suppressed_ids.add(candidate.id)
                        continue
                    if source_blocked:
                        suppressed_ids.add(candidate.id)
                        continue
                    blocked, supersede = self._content_suppression_locked(
                        self._suppression_keys(candidate, source_role),
                        occurred_at=source_occurred_at,
                        explicit=lease_kind in {"remember", "correct"},
                    )
                    if blocked:
                        suppressed_ids.add(candidate.id)
                        continue
                    prior = self.get(candidate.id)
                    versioned = (expected_version is not None and index == 0) or candidate.id in (
                        expected_versions or {}
                    )
                    if versioned:
                        candidate = self._absorb_captured_duplicate_locked(candidate)
                    accepted = self.upsert_canonical(candidate)
                    if (
                        (expected_version is not None and index == 0)
                        or candidate.id in (expected_versions or {})
                    ) and accepted.id != candidate.id:
                        raise CorrectionCanonicalCollisionError(
                            "Expected-version correction collided with another fact"
                        )
                    accepted_chunks.append(accepted)
                    accepted_by_input[candidate.id] = accepted.id
                    accepted_by_input[accepted.id] = accepted.id
                    supersede_ids.extend(supersede)
                    if prior is not None and (
                        prior.content != accepted.content or prior.embedding != accepted.embedding
                    ):
                        self._invalidate_graph_derivation_locked({accepted.id})

                if supersede_ids:
                    # An explicit re-teach that commits lifts the forget for later
                    # observations of the same content, never for earlier ones.
                    self._conn.executemany(
                        "UPDATE memory_suppressions SET superseded_at=?, superseded_by_event_id=? "
                        "WHERE suppression_id=? AND superseded_at IS NULL",
                        [
                            (committed_at.isoformat(), source_id, suppression_id)
                            for suppression_id in dict.fromkeys(supersede_ids)
                        ],
                    )
                if suppressed_ids and not accepted_chunks:
                    result_payload["decision"] = "review_pending" if reviews else "suppressed"
                for item in evidence or []:
                    if item.fact_id in suppressed_ids:
                        continue
                    accepted_fact_id = accepted_by_input.get(item.fact_id, item.fact_id)
                    if item.source_event_id is not None:
                        duplicate_evidence = self._conn.execute(
                            """SELECT 1 FROM fact_evidence
                               WHERE fact_id=? AND source_event_id=? LIMIT 1""",
                            (accepted_fact_id, item.source_event_id),
                        ).fetchone()
                        if duplicate_evidence is not None:
                            continue
                    self._conn.execute(
                        """INSERT INTO fact_evidence
                           (evidence_id, fact_id, source_event_id, excerpt, source_ref, created_at)
                           VALUES (?, ?, ?, ?, ?, ?)""",
                        (
                            item.evidence_id,
                            accepted_fact_id,
                            item.source_event_id,
                            item.excerpt,
                            item.source_ref,
                            item.created_at.isoformat(),
                        ),
                    )
                for fact_revision in all_revisions:
                    if fact_revision.fact_id in suppressed_ids:
                        continue
                    self._conn.execute(
                        """INSERT INTO fact_revisions
                           (revision_id, fact_id, version, content, reason, created_at)
                           VALUES (?, ?, ?, ?, ?, ?)""",
                        (
                            fact_revision.revision_id,
                            accepted_by_input.get(fact_revision.fact_id, fact_revision.fact_id),
                            fact_revision.version,
                            fact_revision.content,
                            fact_revision.reason,
                            fact_revision.created_at.isoformat(),
                        ),
                    )
                event_status = (
                    "deferred"
                    if result_payload.get("decision") == "identity_pending"
                    else "consolidated"
                )
                for review in reviews:
                    # Fact writes above can change an observed review target.
                    # Revalidate before completing the shared transaction.
                    self._validate_review_locked(review)
                    self._conn.execute(
                        """INSERT INTO source_review_records
                        (job_id, candidate_index, source_event_id, target_fact_id,
                         user_profile_id, scope, scope_id, reference)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            job_id,
                            review.candidate_index,
                            review.source_id,
                            review.target_fact_id,
                            review.user_profile_id,
                            review.scope,
                            review.scope_id,
                            review.model_dump_json(),
                        ),
                    )
                if resolution is not None:
                    assert resolution_review is not None
                    assert source_snapshot is not None
                    if len(accepted_chunks) != 1:
                        raise ValueError("Review resolution fact was suppressed or not accepted")
                    accepted = accepted_chunks[0]
                    self._conn.execute(
                        """UPDATE source_review_records
                           SET state='resolved', resolved_fact_id=?, resolved_version=?,
                               resolution_event_id=?, resolved_at=?
                           WHERE job_id=? AND candidate_index=? AND state='open'""",
                        (
                            accepted.id,
                            accepted.version,
                            source_snapshot.id,
                            committed_at.isoformat(),
                            resolution.review_job_id,
                            resolution.candidate_index,
                        ),
                    )
                    if self._conn.execute("SELECT changes()").fetchone()[0] != 1:
                        raise ValueError("Review is no longer open")
                    result_payload["resolved_review"] = {
                        "job_id": resolution.review_job_id,
                        "candidate_index": resolution.candidate_index,
                        "fact_id": accepted.id,
                        "version": accepted.version,
                    }
                if reviews:
                    result_payload["review_count"] = len(reviews)
                    result_payload["review_indices"] = [item.candidate_index for item in reviews]
                for event_id in processed_event_ids or []:
                    updated_event = self._conn.execute(
                        """UPDATE episodic_events SET status=?, error=NULL WHERE id=?""",
                        (event_status, event_id),
                    )
                    if updated_event.rowcount != 1:
                        raise ValueError(
                            f"Cannot mark missing episodic event as processed: {event_id}"
                        )
                result_payload.setdefault("fact_ids", [item.id for item in accepted_chunks])
                updated = self._conn.execute(
                    """UPDATE memory_jobs SET status='completed', result=?, lease_owner=NULL,
                       lease_token=NULL, lease_until=NULL, updated_at=?
                       WHERE id=? AND status='leased' AND lease_owner=? AND lease_token=?
                         AND lease_until > ?""",
                    (
                        json.dumps(result_payload),
                        committed_at.isoformat(),
                        job_id,
                        owner,
                        lease_token,
                        committed_at.isoformat(),
                    ),
                )
                if updated.rowcount != 1:
                    raise RuntimeError("Job lease was lost while committing fact")
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
            finally:
                self._transaction_active = False
            return True

    def capture_event_and_job(
        self,
        event: EpisodicEvent,
        job: DurableJob,
        *,
        suppression_source_ids: tuple[str, ...] = (),
    ) -> EpisodicEvent | None:
        """Atomically check suppression and persist the event and its job.

        Source aliases must come from the caller's verified host identity.
        Content suppression follows forget ordering: a fresh explicit write
        may supersede it, and automatic capture resumes only once it has been
        superseded. Neither may replay a forgotten source.
        """
        source_identity_key = _source_identity_key(event)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            self._transaction_active = True
            try:
                profile = event.metadata.get("user_profile_id")
                content_keys = [
                    compute_canonical_key(event.content, event.scope, event.scope_id, profile)
                ]
                if event.role != "user":
                    content_keys.append(
                        compute_canonical_key(
                            f"{event.role.capitalize()} reported: {event.content}",
                            event.scope,
                            event.scope_id,
                            profile,
                        )
                    )
                if (
                    job.kind == "extract"
                    and event.role == "assistant"
                    and self._contains_forgotten_id(event.content)
                ):
                    self._conn.commit()
                    return None
                content_blocked, _ = self._content_suppression_locked(
                    content_keys,
                    occurred_at=event.occurred_at,
                    explicit=job.kind in {"remember", "correct"},
                )
                if (
                    any(
                        self._source_suppressed_locked(source_id)
                        for source_id in (event.id, *suppression_source_ids)
                    )
                    or content_blocked
                    or (
                        job.kind == "correct"
                        and self.is_suppressed(fact_id=job.payload.get("target_fact_id"))
                    )
                ):
                    self._conn.commit()
                    return None
                existing_row = self._conn.execute(
                    """SELECT id, event_fingerprint, role, content, normalized_content, scope, scope_id,
                              source, hook_event, source_event_id, source_identity_key,
                              user_profile_id, session_id, metadata, status, error, created_at, occurred_at
                       FROM episodic_events
                       WHERE event_fingerprint=?
                          OR (? IS NOT NULL AND source_identity_key=?)""",
                    (event.event_fingerprint, source_identity_key, source_identity_key),
                ).fetchone()
                if existing_row is None:
                    self._conn.execute(
                        """INSERT INTO episodic_events
                           (id, event_fingerprint, role, content, normalized_content, scope, scope_id,
                            source, hook_event, source_event_id, source_identity_key, user_profile_id,
                            session_id, metadata, status, error, created_at, occurred_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        self._episodic_event_to_row(event),
                    )
                    stored_event = event
                else:
                    stored_event = self._row_to_episodic_event(existing_row)
                    if source_identity_key is not None and existing_row[10] == source_identity_key:
                        if (
                            stored_event.content != event.content
                            or stored_event.role != event.role
                            or stored_event.scope != event.scope
                            or stored_event.scope_id != event.scope_id
                        ):
                            raise EventIdentityConflict(
                                "Source event identity already has a different payload"
                            )

                existing_job = self._conn.execute(
                    "SELECT kind, payload FROM memory_jobs WHERE id=?", (job.id,)
                ).fetchone()
                if existing_job is None:
                    self._conn.execute(
                        """INSERT INTO memory_jobs
                           (id, kind, payload, status, attempt_count, max_attempts, available_at,
                            lease_owner, lease_token, lease_until, last_error, result, created_at, updated_at)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        self._job_to_row(job),
                    )
                elif (
                    str(existing_job[0]) != job.kind
                    or json.loads(existing_job[1] or "{}") != job.payload
                ):
                    raise ValueError("Job identity already has a different payload")
                self._conn.commit()
                return stored_event
            except BaseException:
                self._conn.rollback()
                raise
            finally:
                self._transaction_active = False

    def get_episodic_event(self, event_id: str) -> EpisodicEvent | None:
        with self._lock:
            row = self._conn.execute(
                """SELECT id, event_fingerprint, role, content, normalized_content, scope, scope_id,
                          source, hook_event, source_event_id, source_identity_key,
                          user_profile_id, session_id, metadata, status, error, created_at, occurred_at
                   FROM episodic_events WHERE id=?""",
                (event_id,),
            ).fetchone()
        return self._row_to_episodic_event(row) if row is not None else None

    def get_job(self, job_id: str) -> DurableJob | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, kind, payload, status, attempt_count, max_attempts, available_at, "
                "lease_owner, lease_token, lease_until, last_error, result, created_at, updated_at "
                "FROM memory_jobs WHERE id=?",
                (job_id,),
            ).fetchone()
        return self._row_to_job(row) if row else None

    def list_jobs(
        self,
        *,
        status: str | None = None,
        limit: int = 0,
        user_profile_id: str | None = None,
        project_id: str | None = None,
        workspace_id: str | None = None,
    ) -> list[DurableJob]:
        query = """SELECT id, kind, payload, status, attempt_count, max_attempts, available_at,
                   lease_owner, lease_token, lease_until, last_error, result, created_at, updated_at
                   FROM memory_jobs"""
        params: list[Any] = []
        clauses = []
        if status is not None:
            clauses.append("status=?")
            params.append(status)
        if user_profile_id is not None:
            clauses.extend(
                [
                    "json_extract(payload, '$.context.user_profile_id')=?",
                    "json_extract(payload, '$.context.project_id') IS ?",
                    "json_extract(payload, '$.context.workspace_id') IS ?",
                ]
            )
            params.extend([user_profile_id, project_id, workspace_id])
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY available_at ASC, created_at ASC"
        if limit > 0:
            query += " LIMIT ?"
            params.append(limit)
        with self._lock:
            rows = self._conn.execute(query, tuple(params)).fetchall()
        return [self._row_to_job(row) for row in rows]

    def job_summary(
        self,
        *,
        now: datetime,
        user_profile_id: str | None = None,
        project_id: str | None = None,
        workspace_id: str | None = None,
    ) -> dict[str, Any]:
        where, parameters = "", []
        if user_profile_id is not None:
            where = " WHERE json_extract(payload, '$.context.user_profile_id')=? AND json_extract(payload, '$.context.project_id') IS ? AND json_extract(payload, '$.context.workspace_id') IS ?"
            parameters = [user_profile_id, project_id, workspace_id]
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, COUNT(*), MIN(created_at), "
                "COALESCE(SUM(MAX(attempt_count-1, 0)), 0), "
                "COALESCE(SUM(provider_failures > 0), 0) FROM memory_jobs"
                + where
                + " GROUP BY status",
                parameters,
            ).fetchall()
        result: dict[str, Any] = {
            status: 0 for status in ("pending", "leased", "exhausted", "completed")
        }
        result.update(
            retry_count=0,
            waiting_for_provider=0,
            oldest_unfinished_seconds=0,
            oldest_pending_seconds=0,
        )
        for status, count, oldest, retries, provider_waits in rows:
            result[status] = count
            result["retry_count"] += retries
            if status == "pending":
                result["waiting_for_provider"] = provider_waits
            age = max(0, (now - datetime.fromisoformat(oldest)).total_seconds())
            if status != "completed":
                result["oldest_unfinished_seconds"] = max(result["oldest_unfinished_seconds"], age)
            if status == "pending":
                result["oldest_pending_seconds"] = age
        return result

    @contextmanager
    def read_snapshot(self) -> Iterator[None]:
        """Keep related reads on one SQLite snapshot without owning caller work."""
        with self._lock:
            savepoint = f"mnemos_read_{uuid4().hex}"
            self._conn.execute(f"SAVEPOINT {savepoint}")
            try:
                yield
            except BaseException:
                self._conn.execute(f"ROLLBACK TO SAVEPOINT {savepoint}")
                raise
            finally:
                self._conn.execute(f"RELEASE SAVEPOINT {savepoint}")

    def list_fact_evidence(self, fact_id: str) -> list[FactEvidence]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT evidence_id, fact_id, source_event_id, excerpt, source_ref, created_at
                 FROM fact_evidence WHERE fact_id=? ORDER BY created_at ASC""",
                (fact_id,),
            ).fetchall()
        return [
            FactEvidence(
                evidence_id=str(row[0]),
                fact_id=str(row[1]),
                source_event_id=str(row[2]) if row[2] is not None else None,
                excerpt=str(row[3]),
                source_ref=str(row[4]) if row[4] is not None else None,
                created_at=cast(datetime, self._parse_dt(str(row[5]))),
            )
            for row in rows
        ]

    def _related_forget_target(
        self, fact_id: str, *, expected_version: int, user_profile_id: str, project_id: str
    ) -> tuple[MemoryChunk, list[str]]:
        chunk = self.get(fact_id)
        if chunk is None:
            raise KeyError("Memory not found")
        if chunk.version != expected_version:
            raise ValueError("Forget preview is stale")
        if (
            chunk.metadata.get("user_profile_id") != user_profile_id
            or chunk.metadata.get("scope") != "project"
            or chunk.metadata.get("scope_id") != project_id
        ):
            raise ValueError("Related forget requires a project-scoped fact")
        assertions = [normalize_memory_text(chunk.content)]
        assertions.extend(
            normalize_memory_text(item.content) for item in self.list_fact_revisions(fact_id)
        )
        return chunk, list(dict.fromkeys(item for item in assertions if item))

    def _related_forget_fact_dependencies_locked(self, fact_id: str) -> tuple[set[str], set[str]]:
        """Return every source and job touched by the existing forget cleanup."""
        source_ids = {
            item.source_event_id
            for item in self.list_fact_evidence(fact_id)
            if item.source_event_id
        }
        job_ids: set[str] = set()
        for row in self._conn.execute(
            "SELECT id, json_extract(payload, '$.event_id') FROM memory_jobs "
            "WHERE json_extract(payload, '$.target_fact_id')=?",
            (fact_id,),
        ):
            job_ids.add(str(row[0]))
            if row[1]:
                source_ids.add(str(row[1]))
        for row in self._conn.execute(
            "SELECT memory_jobs.id, evidence.value FROM memory_jobs, "
            "json_each(payload, '$.evidence_ids') AS evidence "
            "WHERE json_extract(payload, '$.target_fact_id')=?",
            (fact_id,),
        ):
            job_ids.add(str(row[0]))
            if row[1]:
                source_ids.add(str(row[1]))
        return {str(item) for item in source_ids}, job_ids

    def _related_forget_source_detail_locked(
        self,
        source_event_id: str,
        assertions: list[str],
        *,
        match_type: str = "exact_assertion",
        user_profile_id: str,
        project_id: str,
    ) -> dict[str, Any] | None:
        job_id_rows = self._conn.execute(
            "SELECT id FROM memory_jobs WHERE json_extract(payload, '$.event_id')=? "
            "UNION SELECT memory_jobs.id FROM memory_jobs, "
            "json_each(payload, '$.evidence_ids') AS evidence "
            "WHERE evidence.value=? ORDER BY id",
            (source_event_id, source_event_id),
        ).fetchall()
        job_ids = sorted(str(row[0]) for row in job_id_rows)
        derived_fact_rows = self._conn.execute(
            "SELECT fact_id FROM fact_evidence WHERE source_event_id=? "
            "UNION SELECT json_extract(payload, '$.target_fact_id') FROM memory_jobs "
            "WHERE json_extract(payload, '$.event_id')=? "
            "UNION SELECT json_extract(memory_jobs.payload, '$.target_fact_id') "
            "FROM memory_jobs, json_each(payload, '$.evidence_ids') AS evidence "
            "WHERE evidence.value=? ORDER BY fact_id",
            (source_event_id, source_event_id, source_event_id),
        ).fetchall()
        derived_fact_ids = sorted(str(row[0]) for row in derived_fact_rows if row[0] is not None)
        event = self.get_episodic_event(source_event_id)
        if event is None:
            return {
                "source_event_id": source_event_id,
                "status": "expired",
                "content": "",
                "match_type": match_type,
                "matched_assertions": [],
                "job_ids": job_ids,
                "derived_fact_ids": derived_fact_ids,
                "scope": None,
                "scope_id": None,
                "user_profile_id": None,
                "explicit_remember": None,
                "selection_allowed": False,
                "source_allowed": False,
            }
        metadata_profile = event.metadata.get("user_profile_id")
        if metadata_profile is None:
            metadata_profile = event.metadata.get("profile_id")
        source_allowed = (
            event.scope == "project"
            and event.scope_id == project_id
            and metadata_profile == user_profile_id
            and event.metadata.get("scope") in (None, "project")
            and event.metadata.get("scope_id") in (None, project_id)
        )
        if not source_allowed:
            return {
                "source_event_id": event.id,
                "status": "blocked",
                "content": "",
                "match_type": match_type,
                "matched_assertions": [],
                "job_ids": [],
                "derived_fact_ids": [],
                "scope": None,
                "scope_id": None,
                "user_profile_id": None,
                "explicit_remember": None,
                "source_allowed": False,
                "reason": "linked_source_out_of_scope",
            }
        normalized = event.normalized_content or normalize_memory_text(event.content)
        matches = [assertion for assertion in assertions if assertion in normalized]
        return {
            "source_event_id": event.id,
            "status": event.status,
            "content": event.content,
            "match_type": (
                match_type
                if match_type != "exact_assertion" or matches
                else "linked_capture_source"
            ),
            "matched_assertions": matches,
            "job_ids": job_ids,
            "derived_fact_ids": derived_fact_ids,
            "scope": event.scope,
            "scope_id": event.scope_id,
            "user_profile_id": metadata_profile,
            "explicit_remember": event.metadata.get("explicit_remember"),
            "source_allowed": True,
        }

    def _related_forget_preview_locked(
        self,
        *,
        fact_id: str,
        expected_version: int,
        user_profile_id: str,
        project_id: str,
        limit: int,
    ) -> dict[str, Any]:
        target, assertions = self._related_forget_target(
            fact_id,
            expected_version=expected_version,
            user_profile_id=user_profile_id,
            project_id=project_id,
        )
        revisions = self.list_fact_revisions(fact_id)
        target_source_event_id_set, target_job_id_set = (
            self._related_forget_fact_dependencies_locked(target.id)
        )
        target_source_event_ids = sorted(target_source_event_id_set)
        target_job_ids = sorted(target_job_id_set)
        target_source_details: list[dict[str, Any]] = []
        target_source_overflow = len(target_source_event_ids) > limit
        target_omitted_source_event_ids = target_source_event_ids[limit:]
        for source_event_id in target_source_event_ids[:limit]:
            detail = self._related_forget_source_detail_locked(
                source_event_id,
                assertions,
                match_type="linked_target_source",
                user_profile_id=user_profile_id,
                project_id=project_id,
            )
            if detail is None:
                detail = {
                    "source_event_id": source_event_id,
                    "status": "expired",
                    "content": "",
                    "match_type": "linked_target_source",
                    "matched_assertions": [],
                    "job_ids": [],
                    "derived_fact_ids": [],
                    "scope": None,
                    "scope_id": None,
                    "user_profile_id": None,
                    "explicit_remember": None,
                }
            target_source_details.append(detail)
        # Both vectors were stored with the document embedding role. This is
        # advisory discovery, not evidence that two assertions mean the same thing.
        # Avoid provider calls and retrieval side effects in this read-only path.
        similarity_limit = 20
        target_vector = target.embedding
        similarity_available = bool(
            target_vector
            and all(math.isfinite(value) for value in target_vector)
            and any(value != 0 for value in target_vector)
        )
        exact: list[tuple[MemoryChunk, list[str], float | None]] = []
        similar: list[tuple[MemoryChunk, list[str], float | None]] = []
        similar_count = 0
        unsearchable_count = 0
        rows = self._conn.execute(
            f"SELECT {self._CHUNK_SELECT_COLUMNS} FROM memory_chunks "
            "WHERE (user_profile_id=? OR json_extract(metadata, '$.user_profile_id')=?) "
            "AND json_extract(metadata, '$.scope')='project' "
            "AND json_extract(metadata, '$.scope_id')=? AND id != ? ORDER BY id",
            (user_profile_id, user_profile_id, project_id, fact_id),
        )
        for row in rows:
            chunk = self._row_to_chunk(row)
            if (
                chunk.metadata.get("user_profile_id") != user_profile_id
                or chunk.metadata.get("scope") != "project"
                or chunk.metadata.get("scope_id") != project_id
            ):
                continue
            if chunk.metadata.get("source") not in {"sleep_consolidation", "captured_passthrough"}:
                continue
            normalized = normalize_memory_text(chunk.content)
            matches = [assertion for assertion in assertions if assertion in normalized]
            if matches:
                # One extra exact result is sufficient to detect overflow.
                if len(exact) <= limit:
                    exact.append((chunk, matches, None))
                continue
            if not similarity_available:
                continue
            vector = chunk.embedding
            if (
                not vector
                or target_vector is None
                or len(vector) != len(target_vector)
                or not all(math.isfinite(value) for value in vector)
                or not any(value != 0 for value in vector)
            ):
                unsearchable_count += 1
                continue
            score = cosine_similarity(target_vector, vector)
            if not math.isfinite(score) or score <= 0:
                continue
            similar_count += 1
            similar.append((chunk, [], round(score, 8)))
            similar.sort(key=lambda item: (-cast(float, item[2]), item[0].id))
            del similar[similarity_limit:]

        def vector_digest(vector: list[float] | None) -> str:
            return hashlib.sha256(
                json.dumps(vector, separators=(",", ":")).encode("utf-8")
            ).hexdigest()

        similarity_search = {
            "status": "available" if similarity_available else "unavailable",
            "method": "stored_current_document_cosine",
            "limit": similarity_limit,
            "truncated": similar_count > similarity_limit,
            "unsearchable_fact_count": unsearchable_count,
            "exhaustive": False,
            "limitations": [
                "Similarity is advisory and does not establish a copied assertion.",
                "Historical-only meanings and unindexed episodic paraphrases may be missed.",
            ],
        }
        ranked = exact + similar
        candidate_overflow = len(ranked) > limit
        candidates: list[dict[str, Any]] = []
        for chunk, matches, candidate_score in ranked[:limit]:
            source_event_id_set, candidate_job_id_set = (
                self._related_forget_fact_dependencies_locked(chunk.id)
            )
            source_event_ids = sorted(source_event_id_set)
            candidates.append(
                {
                    "fact_id": chunk.id,
                    "version": chunk.version,
                    "content": chunk.content,
                    "match_type": "exact_assertion" if matches else "similarity_candidate",
                    "record_kind": (
                        "captured_evidence"
                        if chunk.metadata.get("source") == "captured_passthrough"
                        else "memory"
                    ),
                    "assertion_status": assertion_status(chunk),
                    "matched_assertions": matches,
                    "similarity": candidate_score,
                    "embedding_digest": vector_digest(chunk.embedding),
                    "source_event_ids": source_event_ids,
                    "job_ids": sorted(candidate_job_id_set),
                }
            )

        source_events: list[dict[str, Any]] = []
        source_overflow = False
        event_patterns = [f"%{assertion}%" for assertion in assertions]
        pattern_clause = (
            " OR ".join(
                "COALESCE(NULLIF(normalized_content, ''), lower(content)) LIKE ?"
                for _ in assertions
            )
            or "0"
        )
        event_query = f"""
            SELECT id, event_fingerprint, role, content, normalized_content, scope, scope_id,
                   source, hook_event, source_event_id, source_identity_key,
                   user_profile_id, session_id, metadata, status, error, created_at, occurred_at
            FROM episodic_events
            WHERE scope=? AND scope_id=? AND user_profile_id=?
              AND ({pattern_clause})
            ORDER BY occurred_at ASC, id ASC
        """
        event_params: list[Any] = ["project", project_id, user_profile_id, *event_patterns]
        for event_row in self._conn.execute(event_query, tuple(event_params)):
            event = self._row_to_episodic_event(event_row)
            metadata_profile = event.metadata.get("user_profile_id")
            if metadata_profile is None:
                metadata_profile = event.metadata.get("profile_id")
            if metadata_profile is not None and metadata_profile != user_profile_id:
                continue
            metadata_scope = event.metadata.get("scope")
            if metadata_scope is not None and metadata_scope != "project":
                continue
            metadata_scope_id = event.metadata.get("scope_id")
            if metadata_scope_id is not None and metadata_scope_id != project_id:
                continue
            if event.metadata.get("explicit_remember") is not False:
                continue
            normalized = event.normalized_content or normalize_memory_text(event.content)
            matches = [assertion for assertion in assertions if assertion in normalized]
            if not matches:
                continue
            if len(source_events) >= limit:
                source_overflow = True
                break
            detail = self._related_forget_source_detail_locked(
                event.id,
                assertions,
                match_type="exact_assertion",
                user_profile_id=user_profile_id,
                project_id=project_id,
            )
            if detail is None or detail.get("source_allowed") is not True:
                continue
            detail["selection_allowed"] = True
            source_events.append(detail)

        source_by_id = {item["source_event_id"]: item for item in source_events}
        for candidate in candidates:
            required_source_ids: list[str] = []
            expired_source_ids: list[str] = []
            blocked_source_ids: list[str] = []
            unlisted_source_ids: list[str] = []
            for source_event_id in candidate["source_event_ids"]:
                detail = source_by_id.get(source_event_id)
                if detail is not None:
                    if detail.get("status") == "expired":
                        expired_source_ids.append(source_event_id)
                    elif detail.get("selection_allowed", False):
                        required_source_ids.append(source_event_id)
                    else:
                        blocked_source_ids.append(source_event_id)
                    continue
                linked_event = self.get_episodic_event(source_event_id)
                if linked_event is None:
                    expired_source_ids.append(source_event_id)
                    if len(source_events) >= limit:
                        unlisted_source_ids.append(source_event_id)
                        source_overflow = True
                        continue
                    expired = self._related_forget_source_detail_locked(
                        source_event_id,
                        assertions,
                        match_type="expired_linked_source",
                        user_profile_id=user_profile_id,
                        project_id=project_id,
                    )
                    if expired is not None:
                        source_events.append(expired)
                        source_by_id[source_event_id] = expired
                    continue
                metadata_profile = linked_event.metadata.get("user_profile_id")
                if metadata_profile is None:
                    metadata_profile = linked_event.metadata.get("profile_id")
                eligible = (
                    linked_event.scope == "project"
                    and linked_event.scope_id == project_id
                    and metadata_profile in (None, user_profile_id)
                    and linked_event.metadata.get("scope") in (None, "project")
                    and linked_event.metadata.get("scope_id") in (None, project_id)
                    and linked_event.metadata.get("explicit_remember") is False
                )
                if not eligible:
                    if len(source_events) >= limit:
                        unlisted_source_ids.append(source_event_id)
                        source_overflow = True
                        blocked_source_ids.append(source_event_id)
                        continue
                    blocked = self._related_forget_source_detail_locked(
                        source_event_id,
                        assertions,
                        match_type="blocked_linked_source",
                        user_profile_id=user_profile_id,
                        project_id=project_id,
                    )
                    if blocked is not None:
                        blocked["reason"] = "linked_source_not_eligible_capture"
                        blocked["selection_allowed"] = False
                        source_events.append(blocked)
                        source_by_id[source_event_id] = blocked
                    blocked_source_ids.append(source_event_id)
                    continue
                linked = self._related_forget_source_detail_locked(
                    source_event_id,
                    assertions,
                    match_type="linked_capture_source",
                    user_profile_id=user_profile_id,
                    project_id=project_id,
                )
                if linked is not None:
                    if len(source_events) >= limit:
                        unlisted_source_ids.append(source_event_id)
                        source_overflow = True
                        continue
                    source_events.append(linked)
                    linked["selection_allowed"] = True
                    source_by_id[source_event_id] = linked
                    required_source_ids.append(source_event_id)
            candidate["required_source_event_ids"] = required_source_ids
            candidate["expired_source_event_ids"] = expired_source_ids
            candidate["blocked_source_event_ids"] = blocked_source_ids
            candidate["unlisted_source_event_ids"] = unlisted_source_ids

        complete = not candidate_overflow and not source_overflow and not target_source_overflow
        target_digest: dict[str, Any] = {
            "fact_id": target.id,
            "version": target.version,
            "content": normalize_memory_text(target.content),
            "record_kind": (
                "captured_evidence"
                if target.metadata.get("source") == "captured_passthrough"
                else "memory"
            ),
            "assertion_status": assertion_status(target),
            "embedding_digest": vector_digest(target.embedding),
            "source_event_ids": target_source_event_ids,
            "job_ids": target_job_ids,
            "affected_sources": target_source_details,
            "omitted_source_event_ids": target_omitted_source_event_ids,
        }
        digest_state: dict[str, Any] = {
            "target": target_digest,
            "scope": {"user_profile_id": user_profile_id, "project_id": project_id},
            "limit": limit,
            "assertions": assertions,
            "similarity_search": similarity_search,
            "embedding_identity": self._meta_value("embedding_identity"),
            "candidates": [
                {
                    "fact_id": item["fact_id"],
                    "version": item["version"],
                    "content": normalize_memory_text(item["content"]),
                    "match_type": item["match_type"],
                    "record_kind": item["record_kind"],
                    "assertion_status": item["assertion_status"],
                    "similarity": item["similarity"],
                    "embedding_digest": item["embedding_digest"],
                    "source_event_ids": item["source_event_ids"],
                    "job_ids": item["job_ids"],
                    "required_source_event_ids": item["required_source_event_ids"],
                    "expired_source_event_ids": item["expired_source_event_ids"],
                    "blocked_source_event_ids": item["blocked_source_event_ids"],
                    "unlisted_source_event_ids": item["unlisted_source_event_ids"],
                }
                for item in candidates
            ],
            "source_events": [
                {
                    "source_event_id": item["source_event_id"],
                    "status": item["status"],
                    "content": normalize_memory_text(item["content"]),
                    "job_ids": item["job_ids"],
                    "derived_fact_ids": item["derived_fact_ids"],
                    "selection_allowed": item.get("selection_allowed", False),
                    "source_allowed": item.get("source_allowed", False),
                    "reason": item.get("reason"),
                }
                for item in source_events
            ],
            "complete": complete,
        }
        digest = hashlib.sha256(
            json.dumps(digest_state, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return {
            "matching_policy": "exact_assertion_and_advisory_similarity",
            "matching_guidance": (
                "Match type describes text overlap or similarity, not assertion status. "
                "Captured evidence is unverified conversation and may be outdated. "
                "Asserted is a stored claim, not an independent truth judgment. "
                "Every selected record still requires explicit source review."
            ),
            "similarity_search": similarity_search,
            "scope": {
                "user_profile_id": user_profile_id,
                "project_id": project_id,
            },
            "target": {
                "fact_id": target.id,
                "version": target.version,
                "content": target.content,
                "current_assertion": target.content,
                "record_kind": target_digest["record_kind"],
                "assertion_status": target_digest["assertion_status"],
                "historical_assertions": [item.content for item in revisions],
                "source_event_ids": target_source_event_ids,
                "job_ids": target_job_ids,
                "affected_sources": target_source_details,
                "omitted_source_event_ids": target_omitted_source_event_ids,
            },
            "candidates": candidates,
            "source_events": source_events,
            "complete": complete,
            "limit": limit,
            "preview_digest": digest,
            "apply_preconditions": (
                {
                    "fact_id": target.id,
                    "expected_version": target.version,
                    "preview_digest": digest,
                    "preview_limit": limit,
                }
                if complete
                else None
            ),
        }

    def preview_related_forget(
        self,
        *,
        fact_id: str,
        expected_version: int,
        user_profile_id: str,
        project_id: str,
        limit: int = 100,
    ) -> dict[str, Any]:
        with self._lock:
            return self._related_forget_preview_locked(
                fact_id=fact_id,
                expected_version=expected_version,
                user_profile_id=user_profile_id,
                project_id=project_id,
                limit=max(1, min(limit, 500)),
            )

    def _forget_fact_locked(
        self,
        fact_id: str,
        *,
        expected_version: int,
        preserve_shared_sources: bool = False,
        record_suppressions: bool = True,
        remove_raw_copies: bool = False,
    ) -> bool:
        chunk = self.get(fact_id)
        if chunk is None:
            return False
        if chunk.version != expected_version:
            raise VersionConflict("Forget version conflict")
        evidence = self.list_fact_evidence(fact_id)
        event_ids = {item.source_event_id for item in evidence if item.source_event_id}
        event_ids.update(
            row[0]
            for row in self._conn.execute(
                "SELECT json_extract(payload, '$.event_id') FROM memory_jobs "
                "WHERE json_extract(payload, '$.target_fact_id')=?",
                (fact_id,),
            ).fetchall()
            if row[0]
        )
        event_ids.update(
            row[0]
            for row in self._conn.execute(
                "SELECT evidence.value FROM memory_jobs, json_each(payload, '$.evidence_ids') AS evidence "
                "WHERE json_extract(payload, '$.target_fact_id')=?",
                (fact_id,),
            ).fetchall()
            if row[0]
        )
        scope = chunk.metadata.get("scope", "unassigned")
        scope_id = chunk.metadata.get("scope_id")
        profile = chunk.metadata.get("user_profile_id")
        current_key = chunk.canonical_key or compute_canonical_key(
            chunk.content, scope, scope_id, profile
        )
        forgotten_texts = {current_key: chunk.content}
        for revision in self.list_fact_revisions(fact_id):
            key = compute_canonical_key(revision.content, scope, scope_id, profile)
            if key in forgotten_texts:
                continue
            # An older wording that another live fact asserts independently is
            # not what the user forgot. Suppressing it would starve that fact of
            # evidence and delete it on restore.
            if self._conn.execute(
                "SELECT 1 FROM memory_chunks WHERE canonical_key=? AND id != ? LIMIT 1",
                (key, fact_id),
            ).fetchone():
                continue
            forgotten_texts[key] = revision.content
        stamp = datetime.now(timezone.utc).isoformat()
        if record_suppressions:
            for key in forgotten_texts:
                self._insert_suppression_locked(
                    fact_id=fact_id, canonical_key=key, created_at=stamp
                )
            for absorbed_id in chunk.metadata.get("absorbed_captured_ids", []):
                self._insert_suppression_locked(fact_id=absorbed_id, created_at=stamp)
        for event_id in event_ids:
            shared = (
                preserve_shared_sources
                and self._conn.execute(
                    "SELECT 1 FROM fact_evidence WHERE source_event_id=? AND fact_id != ? LIMIT 1",
                    (event_id, fact_id),
                ).fetchone()
            )
            if record_suppressions:
                self._insert_suppression_locked(
                    fact_id=fact_id, source_event_id=event_id, created_at=stamp
                )
            if not shared:
                self._conn.execute("DELETE FROM episodic_events WHERE id=?", (event_id,))
                self._conn.execute("DELETE FROM fact_evidence WHERE source_event_id=?", (event_id,))
                self._complete_forgotten_jobs_locked(event_id, stamp)
        if remove_raw_copies:
            self._forget_raw_copies_locked(forgotten_texts, chunk=chunk, stamp=stamp)
        self._conn.execute(
            "UPDATE memory_jobs SET status='completed', result=?, last_error=NULL, "
            "lease_owner=NULL, lease_token=NULL, lease_until=NULL, updated_at=?, "
            "payload=json_remove(payload, '$.content') WHERE json_extract(payload, '$.target_fact_id')=?",
            (json.dumps({"decision": "forgotten"}), stamp, fact_id),
        )
        self._conn.execute("DELETE FROM fact_evidence WHERE fact_id=?", (fact_id,))
        self._conn.execute(
            "DELETE FROM retrieval_feedback_events WHERE EXISTS "
            "(SELECT 1 FROM json_each(chunk_ids) WHERE value=?)",
            (fact_id,),
        )
        if self._sqlite_vec_enabled and self._vec_table_exists():
            self._conn.execute(
                "DELETE FROM memory_vec WHERE rowid IN "
                "(SELECT rowid FROM memory_chunks WHERE id=?)",
                (fact_id,),
            )
        self._invalidate_graph_derivation_locked({fact_id})
        self._conn.execute("DELETE FROM memory_chunks WHERE id=?", (fact_id,))
        return True

    def _forget_raw_copies_locked(
        self, forgotten_texts: dict[str, str], *, chunk: MemoryChunk, stamp: str
    ) -> None:
        """Remove pipeline copies of forgotten wording that no remaining fact cites.

        A copy is a deferred provisional capture, or an event whose job can
        still run: pending, failed or exhausted. Such copies would otherwise
        keep the text until retention and feed it back into later prediction
        prompts. Copies whose job is leased are left to the commit-time
        ordering check, which records them as suppressed without revoking a
        live worker's lease. Events outside the pipeline are left alone.
        """
        scope = chunk.metadata.get("scope", "unassigned")
        scope_id = chunk.metadata.get("scope_id")
        profile = chunk.metadata.get("user_profile_id")
        normalized: set[str] = set()
        for text in forgotten_texts.values():
            normalized.add(normalize_memory_text(text))
            attributed = re.match(r"(?:User|Assistant|Tool|System) reported: ", text)
            if attributed:
                normalized.add(normalize_memory_text(text[attributed.end() :]))
        cutoff = cast(datetime, self._parse_dt(stamp))
        placeholders = ",".join("?" for _ in normalized)
        rows = self._conn.execute(
            f"""SELECT id, role, content, occurred_at, metadata FROM episodic_events AS e
                WHERE scope=? AND scope_id IS ? AND normalized_content IN ({placeholders})
                  AND NOT EXISTS (SELECT 1 FROM fact_evidence WHERE source_event_id=e.id)
                  AND NOT EXISTS (
                      SELECT 1 FROM memory_jobs
                      WHERE status='leased' AND json_extract(payload, '$.event_id')=e.id
                  )
                  AND (
                      e.status='deferred'
                      OR EXISTS (
                          SELECT 1 FROM memory_jobs
                          WHERE status IN ('pending', 'failed', 'exhausted')
                            AND json_extract(payload, '$.event_id')=e.id
                      )
                  )""",
            (scope, scope_id, *normalized),
        ).fetchall()
        for event_id, role, content, occurred_at, raw_metadata in rows:
            if json.loads(raw_metadata or "{}").get("user_profile_id") != profile:
                continue
            occurred = self._parse_dt(str(occurred_at))
            if occurred is None or occurred > cutoff:
                continue
            text = str(content)
            spoken = text if role == "user" else f"{str(role).capitalize()} reported: {text}"
            event_keys = {
                compute_canonical_key(text, scope, scope_id, profile),
                compute_canonical_key(spoken, scope, scope_id, profile),
            }
            if event_keys.isdisjoint(forgotten_texts):
                continue
            self._conn.execute("DELETE FROM episodic_events WHERE id=?", (event_id,))
            self._complete_forgotten_jobs_locked(str(event_id), stamp)

    def _suppress_related_source_locked(self, source_event_id: str, *, fact_id: str) -> None:
        event = self.get_episodic_event(source_event_id)
        if event is None:
            return
        stamp = datetime.now(timezone.utc).isoformat()
        shared = self._conn.execute(
            "SELECT 1 FROM fact_evidence WHERE source_event_id=? AND fact_id != ? LIMIT 1",
            (source_event_id, fact_id),
        ).fetchone()
        self._insert_suppression_locked(
            fact_id=fact_id, source_event_id=source_event_id, created_at=stamp
        )
        if shared:
            raise ValueError("Source selection would remove an unselected derived fact")
        self._conn.execute("DELETE FROM episodic_events WHERE id=?", (source_event_id,))
        self._conn.execute("DELETE FROM fact_evidence WHERE source_event_id=?", (source_event_id,))
        self._complete_forgotten_jobs_locked(source_event_id, stamp)

    def forget_related(
        self,
        *,
        fact_id: str,
        expected_version: int,
        user_profile_id: str,
        project_id: str,
        preview_digest: str,
        selected_fact_ids: list[str],
        selected_source_event_ids: list[str],
        limit: int = 100,
    ) -> dict[str, Any]:
        if len(set(selected_fact_ids)) != len(selected_fact_ids):
            raise RelatedForgetSelectionInvalid("Duplicate selected fact IDs")
        if len(set(selected_source_event_ids)) != len(selected_source_event_ids):
            raise RelatedForgetSelectionInvalid("Duplicate selected source event IDs")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            self._transaction_active = True
            try:
                try:
                    preview = self._related_forget_preview_locked(
                        fact_id=fact_id,
                        expected_version=expected_version,
                        user_profile_id=user_profile_id,
                        project_id=project_id,
                        limit=max(1, min(limit, 500)),
                    )
                except ValueError as exc:
                    if str(exc) == "Forget preview is stale":
                        raise RelatedForgetPreviewStale() from exc
                    raise
                if not preview["complete"]:
                    raise RelatedForgetPreviewIncomplete()
                if preview["preview_digest"] != preview_digest:
                    raise RelatedForgetPreviewStale()
                candidates = {item["fact_id"]: item for item in preview["candidates"]}
                sources = {item["source_event_id"]: item for item in preview["source_events"]}
                selected_facts = [item for item in selected_fact_ids if item != fact_id]
                unknown_facts = set(selected_facts) - set(candidates)
                if unknown_facts:
                    raise RelatedForgetSelectionInvalid()
                unknown_sources = set(selected_source_event_ids) - set(sources)
                if unknown_sources:
                    raise RelatedForgetSelectionInvalid()
                selected_sources = set(selected_source_event_ids)
                for selected_id in selected_facts:
                    candidate = candidates[selected_id]
                    if candidate["blocked_source_event_ids"]:
                        raise RelatedForgetSelectionConflict(
                            "Selected fact has an unavailable linked source"
                        )
                    for source_id in candidate["expired_source_event_ids"]:
                        source = sources.get(source_id)
                        if source is None:
                            raise RelatedForgetPreviewStale()
                        dependencies = set(source["derived_fact_ids"])
                        unselected_dependencies = dependencies - set(selected_facts) - {fact_id}
                        if unselected_dependencies:
                            raise RelatedForgetSelectionConflict(
                                "Source selection would remove an unselected derived fact"
                            )
                    missing = set(candidate["required_source_event_ids"]) - selected_sources
                    if missing:
                        raise RelatedForgetSourceSelectionRequired()
                for selected_id in selected_sources:
                    if not sources[selected_id].get("selection_allowed", False):
                        raise RelatedForgetSelectionConflict(
                            "Selected source is not an eligible capture"
                        )
                    dependencies = set(sources[selected_id]["derived_fact_ids"])
                    unselected_dependencies = dependencies - set(selected_facts) - {fact_id}
                    if unselected_dependencies:
                        raise RelatedForgetSelectionConflict(
                            "Source selection would remove an unselected derived fact"
                        )
                for source in preview["target"]["affected_sources"]:
                    dependencies = set(source["derived_fact_ids"])
                    unselected_dependencies = dependencies - set(selected_facts) - {fact_id}
                    if unselected_dependencies:
                        raise RelatedForgetSelectionConflict(
                            "Target cleanup would remove an unselected derived fact"
                        )
                    if source["status"] != "expired" and (
                        source["scope"] != "project"
                        or source["scope_id"] != project_id
                        or source.get("source_allowed") is not True
                    ):
                        raise ValueError("Target cleanup has an out-of-scope linked source")

                target = self.get(fact_id)
                if target is None or target.version != expected_version:
                    raise RelatedForgetPreviewStale()
                changed_ids = [fact_id]
                if not self._forget_fact_locked(
                    fact_id, expected_version=expected_version, preserve_shared_sources=True
                ):
                    raise KeyError("Memory not found")
                for selected_id in selected_facts:
                    candidate = self.get(selected_id)
                    if candidate is None:
                        raise RelatedForgetPreviewStale()
                    self._forget_fact_locked(
                        selected_id,
                        expected_version=candidate.version,
                        preserve_shared_sources=True,
                    )
                    changed_ids.append(selected_id)
                for source_id in selected_sources:
                    if self.get_episodic_event(source_id) is not None:
                        self._suppress_related_source_locked(source_id, fact_id=fact_id)
                retained_candidates = [
                    candidate
                    for candidate in candidates.values()
                    if self.get(candidate["fact_id"]) is not None
                ]
                # Count only the permitted preview records, while the same write
                # transaction still owns the snapshot. Advisory matches are not
                # proof of copied assertions, even when the count is zero.
                deletion_coverage = {
                    "selection": (
                        "reviewed_selection"
                        if selected_facts or selected_sources
                        else "target_only"
                    ),
                    "retained_exact_fact_count": sum(
                        candidate["match_type"] == "exact_assertion"
                        for candidate in retained_candidates
                    ),
                    "retained_advisory_fact_count": sum(
                        candidate["match_type"] == "similarity_candidate"
                        for candidate in retained_candidates
                    ),
                    "retained_eligible_source_event_count": sum(
                        source.get("selection_allowed") is True
                        and self.get_episodic_event(source["source_event_id"]) is not None
                        for source in sources.values()
                    ),
                    "semantic_erasure_proven": False,
                }
                self._conn.commit()
                return {
                    "status": "committed",
                    "forgotten": True,
                    "fact_id": fact_id,
                    "selected_fact_ids": changed_ids,
                    "selected_source_event_ids": sorted(selected_sources),
                    "erasure_scope": "live_memory_and_replay_suppression",
                    "deletion_coverage": deletion_coverage,
                }
            except BaseException:
                self._conn.rollback()
                raise
            finally:
                self._transaction_active = False

    def forget_fact(self, fact_id: str, *, expected_version: int) -> bool:
        """Erase live derivations and atomically leave content-free replay suppressions."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            self._transaction_active = True
            try:
                forgotten = self._forget_fact_locked(
                    fact_id,
                    expected_version=expected_version,
                    preserve_shared_sources=False,
                    remove_raw_copies=True,
                )
                if not forgotten:
                    self._conn.rollback()
                    return False
                self._conn.commit()
                return True
            except Exception:
                self._conn.rollback()
                raise
            finally:
                self._transaction_active = False

    def enforce_suppressions(self) -> dict[str, int]:
        """Apply the stored forget ordering to every row, as after a restore.

        Removal records no new suppressions: a restored store must reach the
        live store's decisions, not widen them.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            self._transaction_active = True
            try:
                removed_facts = 0
                for chunk in self.get_all():
                    if self._fact_blocked_locked(chunk) and self._forget_fact_locked(
                        chunk.id, expected_version=chunk.version, record_suppressions=False
                    ):
                        removed_facts += 1
                removed_events = self._remove_blocked_events_locked()
                self._conn.commit()
                return {"facts": removed_facts, "events": removed_events}
            except Exception:
                self._conn.rollback()
                raise
            finally:
                self._transaction_active = False

    def _fact_blocked_locked(self, chunk: MemoryChunk) -> bool:
        if self._conn.execute(
            "SELECT 1 FROM memory_suppressions WHERE fact_id=? LIMIT 1", (chunk.id,)
        ).fetchone():
            return True
        key = chunk.canonical_key or compute_canonical_key(
            chunk.content,
            chunk.metadata.get("scope", "unassigned"),
            chunk.metadata.get("scope_id"),
            chunk.metadata.get("user_profile_id"),
        )
        blocked, _ = self._content_suppression_locked(
            [key], occurred_at=chunk.last_observed_at or chunk.created_at, explicit=False
        )
        return blocked

    def _remove_blocked_events_locked(self) -> int:
        stamp = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            "UPDATE memory_jobs SET status='completed', "
            'result=\'{"decision":"suppressed"}\', lease_owner=NULL, lease_token=NULL, '
            "lease_until=NULL WHERE json_extract(payload, '$.event_id') IN "
            "(SELECT source_event_id FROM memory_suppressions WHERE source_event_id IS NOT NULL)"
        )
        removed = int(
            self._conn.execute(
                "DELETE FROM episodic_events WHERE id IN "
                "(SELECT source_event_id FROM memory_suppressions "
                "WHERE source_event_id IS NOT NULL)"
            ).rowcount
        )
        suppressed_keys = {
            str(row[0])
            for row in self._conn.execute(
                "SELECT canonical_key FROM memory_suppressions WHERE canonical_key IS NOT NULL"
            )
        }
        if not suppressed_keys:
            return removed
        rows = self._conn.execute(
            """SELECT id, role, content, scope, scope_id, occurred_at, metadata
               FROM episodic_events AS e
               WHERE NOT EXISTS (SELECT 1 FROM fact_evidence WHERE source_event_id=e.id)"""
        ).fetchall()
        for event_id, role, content, scope, scope_id, occurred_at, raw_metadata in rows:
            metadata = json.loads(raw_metadata or "{}")
            profile = metadata.get("user_profile_id")
            text = str(content)
            spoken = text if role == "user" else f"{str(role).capitalize()} reported: {text}"
            keys = {
                compute_canonical_key(text, str(scope), scope_id, profile),
                compute_canonical_key(spoken, str(scope), scope_id, profile),
            }
            if keys.isdisjoint(suppressed_keys):
                continue
            blocked, _ = self._content_suppression_locked(
                keys,
                occurred_at=self._parse_dt(str(occurred_at)) or datetime.now(timezone.utc),
                explicit=bool(metadata.get("explicit_remember")),
            )
            if blocked:
                self._conn.execute("DELETE FROM episodic_events WHERE id=?", (event_id,))
                self._complete_forgotten_jobs_locked(str(event_id), stamp)
                removed += 1
        return removed

    def _validate_review_locked(self, review: SourceReviewReference) -> None:
        event = self.get_episodic_event(review.source_id)
        if event is None or self.is_suppressed(source_event_id=review.source_id):
            raise ValueError("Review source is missing or suppressed")
        target = self.get(review.target_fact_id) if review.target_fact_id is not None else None
        if review.target_fact_id is not None and self.is_suppressed(fact_id=review.target_fact_id):
            raise ValueError("Review target is suppressed")
        excerpt = review.resolve_source(event, target=target)
        excerpt_blocked, _ = self._content_suppression_locked(
            [compute_canonical_key(excerpt, review.scope, review.scope_id, review.user_profile_id)],
            occurred_at=event.occurred_at,
            explicit=False,
        )
        if excerpt_blocked or (
            event.role == "assistant" and self._contains_forgotten_id(event.content)
        ):
            raise ValueError("Review source assertion is suppressed")

    def _validate_resolution_locked(
        self,
        resolution: ReviewResolutionReference,
        *,
        source_snapshot: EpisodicEvent,
        lease_kind: str,
        leased_payload: dict[str, Any],
        processed_event_ids: list[str] | None,
        fact_chunks: list[MemoryChunk],
        evidence: list[FactEvidence] | None,
        expected_versions: dict[str, int] | None,
    ) -> tuple[SourceReviewReference, str]:
        if lease_kind not in {"remember", "correct"}:
            raise ValueError("Review resolutions require an explicit remember or correct job")
        if leased_payload.get("review_resolution") != resolution.model_dump(mode="json"):
            raise ValueError("Review resolution does not match the leased job")
        if (
            source_snapshot.role != "user"
            or source_snapshot.metadata.get("source_kind") != "explicit_review_resolution"
        ):
            raise ValueError("Review resolutions require a direct user clarification source")
        if source_snapshot.metadata.get("user_profile_id") != resolution.user_profile_id:
            raise ValueError("Review resolution profile does not match its source")
        if (
            source_snapshot.scope != resolution.scope
            or source_snapshot.scope_id != resolution.scope_id
        ):
            raise ValueError("Review resolution scope does not match its source")
        if processed_event_ids != [source_snapshot.id]:
            raise ValueError("Review resolution must process its clarification source only")
        if resolution.operation == "add" and lease_kind != "remember":
            raise ValueError("Add resolutions require a remember job")
        if resolution.operation == "correct" and lease_kind != "correct":
            raise ValueError("Correct resolutions require a correct job")
        if len(fact_chunks) != 1 or len(evidence or []) != 1:
            raise ValueError("Review resolutions require one fact and one evidence row")
        item = self._conn.execute(
            "SELECT state, reference FROM source_review_records "
            "WHERE job_id=? AND candidate_index=? AND user_profile_id=? "
            "AND scope=? AND scope_id IS ?",
            (
                resolution.review_job_id,
                resolution.candidate_index,
                resolution.user_profile_id,
                resolution.scope,
                resolution.scope_id,
            ),
        ).fetchone()
        if item is None or item[0] != "open":
            raise ValueError("Review is no longer open")
        review = SourceReviewReference.model_validate_json(item[1])
        if review.user_profile_id != resolution.user_profile_id or review.scope != resolution.scope:
            raise ValueError("Review resolution partition mismatch")
        if review.scope_id != resolution.scope_id:
            raise ValueError("Review resolution scope mismatch")
        self._validate_review_locked(review)
        if review.target_fact_id is not None:
            if (
                resolution.operation != "correct"
                or resolution.target_fact_id != review.target_fact_id
                or resolution.expected_version != review.expected_version
            ):
                raise ValueError("A targeted review requires correction of its observed target")
        target = self.get(resolution.target_fact_id) if resolution.target_fact_id else None
        if resolution.operation == "correct":
            if target is None or target.version != resolution.expected_version:
                raise ValueError("Review resolution target is unavailable or stale")
            if (expected_versions or {}).get(target.id) != target.version:
                raise ValueError("Review resolution target is not fenced by its expected version")
        fact = fact_chunks[0]
        evidence_item = (evidence or [])[0]
        if fact.content != source_snapshot.content:
            raise ValueError("Review resolution fact must use the explicit clarification content")
        if (
            fact.metadata.get("user_profile_id") != resolution.user_profile_id
            or fact.metadata.get("scope") != resolution.scope
            or fact.metadata.get("scope_id") != resolution.scope_id
        ):
            raise ValueError("Review resolution fact is outside its partition")
        if resolution.operation == "correct" and fact.id != resolution.target_fact_id:
            raise ValueError("Review correction must retain its target fact identity")
        if evidence_item.source_event_id != source_snapshot.id:
            raise ValueError("Review resolution evidence must cite its clarification source")
        if (
            evidence_item.fact_id != fact.id
            or evidence_item.excerpt != source_snapshot.content[:1000]
        ):
            raise ValueError("Review resolution evidence does not match its clarification source")
        return review, fact.id

    def _current_review_state_locked(self, review: SourceReviewReference) -> str:
        """Derive validity without changing the durable review disposition."""
        try:
            self._validate_review_locked(review)
        except ValueError:
            target = self.get(review.target_fact_id) if review.target_fact_id else None
            invalid_target = review.target_fact_id is not None and (
                target is None
                or target.version != review.expected_version
                or target.metadata.get("scope") != review.scope
                or target.metadata.get("scope_id") != review.scope_id
                or target.metadata.get("user_profile_id") != review.user_profile_id
                or self.is_suppressed(fact_id=review.target_fact_id)
            )
            return "invalidated_target" if invalid_target else "invalidated_source"
        return "open"

    def _refresh_source_reviews_locked(self) -> None:
        rows = self._conn.execute(
            "SELECT job_id, candidate_index, reference FROM source_review_records WHERE state='open'"
        ).fetchall()
        for job_id, candidate_index, encoded in rows:
            state = self._current_review_state_locked(
                SourceReviewReference.model_validate_json(encoded)
            )
            if state != "open":
                self._conn.execute(
                    "UPDATE source_review_records SET state=? WHERE job_id=? AND candidate_index=?",
                    (state, job_id, candidate_index),
                )

    def list_source_reviews(
        self, *, user_profile_id: str, scope: str, scope_id: str | None
    ) -> list[dict[str, Any]]:
        """Inspect one explicit partition without persisting validity changes."""
        if not user_profile_id.strip() or scope not in {"project", "workspace", "global"}:
            raise ValueError("Review inspection requires an explicit profile and scope")
        if scope != "global" and not scope_id:
            raise ValueError("Review inspection requires a scope identity")
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                rows = self._conn.execute(
                    "SELECT job_id, candidate_index, state, reference, resolved_fact_id, "
                    "resolved_version, resolution_event_id, resolved_at "
                    "FROM source_review_records "
                    "WHERE user_profile_id=? AND scope=? AND scope_id IS ? "
                    "ORDER BY job_id, candidate_index",
                    (user_profile_id, scope, scope_id),
                ).fetchall()
                items = []
                for (
                    job_id,
                    candidate_index,
                    state,
                    encoded,
                    resolved_fact_id,
                    resolved_version,
                    resolution_event_id,
                    resolved_at,
                ) in rows:
                    reference = json.loads(encoded)
                    if state == "open":
                        state = self._current_review_state_locked(
                            SourceReviewReference.model_validate(reference)
                        )
                    items.append(
                        dict(
                            job_id=job_id,
                            candidate_index=candidate_index,
                            state=state,
                            reference=reference,
                            resolved_fact_id=resolved_fact_id,
                            resolved_version=resolved_version,
                            resolution_event_id=resolution_event_id,
                            resolved_at=resolved_at,
                        )
                    )
                self._conn.commit()
                return items
            except BaseException:
                self._conn.rollback()
                raise

    def _review_item_locked(
        self,
        job_id: str,
        candidate_index: int,
        *,
        user_profile_id: str,
        scope: str,
        scope_id: str | None,
    ) -> dict[str, Any]:
        if type(candidate_index) is not int or candidate_index < 0:
            raise ValueError("Review candidate index must be a nonnegative integer")
        if not user_profile_id.strip() or scope not in {"project", "workspace", "global"}:
            raise ValueError("Review inspection requires an explicit profile and scope")
        if scope != "global" and not scope_id:
            raise ValueError("Review inspection requires a scope identity")
        row = self._conn.execute(
            "SELECT state, reference, resolved_fact_id, resolved_version, "
            "resolution_event_id, resolved_at FROM source_review_records "
            "WHERE job_id=? AND candidate_index=? AND user_profile_id=? "
            "AND scope=? AND scope_id IS ?",
            (job_id, candidate_index, user_profile_id, scope, scope_id),
        ).fetchone()
        if row is None:
            raise ValueError("Review not found in the requested scope")
        return dict(
            job_id=job_id,
            candidate_index=candidate_index,
            state=row[0],
            reference=json.loads(row[1]),
            resolved_fact_id=row[2],
            resolved_version=row[3],
            resolution_event_id=row[4],
            resolved_at=row[5],
        )

    def inspect_source_review(
        self,
        job_id: str,
        candidate_index: int,
        *,
        user_profile_id: str,
        scope: str,
        scope_id: str | None,
        firewall: MemoryWriteFirewall | None = None,
    ) -> dict[str, Any]:
        """Resolve a current excerpt inside the same transaction as validation."""
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                item = self._review_item_locked(
                    job_id,
                    candidate_index,
                    user_profile_id=user_profile_id,
                    scope=scope,
                    scope_id=scope_id,
                )
                item["excerpt"] = None
                if item["state"] == "open":
                    review = SourceReviewReference.model_validate(item["reference"])
                    item["state"] = self._current_review_state_locked(review)
                if item["state"] == "open":
                    event = self.get_episodic_event(review.source_id)
                    assert event is not None  # validated in the same read snapshot
                    target = self.get(review.target_fact_id) if review.target_fact_id else None
                    try:
                        item["excerpt"] = review.resolve_source(
                            event, target=target, firewall=firewall
                        )
                    except ValueError:
                        item["state"] = "invalidated_source"
                self._conn.commit()
                return item
            except BaseException:
                self._conn.rollback()
                raise

    def discard_source_review(
        self,
        job_id: str,
        candidate_index: int,
        *,
        user_profile_id: str,
        scope: str,
        scope_id: str | None,
    ) -> bool:
        """Close an open review and release its source-retention hold."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._refresh_source_reviews_locked()
                item = self._review_item_locked(
                    job_id,
                    candidate_index,
                    user_profile_id=user_profile_id,
                    scope=scope,
                    scope_id=scope_id,
                )
                changed = bool(item["state"] == "open")
                if changed:
                    self._conn.execute(
                        "UPDATE source_review_records SET state='discarded' "
                        "WHERE job_id=? AND candidate_index=? AND state='open'",
                        (job_id, candidate_index),
                    )
                self._conn.commit()
                return changed
            except BaseException:
                self._conn.rollback()
                raise

    def prune_processed_evidence(self, *, before: datetime, limit: int = 100) -> int:
        """Expire processed raw events; retained support excerpts remain inspectable."""
        with self._lock:
            self._refresh_source_reviews_locked()
            cursor = self._conn.execute(
                "DELETE FROM episodic_events WHERE id IN (SELECT id FROM episodic_events "
                "WHERE status IN ('consolidated', 'deferred') AND created_at < ? "
                "AND NOT EXISTS (SELECT 1 FROM memory_jobs WHERE "
                "json_extract(payload, '$.event_id')=episodic_events.id "
                "AND status != 'completed') "
                "AND NOT EXISTS (SELECT 1 FROM source_review_records WHERE "
                "source_event_id=episodic_events.id AND state='open') "
                "ORDER BY created_at LIMIT ?)",
                (before.isoformat(), max(0, min(limit, 1000))),
            )
            self._conn.commit()
            return cursor.rowcount

    def record_suppression(
        self,
        *,
        fact_id: str | None = None,
        canonical_key: str | None = None,
        source_event_id: str | None = None,
        reason: str,
    ) -> str:
        suppression_id = str(uuid4())
        with self._lock:
            self._conn.execute(
                """INSERT INTO memory_suppressions
                   (suppression_id, fact_id, canonical_key, source_event_id, reason, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    suppression_id,
                    fact_id,
                    canonical_key,
                    source_event_id,
                    reason,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            self._conn.commit()
        return suppression_id

    def is_suppressed(
        self,
        *,
        fact_id: str | None = None,
        canonical_key: str | None = None,
        source_event_id: str | None = None,
    ) -> bool:
        selectors = [
            ("fact_id", fact_id),
            ("canonical_key", canonical_key),
            ("source_event_id", source_event_id),
        ]
        selectors = [(column, value) for column, value in selectors if value is not None]
        if not selectors:
            return False
        where = " OR ".join(f"{column} = ?" for column, _ in selectors)
        with self._lock:
            row = self._conn.execute(
                f"SELECT 1 FROM memory_suppressions WHERE {where} LIMIT 1",
                tuple(value for _, value in selectors),
            ).fetchone()
        return row is not None

    def suppression_blocks(
        self,
        *,
        canonical_keys: Iterable[str],
        occurred_at: datetime,
        explicit: bool,
        source_event_id: str | None = None,
    ) -> bool:
        """Report whether forget ordering blocks a write, without superseding anything."""
        with self._lock:
            if self._source_suppressed_locked(source_event_id):
                return True
            blocked, _ = self._content_suppression_locked(
                canonical_keys, occurred_at=occurred_at, explicit=explicit
            )
            return blocked

    def _source_suppressed_locked(self, source_event_id: str | None) -> bool:
        if not source_event_id:
            return False
        row = self._conn.execute(
            "SELECT 1 FROM memory_suppressions WHERE source_event_id=? LIMIT 1",
            (source_event_id,),
        ).fetchone()
        return row is not None

    def _content_suppression_locked(
        self, canonical_keys: Iterable[str], *, occurred_at: datetime, explicit: bool
    ) -> tuple[bool, list[str]]:
        """Apply forget ordering to the content keys of one write.

        Evidence that occurred at or before the latest suppression of a key is
        always blocked. Later evidence stays blocked while any suppression of
        the key is active, unless it arrives as an explicit remember or
        correction. The caller supersedes the returned rows once that write
        commits.
        """
        if occurred_at.tzinfo is None:
            occurred_at = occurred_at.replace(tzinfo=timezone.utc)
        supersede: list[str] = []
        for key in dict.fromkeys(key for key in canonical_keys if key):
            rows = self._conn.execute(
                "SELECT suppression_id, created_at, superseded_at FROM memory_suppressions "
                "WHERE canonical_key=?",
                (key,),
            ).fetchall()
            if not rows:
                continue
            latest = max(cast(datetime, self._parse_dt(str(row[1]))) for row in rows)
            if occurred_at <= latest:
                return True, []
            active = [str(row[0]) for row in rows if row[2] is None]
            if active and not explicit:
                return True, []
            supersede.extend(active)
        return False, supersede

    @staticmethod
    def _suppression_keys(candidate: MemoryChunk, source_role: str) -> list[str]:
        """Content keys for a candidate fact, with and without speaker attribution."""
        scope = candidate.metadata.get("scope", "unassigned")
        scope_id = candidate.metadata.get("scope_id")
        profile = candidate.metadata.get("user_profile_id")
        keys = [compute_canonical_key(candidate.content, scope, scope_id, profile)]
        prefix = f"{source_role.capitalize()} reported: "
        if source_role and source_role != "user" and candidate.content.startswith(prefix):
            keys.append(
                compute_canonical_key(candidate.content[len(prefix) :], scope, scope_id, profile)
            )
        return keys

    def _insert_suppression_locked(
        self,
        *,
        fact_id: str | None,
        created_at: str,
        canonical_key: str | None = None,
        source_event_id: str | None = None,
        reason: str = "explicit_forget",
    ) -> None:
        self._conn.execute(
            """INSERT INTO memory_suppressions
               (suppression_id, fact_id, canonical_key, source_event_id, reason, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (str(uuid4()), fact_id, canonical_key, source_event_id, reason, created_at),
        )

    def _complete_forgotten_jobs_locked(self, event_id: str, stamp: str) -> None:
        self._conn.execute(
            "UPDATE memory_jobs SET status='completed', result=?, last_error=NULL, "
            "lease_owner=NULL, lease_token=NULL, lease_until=NULL, updated_at=?, "
            "payload=json_remove(payload, '$.content') "
            "WHERE json_extract(payload, '$.event_id')=? OR EXISTS ("
            "SELECT 1 FROM json_each(memory_jobs.payload, '$.evidence_ids') "
            "WHERE value=?)",
            (json.dumps({"decision": "forgotten"}), stamp, event_id, event_id),
        )

    def _contains_forgotten_id(self, content: str) -> bool:
        """Match exact explicitly forgotten IDs without exposing tombstones.

        Automatic assistant captures that quote an erased native UUID are
        conservatively suppressed. User captures and explicit writes do not
        call this helper. The boundaries avoid matching an ID embedded inside
        another opaque token.
        """
        tokens = {match.group(0) for match in re.finditer(r"[A-Za-z0-9_-]+", content)}
        if not tokens:
            return False
        with self._lock:
            token_list = list(tokens)
            for start in range(0, len(token_list), 200):
                batch = token_list[start : start + 200]
                placeholders = ",".join("?" for _ in batch)
                row = self._conn.execute(
                    f"""SELECT 1 FROM memory_suppressions
                        WHERE reason='explicit_forget' AND fact_id IN ({placeholders})
                        LIMIT 1""",
                    batch,
                ).fetchone()
                if row is not None:
                    return True
        return False

    def list_fact_revisions(self, fact_id: str) -> list[FactRevision]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT revision_id, fact_id, version, content, reason, created_at
                 FROM fact_revisions WHERE fact_id=? ORDER BY version ASC""",
                (fact_id,),
            ).fetchall()
        return [
            FactRevision(
                revision_id=str(row[0]),
                fact_id=str(row[1]),
                version=int(row[2]),
                content=str(row[3]),
                reason=str(row[4]) if row[4] is not None else None,
                created_at=cast(datetime, self._parse_dt(str(row[5]))),
            )
            for row in rows
        ]

    def mark_retrieved_many(
        self, chunk_ids: list[str], *, retrieved_at: datetime | None = None
    ) -> int:
        identities = list(dict.fromkeys(chunk_ids))
        if not identities:
            return 0
        touched_at = retrieved_at or datetime.now(timezone.utc)
        touched_iso = touched_at.isoformat()
        with self._lock:
            nested = self._transaction_active
            if nested:
                self._conn.execute("SAVEPOINT mnemos_mark_retrieved_many")
            try:
                updated = 0
                for batch in self._chunk_ids(identities):
                    placeholders = ",".join("?" for _ in batch)
                    self._conn.execute(
                        """INSERT OR IGNORE INTO memory_chunk_access
                           (chunk_id, access_count, last_retrieved_at, reconsolidation_due_at)
                           SELECT id, access_count, last_retrieved_at, reconsolidation_due_at
                           FROM memory_chunks WHERE id IN (""" + placeholders + ")",
                        batch,
                    )
                    cursor = self._conn.execute(
                        "UPDATE memory_chunk_access SET access_count=access_count+1, "
                        "last_retrieved_at=?, reconsolidation_due_at=NULL "
                        "WHERE chunk_id IN (" + placeholders + ")",
                        [touched_iso, *batch],
                    )
                    updated += max(0, cursor.rowcount)
                if nested:
                    self._conn.execute("RELEASE SAVEPOINT mnemos_mark_retrieved_many")
                else:
                    self._conn.commit()
                return updated
            except BaseException:
                if nested:
                    self._conn.execute("ROLLBACK TO SAVEPOINT mnemos_mark_retrieved_many")
                    self._conn.execute("RELEASE SAVEPOINT mnemos_mark_retrieved_many")
                else:
                    self._conn.rollback()
                raise

    def mark_retrieved(
        self,
        chunk_id: str,
        *,
        retrieved_at: datetime | None = None,
        reconsolidation_due_at: datetime | None = None,
    ) -> bool:
        touched_at = retrieved_at or datetime.now(timezone.utc)
        due_at_iso = (
            reconsolidation_due_at.isoformat() if reconsolidation_due_at is not None else None
        )
        with self._lock:
            nested = self._transaction_active
            if nested:
                self._conn.execute("SAVEPOINT mnemos_mark_retrieved")
            try:
                self._conn.execute(
                    """INSERT OR IGNORE INTO memory_chunk_access
                       (chunk_id, access_count, last_retrieved_at, reconsolidation_due_at)
                       SELECT id, access_count, last_retrieved_at, reconsolidation_due_at
                       FROM memory_chunks WHERE id=?""",
                    (chunk_id,),
                )
                cursor = self._conn.execute(
                    """
                    UPDATE memory_chunk_access
                    SET access_count = access_count + 1,
                        last_retrieved_at = ?,
                        reconsolidation_due_at = ?
                    WHERE chunk_id = ?
                    """,
                    (touched_at.isoformat(), due_at_iso, chunk_id),
                )
                if nested:
                    self._conn.execute("RELEASE SAVEPOINT mnemos_mark_retrieved")
                else:
                    self._conn.commit()
                return cursor.rowcount > 0
            except BaseException:
                if nested:
                    self._conn.execute("ROLLBACK TO SAVEPOINT mnemos_mark_retrieved")
                    self._conn.execute("RELEASE SAVEPOINT mnemos_mark_retrieved")
                else:
                    self._conn.rollback()
                raise

    def touch(
        self,
        chunk_id: str,
        *,
        access_count: int | None = None,
        updated_at: datetime | None = None,
    ) -> bool:
        """Persist access_count/updated_at with a narrow UPDATE statement."""
        touched_at = updated_at or datetime.now(timezone.utc)
        with self._lock:
            nested = self._transaction_active
            if nested:
                self._conn.execute("SAVEPOINT mnemos_touch")
            try:
                exists = self._conn.execute(
                    "SELECT 1 FROM memory_chunks WHERE id = ?", (chunk_id,)
                ).fetchone()
                if exists is None:
                    if nested:
                        self._conn.execute("RELEASE SAVEPOINT mnemos_touch")
                    return False
                self._conn.execute(
                    """INSERT OR IGNORE INTO memory_chunk_access
                       (chunk_id, access_count, last_retrieved_at, reconsolidation_due_at)
                       SELECT id, access_count, last_retrieved_at, reconsolidation_due_at
                       FROM memory_chunks WHERE id=?""",
                    (chunk_id,),
                )
                cursor = self._conn.execute(
                    "UPDATE memory_chunks SET updated_at = ? WHERE id = ?",
                    (touched_at.isoformat(), chunk_id),
                )
                if access_count is None:
                    self._conn.execute(
                        "UPDATE memory_chunk_access SET access_count = access_count + 1 "
                        "WHERE chunk_id = ?",
                        (chunk_id,),
                    )
                else:
                    self._conn.execute(
                        "UPDATE memory_chunk_access SET access_count = ? WHERE chunk_id = ?",
                        (access_count, chunk_id),
                    )
                if nested:
                    self._conn.execute("RELEASE SAVEPOINT mnemos_touch")
                else:
                    self._conn.commit()
                return cursor.rowcount > 0
            except BaseException:
                if nested:
                    self._conn.execute("ROLLBACK TO SAVEPOINT mnemos_touch")
                    self._conn.execute("RELEASE SAVEPOINT mnemos_touch")
                else:
                    self._conn.rollback()
                raise

    def get(self, chunk_id: str) -> MemoryChunk | None:
        """O(1) lookup by primary key."""
        with self._lock:
            cursor = self._conn.execute(
                f"SELECT {self._CHUNK_SELECT_COLUMNS} FROM memory_chunks WHERE id = ?",
                (chunk_id,),
            )
            row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_chunk(row)

    def get_many(self, chunk_ids: Iterable[str]) -> dict[str, MemoryChunk]:
        """Batch lookup by primary key within SQLite's parameter limit.

        Subclasses that override ``get()`` without overriding ``get_many()``
        fall back to ``MemoryStore.get_many()`` so custom filtering/redaction
        is never bypassed.
        """
        if type(self).get is not SQLiteStore.get:
            return super().get_many(chunk_ids)
        unique_ids = list(dict.fromkeys(chunk_ids))
        if not unique_ids:
            return {}
        rows: list[Any] = []
        with self._lock:
            own_snapshot = not self._conn.in_transaction
            if own_snapshot:
                self._conn.execute("BEGIN DEFERRED")
            try:
                for batch in self._chunk_ids(unique_ids):
                    placeholders = ", ".join("?" for _ in batch)
                    rows.extend(
                        self._conn.execute(
                            f"SELECT {self._CHUNK_SELECT_COLUMNS} FROM memory_chunks "
                            f"WHERE id IN ({placeholders})",
                            tuple(batch),
                        ).fetchall()
                    )
            finally:
                if own_snapshot and self._conn.in_transaction:
                    self._conn.rollback()
        chunks = [self._row_to_chunk(row) for row in rows]
        return {chunk.id: chunk for chunk in chunks}

    def get_all(self) -> list[MemoryChunk]:
        """Load all chunks from the database."""
        with self._lock:
            cursor = self._conn.execute(f"SELECT {self._CHUNK_SELECT_COLUMNS} FROM memory_chunks")
            rows = cursor.fetchall()
        return [self._row_to_chunk(row) for row in rows]

    def store_feedback_event(self, event: RetrievalFeedbackEvent) -> None:
        row = self._feedback_event_to_row(event)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO retrieval_feedback_events
                (id, event_type, query, scope, scope_id, chunk_ids, notes, created_at, user_profile_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    event_type=excluded.event_type,
                    query=excluded.query,
                    scope=excluded.scope,
                    scope_id=excluded.scope_id,
                    chunk_ids=excluded.chunk_ids,
                    notes=excluded.notes,
                    created_at=excluded.created_at,
                    user_profile_id=excluded.user_profile_id
                """,
                row,
            )
            self._conn.commit()

    def list_feedback_events(
        self,
        *,
        event_type: str | None = None,
        user_profile_id: str | None = None,
        scope: str | None = None,
        scope_id: str | None = None,
    ) -> list[RetrievalFeedbackEvent]:
        query = """
            SELECT id, event_type, query, scope, scope_id, chunk_ids, notes, created_at, user_profile_id
            FROM retrieval_feedback_events
        """
        clauses: list[str] = []
        params: list[Any] = []

        if user_profile_id is not None:
            clauses.append("user_profile_id = ?")
            params.append(user_profile_id)
        if event_type is not None:
            clauses.append("event_type = ?")
            params.append(event_type)
        if scope is not None:
            clauses.append("scope = ?")
            params.append(scope)
        if scope_id is not None:
            clauses.append("scope_id = ?")
            params.append(scope_id)

        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at DESC"

        with self._lock:
            rows = self._conn.execute(query, tuple(params)).fetchall()
        return [self._row_to_feedback_event(row) for row in rows]

    def append_episodic_event(self, event: EpisodicEvent) -> EpisodicEvent:
        source_event_id = event.metadata.get("source_event_id") or event.metadata.get("event_id")
        source_identity_key = _source_identity_key(event)
        with self._lock:
            existing_row = self._conn.execute(
                """
                SELECT id, event_fingerprint, role, content, normalized_content, scope, scope_id,
                       source, hook_event, source_event_id, source_identity_key,
                       user_profile_id, session_id,
                       metadata, status, error, created_at, occurred_at
                FROM episodic_events
                WHERE event_fingerprint = ?
                   OR (? IS NOT NULL AND source_identity_key = ?)
                """,
                (event.event_fingerprint, source_identity_key, source_identity_key),
            ).fetchone()
            if existing_row is not None:
                if source_identity_key is not None and existing_row[10] == source_identity_key:
                    if (
                        str(existing_row[3]) != event.content
                        or str(existing_row[2]) != event.role
                        or str(existing_row[5]) != event.scope
                        or existing_row[6] != event.scope_id
                    ):
                        raise EventIdentityConflict(
                            "Source event identity already has a different payload"
                        )
                return self._row_to_episodic_event(existing_row)

            self._conn.execute(
                """
                INSERT INTO episodic_events
                (id, event_fingerprint, role, content, normalized_content, scope, scope_id,
                 source, hook_event, source_event_id, source_identity_key, user_profile_id,
                 session_id, metadata, status, error, created_at, occurred_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._episodic_event_to_row(event),
            )
            if not self._transaction_active:
                self._conn.commit()
            return event

    def list_episodic_events(
        self,
        *,
        status: str | None = None,
        scope: str | None = None,
        scope_id: str | None = None,
        user_profile_id: str | None = None,
        session_id: str | None = None,
        before: datetime | None = None,
        newest_first: bool = False,
        limit: int = 0,
    ) -> list[EpisodicEvent]:
        query = """
            SELECT id, event_fingerprint, role, content, normalized_content, scope, scope_id,
                   source, hook_event, source_event_id, source_identity_key,
                   user_profile_id, session_id,
                   metadata, status, error, created_at, occurred_at
            FROM episodic_events
        """
        clauses: list[str] = []
        params: list[Any] = []
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if scope is not None:
            clauses.append("scope = ?")
            params.append(scope)
        if scope_id is not None:
            clauses.append("scope_id = ?")
            params.append(scope_id)
        if user_profile_id is not None:
            clauses.append("user_profile_id = ?")
            params.append(user_profile_id)
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if before is not None:
            clauses.append("occurred_at < ?")
            params.append(before.isoformat())
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += (
            " ORDER BY occurred_at "
            + ("DESC" if newest_first else "ASC")
            + ", id "
            + ("DESC" if newest_first else "ASC")
        )
        if limit > 0:
            query += " LIMIT ?"
            params.append(limit)

        with self._lock:
            rows = self._conn.execute(query, tuple(params)).fetchall()
        return [self._row_to_episodic_event(row) for row in rows]

    def update_episodic_event(
        self,
        event_id: str,
        *,
        status: str,
        error: str | None = None,
    ) -> bool:
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE episodic_events
                SET status = ?, error = ?
                WHERE id = ?
                """,
                (status, error, event_id),
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def enqueue_reconsolidation_job(self, job: ReconsolidationJob) -> ReconsolidationJob:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO reconsolidation_jobs
                (id, chunk_id, context, status, error, attempt_count, queued_at, due_at, last_attempt_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id) DO UPDATE SET
                    context=excluded.context,
                    status='pending',
                    error=NULL,
                    queued_at=excluded.queued_at,
                    due_at=excluded.due_at
                """,
                self._reconsolidation_job_to_row(job),
            )
            self._conn.commit()
            row = self._conn.execute(
                """
                SELECT id, chunk_id, context, status, error, attempt_count, queued_at, due_at,
                       last_attempt_at
                FROM reconsolidation_jobs
                WHERE chunk_id = ?
                """,
                (job.chunk_id,),
            ).fetchone()
        return self._row_to_reconsolidation_job(cast(tuple[Any, ...], row))

    def list_reconsolidation_jobs(
        self,
        *,
        status: str | None = None,
        limit: int = 0,
    ) -> list[ReconsolidationJob]:
        query = """
            SELECT id, chunk_id, context, status, error, attempt_count, queued_at, due_at,
                   last_attempt_at
            FROM reconsolidation_jobs
        """
        params: list[Any] = []
        if status is not None:
            query += " WHERE status = ?"
            params.append(status)
        query += " ORDER BY due_at ASC, queued_at ASC"
        if limit > 0:
            query += " LIMIT ?"
            params.append(limit)
        with self._lock:
            rows = self._conn.execute(query, tuple(params)).fetchall()
        return [self._row_to_reconsolidation_job(row) for row in rows]

    def update_reconsolidation_job(
        self,
        chunk_id: str,
        *,
        status: str,
        error: str | None = None,
    ) -> bool:
        attempted_at = datetime.now(timezone.utc).isoformat()
        with self._lock:
            cursor = self._conn.execute(
                """
                UPDATE reconsolidation_jobs
                SET status = ?,
                    error = ?,
                    attempt_count = attempt_count + 1,
                    last_attempt_at = ?
                WHERE chunk_id = ?
                """,
                (status, error, attempted_at, chunk_id),
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def delete_reconsolidation_job(self, chunk_id: str) -> bool:
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM reconsolidation_jobs WHERE chunk_id = ?",
                (chunk_id,),
            )
            self._conn.execute(
                "UPDATE memory_chunk_access SET reconsolidation_due_at = NULL WHERE chunk_id = ?",
                (chunk_id,),
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def list_chunks(
        self,
        *,
        limit: int = 100,
        after_id: str = "",
        filter_fn: Callable[[MemoryChunk], bool] | None = None,
    ) -> list[MemoryChunk]:
        where, bindings, compiled = self._scope_sql(filter_fn)
        if not compiled:
            return super().list_chunks(limit=limit, after_id=after_id, filter_fn=filter_fn)
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {self._CHUNK_SELECT_COLUMNS} FROM memory_chunks WHERE {where} "
                "AND id > ? ORDER BY id LIMIT ?",
                [*bindings, after_id, max(0, limit)],
            ).fetchall()
        return [self._row_to_chunk(row) for row in rows]

    def list_legacy_chunks(self, *, limit: int = 100, after_id: str = "") -> list[MemoryChunk]:
        """List unassigned legacy facts with filtering before pagination."""
        page_size = max(0, limit)
        if page_size == 0:
            return []
        query = f"""
            SELECT {self._CHUNK_SELECT_COLUMNS}
            FROM memory_chunks
            WHERE id > ?
              AND (user_profile_id IS NULL OR TRIM(user_profile_id) = '')
              AND (
                    json_extract(metadata, '$.user_profile_id') IS NULL
                    OR TRIM(CAST(json_extract(metadata, '$.user_profile_id') AS TEXT)) = ''
                  )
              AND (
                    json_extract(metadata, '$.profile_id') IS NULL
                    OR TRIM(CAST(json_extract(metadata, '$.profile_id') AS TEXT)) = ''
                  )
            ORDER BY id
            LIMIT ?
        """
        with self._lock:
            rows = self._conn.execute(query, (after_id, page_size)).fetchall()
        return [self._row_to_chunk(row) for row in rows]

    def get_graph_neighbors(
        self, source_id: str, *, filter_fn: Callable[[MemoryChunk], bool], limit: int = 32
    ) -> list[tuple[MemoryChunk, float]]:
        where, bindings, compiled = self._scope_sql(filter_fn)
        if not compiled:
            return []
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {self._CHUNK_SELECT_COLUMNS}, (SELECT MAX(weight) FROM memory_edges "
                "WHERE edge_type=? AND ((source_id=? AND target_id=memory_chunks.id) "
                "OR (target_id=? AND source_id=memory_chunks.id))) AS edge_weight "
                f"FROM memory_chunks WHERE {where} AND id IN "
                "(SELECT target_id FROM memory_edges WHERE edge_type=? AND source_id=? UNION "
                "SELECT source_id FROM memory_edges WHERE edge_type=? AND target_id=?) "
                "ORDER BY edge_weight DESC, id LIMIT ?",
                [
                    self._GRAPH_EDGE_TYPE,
                    source_id,
                    source_id,
                    *bindings,
                    self._GRAPH_EDGE_TYPE,
                    source_id,
                    self._GRAPH_EDGE_TYPE,
                    source_id,
                    max(0, limit),
                ],
            ).fetchall()
        return [(self._row_to_chunk(row[:-1]), float(row[-1])) for row in rows]

    def get_graph_edges(self, chunk_ids: list[str] | None = None) -> dict[str, dict[str, float]]:
        rows: list[Any] = []
        allowed_targets: set[str] | None = None
        with self._lock:
            if chunk_ids:
                unique_ids = list(dict.fromkeys(chunk_ids))
                allowed_targets = set(unique_ids)
                for batch in self._chunk_ids(unique_ids):
                    placeholders = ", ".join("?" for _ in batch)
                    rows.extend(
                        self._conn.execute(
                            "SELECT source_id, target_id, weight FROM memory_edges "
                            f"WHERE edge_type = ? AND source_id IN ({placeholders})",
                            (self._GRAPH_EDGE_TYPE, *batch),
                        ).fetchall()
                    )
            else:
                rows = self._conn.execute(
                    "SELECT source_id, target_id, weight FROM memory_edges WHERE edge_type = ?",
                    (self._GRAPH_EDGE_TYPE,),
                ).fetchall()

        edge_map: dict[str, dict[str, float]] = {}
        for source_id, target_id, weight in rows:
            if source_id == target_id:
                continue
            if allowed_targets is not None and str(target_id) not in allowed_targets:
                continue
            edge_map.setdefault(str(source_id), {})[str(target_id)] = float(weight)
        return edge_map

    def get_graph_preferences(
        self, source_ids: list[str] | None = None, *, completed_only: bool = False
    ) -> dict[str, dict[str, float]]:
        rows: list[Any] = []
        with self._lock:
            if source_ids:
                unique_ids = list(dict.fromkeys(source_ids))
                for batch in self._chunk_ids(unique_ids):
                    placeholders = ", ".join("?" for _ in batch)
                    rows.extend(
                        self._conn.execute(
                            "SELECT source_id, target_id, weight FROM memory_edges "
                            f"WHERE edge_type = ? AND source_id IN ({placeholders})",
                            (self._GRAPH_PREFERENCE_EDGE_TYPE, *batch),
                        ).fetchall()
                    )
            else:
                rows = self._conn.execute(
                    "SELECT source_id, target_id, weight FROM memory_edges WHERE edge_type = ?",
                    (self._GRAPH_PREFERENCE_EDGE_TYPE,),
                ).fetchall()
            raw_marker = self._meta_value(self._GRAPH_PREFERENCE_MARKER_KEY)
            raw_contract = self._meta_value("graph_contract")
            current = dict(
                self._conn.execute(
                    "SELECT id, version FROM memory_chunks WHERE embedding IS NOT NULL"
                ).fetchall()
            )
        result: dict[str, dict[str, float]] = {}
        for source_id, target_id, weight in rows:
            if source_id != target_id:
                result.setdefault(str(source_id), {})[str(target_id)] = float(weight)

        # A completed source with no neighbors has no preference rows.  Its
        # marker is still durable state and must be hydrated as an explicit
        # empty map, otherwise a restart forgets that this source was built
        # and a later insertion cannot compare it as an incoming candidate.
        completed: set[str] = set()
        if raw_marker:
            try:
                marker = json.loads(raw_marker)
            except (TypeError, ValueError):
                marker = None
            marked = marker.get("sources") if isinstance(marker, dict) else None
            try:
                contract = json.loads(raw_contract) if raw_contract else {}
            except (TypeError, ValueError):
                contract = {}
            version_matches = (
                isinstance(marker, dict)
                and isinstance(contract, dict)
                and (
                    not raw_contract
                    or marker.get("version") == contract.get("edge_builder_version")
                )
            )
            if isinstance(marked, dict):
                requested = set(source_ids) if source_ids else None
                for source_id, identity in marked.items():
                    source_id = str(source_id)
                    if requested is not None and source_id not in requested:
                        continue
                    if not isinstance(identity, list) or len(identity) < 1:
                        continue
                    if version_matches and current.get(source_id) == identity[0]:
                        completed.add(source_id)
                        result.setdefault(source_id, {})
        if completed_only:
            return {source: targets for source, targets in result.items() if source in completed}
        return result

    def replace_graph_preferences(self, source_id: str, preferences: dict[str, float]) -> None:
        self.replace_graph_preferences_batch({source_id: preferences}, builder_version="")

    def graph_snapshot_identities(
        self, chunks: Iterable[MemoryChunk]
    ) -> dict[str, tuple[int, str]]:
        """Capture (version, content/embedding/metadata fingerprint) for embedded chunks."""
        identities: dict[str, tuple[int, str]] = {}
        for chunk in chunks:
            if chunk.embedding is None:
                continue
            identities[chunk.id] = (
                int(chunk.version),
                self._graph_fact_fingerprint(
                    chunk.content,
                    json.dumps(chunk.embedding),
                    json.dumps(chunk.metadata),
                ),
            )
        return identities

    def replace_graph_preferences_batch(
        self,
        updates: dict[str, dict[str, float]],
        *,
        builder_version: str,
        expected_identities: Mapping[str, tuple[int, str]] | None = None,
    ) -> None:
        validated: dict[str, dict[str, float]] = {}
        for source_id, preferences in updates.items():
            checked: dict[str, float] = {}
            for target_id, raw_weight in preferences.items():
                try:
                    weight = float(raw_weight)
                except (TypeError, ValueError) as exc:
                    raise ValueError("graph preference weights must be finite numbers") from exc
                if not math.isfinite(weight) or not 0.0 <= weight <= 1.0:
                    raise ValueError("graph preference weights must be between 0 and 1")
                checked[str(target_id)] = weight
            validated[str(source_id)] = checked
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                current_rows = self._conn.execute(
                    "SELECT id, version, content, embedding, metadata "
                    "FROM memory_chunks WHERE embedding IS NOT NULL"
                ).fetchall()
                current_versions = {str(row[0]): int(row[1]) for row in current_rows}
                if expected_identities is not None:
                    current_identities = {
                        str(row[0]): (
                            int(row[1]),
                            self._graph_fact_fingerprint(str(row[2]), row[3], row[4]),
                        )
                        for row in current_rows
                    }
                    if current_identities != dict(expected_identities):
                        # A fact was added, corrected, replaced, or deleted after this
                        # derivation snapshot was read. Leave the graph pending instead
                        # of certifying stale edges against the newer fact state.
                        self._conn.execute(
                            "INSERT INTO mnemos_meta(key,value) VALUES ('graph_rebuild_after','') "
                            "ON CONFLICT(key) DO UPDATE SET value=''"
                        )
                        self._conn.commit()
                        return
                all_ids = sorted(
                    set(validated)
                    | {target for preferences in validated.values() for target in preferences}
                )
                existing: set[str] = set()
                for batch in self._chunk_ids(all_ids):
                    placeholders = ", ".join("?" for _ in batch)
                    existing.update(
                        str(row[0])
                        for row in self._conn.execute(
                            f"SELECT id FROM memory_chunks WHERE id IN ({placeholders})",
                            tuple(batch),
                        ).fetchall()
                    )
                now = datetime.now(timezone.utc).isoformat()
                for source_id, preferences in validated.items():
                    # Another client may have deleted a cached graph source.
                    if source_id not in existing:
                        continue
                    self._conn.execute(
                        "DELETE FROM memory_edges WHERE source_id = ? AND edge_type = ?",
                        (source_id, self._GRAPH_PREFERENCE_EDGE_TYPE),
                    )
                    rows = [
                        (source_id, target, float(weight), self._GRAPH_PREFERENCE_EDGE_TYPE, now)
                        for target, weight in preferences.items()
                        if target in existing and target != source_id
                    ]
                    if rows:
                        self._conn.executemany(
                            """
                            INSERT INTO memory_edges(source_id, target_id, weight, edge_type, updated_at)
                            VALUES (?, ?, ?, ?, ?)
                            ON CONFLICT(source_id, target_id, edge_type) DO UPDATE SET
                                weight=excluded.weight, updated_at=excluded.updated_at
                            """,
                            rows,
                        )
                raw = self._meta_value(self._GRAPH_PREFERENCE_MARKER_KEY)
                marker: dict[str, Any] = {"version": builder_version, "sources": []}
                if raw:
                    try:
                        loaded = json.loads(raw)
                        if isinstance(loaded, dict) and (
                            not builder_version or loaded.get("version") == builder_version
                        ):
                            marker.update(loaded)
                    except (TypeError, ValueError):
                        pass
                marker["version"] = builder_version or marker.get("version")
                marked_raw = marker.get("sources", {})
                marked = (
                    {str(key): value for key, value in marked_raw.items()}
                    if isinstance(marked_raw, dict)
                    else {}
                )
                source_rows: list[Any] = []
                for batch in self._chunk_ids(sorted(validated)):
                    placeholders = ",".join("?" for _ in batch)
                    source_rows.extend(
                        self._conn.execute(
                            "SELECT id, version, content, embedding, metadata FROM memory_chunks "
                            f"WHERE id IN ({placeholders})",
                            tuple(batch),
                        ).fetchall()
                    )
                marked.update(
                    {
                        str(row[0]): [
                            int(row[1]),
                            self._graph_fact_fingerprint(str(row[2]), row[3], row[4]),
                        ]
                        for row in source_rows
                    }
                )
                marker["sources"] = marked
                self._conn.execute(
                    "INSERT INTO mnemos_meta(key,value) VALUES (?,?) "
                    "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                    (self._GRAPH_PREFERENCE_MARKER_KEY, json.dumps(marker, sort_keys=True)),
                )
                if all(
                    isinstance(marked.get(source_id), list)
                    and len(marked[source_id]) > 0
                    and marked[source_id][0] == version
                    for source_id, version in current_versions.items()
                ):
                    self._conn.execute("DELETE FROM mnemos_meta WHERE key='graph_rebuild_after'")
                self._project_graph_edges_locked(now)
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

    def _project_graph_edges_locked(self, now: str) -> None:
        self._conn.execute("DELETE FROM memory_edges WHERE edge_type = ?", (self._GRAPH_EDGE_TYPE,))
        self._conn.execute(
            """
            INSERT INTO memory_edges(source_id, target_id, weight, edge_type, updated_at)
            SELECT p.source_id, p.target_id,
                   CASE WHEN p.weight < q.weight THEN p.weight ELSE q.weight END,
                   ?, ?
            FROM memory_edges AS p
            JOIN memory_edges AS q
              ON q.source_id = p.target_id AND q.target_id = p.source_id
             AND q.edge_type = ?
            WHERE p.edge_type = ? AND p.source_id < p.target_id
            UNION ALL
            SELECT p.target_id, p.source_id,
                   CASE WHEN p.weight < q.weight THEN p.weight ELSE q.weight END,
                   ?, ?
            FROM memory_edges AS p
            JOIN memory_edges AS q
              ON q.source_id = p.target_id AND q.target_id = p.source_id
             AND q.edge_type = ?
            WHERE p.edge_type = ? AND p.source_id < p.target_id
            """,
            (
                self._GRAPH_EDGE_TYPE,
                now,
                self._GRAPH_PREFERENCE_EDGE_TYPE,
                self._GRAPH_PREFERENCE_EDGE_TYPE,
                self._GRAPH_EDGE_TYPE,
                now,
                self._GRAPH_PREFERENCE_EDGE_TYPE,
                self._GRAPH_PREFERENCE_EDGE_TYPE,
            ),
        )

    def graph_derivation_status(self) -> dict[str, Any]:
        with self._lock:
            raw = self._meta_value(self._GRAPH_PREFERENCE_MARKER_KEY)
            marker: dict[str, Any] = {}
            if raw:
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        marker = parsed
                except (TypeError, ValueError):
                    marker = {}
            source_ids = marker.get("sources")
            marked = source_ids if isinstance(source_ids, dict) else {}
            # Readiness is a hot-path query during retrieval and health.  The
            # write path invalidates markers whenever content, metadata, or
            # vectors change, so checking the durable version identity here
            # avoids reparsing every stored embedding on every request.
            rows = self._conn.execute(
                "SELECT id, version FROM memory_chunks WHERE embedding IS NOT NULL"
            ).fetchall()
            current = {str(row[0]): int(row[1]) for row in rows}
            total = len(current)
            cursor = self._meta_value("graph_rebuild_after")
            contract_raw = self._meta_value("graph_contract")
            expected_version = None
            if contract_raw:
                try:
                    contract = json.loads(contract_raw)
                    if isinstance(contract, dict):
                        expected_version = contract.get("edge_builder_version")
                except (TypeError, ValueError):
                    pass
            version_ok = expected_version is not None and marker.get("version") == expected_version
            pending = sum(
                1
                for source_id, version in current.items()
                if not (
                    isinstance(marked.get(source_id), list)
                    and len(marked[source_id]) > 0
                    and marked[source_id][0] == version
                )
            )
            if not version_ok:
                pending = total
            preference_count = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM memory_edges WHERE edge_type=?",
                    (self._GRAPH_PREFERENCE_EDGE_TYPE,),
                ).fetchone()[0]
            )
            semantic_count = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM memory_edges WHERE edge_type=?",
                    (self._GRAPH_EDGE_TYPE,),
                ).fetchone()[0]
            )
            # Managed graph contracts require preference markers.  The
            # legacy flag is reserved for explicit contextless fixtures and
            # must never make a lost v4 marker appear ready.
            legacy_graph = (
                not contract_raw
                and cursor is None
                and preference_count == 0
                and semantic_count > 0
                and self._meta_value(self._GRAPH_LEGACY_EDGE_KEY) == "1"
            )
            return {
                "managed_preferences": True,
                "ready": (
                    legacy_graph
                    or (cursor is None and pending == 0 and bool(version_ok or total == 0))
                ),
                "pending_count": pending,
                "cursor": cursor,
                "marked_sources": sum(
                    1
                    for source_id, identity in current.items()
                    if (
                        isinstance(marked.get(source_id), list)
                        and len(marked[source_id]) > 0
                        and marked[source_id][0] == identity
                        and version_ok
                    )
                ),
                "total_sources": total,
                "legacy_graph": legacy_graph,
            }

    @staticmethod
    def _graph_fact_fingerprint(content: str, embedding: str | None, metadata: str | None) -> str:
        payload = json.dumps(
            [
                content,
                json.loads(embedding) if embedding else None,
                json.loads(metadata) if metadata else {},
            ],
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _invalidate_graph_derivation_locked(self, target_ids: set[str]) -> None:
        affected_rows = self._conn.execute(
            "SELECT DISTINCT source_id FROM memory_edges WHERE edge_type=? "
            "AND (source_id IN ({0}) OR target_id IN ({0}))".format(
                ",".join("?" for _ in target_ids) or "NULL"
            ),
            [self._GRAPH_PREFERENCE_EDGE_TYPE, *target_ids, *target_ids],
        ).fetchall()
        self._conn.execute(
            "DELETE FROM memory_edges WHERE edge_type IN (?, ?) "
            "AND (source_id IN ({0}) OR target_id IN ({0}))".format(
                ",".join("?" for _ in target_ids) or "NULL"
            ),
            [self._GRAPH_EDGE_TYPE, self._GRAPH_PREFERENCE_EDGE_TYPE, *target_ids, *target_ids],
        )
        raw = self._meta_value(self._GRAPH_PREFERENCE_MARKER_KEY)
        marker: dict[str, Any] = {"version": None, "sources": []}
        if raw:
            try:
                loaded = json.loads(raw)
                if isinstance(loaded, dict):
                    marker.update(loaded)
            except (TypeError, ValueError):
                pass
        affected_ids = target_ids | {str(row[0]) for row in affected_rows}
        marked_raw = marker.get("sources", {})
        marked = (
            {str(key): value for key, value in marked_raw.items()}
            if isinstance(marked_raw, dict)
            else {}
        )
        for affected_id in affected_ids:
            marked.pop(affected_id, None)
        marker["sources"] = marked
        self._conn.execute(
            "INSERT INTO mnemos_meta(key,value) VALUES (?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (self._GRAPH_PREFERENCE_MARKER_KEY, json.dumps(marker, sort_keys=True)),
        )
        self._conn.execute(
            "INSERT INTO mnemos_meta(key,value) VALUES ('graph_rebuild_after','') "
            "ON CONFLICT(key) DO UPDATE SET value=''"
        )

    def project_graph_edges(self) -> None:
        """Rebuild reciprocal semantic edges from directed preferences."""
        with self._lock:
            now = datetime.now(timezone.utc).isoformat()
            self._project_graph_edges_locked(now)
            self._conn.commit()

    def replace_graph_neighbors(self, chunk_id: str, neighbors: dict[str, float]) -> None:
        with self._lock:
            # A savepoint makes replacement atomic without committing a caller's
            # transaction. The DELETE acquires the writer lock before checking
            # source/target existence, so another connection cannot race the check.
            self._conn.execute("SAVEPOINT mnemos_graph_neighbors")
            try:
                self._conn.execute(
                    "DELETE FROM memory_edges WHERE source_id = ? AND edge_type = ?",
                    (chunk_id, self._GRAPH_EDGE_TYPE),
                )
                if (
                    self._conn.execute(
                        "SELECT 1 FROM memory_chunks WHERE id = ?", (chunk_id,)
                    ).fetchone()
                    is not None
                ):
                    if neighbors:
                        target_ids = [target_id for target_id in neighbors if target_id != chunk_id]
                        existing_targets: set[str] = set()
                        if target_ids:
                            placeholders = ", ".join("?" for _ in target_ids)
                            existing_targets = {
                                str(row[0])
                                for row in self._conn.execute(
                                    f"SELECT id FROM memory_chunks WHERE id IN ({placeholders})",
                                    tuple(target_ids),
                                ).fetchall()
                            }

                        now = datetime.now(timezone.utc).isoformat()
                        rows = [
                            (chunk_id, target_id, float(weight), self._GRAPH_EDGE_TYPE, now)
                            for target_id, weight in neighbors.items()
                            if target_id != chunk_id and target_id in existing_targets
                        ]
                        if rows:
                            self._conn.executemany(
                                """
                                INSERT INTO memory_edges(
                                    source_id, target_id, weight, edge_type, updated_at)
                                VALUES (?, ?, ?, ?, ?)
                                ON CONFLICT(source_id, target_id, edge_type) DO UPDATE SET
                                    weight=excluded.weight,
                                    updated_at=excluded.updated_at
                                """,
                                rows,
                            )

                    self._conn.execute(
                        "INSERT INTO mnemos_meta(key,value) VALUES (?, '1') "
                        "ON CONFLICT(key) DO UPDATE SET value='1'",
                        (self._GRAPH_LEGACY_EDGE_KEY,),
                    )
                self._conn.execute("RELEASE SAVEPOINT mnemos_graph_neighbors")
            except BaseException as exc:
                rolled_back = False
                try:
                    self._conn.execute("ROLLBACK TO SAVEPOINT mnemos_graph_neighbors")
                    self._conn.execute("RELEASE SAVEPOINT mnemos_graph_neighbors")
                    rolled_back = True
                except sqlite3.Error:
                    # SQLite may have already aborted the transaction (e.g. RAISE(ROLLBACK)).
                    # Never mask the primary storage error during savepoint cleanup.
                    rolled_back = not self._conn.in_transaction
                try:
                    log_event(
                        "mnemos.storage_failure",
                        level=logging.ERROR,
                        store_backend="SQLiteStore",
                        operation="replace_graph_neighbors",
                        error_type=type(exc).__name__,
                        replacement_rolled_back=rolled_back,
                    )
                except Exception:
                    # A diagnostic handler must not replace the storage error.
                    pass
                raise

    def get_stats(self) -> dict[str, Any]:
        """Return statistics from the database."""
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) FROM memory_chunks").fetchone()[0]
            avg_salience = (
                self._conn.execute("SELECT AVG(salience) FROM memory_chunks").fetchone()[0] or 0.0
            )
            avg_access = (
                self._conn.execute("""SELECT AVG(COALESCE(a.access_count, c.access_count))
                       FROM memory_chunks AS c
                       LEFT JOIN memory_chunk_access AS a ON a.chunk_id = c.id""").fetchone()[0]
                or 0.0
            )
            with_embedding = self._conn.execute(
                "SELECT COUNT(*) FROM memory_chunks WHERE embedding IS NOT NULL"
            ).fetchone()[0]
            directed_edges = self._conn.execute(
                "SELECT COUNT(*) FROM memory_edges WHERE edge_type = ?",
                (self._GRAPH_EDGE_TYPE,),
            ).fetchone()[0]
            episodic_pending = self._conn.execute(
                "SELECT COUNT(*) FROM episodic_events WHERE status = 'pending'"
            ).fetchone()[0]
            reconsolidation_pending = self._conn.execute(
                "SELECT COUNT(*) FROM reconsolidation_jobs WHERE status = 'pending'"
            ).fetchone()[0]
            schema_version_raw = self._conn.execute(
                "SELECT value FROM mnemos_meta WHERE key = 'schema_version'"
            ).fetchone()
            fts_exists = (
                self._conn.execute(
                    "SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'memory_fts'"
                ).fetchone()[0]
                > 0
            )

        return {
            "backend": "SQLiteStore",
            "name": self.name,
            "db_path": self.db_path,
            "migration_backup": self.migration_backup,
            "total_chunks": total,
            "chunks_with_embeddings": with_embedding,
            "average_salience": round(avg_salience, 4),
            "average_access_count": round(avg_access, 4),
            "related_edges": int(directed_edges // 2),
            "semantic_similar_edges": int(directed_edges // 2),
            "pending_episodic_events": int(episodic_pending),
            "pending_reconsolidation_jobs": int(reconsolidation_pending),
            "fts_enabled": bool(fts_exists),
            "schema_version": int(schema_version_raw[0]) if schema_version_raw else None,
            "sqlite_vec_enabled": self._sqlite_vec_enabled,
            "sqlite_vec_indexed": self._vec_table_exists(),
            "sqlite_vec_dim": self._sqlite_vec_dim,
        }

    def rebuild_indexes(
        self,
        *,
        rebuild_fts: bool = True,
        rebuild_vec: bool = True,
    ) -> dict[str, Any]:
        performed = False
        with self._lock:
            if rebuild_fts:
                self._conn.execute("INSERT INTO memory_fts(memory_fts) VALUES ('rebuild');")
                performed = True
            if rebuild_vec and self._sqlite_vec_enabled:
                if self._vec_table_exists():
                    self._conn.execute("DROP TABLE memory_vec")
                    self._conn.execute(
                        "DELETE FROM mnemos_meta WHERE key = ?",
                        (self._SQLITE_VEC_DIM_KEY,),
                    )
                    self._sqlite_vec_dim = None
                first_embedding = self._conn.execute(
                    "SELECT embedding FROM memory_chunks WHERE embedding IS NOT NULL LIMIT 1"
                ).fetchone()
                if first_embedding is not None and first_embedding[0]:
                    embedding = json.loads(first_embedding[0])
                    if isinstance(embedding, list) and embedding:
                        self._ensure_vec_table(len(embedding))
                        self._rebuild_vec_index()
                        performed = True
            self._conn.commit()
        return {
            "rebuild_fts": rebuild_fts,
            "rebuild_vec": rebuild_vec,
            "performed": performed,
        }

    def close(self) -> None:
        """Close the database connection."""
        with self._lock:
            self._conn.close()

    def __del__(self) -> None:
        """Ensure connection is closed on garbage collection."""
        try:
            self.close()
        except Exception:
            pass
