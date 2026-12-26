# Retrieval Benchmarking

## Current local-memory evaluation

The unreleased managed-service evaluation lives in [benchmarks/local_memory](../benchmarks/local_memory/README.md). It separates development from 200 held-out synthetic sessions and compares baseline, full, and five single-module ablations with three repetitions. Model/dataset/code identities, raw failures, missing judgments, and uncertainty belong in every result. Human scenario acceptance and native-host behavior are separate gates.

See archived [validation progress](https://github.com/anthony-maio/mnemos/blob/archive/2026-12-10-experiments-and-validation/docs/validation/2026-09-16/progress.md) and [10,000-fact performance](https://github.com/anthony-maio/mnemos/blob/archive/2026-12-10-experiments-and-validation/docs/validation/2026-09-16/performance-10k.md) on `archive/2026-12-10-experiments-and-validation`. The older harness below is a reproduction/development tool. Its mock/simple-provider results and production_replacement field do not establish production readiness. Its default unscoped baseline is unsuitable for a fair quality comparison with scoped retrieval.

The corrected real-model run measured warm recall p95 at 1,088.094 ms against
the unchanged 500 ms gate. A later [SQLite write-stage follow-up](https://github.com/anthony-maio/mnemos/blob/archive/2026-12-10-experiments-and-validation/docs/validation/2026-09-17/retrieval-commit-profile-v1/README.md)
measured 33 five-fact updates on a separate 10,000-fact fixture: total p95
86.372 ms, almost entirely commit, with WAL/FULL preserved. It did not reproduce
the earlier metadata tail and does not replace the failed end-to-end result.

The `heldout_run`, `module_mechanism_run`, and `lifecycle_target_smoke`
modules accept `--think false`, `--think true`, or a model-supported level
(`low`, `medium`, `high`, `max`). Omit the option to preserve the Ollama model's
default. An explicitly selected mode is part of the recorded generation
options and provenance fingerprint. Use new output and work directories when
changing it; checkpoints from different modes cannot be combined. This option
does not change the default model, dataset, labels, or acceptance thresholds.

## Historical harness

Mnemos ships a benchmark harness via `mnemos-benchmark` to measure retrieval quality and latency across retrieval modes and local store implementations.

## Metrics

- `Recall@k`: fraction of queries where at least one relevant chunk appears in top-k results.
- `MRR`: mean reciprocal rank of the first relevant result.
- `p95 latency (ms)`: 95th percentile retrieval latency for retrieval path execution.

Each result also includes `query_latencies_ms`, in dataset query order. These
are the raw observations used for the mean and p95, including access-metadata
persistence on the engine path. Keep them when investigating a failed gate;
the scoped pack currently has only seven queries, so one slow query can have
a large effect on p95.

Add `--query-evidence` to see which documents each retriever returned.
Each result gains a `query_evidence` list in the same order as
`query_latencies_ms`. Compare `relevant_document_ids` with
`returned_document_ids`, one group of fixture IDs per rank. Repeated
observations can share a rank when they map to the same memory.
The report uses the IDs you supply, so use non-sensitive fixture IDs.
Mnemos builds this list after timing retrieval and omits the query text,
document contents and scope metadata.

## Quick Start

```bash
mnemos-benchmark --stores memory,sqlite --retrievers baseline,engine --top-k 5
```

Copy-paste-safe contributor command for the 0.7 deterministic CI regression gate (scope isolation + latency parity + explicit correction/forget contracts):

```bash
MNEMOS_LLM_PROVIDER=mock MNEMOS_EMBEDDING_PROVIDER=simple \
mnemos-benchmark --stores memory,sqlite --retrievers baseline,engine \
  --dataset-pack scope-isolation --top-k 1 --repetitions 2 \
  --engine-relevance-floor 0.0 --enforce-production-gate
```

The historical 0.6 `claim-driving` pack (`contradiction-update-v1`, `preference-drift-v1`, `cross-project-scope-v1`) remains available for historical reproduction, but 0.7 deliberately replaced un-reconciled recency guessing with explicit versioned corrections (`mnemos_correct`) and source-bound reconciliation. Real-model retrieval quality and no-answer abstention remain separate real-model evaluation gates.

Retriever modes:
- `baseline`: direct vector retrieval from the store (`store.retrieve`)
- `engine`: full Mnemos retrieval path (`MnemosEngine.retrieve`)

`baseline` is intentionally scope-agnostic by default so scoped retrieval value is visible in cross-project benchmarks. To make baseline scope-aware for strict apples-to-apples runs, pass `--baseline-scope-aware`.

New runs assign observations in dataset order, one second apart. The CLI shares
one UTC anchor across retrievers, stores and repetitions and records it under
`chronology`, with policy `dataset_order_1s_v1`. Programmatic comparisons should
pass the same timezone-aware `observation_end` to each run. This removes clock
resolution and ingestion speed from the synthetic old/new ordering. Dataset
order is a fixture assumption, not inferred chronology for real documents.

Timestamp assignment is included in ingestion, outside retrieval timing.
Engine `ingest_seconds` now stops before query execution, matching the baseline
measurement boundary. Previously it also included retrieval. Preserve existing
reports as recorded; do not relabel or regrade them using these changes. New
results need their own source/data bindings. This legacy harness does not replace
the separate accepted-fact snapshot, answer-support or native-latency evaluations.

The report includes a `comparisons` section with per-store deltas:
- `delta_engine_minus_baseline.recall_at_k`
- `delta_engine_minus_baseline.mrr`
- `delta_engine_minus_baseline.latency_p95_ms`

When `--repetitions` is greater than `1`, the top-level report shape changes:
- `runs[]`: each full benchmark run with its own `results`, `comparisons`, and `gates`
- `summary.runs`
- `summary.passed_runs`
- `summary.failed_runs`
- `summary.all_passed`
- `summary.stores.<store>.latency_p95_ratio.min|max`
- `summary.stores.<store>.mrr_lift_ratio.min|max`

This command uses the built-in benchmark dataset.

## Claim-Driving Dataset Pack

Mnemos includes fixed-version datasets for replacement-claim evaluation:

- `benchmarks/datasets/contradiction-update-v1.jsonl`
- `benchmarks/datasets/preference-drift-v1.jsonl`
- `benchmarks/datasets/cross-project-scope-v1.jsonl`

Run:

```bash
mnemos-benchmark --stores memory --retrievers baseline,engine --dataset-pack claim-driving --top-k 1
```

## Production Replacement Gate

The benchmark report includes:

- `gates.production_replacement.required_mrr_lift_ratio`
- `gates.production_replacement.max_latency_p95_ratio`
- `gates.production_replacement.latency_ratio_floor_ms`
- `gates.production_replacement.passed`
- `gates.production_replacement.details[]`

Enforce gate (non-zero exit on failure):

```bash
mnemos-benchmark --stores memory --retrievers baseline,engine --dataset-pack claim-driving --top-k 1 --enforce-production-gate
```

Repeat the full benchmark and require every run to pass:

```bash
mnemos-benchmark --stores memory,sqlite --retrievers baseline,engine --dataset-pack claim-driving --top-k 1 --repetitions 2 --enforce-production-gate
```

Default gate thresholds:

- MRR lift ratio: `>= 0.15`
- p95 latency ratio: `<= 2.0`
- latency floor for ratio denominator:
  - `memory`: `1.0 ms`
  - `sqlite`: `2.0 ms`

CI profile-specific production gates:

- `memory` profile: `MRR lift >= 0.15`, `p95 ratio <= 2.0`
- `sqlite` default profile: `MRR lift >= 0.15`, `p95 ratio <= 4.0`

Current trust-release benchmark summary on the shipped SQLite path:

- repeated `claim-driving` gate: `2/2` runs passed
- SQLite `mrr_lift_ratio` range: `0.40` to `1.67`
- SQLite `latency_p95_ratio` range: `1.05` to `2.49`

## Feedback-Driven Eval Export

Synthetic benchmark packs are still useful, but Mnemos now also supports a
stable JSONL export shape for explicit retrieval feedback events.

The first checked-in seed pack is:

- `benchmarks/datasets/real-world-feedback-v1.jsonl`

Each row captures:

- `query`
- `feedback_event_type`
- `current_scope`
- `scope_id`
- `allowed_scopes`
- `relevant_chunk_ids` for explicitly helpful recalls
- `retrieved_chunk_ids` for audit/debugging
- `notes`
- `created_at`

This is not yet a full automatic benchmark runner input. It is the stable
bridge between real pilot feedback and future benchmark packs.

## Custom Dataset Format

Use `.json` (array) or `.jsonl` (one object per line). Each item must include:

- `id`: stable document ID
- `content`: stored memory text
- `queries`: list of query variants expected to retrieve that document (can be empty for distractor documents)

Optional scoped-memory fields:
- document-level: `scope` (`project|workspace|global`), `scope_id`
- query object fields: `text`, `current_scope`, `scope_id`, `allowed_scopes`, `relevant_ids`

Example:

```json
[
  {
    "id": "aws-ecs",
    "scope": "project",
    "scope_id": "repo-alpha",
    "content": "We deploy microservices on AWS ECS with blue-green releases.",
    "queries": [
      {
        "text": "blue green ecs deployment",
        "current_scope": "project",
        "scope_id": "repo-alpha",
        "allowed_scopes": ["project", "global"]
      }
    ]
  }
]
```

Run:

```bash
mnemos-benchmark --stores sqlite --retrievers baseline,engine --dataset ./benchmarks/retrieval.json --top-k 10
```
