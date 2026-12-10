# Experiments and ablations handoff -- December 10, 2026

Start here when continuing on another machine. The source and recorded experiments are preserved in PRs; the work is not a published or accepted 0.7.0 release. PyPI was checked on December 10 and still serves 0.6.0. Do not treat passing unit tests as evidence of memory quality, native-host compatibility or daily-use reliability.

## Read these first

1. This document for current status and continuation order.
2. [Complete evidence index](2026-12-10-experiment-index.md) for every tracked validation group across the eight development snapshots.
3. [Machine-readable inventory](2026-12-10-experiment-inventory.json) for exact commits, paths and Git blob identities, including all benchmark runners, scripts, plans and handoffs. Different versions of the same path are retained separately.
4. [Typed judgment handoff](2026-09-22-typed-judgment-layer.md), [research history](substack-local-memory.md), and [November pause checkpoint](../validation/2026-11-08/pause-handoff.md) for detailed historical protocols. Their next-step lists and branch/publication states are historical; use the updates below.

## Get the work onto the new machine

```sh
git clone https://github.com/anthony-maio/mnemos.git
cd mnemos
git fetch origin
git switch --track origin/wt/070-support-evaluation-20261210
git lfs install
git lfs pull
```

This branch contains the broadest experiment archive and this handoff. It is not the newest integrated runtime. For current shared-runtime checks plus judged evaluation, create a separate worktree:

```sh
git worktree add ../mnemos-judged origin/wt/typed-judgment-evaluation
cd ../mnemos-judged
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
MNEMOS_AUTO_START=0 .venv/bin/python -m pytest -q -p no:cacheprovider --basetemp /tmp/mnemos-handoff-tests
```

On Windows use a Python 3.12 interpreter and `.venv/Scripts/python.exe`; set `$env:MNEMOS_AUTO_START='0'` in PowerShell. Put pytest basetemp outside every Git checkout. Otherwise scope tests can resolve separate fixture projects to the enclosing repository and fail for the wrong reason. Keep runtime/configuration/database paths isolated from live host profiles. Dependencies above install the standard development checks, not every optional model-training or native-host dependency. Read the selected experiment's manifest before provisioning those.

Fetch LFS payloads before replaying an archive. A Git LFS pointer is not the evidence ZIP. Check hashes against the experiment's manifest. The [LFS rewrite map](2026-09-22-lfs-rewrite-hash-map.txt) maps historical source hashes to rewritten commits; older reports and Colab bundles use pre-rewrite hashes. Do not rewrite historical receipts to make them name a newer checkout.

## Branch and PR map

All source PR links below are in `anthony-maio/mnemos`. Exact commits are in the inventory; fetch current remote state before starting work.

| PR | Branch | Responsibility and boundary |
| --- | --- | --- |
| [11](https://github.com/anthony-maio/mnemos/pull/11) | `feat/typed-judgment-layer` | Functional service, host adapters, typed judgments, foundational ablation archive. Conflicts with master remain. |
| [12](https://github.com/anthony-maio/mnemos/pull/12) | `wt/070-delivery-base-20261210` | Shared delivery baseline, package validation and December compatibility repairs; head `2ad9ff01`. |
| [10](https://github.com/anthony-maio/mnemos/pull/10) | `wt/typed-judgment-evaluation` | Merges #12, adds repaired judged notebook and comparison records; tested head `a75c8e03`. |
| [13](https://github.com/anthony-maio/mnemos/pull/13) | `wt/070-delivery-fixes-20261210` | Snapshot consistency, capture/replay, batch review, episode identity, chronology and embedding controls; `32c9dba7`. |
| [14](https://github.com/anthony-maio/mnemos/pull/14) | `wt/070-support-evaluation-20261210` | Support/extraction research, training contracts, native-review measurements; historical research tip `19f294fb`, followed by this handoff. |
| [15](https://github.com/anthony-maio/mnemos/pull/15) | `wt/070-support-concurrency-20261210` | Optional concurrent selectors; sequential remains default. |
| [16](https://github.com/anthony-maio/mnemos/pull/16) | `wt/legacy-recency-review-20261210` | Separate legacy recency/benchmark packaging candidate; coordinate its 0.6.1rc2 metadata with #9. |
| [17](https://github.com/anthony-maio/mnemos/pull/17) | `wt/070-capture-review-fixes-20261210` | Capture and inactive Git identity-cache prototypes. Conflicts with #13 remain; do not overwrite later delivery fixes. |

#13 and #14 diverged after `a7c6dcc8`; neither is an additive replacement for the other. #12 has since gained compatibility repairs. #10 is based on #12, not on #14. Preserve this distinction when constructing a combined candidate.

Existing #6 repairs sleep configuration and has green CI after reconciliation. #9 is the separate 0.6.1 storage patch candidate; nine graph-write tests passed in the current review. Website evaluation reports are in [mnemos-web PR 1](https://github.com/anthony-maio/mnemos-web/pull/1), candidate `009ccca`, and were not deployed.

## Experiment families and what they establish

### Module ablations and held-out lifecycle

Read `benchmarks/local_memory/README.md`, `ablation.py`, `heldout_run.py`, and the encoding/retrieval protocols under `docs/plans/`. The profiles include baseline, full, and individual ablations of surprisal gating, mutable RAG, affective routing, sleep consolidation and spreading activation. The evidence index preserves development runs, incomplete attempts, revised protocols and held-out runs separately.

In the original judged held-out harness, the sleep-consolidation switch also enables extraction, while baseline retains events verbatim. That comparison therefore mixes extraction with the named module switch. Do not describe it as an isolated sleep mechanism effect. The September typed-judgment report records 4,200 observations, supported precision 0.285 -> 0.552 on completing sessions, and 0/60 committed corrections. Failed correction observations were excluded from the paired comparison. The other four modules showed no measurable effect on that corpus despite live toggle verification. These observations do not establish that the modules never help on other workloads.

Use manifests and per-observation outputs to preserve denominators, task failures, no-answer behavior, provider identity, corpus hashes and source revision. Do not choose the best development run and relabel it held-out.

### Judged extraction, reconciliation and repaired Colab run

The optional judgment layer separates typed decisions from generative text. Scope, authority, version and deletion checks remain deterministic. Local inference remains the default; hosted judgment is explicit opt-in. Read the project TypeSafe skill and its current documentation before changing questions or API behavior.

The old handoff's request to repair "keep this in mind" and rerun the full profile has been carried out. PR #10 contains the source-bound baseline, repaired judged comparison, notebook and original receipts under `docs/validation/2026-09-22/heldout-source-bound-v7/` and `docs/validation/2026-09-23/repaired-judged-comparison/`. Locate exact paths through the inventory if a particular snapshot differs.

The repaired run completed all 600 observations and committed all 60 corrections. Answerable retrieval remained 38.5%; empty retrieval for no-answer queries fell from 36.4% to 22.7%. Lifecycle completion improved, but abstention became worse. Keep both results visible. These are recorded experiment results, not a newly executed run on the December integrated runtime.

Notebook entry points are in `benchmarks/local_memory/colab/`, particularly `JUDGED_FULL.md`, `judged_full_one_shot.py` and `mnemos-judged-full-one-shot.ipynb` on #10. Frozen bundles bind source archives, preparation hashes and model settings. Recreate a new bound bundle when inputs change; never silently resume a checkpoint against different source or settings.

### Answer support, source qualification and learning

#14 contains the broad research series: extractive/contrast/intersection support, temporal and relation checks, source identity and qualifier coverage, token/named/sparse/packed/condition query formats, rerankers, joint support, reduced-depth and grouped-attention capacity, and claim-span learning. The complete inventory includes their runners, datasets, label audits, fixed recipes, reports and receipts.

The latest trained joint/claim-span candidates failed their quality or merge checks. The November pause report explicitly does not claim fresh held-out acceptance. Read each result's own precision, recall, abstention, latency and export-parity accounting; do not transfer measurements between candidates. Tests of label contracts or tensor execution are not successful training outcomes. Optional tensor-runtime skips in the December focused checks remain skips.

Key entry points include `benchmarks/local_memory/claim_span_learning.py`, `claim_span_learning_protocol.json`, `source_qualification.py`, the `joint_support_*` and `local_support_v2_*` series, and their matching tests. Search the inventory for the exact family instead of starting another untracked experiment. Provider-backed reruns and new training require an explicit resource budget and provisioned credentials; no new GPU run was started in the December PR recovery.

### Retrieval, chronology and the remaining CI gate

[CI run 48625339314](https://github.com/anthony-maio/mnemos/actions/runs/48625339314) on #10 at `a75c8e03` passed 3,648 tests and skipped 144 on each of Python 3.10, 3.11 and 3.12. Formatting/typing, both MCP smoke jobs and installed-artifact checks passed. The legacy retrieval benchmark failed both repetitions; release-readiness was skipped.

| Dataset | Baseline MRR | Engine MRR | Lift on both stores |
| --- | --- | --- | --- |
| Contradiction updates | 0.500 | 0.375 | -25% |
| Preference drift | 0.375 | 0.375 | 0% |
| Cross-project scope | 0.714286 | 0.428571 | -40% |

The gate requires at least 15% lift for every dataset/store pair: zero of six pairs passed per repetition. Latency ratios passed. The same failure range is documented in the September retrieval-parity checkpoint. The harness enables module flags but leaves `retrieval.profile` at `baseline`; affective/spreading ranking requires `biomimetic`. Review the intended ingestion, profile and baseline comparison contract before rerunning. Do not lower thresholds to obtain green CI.

PR #13's `7a77e40f` gives observations deterministic chronology and repairs ingestion timing. It does not change ranking, defaults or thresholds and does not prove this gate passes. Legacy content-recency behavior lives separately in #16 and must not replace the functional schema blindly.

### Host lifecycle, capture, latency and review payloads

The Hermes provider is real: `hermes_agent.memory_providers` registers `mnemos.adapters.hermes:register`, selected by `memory.provider: mnemos`. The December foundation check passed all 276 Hermes tests and a fresh wheel/entrypoint/eight-tool smoke. It did not run a native Hermes conversation. The inspected host's cwd propagation, durable-message identity and compaction provenance requirements are documented in `docs/integrations/hermes.md`; proposed host patches are not evidence of acceptance on an unmodified current host.

Native Codex explicit-memory workflows passed on named frozen packages. Later Claude batch attempts did not complete the required forgetting/replay/restart sequence. Desktop isolation and actual daily-use validation remain open. Config activation with zero actual-use days is not a completed pilot. Consult `docs/client-compatibility-matrix.md` and the individual native-host protocols before replaying a workflow.

Capture queues, SQLite replay, native command transport, response completion, process ownership and Git identity-cache experiments have separate receipts. The cache prototype remains inactive. Selector concurrency is opt-in and its cleanup tests do not prove a latency gain. Embedding thread limits remain opt-in after the failed default-policy comparison.

The November batch-review measurement found larger paged representations: preview 43,797 -> 51,615 bytes and inspection batch 22,259 -> 26,903 bytes. These are UTF-8 byte counts, not token cost or latency. The largest individual result envelope does not prove a whole rendered page fits its cap. Preserve complete IDs, versions, source dependencies, ordering and stale-preview checks in any new packing experiment.

## What is not portable through this checkout

- Credentials, live memory databases, host profiles, local virtual environments and untracked temporary outputs were not uploaded. Provision credentials separately; never commit them or copy a live profile as a test fixture.
- Some private native traces and approximately 10 GB of historical backups remain machine-local. Their integrity and completeness have not been established by this handoff. The November checkpoint names the private Claude v7 archive and its hash; this handoff does not claim that archive is on GitHub.
- Colab Drive bundles, runtime checkpoints and raw outputs referenced by reports may require access to the original Drive account. A notebook in Git is not proof that its frozen bundle is present on the new machine. Verify bundle availability and hashes before spending compute.
- LFS objects must be fetched separately. The inventory records Git blob identities, which can identify LFS pointers rather than payload bytes.
- The December local review directory and wheel smoke logs were not bulk uploaded. The linked GitHub CI run is portable evidence for the integrated candidate; local-only checks are labeled as such in PR descriptions.

If an artifact is missing, record that exact gap. Do not fabricate a replacement receipt or infer success from a protocol file. Keep historical failures and incomplete runs alongside successful results.

## Recommended continuation order

1. Fetch the branches, verify LFS and required frozen bundles, and choose the source revision for the question being studied. Keep #13 and #14 separate until their divergent changes are reconciled deliberately.
2. Resolve the legacy benchmark/profile contract, preserve the existing quality thresholds, and record a new comparison bound to the selected source and configuration. This is the current automated release blocker.
3. Review the repaired judged run's no-answer regression and the extraction/retention confounds before recommending judged mode or making broad ablation claims.
4. Reconcile foundation and capture-prototype conflicts, then repeat package, concurrency and deletion checks on the actual combined candidate. Passing checks on an ancestor do not transfer automatically.
5. Validate the native Hermes integration against a pinned, supported host revision using isolated profiles. Preserve source identities across replay, rewind and compaction. Then address the remaining Claude/Desktop and daily-use acceptance work.
6. Resume support-model research only from a named protocol and audited inputs, with a defined question, comparison, budget and stop condition. Preserve failed candidates; avoid another unbounded sequence of retries.

No merge, PyPI publication, website deployment or live host installation was performed as part of the PR recovery or this handoff.
