# Mnemos: prove useful general-purpose agent memory

Date: 2026-09-22. Design baseline: `484b37b`. Status: proposed, not implemented.
See the [design audit](../design/2026-09-22-jev-memory-audit.md) for evidence and
limitations. The installed [TypeSafe skill](../../.agents/skills/typesafe-ai/SKILL.md)
applies to question design and integration work.

## Product contract

Given the current conversation or activity, authorized identity, and permitted
scopes, return applicable memories with source references and current
qualifications. The same plugin serves different hosts and domains. Support:

1. Remember user-stated preferences and constraints, including scoped exceptions.
2. Recall people, relationships, events, and their evidence without merging
   ambiguous identities or erasing history.
3. Resume a goal, plan, decision, commitment, or unresolved question across sessions.
4. Reuse knowledge while distinguishing conflicting sources and uncertain claims.
5. Reuse successful procedures and avoid failed approaches when conditions match.
6. Apply corrections, withdrawals, completion, and expiry while preserving the
   distinction between current and historical state.

Evaluate these capabilities across personal assistance, relationships and meetings,
research, planning, operational work, and coding. Domain-specific adapters may
provide extra context; the core storage and retrieval contracts remain general.

Explicit remember, correct, inspect, and forget remain supported. Model judgments
must not override identity, source authority, expected versions, or suppression.
Keep existing defaults while experiments run; installing the skill does not
enable hosted judgment or change the extraction default.

Provide two access patterns through the existing MCP and hook paths: explicit
recall and bounded automatic context delivery. Both return the same evidence and
qualifications. Preserve agent identity and configuration when installing the
plugin. Capture, hosted inference, and background enrichment are independent
options; none follows automatically from remembering one fact.

## Phase 0: finish and interpret the existing runs

Consume the corrected judged full-profile output at `484b37b` and the frozen
source-bound baseline/full output. Preserve their source, corpus, model, option,
and hardware manifests. The one-shot notebook and Drive monitoring already
exist; do not rebuild a running bundle to include this audit.

Report all attempts, complete observations, correction commits and failures,
supported precision, retention, answerable recall, empty-result correctness,
wall time, provider usage, and estimated cost. Link paired raw examples for each
remaining failure class. Report incomplete results as incomplete.

Use these runs to answer whether the capture repair restores correction targets
and whether unrelated-context selection persists. Their different provider and
surprisal settings prevent an extractor-only causal conclusion. Do not order
another full module matrix without a specific unresolved hypothesis.

Acceptance: a result report tied to exact source versions, with denominators, failures, and a clear
separation between regression evidence and generalization. If Colab terminates,
recover checkpoints and resume the same pinned job rather than changing options.

## Phase 1: a retrieval experiment that cannot mutate memory

This is the first new implementation slice. Start offline against disposable,
frozen stores. Reuse the existing `Judge`, question primitives, scope checks,
hybrid candidate collection, rendering, and budget logic.

Also establish plugin conformance fixtures using ordinary preferences, people,
and plans: remember -> restart/new session -> recall -> correct -> inspect ->
forget -> replay. Exercise projectless user memory, workspace memory, and
project-specific memory under distinct identities. Existing host bindings and
`manual` context are the starting points. Identify any filesystem or named-host
assumption that blocks a general MCP client before introducing a new adapter.

### Inputs and judgments

Add an experimental retrieval-purpose contract alongside the existing query:
`answer_question` or `prepare_context`. Supply a bounded intent description,
relevant entity or resource references, and optional time constraints. Represent
current-state and historical questions explicitly. Obtain identity and allowed
scopes from the validated request, never from a model response. Preserve plain
query compatibility and do not require a repository, file, or programming concept.

For each candidate, provide its exact text, fact ID/version, source role, and
available assertion qualifications. Define independent questions:

| Judgment | Primitive | Meaning |
| --- | --- | --- |
| Context utility | Score | Irrelevant, background only, useful context, or necessary constraint/evidence for this intent, with concrete criteria. |
| Direct evidence | Noul | The supplied candidate provides evidence for the requested answer. Use this for question answering, not as a universal task-context gate. |
| Contrary evidence | Noul | The candidate contains evidence against the question's premise or proposed approach. Preserve useful counterevidence. |

These are proposed semantics, not calibrated prompts. Author questions from the
live reranking and passage-classification cookbooks, then version them. Do not
ask the model to infer trusted scope or source roles from prose. Do not silently
treat a low applicability score as permission to delete a fact.

### Controlled comparison

- Capture the full bounded candidate pool before final selection. Existing raw
  outputs containing only returned facts cannot establish candidate coverage.
- Run current selection and Jev selection over the identical frozen pool,
  versions, query, and context budget. Hold extraction and graph configuration fixed.
- Record candidate coverage, selected evidence precision/recall, retained hard
  constraints, irrelevant context, rendered context size, latency, and usage.
- Initially keep candidate generation unchanged. If gold evidence is missing
  from the pool, diagnose generation separately; a reranker cannot recover it.
- Pin Jev and question versions. Compare local judgment only as a separate arm
  with its own calibrated operating point and latency, not shared probabilities.

Use v7 failures as development regressions. Create a small development set for
question wording, then freeze a separate evaluation set before scoring it.
Suggested initial evaluation: 12 independent histories, two from each of the six
domains above, and 60 retrieval situations with both purposes represented. Cover
all six product capabilities. Include missing answers, similar but irrelevant
facts, forbidden-scope facts, changed versions, same-name people, past-versus-current
questions, quoted instructions, non-user proposals, and explicit uncertainty.
Report each domain as well as the aggregate so coding cannot hide failures in
personal or research memory. This size is a screening experiment, not a
production generalization claim.

Label useful evidence, mandatory constraints, counterevidence, and known absent
answers before inspecting model rankings. Blind review to the evaluated arm and
adjudicate disputed labels from original sources. Cluster uncertainty estimates
by independent history; repeated model calls are not independent histories.

### Implementation boundaries and acceptance

Primary seams: `mnemos/retrieval.py`, `mnemos/engine.py`, `mnemos/judgment.py`,
`mnemos/contracts.py`, and `benchmarks/local_memory/`. Keep the experiment behind
an explicit option. Offline shadow results are diagnostic and do not change the
context returned by a live host.

Accept the slice when a replay report can identify, for every candidate, the
judgment distribution, policy decision, selected status, model/question version,
and cost. Test identity filtering before provider calls, stable candidate/version
binding, deterministic budgeting, and provider failure behavior. Fix malformed
or missing answers through explicit failure handling, never invented scores.

Promote to a runtime experiment only if Jev improves useful-context selection
at matched evidence recall and budget, preserves required constraints, and the
paired uncertainty supports an improvement. An ambiguous result stays inconclusive.
Measure latency and cost before freezing numerical runtime limits for the next
stage; do not select favorable limits after seeing final evaluation outcomes.

## Phase 2: repair admission and preserve typed evidence

Keep these changes separate so improvements can be attributed:

1. Fix `_segment` to ask every adjacent-pair question across request boundaries.
   Regress 39/40/41/80/81 units, empty units, and distinct statements. Assert exact
   original-source offsets and no duplicated or omitted pair.
2. Extend the existing proposal/evidence path to retain selected spans, source
   hash, semantic kind, and explicit uncertainty or proposal status. Version the
   stored metadata. Old rows render conservatively without invented annotations.
3. Separate semantic status from retention horizon. Add opt-in working-state
   semantics with deterministic expiry/resolution policy. Separate observation
   time from event time and validate temporal comparisons in code. Preserve explicit
   retention requests and existing role attribution. Send ambiguous admission
   cases to the existing review mechanism when policy requires it.
4. Supply bounded adjacent conversational context for dependent assertions,
   while validating that stored text and its authority come from the selected
   source. Evaluate quoted controls and assistant suggestions accepted later.
5. Retrieve reconciliation targets per selected assertion with bounded semantic
   and identifier candidates. Test entity aliases and same-name collisions;
   ambiguous identity stays unresolved. Record target coverage before relation accuracy.
   Preserve expected-version checks and pending conflict behavior.
6. Enforce both TypeSafe request limits, including state plus longest question.
   Define an explicit oversized-source policy with lossless source mapping.
   Keep bounded receipts for model/question versions and decisions.

Main files: `extraction/judged_classification.py`, `extraction/source_pipeline.py`,
`extraction/source_selection.py`, `contracts.py`, `memory_service.py`,
`judgment.py`, and `utils/typesafe.py` under `mnemos/`. Extend storage contracts
only where metadata cannot express the required lifecycle invariant.

Acceptance: selected evidence survives extract -> proposal -> commit -> retrieve
without losing its qualifications. Correction, support, forget-during-provider-
await, replay, source mutation, and old-row compatibility tests pass. Admission
quality is measured on fresh paraphrases and multi-event cases, alongside the
existing development regressions. The current segmentation reproduction is a
known failure until its repair lands; the audit itself does not repair it.

Update stale README and type documentation about retrieval-driven rewriting.
Use the implemented evidence-driven revision contract as the description.

## Phase 3: bounded recovery from missing detail

Start only after identifying misses that source lookup could actually recover.
The current `captured_evidence` view is not a general episodic-event search API.

Add an authorized source lookup over retained events, with the same identity,
scope, retention, and suppression rules as accepted facts. A retained raw event
must not become a route around deliberate forgetting. Define how source deletion
invalidates dependent notes and caches before enabling this path.

Test an optional derived note containing source IDs, selected evidence, creation
version, and unresolved qualifications. A local generative model may draft the
note; source-alignment checks and claim verification govern acceptance. Keep the
original evidence available under its retention policy. Mark unsupported notes
as unusable rather than letting fluent wording confer authority.

Allow at most one initial evidence-driven expansion in the experiment. Bound
source pages, bytes, provider calls, latency, and total context. Jev may judge
whether supplied evidence leaves a task-specific gap; it cannot establish that
an unseen corpus contains no answer. When the budget expires, return qualified
partial evidence or an explicit empty result with diagnostics.

Acceptance: recover predeclared summary-loss cases without increasing stale or
unsupported guidance, violating suppression, or exceeding the configured bounds.
If source lookup adds little value, defer generated notes and keep direct evidence.

## Phase 4: live retrieval and agent usefulness

Extend `mnemos/mcp_server.py` and host adapters additively with the chosen context
contract. Return qualified evidence, source references, current/historical status,
budget accounting, and empty/degraded diagnostics consistently. Validate ordinary
conversational queries without a repository. Do not adopt another project's tool
names or claim compatibility without testing its full contract.

For automatic context delivery, use bounded recent conversation, deduplicate by
fact ID and version, cap context, and provide an off switch. A corrected fact
must be eligible again even when its earlier version was delivered. Record
selection, delivery, and actual host injection separately where observable;
report unobservable stages as unknown. Evaluate volunteered context against
explicit-recall-only behavior, including noise and repeated injections.

Before exposing a Jev decision to a live host, add a deadline and an explicit
fallback to existing retrieval when the provider is unavailable. Record degraded
mode even for empty results. Revalidate selected fact versions, source eligibility,
scope, and suppression after every provider await. Discard stale judgments;
do not render changed content under an earlier fact's score.

Any judgment cache must include the full relevant task state, retrieval purpose,
candidate IDs and versions, scope identity, policy, model, and question versions.
Correction and deletion invalidate dependent entries. Sending candidate text to
TypeSafe remains an explicit hosted-provider choice and passes the existing
outbound firewall.

Replay activities across all six domains with the same host model, tools, initial
environment state, and total context budget in four arms: no memory, maintained static notes,
existing hybrid retrieval, and the best new retrieval variant. Charge memory
context against each arm's budget and report upstream capture/consolidation cost
separately from per-task cost. Do not attribute a bigger context allowance to
better memory.

Primary outcomes: correct evidence-grounded answers and correctly completed
activities under predeclared, domain-appropriate checks. Include preference
adherence, meeting continuity, plan resumption, research evidence, operational
decisions, and coding outcomes. Secondary outcomes: repeated user corrections,
repeated failed approaches, unsupported or
stale guidance, useful constraints delivered, user interruptions, context tokens,
p50/p95 retrieval and task latency, and provider usage. Record wrong guidance
even when the final test passes. Retrieval frequency alone is not helpfulness.

Use existing helpful/not-helpful/missed feedback and inspection records to
review failures; they are observations, not automatic training truth. Test
correction and deletion during in-flight retrieval, service restart, provider
outage, and cross-project distractors with disposable data.

Acceptance: better task outcomes or a clearly measured reduction in effort at
equivalent outcomes, within limits frozen before evaluation, with no failures
of identity/scope, deletion, or source-authority canaries. If uncertainty includes
no benefit, report that result and collect targeted evidence rather than enabling
the variant by default.

Then extend the existing two-week pilot protocol to cover the general-purpose
contract. Retain its two-project lifecycle checks and add observed personal,
relationship, research, and planning use across hosts. Report domain coverage
and misses instead of treating two coding projects as general-purpose evidence.
Prepare exact host
configuration changes and rollback evidence before requesting the explicit live
configuration approval required by that protocol. This plan does not start the
pilot or authorize publication.

## Deferred experiments and stopping rules

- Add typed temporal/causal graph relations or adaptive multi-hop traversal only
  when labeled misses require them. Compare against cheaper query expansion.
- Revisit affective and novelty mechanisms only with a task-specific hypothesis
  and a dataset where the mechanism could change the outcome.
- Do not use model staleness judgments for irreversible eviction. Prefer reversible
  status transitions; deletion follows explicit policy and suppression semantics.
- If Jev selection fails at matched recall and budget, keep hybrid retrieval and
  the lifecycle service. Test a narrower verification task only when failure
  analysis supports it. Jev need not participate in every memory operation.

For implementation commits, run focused lifecycle and new behavior tests with
`MNEMOS_AUTO_START=0` and `pytest --basetemp` outside the repository. Keep known
environment-specific full-suite failures separate from new regressions. Commit
on `feat/typed-judgment-layer`; pushing or merging still requires approval.
