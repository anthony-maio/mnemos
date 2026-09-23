# Mnemos design audit: general-purpose agent memory

Date: 2026-09-22. Source audited: `484b37b4fa0fe783832ff68f3478d90e1b665334`
on `feat/typed-judgment-layer`. This is a design review and implementation plan,
not evidence that the proposed retrieval system has been built or validated.

## Recommendation

Continue building Mnemos as a general-purpose memory plugin shared across agents
and sessions. It should retain preferences, people and relationships, knowledge,
decisions, goals, events, and useful experience, then retrieve what applies to the
current conversation or activity. The storage and lifecycle work provides a useful
foundation. The existing benchmark does not yet establish that Mnemos improves
agent work across those uses.

Use Jev first to judge the usefulness of bounded retrieval candidates for the
current intent and context. Keep local models available for deriving source-backed
notes and interpreting ambiguous context. Preserve deterministic scope, source validation,
versioning, correction, and deletion rules. Measure each added judgment against
the simpler retrieval path at the same context budget.

The product scope is general-purpose memory, as clarified by the user. Coding is
one evaluation domain alongside personal assistance, relationship continuity,
research, planning, and operational work. Host integrations are access paths;
they do not define the memory's domain. The next work is specified in the
[implementation plan](../plans/2026-09-22-jev-memory-product-plan.md).

## Evidence and its limits

The review traced capture, extraction, reconciliation, commit, retrieval,
provider configuration, host context injection, and benchmark scoring. It also
read the TypeSafe skill, current official docs, three Jev implementations, and
GBrain's current product and protocol documentation. It did not independently
reproduce external performance claims or run a daily-use
pilot. The corrected full-profile run and source-bound Colab comparison were
pending when this audit was written; their results must be incorporated separately.

The original [v7 matrix](../validation/2026-09-22/heldout-judged-typesafe-v7/README.md)
shows a useful but limited signal:

| Observation | What it supports |
| --- | --- |
| Supported precision increased from 0.285 to 0.552 on complete observations | Selection can remove unsupported material under the benchmark's exact text/scope/evidence proxy. This is not semantic precision or agent task success. |
| Judged corrections committed 0/60, versus 60/60 for baseline | Admission failure can break later lifecycle operations even when aggregate precision improves. |
| Those correction observations were excluded from complete-pair retention comparisons | The apparent retention tie does not describe end-to-end reliability. |
| Four other module ablations produced no measurable benefit on this corpus | Their value remains unproven here. The corpus cannot establish that the mechanisms are universally useless. |

The [capture wording repair](../validation/2026-09-22/typesafe-spike-keep-in-mind-v1/README.md)
improved the seven-case development spike from 4/7 to 7/7. The separate 46-case
spike remained 41/46 with changed failures. This is a regression repair, not proof
of generalization. Once these failures informed the prompt, v7 became regression
evidence for this change rather than a fresh holdout.

The reported abstention loss is actually a retrieval measurement. The adapter
sets `no_answer_correct` from an empty fact list; it never asks an answer model
whether to abstain. [Paired raw-output analysis](../validation/2026-09-22/heldout-judged-typesafe-v7/no-answer-retrieval-analysis.md)
found 24 empty-to-nonempty changes and no reverse changes across nine sessions.
The returned material was a passing deployment status or an unrelated capture.
All passed scope checks and the cosine floor. That identifies wrong context
selection, while leaving candidate-set, embedding, and ranking contributions
within the extraction path unresolved.

## What useful general-purpose memory must support

| Capability | Example | Required distinction |
| --- | --- | --- |
| Preferences and constraints | Use short explanations; avoid an ingredient when planning meals. | User-stated preference versus an inferred pattern; global preference versus a situational exception. |
| People and relationships | Recall who introduced two people and what was discussed. | Same-name entities, reported relationships, source authority, and changes over time. |
| Goals and unfinished work | Resume planning a trip or preparing an event in another agent. | Goal, proposal, commitment, completed action, and expired working state. |
| Knowledge and evidence | Reuse research findings while retaining conflicting sources. | A source's claim versus accepted fact; evidence versus a generated summary. |
| Decisions and episodes | Explain what was decided at a meeting and what later changed. | Event time versus capture time; current answer versus historical answer. |
| Reusable experience | Recall why an approach failed and when a procedure worked. | Observed outcome, inferred lesson, and conditions where the lesson applies. |

These are related views of shared evidence, not six separate databases. A fixed
list of fact kinds should not constrain what the plugin can remember. Model
judgments can annotate overlapping meanings while code controls authority and
lifecycle. A reminder may be stored as a commitment; delivering it is a separate
host or scheduler action, not a side effect of recall.

## Architecture worth preserving

The important foundation is already in the repository:

- A local service owns scoped identities, durable jobs, acknowledged capture,
  evidence links, revisions, and atomic commits.
- Source-bound and judged extraction select source text and validate proposals
  before writing. Explicit corrections carry expected versions.
- Forget suppression is checked around asynchronous work and at commit, so a
  delayed operation cannot simply recreate a deliberately forgotten fact.
- Retrieval has scoped vector and lexical candidates, bounded graph expansion,
  context budgeting, diagnostics, and an embedding-outage fallback.
- Review records and inspection already exist. A redesign should extend those
  contracts instead of adding a second memory database or another review queue.

These are visible in [memory_service.py](../../mnemos/memory_service.py),
[source_pipeline.py](../../mnemos/extraction/source_pipeline.py), and
[engine.py](../../mnemos/engine.py). Bounded host lifecycle checks are documented
in the [compatibility matrix](../client-compatibility-matrix.md). The
[daily-use pilot](../plans/2026-09-20-local-memory-daily-use-pilot.md) is still
marked NOT STARTED; scripted integration checks do not substitute for that use.

## Findings

### 1. Retrieval lacks a judgment about the current task

`MemoryEngine.retrieve` gathers candidates and `score_candidate` combines cosine
similarity with optional cognitive-state similarity and graph activation.
Nothing asks whether a candidate answers the question, constrains the planned
work, records a failed approach, or applies to the current version of the project.
Scope correctness and topical similarity are insufficient for those decisions.

The lexical union is also subject to the cosine floor when embeddings are
available. This may exclude useful exact identifiers; it is a candidate-coverage
hypothesis to measure, not an established cause of the v7 failures.

The Codex adapter's non-prompt fallback query is generic recent project context.
Give retrieval a bounded description of current intent, purpose, relevant
entities, time constraint, and permitted scope. Files and symbols are optional
domain context, like people or event references. Distinguish direct-answer
retrieval from preparing useful context: a dietary preference, prior commitment,
or build constraint can matter without directly answering a question.

### 2. Admission collapses several different decisions

The `kind` Choice in
[judged_classification.py](../../mnemos/extraction/judged_classification.py)
mixes semantic category with conversational status and retention policy. The
keep-in-mind failure demonstrates how phrasing can send useful content into a
discard category. Low-confidence retained kinds also become rejected candidates;
the downstream pipeline does not preserve their range-level decision records.

Separate what the source says, who asserts it, and how long it should remain
useful. A temporary task state can belong in an expiring working-memory view.
A user proposal should remain a proposal. Neither needs to become an unqualified
permanent fact. Existing non-user role attribution should remain intact.

Automatic extraction currently receives one event. It cannot reliably resolve
"yes, do that" without the preceding proposal. Reconciliation retrieves five
targets using an embedding of the entire event; a relevant target for one of
several assertions can be absent. Measure target coverage before tuning the
relation classifier.

### 3. Useful source qualifications disappear before commit

`ExtractiveMemory` contains source hash, offsets, kind, retention quote, and
revision intent. `_to_proposal` reduces this to text, event ID, operation, target,
and expected version. `_stage_proposal` persists event links and source roles,
but not the selected offsets or semantic kind. Its evidence excerpt is the first
1,000 characters of the event rather than the selected span.

Provenance therefore exists, but accepted facts lose qualifications that would
help retrieval and inspection. Preserve the selected evidence and typed status
through the existing proposal/evidence path. Keep model confidence as a recorded
assessment tied to a model and question version, not as authority to write.

### 4. A segmentation boundary is deterministically wrong

`_segment` batches source units before constructing adjacent-pair questions.
With the default batch size of 40, it never asks whether unit 40 continues unit
39. Missing answers default to a split. A 41-unit event therefore splits into
`[(0, 39), (40, 40)]` even when every asked continuation answer is true.

This was reproduced offline with `MockJudge`; no provider behavior is involved.
The [reproduction and output](../validation/2026-09-22/jev-design-audit/README.md)
cover 39, 40, 41, 80, and 81 units. Batch adjacent pairs or overlap one unit when
repairing it. It remains unfixed in this audit commit.

### 5. The provider contract needs stronger experimental boundaries

The TypeSafe wrapper validates response types and applies the outbound firewall.
Its request estimate is total characters divided by four, not a reliable upper
bound. It does not independently enforce state plus longest-question size.
Current TypeSafe docs describe both a 64k total-request limit and a 32k limit for
state plus the longest question. Long source events are repeated in request state,
so batching questions alone cannot ensure compliance. Pin validated model versions
and handle both limits explicitly. [Official model contract](https://docs.typesafe.ai/models.md)

`JudgmentTrace` retains call usage and timing but the production extraction path
does not retain the classification distributions available in the spike. Add
bounded diagnostic receipts containing model version, question version, source
hashes, decision distributions, and policy outcome. Avoid duplicating private
source text in logs. Thresholds need decision-specific calibration; a Jev
probability and a local model's generated score are not interchangeable measures.
[Confidence guidance](https://docs.typesafe.ai/confidence.md)

### 6. The product contract and its public explanation diverge

The README still says every recall rewrites the trace and shows retrieval-driven
background mutation. Current retrieval explicitly ignores `reconsolidate` for
compatibility: revisions require new evidence or an explicit correction. The
functional guide reflects that safer implementation. Update the README and type
docstrings to match the code before presenting the architecture to users.

Other mechanisms need evidence before promotion. Novelty can suppress repetition
that corroborates a fact or refreshes its applicability. Affective similarity is
not task relevance. Similarity edges alone do not encode temporal or causal
relationships. Keep these as measured experiments, with explicit memory commands
and corrections retaining their existing bypasses and guarantees.

## What the Jev examples contribute

The supplied [Jevfast page](https://jevfast.com/jev-memory-retrieval/) describes
on-demand retrieval and reports lower token use and faster retrieval. It does not
provide enough method or evaluation detail to reproduce those claims. The linked
social post was inaccessible during this review. No connection between that
showcase and the repositories below was established.

| Inspected implementation | Pattern worth testing | Limit |
| --- | --- | --- |
| [jev-memory at ef3d199](https://github.com/NicolasMontone/jev-memory/tree/ef3d199ee2889a3397fa0e1c30ceb0d1d7aaeb85) | Score candidate relevance against current state, then select within a token budget. | It evaluates the stored set and can evict via model judgment. Mnemos should retain bounded candidate search and deterministic deletion rules. |
| [Jev-Mem at 81574eb](https://github.com/libingzheren/Jev-Mem/tree/81574eb23f3fd8d1a6c4d54a1e7d6f2dd539e9bb) | Admission, relation judgments, query routing, and evidence-sufficiency checks can form a retrieval workflow. | Its graph design and reported benchmark performance need separate reproduction. They do not justify an immediate graph rewrite. |
| [Tiermem Jev extension at ca486bd](https://github.com/FreedomIntelligence/Tiermem/tree/ca486bd626ec77960fb538dcaffb9542e29917a2/jev_tiermem) | Derived notes retain raw-source IDs; a bounded lookup can recover detail when summaries are insufficient. | This is an experimental implementation. Evidence for the broader project does not validate this extension. |

The official [reranking cookbook](https://docs.typesafe.ai/cookbooks/rerank_typesafe.md)
and [passage-classification cookbook](https://docs.typesafe.ai/cookbooks/classifying_rag_passages.md)
support a small first experiment: supply task and candidate evidence, ask narrow
questions about usefulness and direct support, and let code select context.
Their example thresholds are starting points for development, not Mnemos quality
gates. Semantic detection of hostile text also cannot replace instruction
boundaries, identity checks, or source authority.

## GBrain as a general-purpose reference

The reference inspected here is
[garrytan/gbrain at 287d922](https://github.com/garrytan/gbrain/tree/287d922814b1ddaa9bfefaedadbaaf32440ef591).
Its documented product is shared memory for existing agents, including sourced
facts, corrections, withdrawal, optional synthesis, and entity relationships.
That is the relevant product category for Mnemos. Repository popularity and
reported scale do not establish comparative quality.

Two documented patterns sharpen the Mnemos plan:

- A small, versioned memory interface carries evidence, provenance, budget and
  failure metadata across hosts. GBrain separates interface conformance from
  ranking quality. Mnemos should test its own lifecycle and response contracts
  across agents before considering any compatibility layer.
  [Memory protocol](https://github.com/garrytan/gbrain/blob/287d922814b1ddaa9bfefaedadbaaf32440ef591/docs/protocol/MEMORY_VERBS_v1.md)
- Context can be volunteered from recent conversation, with bounded output,
  duplicate suppression, and explicit controls. Its documentation distinguishes
  delivery from approximate usage signals. Mnemos should measure what reaches
  the host and what helps, including unwanted interruptions, rather than count
  retrieval calls as success.
  [Context delivery](https://github.com/garrytan/gbrain/blob/287d922814b1ddaa9bfefaedadbaaf32440ef591/docs/guides/push-context.md)

Mnemos already has MCP and host-hook paths; these patterns motivate consistent
behavior and evidence, not a replacement integration stack. `ScopeContext`
permits absent project/workspace IDs, but enumerates three named hosts plus
`manual`, and project registration centers on filesystem roots. Demonstrate
projectless personal memory and non-coding workspace use explicitly. Do not
assume that existing coding-host smoke tests cover those flows.

Keep durable memory separate from credentials, current tool permissions, and
binding host instructions. Shared commitments or unfinished plans may deserve
time-limited memory; every transient tool result does not. GBrain's
[memory-boundary guide](https://github.com/garrytan/gbrain/blob/287d922814b1ddaa9bfefaedadbaaf32440ef591/docs/guides/brain-vs-memory.md)
is a useful reference for that distinction. This review did not install GBrain,
run its tests, or establish Mnemos protocol compatibility.

## Proposed division of work

| Component | Responsibility |
| --- | --- |
| Deterministic service | Identity, scope, exact source alignment, timestamps, versions, atomic mutation, suppression, deadlines, budgets, and provenance. |
| Jev | Bounded semantic judgments: task usefulness, direct evidence, support/contradiction, applicability, and whether supplied evidence leaves a gap. |
| Optional local generative model | Query reformulation, source-backed derived notes, or interpretation of ambiguous context, followed by source and policy validation. |
| Host agent | Reason over the supplied evidence, choose actions, use tools, and explain conclusions. |

Keep three distinguishable forms of memory: retained source events under explicit
retention policy; accepted assertions, preferences, constraints, relationships,
decisions, and revisions; and derived notes that point back to their evidence.
Episodes and reusable procedures can reference the same sources. A stored summary
cannot grant itself authority or outlive deletion of its supporting evidence
unnoticed. Preserve current and historical views without treating every update
as a contradiction or every repeated observation as useless duplication.

```mermaid
flowchart TD
    E[Captured source event] --> S[Scoped durable event store]
    S --> C[Source candidates and bounded context]
    C --> J[Typed semantic judgments]
    J --> V[Code validates source, authority and version]
    V --> M[Accepted memory or review record]
    T[Current task and retrieval purpose] --> H[Scoped hybrid candidates]
    M --> H
    H --> R[Jev judges task usefulness and evidence]
    R --> B[Code rechecks versions and selects within budget]
    B --> A[Host agent receives qualified evidence]
    R --> G[Evidence gap]
    G --> L[Bounded source lookup]
    S --> L
    L --> B
```

The ordinary `captured_evidence` view currently searches passthrough facts, not
all retained raw events. A source-lookup stage would be a new capability with
the same scope, retention, and forget protections. Add it only after measuring
which misses it can recover.

Batch independent questions against small, named state. Use Noul for whether a
condition holds, Score for a described degree, and Choice for competing options.
Do not multiply their probabilities as if independent. Ask a second round only
when it depends on new evidence. These distinctions follow the
[TypeSafe skill](../../.agents/skills/typesafe-ai/SKILL.md) and
[fan-out guidance](https://docs.typesafe.ai/patterns/fan-out.md).

## Decision standard

Success means the agent maintains useful continuity across conversations, answers
from the right evidence, finishes more real tasks correctly, needs fewer repeated
corrections, and receives less irrelevant or stale context at an acceptable
latency and cost. Lower storage volume or attractive classification scores alone
do not establish that outcome.

The harness already bootstraps by session; preserve that grouping. Add all-attempt
completion and correction rates beside complete-pair quality. Distinguish exact
text proxies from semantic evidence labels and downstream task results. Compare
no memory, maintained static notes, current hybrid retrieval, and the Jev variant
under the same host and context budget. The current source-bound and judged
bundles also differ in provider and surprisal mode, so their comparison describes
whole configurations rather than an isolated extraction effect.

The differentiating hypothesis is dependable continuity across changing life and
work: what matters to the user, who or what a statement concerns, which decision
applies now, what evidence supports it, which approach already failed, and what
remains uncertain. Other projects explore similar mechanisms;
novelty and usefulness both remain to be demonstrated. If bounded Jev selection
does not improve that experience, retain the useful local service and choose
the simpler retrieval path.
