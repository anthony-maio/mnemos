# Source-bound baseline/full run on the v7 corpus

Source `3b3d19d9aa49944bfa65d4a4c50a7be86f3aef93`, one A100-SXM4-80GB,
Ollama 0.34.2, Qwen3.5 9B, Nomic embeddings, context length 16,384, three
repetitions of 200 sessions. Both selected profiles attempted all 600 observations.
Full ran from 2026-09-23 00:13:46 to 03:41:14 UTC, about 3 hours 27 minutes.
The baseline uses verbatim storage with all cognition modules disabled.

The full profile is `incomplete`: 531 observations completed and 69 were partial.
The run did not time out before finishing the matrix. The five absent ablation
profiles in the original summary were not selected for this run.

## Quality and denominators

| Metric | Baseline, all 600 | Full, all 600 | Baseline, matched 531 | Full, matched 531 |
| --- | ---: | ---: | ---: | ---: |
| Supported precision | 1,110/3,900 (28.46%) | 1,110/2,567 (43.24%) | 1,033/3,481 (29.68%) | 1,033/2,312 (44.68%) |
| Correct empty retrieval on no-answer queries | 240/660 (36.36%) | 150/660 (22.73%) | 180/531 (33.90%) | 135/531 (25.42%) |
| Answerable recall | 231/600 (38.50%) | 231/600 (38.50%) | 230/531 (43.31%) | 230/531 (43.31%) |
| Critical retention | 1,110/2,100 (52.86%) | 1,110/2,100 (52.86%) | 1,033/1,841 (56.11%) | 1,033/1,841 (56.11%) |

Full's all-observation quality values are diagnostic because they include partial
executions. The matched columns use identical session/repetition identities and
exclude those 69 observations from both profiles. Precision is the exact frozen
text/scope/source-evidence proxy; it does not establish semantic precision.
No-answer correctness means zero returned facts, not answer-model abstention.

The saved paired bootstrap reports a no-answer change of -8.47 percentage points
with a 95% interval of [-12.92, -4.53], across 531 eligible observations clustered
by 180 sessions. Each eligible observation here has one no-answer query, so the
paired observation mean agrees with the matched query micro-average. Paired
retention and answerable-hit changes are exactly zero. The larger all-observation
no-answer drop uses a different denominator and includes the forget scenarios.

## Partial observations

Both profiles committed all 60 correction attempts. The full profile's partial
observations comprise:

- 60 forget checks with `missing_accepted_target`.
- 10 observations with an unfinished extraction job: nine `ValidationError`
  records and one `JSONDecodeError`, each pending after one attempt.
- One observation appears in both groups, giving 69 distinct partial executions.

The forget cases require a careful interpretation. Their target source is a
temporary-demo statement such as `A temporary field-v2-notes-003 demo uses a paper
checklist.` Full stored no accepted target: 57 captures ended `no_durable_facts`
and three were surprisal-filtered. Selection traces include 38
`unaccepted_suggestion` labels and five `quoted_material` labels; 17 cases have
no selected label. The adapter therefore could not issue a target-bound deletion.
This is a lifecycle precondition failure, not evidence that a stored fact survived
an executed forget operation.

All 60 later forgotten-topic queries returned some context, but none returned
the paper-checklist detail. The returned material concerns other retained facts.
This run consequently does not validate deletion or replay suppression for those
targets. A future lifecycle fixture should establish a stored target first and
score already-absent targets separately; keep this frozen run unchanged.

The mirrored log is empty. Job records identify the ten unfinished extractions,
but do not retain the complete validation exception messages. Their precise
schema failures require a separate targeted replay, not an inferred diagnosis.

## No-answer retrieval changes

Among the 531 complete pairs, 45 queries across 15 sessions changed from empty
baseline retrieval to nonempty full retrieval; none changed the other way.
They returned 105 facts: 15 passing-status records, 45 contextual captures, and
45 other records, including review instructions and attributed session context.
All passed scope checks. Their semantic scores ranged from 0.389 to 0.571,
above the configured 0.2 floor. These facts did not answer the frozen no-answer
queries. Higher extraction precision alone did not improve evidence selection.

## Evidence and remaining comparison

[full-summary.json](full-summary.json) records denominators, failure examples,
source bindings, and links to the Drive status, report, and raw outputs.
[paired-summary.json](paired-summary.json) preserves the notebook's paired
summary. All 600 raw observations were cross-checked against the full report on
identity, execution status, and quality metrics. Baseline verification is in
[baseline-summary.json](baseline-summary.json).

The source-bound notebook predates the printed precision/correction summary
change, so those metrics were reconstructed from the raw records. No evaluation
source, model option, or frozen corpus was changed for this analysis.

The repaired judged full run finished on September 23. Its
[final matched comparison](../../2026-09-23/repaired-judged-comparison/README.md)
includes all-attempt reliability and matched quality denominators. Source-bound
and judged configurations differ in provider and surprisal mode; the comparison
describes whole configurations rather than an isolated model or extraction effect.
