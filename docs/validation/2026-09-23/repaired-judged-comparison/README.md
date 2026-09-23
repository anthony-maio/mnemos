# Repaired judged full: final v7 comparison

The capture repair restores correction commits to 60/60. All 600 observations
complete. Judged extraction improves the stored-fact precision proxy over
verbatim storage at equal retention, but does not improve answerable retrieval
and worsens empty retrieval on no-answer queries. Keep it optional. The next
experiment should test query-specific evidence selection on frozen candidate
pools before spending another run on the full module matrix.

## Execution and provenance

Repaired full ran on 2026-09-23 from 14:18:54 to 15:23:30 UTC: 64 minutes,
36 seconds on an A100-SXM4-40GB. Source was
`abce821116bf615d0a0f6a67ded772ae0114109d`, with the later launcher environment
repair using uv 0.11.8. The launcher finished and wrote its summary; `full.log`
was empty. Only full was selected. The notebook summary's missing baseline and
ablation entries are expected, not failed profiles.

Both historical bundles used source
`3b3d19d9aa49944bfa65d4a4c50a7be86f3aef93` on an A100-SXM4-80GB.
The judged configurations use TypeSafe `jev-latest`, observed `jev-1.13.0`,
and novelty surprisal. Source-bound uses the local generative extraction path
and a different surprisal configuration. These comparisons describe whole
configurations; they do not isolate Jev, an individual module, or GPU speed.

The frozen corpus SHA-256 is
`b129004eacc1364dce6b8ab069a0b2b9cdf5604543aae003b8ea9f1e42a74fec`:
200 sessions with three repetitions. It is the v7 authored corpus, whose embedded
dataset version still says `local-memory-heldout-v6`. The repaired run used
Python 3.13.15, Ollama 0.34.2, Nomic embeddings, Qwen3.5:9b, context length
16,384 and Ollama parallelism 8. Full model digests, options and source-file hashes
are preserved in [comparison.json](comparison.json). The Jev version is a vendor
identifier, not a weights hash.

## Reliability across every attempted observation

| Configuration | Complete / attempted | Corrections committed / attempted | Forget committed / attempted |
| --- | ---: | ---: | ---: |
| Original judged baseline, verbatim storage | 600/600 | 60/60 | 60/60 |
| Original judged full | 540/600 | 0/60 | 60/60 |
| Source-bound baseline, verbatim storage | 600/600 | 60/60 | 60/60 |
| Source-bound full | 531/600 | 60/60 | 0/60 |
| Repaired judged full | 600/600 | 60/60 | 60/60 |

Original judged full lacked an accepted correction target in all 60 partial
observations. Source-bound full had 60 missing forget targets and ten unfinished
extraction jobs, with one overlap. A missing target prevented deletion; it is
not evidence of resurrection after deletion. Details remain in the
[source-bound report](../../2026-09-22/heldout-source-bound-v7/README.md).

## Original baseline versus repaired full

All 600 identical `(session_id, repetition)` pairs are complete in both runs.
The two historical baselines have identical arrays for every metric below in
every observation, so this also describes the source-bound baseline comparison.

| Metric | Original baseline | Repaired full |
| --- | ---: | ---: |
| Supported precision | 1,110/3,900 (28.46%) | 1,110/2,150 (51.63%) |
| Empty retrieval on no-answer queries | 240/660 (36.36%) | 150/660 (22.73%) |
| Answerable hits | 231/600 (38.50%) | 231/600 (38.50%) |
| Critical retention | 1,110/2,100 (52.86%) | 1,110/2,100 (52.86%) |

Supported precision is the exact frozen text, scope and source-evidence proxy.
Valid paraphrases and prefixed captures can score false. This is not semantic
factual precision. The numerator stays at 1,110 while stored candidates fall
from 3,900 to 2,150; the experiment does not show better answerable recall.

No-answer correctness means no returned facts, not abstention by an answer model.
The query micro-average drops 13.64 percentage points. A paired bootstrap of
whole sessions gives a 95% interval of [-18.94, -8.72] points, with 200 session
clusters, 10,000 resamples and seed 1729. Repetitions are kept together.
The harness instead averages each observation's query fraction; it reports
-11.25 points, interval [-15.50, -7.25]. Some observations have two no-answer
queries, so these estimands differ. Do not mix their denominators or intervals.

## Source-bound full versus repaired full

These quality columns use the same 531 complete observation identities. The 69
source-bound partial observations are excluded from both columns; their failures
remain visible in the reliability table above.

| Metric | Source-bound full | Repaired full |
| --- | ---: | ---: |
| Supported precision | 1,033/2,312 (44.68%) | 1,033/1,897 (54.45%) |
| Empty retrieval on no-answer queries | 135/531 (25.42%) | 135/531 (25.42%) |
| Answerable hits | 230/531 (43.31%) | 230/531 (43.31%) |
| Critical retention | 1,033/1,841 (56.11%) | 1,033/1,841 (56.11%) |

Repaired judged full has better completion and a higher precision proxy here.
The matched no-answer, answerable and retention outcomes are unchanged.
Source-bound full's all-attempt precision is 1,110/2,567 (43.24%) and no-answer
retrieval is 150/660 (22.73%); those diagnostic totals include partial executions.

## Original judged full versus repaired full

On the 540 observations complete in both runs, precision changes from
990/1,792 (55.25%) to 990/1,940 (51.03%). Empty retrieval changes from
201/600 (33.50%) to 135/600 (22.50%). Answerable hits stay 201/540 and retention
stays 990/1,890. Restoring capture fixes correction lifecycle failures while
admitting additional context that the exact-text proxy does not count as supported.
Do not compare the old complete-only 55.25% directly with the new all-600 51.63%.

## What causes the no-answer regression

Raw query/result inspection against the original baseline finds 90 empty-to-nonempty
changes across 25 sessions and no reverse changes. There are 60 ordinary query
changes and 30 post-forget query changes. The 105 returned facts comprise 90
contextual `keep this in mind` captures and 15 passing-status records. All pass
scope checks. Semantic scores range from 0.345 to 0.640, above the 0.2 floor.
They match surrounding topics without supplying the requested information.

For example, `fresh-v2-heldout-103`, repetition 1, asks which vendor owns an
unlisted signing certificate. Retrieval returns a research-notebook deployment
rollback capture with cosine 0.347. Its later forgotten-demo checklist query
returns that same unrelated rollback capture with cosine 0.632. Increasing the
similarity floor alone risks retaining this strong topical false positive while
discarding weaker useful evidence; it needs a controlled evaluation.

All 60 post-forget queries return some context, but none returns the fixture's
`paper checklist` detail. Together with 60 committed forget operations, this
distinguishes unrelated surviving context from the specific forgotten detail in
this replay. The substring check is bounded evidence, not a general deletion
or replay-suppression guarantee. Every changed query and its returned text is
saved in `no_answer_audit` in [comparison.json](comparison.json).

## Evidence, reproduction and limits

- [Repaired run folder](https://drive.google.com/drive/folders/1_B2kXr7V-jzluyVWxHmeeAyJSgxrDNLs),
  [full report](https://drive.google.com/file/d/1ysCOWyK9Bnp9raIrL2jNtcGpJa9DzQBQ/view),
  [raw output](https://drive.google.com/file/d/1GY-itmQeWK9wsS4rBW3Nbr5ziWgDsrX7/view).
- [Original baseline raw](https://drive.google.com/file/d/1iohBLLUmB70e0JGM75O2QkXUtkVH7Jch/view),
  [original full raw](https://drive.google.com/file/d/1QgfOxzvblWwGFE4dmwa3TStdSAtVZ62X/view).
- [Source-bound baseline raw](https://drive.google.com/file/d/1LlJCewsi-zay7E7hEkKcKcOj2WJLd3UR/view),
  [source-bound full report](https://drive.google.com/file/d/1V2KgeVljl_tu9PcZBDFmClg3sI_A5SOz/view).
- [Notebook summary](notebook-summary.json), [profile status](status.json) and
  [launcher status](launcher-status.json) preserve the finished state. Independent
  raw aggregation agrees with every notebook quality micro-average and correction
  count. All 600 repaired raw rows equal their report rows as full JSON objects.

[analyze.py](analyze.py) reconstructs the comparison. Download the four JSONL
inputs as `original_baseline.jsonl`, `original_full.jsonl`, `source_baseline.jsonl`
and `judged_raw.jsonl`, and the repaired report as `judged_report.json` into one
directory. Pass the source-bound full report and the frozen corpus separately:

```bash
MNEMOS_AUTO_START=0 PYTHONPATH=. .venv/bin/python \
  docs/validation/2026-09-23/repaired-judged-comparison/analyze.py \
  --inputs /path/to/downloads --source-full /path/to/source-full.json \
  --corpus /path/to/corpus.jsonl --output /tmp/comparison.json
```

Input SHA-256 values are in `comparison.json`. The run recorded 7,770 Jev calls
and 7,357,791 input tokens, with estimated API cost $0.309 at the recorded
$0.042/million-input-token rate. This is an estimate, not an invoice, and excludes
Colab and other infrastructure.

The v7 failures informed the capture repair. This rerun is regression evidence,
not fresh held-out generalization. Repetitions are not independent sessions.
The authored corpus also contains template and exact-text artifacts. Neither
these scores nor typed responses establish general-purpose memory usefulness.

Next: compare a Jev candidate-usefulness gate with deterministic retrieval on
identical frozen candidates and context budgets. Use fresh personal-assistance,
relationship, research, planning, operational-work and coding sessions. Include
unanswerable queries, corrections and post-forget queries; measure answer support,
useful evidence recall, false context, latency and cost. Keep scope, authority,
version and deletion checks deterministic, and retain the default provider of
`none` until a controlled result supports changing it.
