# Jev memory-request regression spike

Seven authored development cases from
`benchmarks/local_memory/fixtures/judged_keep_in_mind_v1` were run through
`benchmarks.local_memory.typesafe_spike` on 2026-09-22 with TypeSafe
`jev-1.13.0`. The fixture covers three asserted facts, a continuing rule,
retained uncertainty, a one-turn instruction, and a quoted fixture control.

All seven completed without contract errors. Presence agreement was 7/7:
the three facts were labeled `asserted_fact`, the rule
`continuing_requirement`, the uncertainty `explicitly_retained_uncertainty`,
and both controls were discarded. `spike-review.json` shows the retained
verbatim slices and expected meanings. This is a development regression
check, not held-out evidence or a semantic precision measurement.

A live A/B check on the same seven cases used the pushed `b44ee76` kind
descriptions in memory, then the revised descriptions, without changing the
fixture. Jev scored the old descriptions 4/7, missing both contextual facts
and the quoted control; the revised descriptions scored 7/7. This verifies
that the fixture detects the reported classification failure.

Files: `summary.json`, `observations.jsonl`, and `spike-review.json`.
