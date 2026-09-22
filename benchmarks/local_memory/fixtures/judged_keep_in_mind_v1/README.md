# Judged memory-request classification cases

Seven authored development cases isolate the `keep this in mind:` wrapper that
the v7 held-out run exposed. The first four carry a concrete fact or rule, the
fifth carries unresolved uncertainty, and the last two are one-turn and quoted
controls. These are new statements, not copied held-out facts. The historical
46-case v12 fixture and its measured results remain unchanged.

Run this cohort with the same spike runner and a separate output directory:

```bash
MNEMOS_AUTO_START=0 .venv/bin/python -m benchmarks.local_memory.typesafe_spike \
  --judge typesafe \
  --fixture-dir benchmarks/local_memory/fixtures/judged_keep_in_mind_v1 \
  --output-dir docs/validation/2026-09-22/typesafe-spike-keep-in-mind-v1
```

`presence_agreement` checks only that a durable passage was kept or discarded.
Inspect `spike-review.json` for the selected kind and the exact retained text.
There is no prompt-driven baseline for these seven cases.
