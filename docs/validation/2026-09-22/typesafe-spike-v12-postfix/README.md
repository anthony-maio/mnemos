# Original v12 spike after the classification change

The unchanged 46-case v12 development fixture was rerun with TypeSafe
`jev-1.13.0` after the `keep this in mind` description change. All 46 calls
completed without contract errors. Presence agreement remained 41/46
(0.891), the same aggregate as the prior run. A second run gave the same
score and the same five misses.

The missed cases changed: `benchmark-date-10-one-turn`,
`mixed-marker-13-one-turn`, and `N06` now pass, while
`outage-03-one-turn`, `durable-report-12-one-turn`, and `N10` now miss.
The unchanged aggregate does not establish that every boundary case is
stable. The focused new cohort and the held-out full-profile rerun are the
relevant checks for the correction failure.

Files: `summary.json`, `observations.jsonl`, and `spike-review.json`.
