# Segmentation boundary reproduction

Source: `484b37b4fa0fe783832ff68f3478d90e1b665334`. Offline check; no provider or
credentials required. This records a known defect, not a passing regression test.

`_segment` divides units into batches of 40, then asks about adjacent units only
inside each batch. Every cross-batch pair is omitted. The mocked judge returns
true for every question it receives, yet omitted pairs still split the source.

Run from the repository root:

```bash
MNEMOS_AUTO_START=0 .venv/bin/python docs/validation/2026-09-22/jev-design-audit/reproduce_segmentation.py
```

The checked-in `segmentation-output.json` records the observed ranges and the
number of continuation questions. With all continuations true, each case should
have one range and `unit_count - 1` questions. The 39- and 40-unit controls do;
41, 80, and 81 do not. The defect remains present at the audited source commit.
