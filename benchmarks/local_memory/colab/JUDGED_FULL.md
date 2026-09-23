# Standalone repaired judged-full notebook

[Open in Colab](https://colab.research.google.com/drive/1mw9w5ptS6SnC7XtVOMw_xbM5Cb6CWnmZ).

Select an A100 GPU, add `TYPESAFE_API_KEY` in Colab Secrets, enable notebook
access, and choose Run all. Approve the Drive mount. No previous notebook state
or recovery cell is required. The assets already live under
`MyDrive/mnemos-eval/mnemos-heldout-abce821-v7-judged-typesafe-full`.

Only full runs: 200 sessions, three repetitions, source
`abce821116bf615d0a0f6a67ded772ae0114109d`. The launcher verifies the preparation,
archive, corpus, and 243 source files before importing the frozen benchmark.
It leaves the already-completed source-bound runs alone. The proposed retrieval
usefulness experiment is not implemented or included.

The GPU identity is recorded. A100 matches the completed source-bound hardware;
other GPUs with at least 40 GB VRAM can be tried, subject to the pinned Ollama
stack's startup checks. G4 has not been validated. Resume on the same GPU model
and compatible Python/dependency environment. The frozen harness also checks
model and checkpoint identity.

Evaluation runs on local VM storage. Checkpoints, status, logs, and reports
mirror to the existing Drive run folder every five minutes and at runner exit.
A separate worker publishes the final log and summary even if the notebook wait
cell is interrupted. Colab VM termination still requires reconnecting and Run all;
unmirrored work can be repeated. Run only one notebook copy at a time.

The launcher records setup failures in `launcher-status.json`, with setup and
Ollama logs where available. TypeSafe probe output is redacted before logging.
The worker adds observation counts and all/complete component micro-averages to
`summary.json`. Partial observations remain distinct from complete observations.
The existing monitor watches these artifacts and will perform the matched
comparison with prior runs after completion.

## Source and verification

`judged_full_one_shot.py` is embedded verbatim in the notebook by
`build_judged_notebook.py` (requires `nbformat`). The notebook has no saved outputs
or embedded credentials. Changing the launcher does not change the archived
evaluation source or its options.

Setup revision 2 replaces `python -m venv` with uv 0.11.8, installed into a
launcher-local bootstrap directory through the kernel's existing pip. uv creates
and populates `eval-env` without requiring system ensurepip or pip inside that
environment. Colab's Python version and all dependency pins remain unchanged.
The previous incomplete `venv` is preserved. All bootstrap output now goes into
`setup.log`, which is mirrored on failure. This addresses the reported Python
3.13 environment-creation failure; the original venv stderr was not retained,
so missing ensurepip is a likely cause rather than a confirmed diagnosis.

The new setup was executed locally against the complete pinned requirements,
including a second invocation to exercise reuse, with a broken legacy venv
present. The environment can import the frozen benchmark with no installed pip.

Local validation on 2026-09-23:

- 16 focused tests passed across notebook, runner, and TypeSafe model probe tests.
- Failure-log publication and credential redaction exercised with a synthetic test secret.
- Real frozen bundle hashes and all 243 extracted source files verified.
- Notebook schema, code syntax, and embedded launcher equality verified.
- Uploaded notebook downloaded and checked against local bytes.

The full notebook has not been executed on Colab by this agent. Drive authorization,
Colab Secrets, GPU compatibility, model downloads, and the real 600-observation
run are the remaining end-to-end execution steps.

```bash
MNEMOS_AUTO_START=0 .venv/bin/python -m pytest \
  tests/test_judged_colab_notebook.py tests/test_colab_heldout.py \
  tests/test_typesafe_model_probe.py --basetemp=/tmp/mnemos-pytest-one-shot -q
```
