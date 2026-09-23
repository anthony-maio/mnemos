"""Build the self-contained notebook: python build_judged_notebook.py (needs nbformat)."""

from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent
notebook = nbformat.v4.new_notebook(
    metadata={
        "accelerator": "GPU",
        "colab": {"name": "mnemos-judged-full-one-shot.ipynb"},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    },
    cells=[
        nbformat.v4.new_markdown_cell("""# Mnemos: repaired Jev full-profile run

**Choose an A100 GPU, add `TYPESAFE_API_KEY` to Colab Secrets and allow this notebook access,
then select Runtime > Run all. Approve the Drive mount.** No file uploads, old notebook,
recovery cell, or GitHub credentials are needed. Run only one copy at a time.

This runs `mnemos-heldout-abce821-v7-judged-typesafe-full`: **200 sessions x 3 repetitions =
600 attempts**, full profile only, source `abce821116bf615d0a0f6a67ded772ae0114109d`.
It tests the repaired keep-this-in-mind capture and correction behavior, precision,
retention, and no-answer retrieval. The completed source-bound runs are not repeated.
The proposed general-purpose retrieval experiment is not included; it is not implemented yet.

## Setup and recovery

- The bundle already lives in `MyDrive/mnemos-eval/`. The notebook verifies its hashes,
  installs pinned dependencies and Ollama 0.34.2, probes TypeSafe, and checks model weights.
- Setup revision 2 uses uv to create the isolated environment without system `ensurepip`.
  It keeps Colab's Python version and preserves the old failed `venv` directory.
- **A100 is recommended** because our completed comparison used it. H100 is unnecessary.
  Another GPU with at least 40 GB VRAM can be tried; actual GPU identity, inference,
  and GPU loading are checked. A 96 GB G4 has not been validated for this pinned stack.
- The key stays in process memory. Do not paste it into a cell or upload an `.env` file.
- Checkpoints, reports, status, and logs mirror to Drive every five minutes and on exit.
  Summary generation runs with the detached worker, even if the wait cell is interrupted.
- If Colab terminates the VM, reconnect with the **same GPU model** and select Run all.
  It restores the last mirrored checkpoint; work since that mirror can be repeated.
  Runtime, model, and dependency changes can prevent a compatible resume.
- Colab Pro+ supports up to 24 hours of continuous execution with sufficient compute units.
  This notebook cannot restart a terminated VM automatically.
  [Colab resource limits](https://research.google.com/colaboratory/faq.html#resource-limits)

## Run

The code below is self-contained. Setup usually includes model downloads; progress is
printed during evaluation. A reported `incomplete` profile can still mean all 600 attempts
finished, with partial lifecycle observations. The final summary shows both counts.
"""),
        nbformat.v4.new_code_cell((HERE / "judged_full_one_shot.py").read_text()),
        nbformat.v4.new_markdown_cell("""## Results and interpretation

Results are saved in the existing
[repaired run folder](https://drive.google.com/drive/folders/1_B2kXr7V-jzluyVWxHmeeAyJSgxrDNLs).
The existing monitor watches this folder. No download or manual handoff is needed.

- `summary.json`: observation counts, complete-observation supported precision,
  all-attempt correction commit rate, and all/complete query micro-averages.
- `reports/full.json` and `reports/full.raw-outputs.jsonl`: evidence for matched comparisons.
- `status/full.json`, `launcher-status.json`, and `logs/`: execution and failure details.
- `work/full.checkpoint.json`: recovery state.

Precision is the frozen text/scope/evidence proxy. No-answer correctness means empty
retrieval, not answer-model abstention. All-attempt metrics include partial observations
and are diagnostic. No baseline runs here; paired comparisons will be reconstructed
against existing results using identical observation identities and explicit denominators.
Different provider and surprisal settings limit causal comparisons with source-bound results.

Validation before delivery: notebook schema and Python syntax, frozen bundle/source hashes,
resume guards, summary counts, and failure-log publication checked locally. Full execution
requires this Colab GPU runtime, Drive authorization, and the TypeSafe secret.
"""),
    ],
)
for index, cell in enumerate(notebook.cells):
    cell.id = f"judged-full-{index}"
nbformat.validate(notebook)
target = HERE / "mnemos-judged-full-one-shot.ipynb"
nbformat.write(notebook, target)
print(target)
