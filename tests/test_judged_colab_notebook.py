"""Guard costly reruns, experiment identity, and unattended result publication."""

from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import zipfile

import pytest

from benchmarks.local_memory import colab_heldout
from benchmarks.local_memory.colab import judged_full_one_shot as launch


def test_bundle_validation_rejects_changed_source(tmp_path, monkeypatch):
    bundle, source = tmp_path / "bundle", tmp_path / "source"
    bundle.mkdir()
    data = b"VALUE = 1\n"
    (bundle / "corpus.jsonl").write_bytes(b"{}\n")
    with zipfile.ZipFile(bundle / "source.zip", "w") as archive:
        archive.writestr("fixture.py", data)
    prep = {
        "corpus_sha256": hashlib.sha256(b"{}\n").hexdigest(),
        "source_files": {"fixture.py": hashlib.sha256(data).hexdigest()},
    }
    (bundle / "preparation.json").write_text(json.dumps(prep))
    for constant, name in (("PREPARATION_SHA", "preparation.json"), ("ARCHIVE_SHA", "source.zip")):
        monkeypatch.setattr(
            launch, constant, hashlib.sha256((bundle / name).read_bytes()).hexdigest()
        )
    assert launch.verify_inputs(bundle, source) == prep
    (source / "fixture.py").write_bytes(b"VALUE = 2\n")
    with pytest.raises(RuntimeError, match="source mismatch"):
        launch.verify_inputs(bundle, source)


def test_all_attempted_partial_profile_is_finished_but_failed_profile_is_not():
    assert launch.finished({"status": "incomplete", "completed_observations": 600}, 600)
    assert not launch.finished({"status": "failed", "completed_observations": 600}, 600)
    assert not launch.finished({"status": "incomplete", "completed_observations": 599}, 600)


def test_resume_refuses_changed_hardware():
    prep = {"source_commit": "abc", "ollama_version": "0.34.2", "ollama_context_length": 16384}
    binding = {
        "gpu": "A100",
        "preparation_sha256": launch.PREPARATION_SHA,
        "source_commit": "abc",
        "ollama_version": "0.34.2",
        "ollama_context_length": "16384",
        "ollama_num_parallel": "8",
    }
    launch.verify_resume({"binding": binding}, "A100", prep)
    with pytest.raises(RuntimeError, match="gpu"):
        launch.verify_resume({"binding": binding}, "H100", prep)


@pytest.mark.parametrize("fail", [False, True])
def test_worker_publishes_summary_or_redacted_failure(tmp_path, monkeypatch, fail):
    bundle, source, local, mirror = [
        tmp_path / name for name in ("bundle", "source", "local", "mirror")
    ]
    for path in (bundle, source, local, mirror):
        path.mkdir()
    secret = "test-secret-do-not-publish"
    monkeypatch.setenv("MNEMOS_TYPESAFE_API_KEY", secret)

    def run(**kwargs):
        if fail:
            raise RuntimeError(secret)
        report = {
            "status": "incomplete",
            "raw_outputs": [
                {
                    "execution_status": "complete",
                    "supported_precision": [True, False],
                    "no_answer_correct": [True],
                    "raw_output": {
                        "lifecycle_summary": {"correct": {"attempted": 1, "committed": 1}}
                    },
                },
                {
                    "execution_status": "partial",
                    "supported_precision": [False],
                    "no_answer_correct": [False, False],
                    "raw_output": {
                        "lifecycle_summary": {"correct": {"attempted": 1, "committed": 0}}
                    },
                },
            ],
        }
        colab_heldout._write_json(local / "reports" / "full.json", report)

    monkeypatch.setattr(colab_heldout, "run_profile", run)
    monkeypatch.setattr("sys.argv", ["worker", *map(str, (bundle, source, local, mirror))])
    (local / "logs").mkdir()
    with (local / "logs" / "full.log").open("w") as log, redirect_stdout(log):
        with pytest.raises(SystemExit) as result:
            exec(compile(launch.WORKER, "worker", "exec"), {})
    output = (mirror / "logs" / "full.log").read_text()
    assert secret not in output
    assert result.value.code == int(fail)
    assert json.loads((mirror / "launcher-status.json").read_text())["status"] == (
        "failed" if fail else "finished"
    )
    if fail:
        assert "[redacted]" in output
    else:
        summary = json.loads((mirror / "summary.json").read_text())
        assert summary["observation_counts"] == {"attempted": 2, "complete": 1, "partial": 1}
        assert summary["profile_metrics"]["full"]["correction_commit_rate"]["estimate"] == 0.5
        metric = summary["quality_micro_averages"]["all_attempts"]["no_answer_correct"]
        assert metric["numerator"] == 1 and metric["denominator"] == 3
        assert (
            summary["quality_micro_averages"]["complete"]["supported_precision"]["estimate"] == 0.5
        )


def test_notebook_embeds_current_launcher():
    path = Path(launch.__file__).parent / "mnemos-judged-full-one-shot.ipynb"
    notebook = json.loads(path.read_text())
    code = "".join(notebook["cells"][1]["source"])
    assert code == Path(launch.__file__).read_text()
    compile(code, str(path), "exec")
