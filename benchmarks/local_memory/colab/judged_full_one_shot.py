"""Standalone Colab launcher for the frozen abce821 judged-full experiment.

Embedded verbatim in mnemos-judged-full-one-shot.ipynb. It needs no previous
notebook state. Benchmark source, options, and checkpoint identity stay frozen.
"""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from typing import Any, Mapping, cast

BUNDLE_NAME = "mnemos-heldout-abce821-v7-judged-typesafe-full"
PREPARATION_SHA = "90a989cde0b73b828cad0ad6d8bc4214316cdb2fabf7b4f2beb942564f7a7dd5"
ARCHIVE_SHA = "4ec4a93b3012589410210d14ec601d2023076a7e280f651eb365556a4cea7dd0"
NUM_PARALLEL = "8"
UV_VERSION = "0.11.8"
ENDPOINT = "http://127.0.0.1:11434"
PINS = """numpy==2.1.3
pydantic==2.13.5
pydantic-core==2.46.5
httpx==0.28.1
sqlite-vec==0.1.9
platformdirs==4.11.7
fastembed==0.8.0
tomlkit==0.14.0
pyyaml==6.0.3
"""

# This process owns final publication and aggregation even if the notebook's
# wait cell is interrupted. Colab VM termination still requires a fresh Run all.
WORKER = r"""
import json, os, sys, traceback
from pathlib import Path
from benchmarks.local_memory import colab_heldout as runner

bundle, source, local, mirror = map(Path, sys.argv[1:])
secret = os.environ.get("MNEMOS_TYPESAFE_API_KEY", "")
exit_code = 0
try:
    runner.run_profile(bundle=bundle, source=source, run=local,
                       mirror=mirror, profile="full", endpoint="http://127.0.0.1:11434")
except BaseException:
    exit_code = 1
    detail = traceback.format_exc()
    print(detail.replace(secret, "[redacted]") if secret else detail, flush=True)
finally:
    try:
        # Flush the traceback before the final log copy; the frozen runner
        # publishes its status before an outer exception handler executes.
        sys.stdout.flush()
        runner.mirror_profile(local, mirror, "full")
        if (mirror / "reports" / "full.json").is_file():
            summary = runner.aggregate(mirror=mirror, repetitions=3)
            report = json.loads((mirror / "reports" / "full.json").read_text())
            rows = report.get("raw_outputs", [])
            complete = [row for row in rows if row.get("execution_status") == "complete"]
            def metric(observations, name):
                values = [x for row in observations for x in row.get(name, [])
                          if isinstance(x, bool)]
                return {"numerator": sum(values), "denominator": len(values),
                        "estimate": sum(values) / len(values) if values else None}
            summary["selected_profiles"] = ["full"]
            summary["observation_counts"] = {"attempted": len(rows), "complete": len(complete),
                                             "partial": len(rows) - len(complete)}
            summary["quality_micro_averages"] = {
                cohort: {name: metric(records, name) for name in (
                    "supported_precision", "no_answer_correct", "answerable_hits", "critical_retention")}
                for cohort, records in (("all_attempts", rows), ("complete", complete))}
            runner._write_json(mirror / "summary.json", summary)
    except BaseException:
        exit_code = 1
        detail = traceback.format_exc()
        print(detail.replace(secret, "[redacted]") if secret else detail, flush=True)
        runner.mirror_profile(local, mirror, "full")
    runner._write_json(mirror / "launcher-status.json", {
        "status": "failed" if exit_code else "finished",
        "phase": "evaluation_and_summary", "updated_at": runner._now(),
        "source_commit": "abce821116bf615d0a0f6a67ded772ae0114109d"})
raise SystemExit(exit_code)
"""


def read_json(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text())) if path.is_file() else {}


def verify_inputs(bundle: Path, source: Path) -> dict[str, Any]:
    preparation = bundle / "preparation.json"
    if hashlib.sha256(preparation.read_bytes()).hexdigest() != PREPARATION_SHA:
        raise RuntimeError("The repaired preparation.json hash differs. No run started.")
    prep = read_json(preparation)
    for name, digest in (("source.zip", ARCHIVE_SHA), ("corpus.jsonl", prep["corpus_sha256"])):
        if hashlib.sha256((bundle / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Bundle hash mismatch: {name}")
    if not source.exists():
        source.mkdir(parents=True)
        with zipfile.ZipFile(bundle / "source.zip") as archive:
            archive.extractall(source)
    for name, digest in prep["source_files"].items():
        path = source / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Extracted source mismatch: {name}")
    return prep


def finished(state: Mapping[str, Any], expected: int) -> bool:
    return (
        state.get("status") in {"completed", "incomplete"}
        and state.get("completed_observations") == expected
    )


def prepare_environment(local: Path, interpreter: str) -> Path:
    """Use uv without the host's ensurepip; never reuse the failed stdlib venv."""
    setup_log = local / "setup.log"
    bootstrap = local / "bootstrap"
    uv = bootstrap / "bin" / "uv"
    venv = local / "eval-env"
    python = venv / "bin" / "python"
    requirements = local / "pinned-requirements.txt"
    requirements.write_text(PINS)
    with setup_log.open("a") as log:
        if not uv.is_file():
            subprocess.run(
                [
                    interpreter,
                    "-m",
                    "pip",
                    "install",
                    "--disable-pip-version-check",
                    "--no-deps",
                    "--target",
                    str(bootstrap),
                    f"uv=={UV_VERSION}",
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        # Preserve a broken launcher-owned environment for diagnosis. The old
        # /venv and all experiment checkpoints stay put.
        if venv.exists():
            try:
                healthy = (
                    python.is_file()
                    and subprocess.run(
                        [
                            str(python),
                            "-c",
                            "import sys, sqlite3; assert sys.prefix != sys.base_prefix",
                        ],
                        stdout=log,
                        stderr=subprocess.STDOUT,
                    ).returncode
                    == 0
                )
            except OSError:
                healthy = False
            if not healthy:
                venv.rename(local / f"eval-env.failed-{time.time_ns()}")
        if not venv.exists():
            subprocess.run(
                [
                    str(uv),
                    "venv",
                    "--no-project",
                    "--no-python-downloads",
                    "--python",
                    interpreter,
                    str(venv),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        subprocess.run(
            [str(uv), "pip", "install", "--python", str(python), "-r", str(requirements)],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    return python


def verify_resume(state: Mapping[str, Any], gpu: str, prep: Mapping[str, Any]) -> None:
    binding = state.get("binding", {})
    expected = {
        "gpu": gpu,
        "preparation_sha256": PREPARATION_SHA,
        "source_commit": prep["source_commit"],
        "ollama_version": prep["ollama_version"],
        "ollama_context_length": str(prep["ollama_context_length"]),
        "ollama_num_parallel": NUM_PARALLEL,
    }
    if binding and binding != expected:
        changed = [name for name in expected if binding.get(name) != expected[name]]
        raise RuntimeError(
            f"Resume binding differs ({', '.join(changed)}). "
            "Use the original GPU/settings; existing results were preserved."
        )


def active_runner(bundle: Path, worker: Path) -> bool:
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")
            if str(worker) in args and str(bundle) in args:
                return True
            if "benchmarks.local_memory.colab_heldout" in args and "--bundle" in args:
                if args[args.index("--bundle") + 1] == str(bundle):
                    return True
        except (OSError, ValueError, IndexError):
            continue
    return False


def request(path: str, payload: dict[str, Any] | None = None, timeout: int = 30) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        ENDPOINT + path, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return cast(dict[str, Any], json.load(response))


def verify_server_settings(expected: Mapping[str, str]) -> None:
    # The frozen runner binds settings from its environment. Verify that an
    # already-running server actually uses those settings before accepting it.
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")
            if len(args) < 2 or Path(args[0]).name != "ollama" or args[1] != "serve":
                continue
            values = dict(
                item.split("=", 1)
                for item in (proc / "environ").read_bytes().decode().split("\0")
                if "=" in item
            )
            for name in ("OLLAMA_CONTEXT_LENGTH", "OLLAMA_NUM_PARALLEL"):
                if values.get(name) != expected[name]:
                    raise RuntimeError(f"Running Ollama has different {name}; use a fresh runtime.")
            return
        except (OSError, UnicodeError):
            continue
    raise RuntimeError("Cannot verify the existing Ollama server settings. Use a fresh runtime.")


def wait_for_run(bundle: Path, worker: Path, local: Path, mirror: Path, expected: int) -> None:
    while active_runner(bundle, worker):
        checkpoint = read_json(local / "work" / "full.checkpoint.json")
        count = len(checkpoint.get("completed_observation_ids", []))
        print(time.strftime("%H:%M:%S"), f"{count}/{expected} observations attempted", flush=True)
        time.sleep(60)
    state = read_json(mirror / "status" / "full.json")
    print(
        "Final status:",
        state.get("status", "unknown"),
        "attempted:",
        state.get("completed_observations", 0),
        "/",
        expected,
    )
    summary = read_json(mirror / "summary.json")
    if summary:
        print(
            json.dumps(
                {
                    name: summary.get(name)
                    for name in ("observation_counts", "profile_metrics", "quality_micro_averages")
                },
                indent=2,
            )
        )
    print("Drive results:", mirror)
    if read_json(mirror / "launcher-status.json").get("status") == "failed":
        raise RuntimeError("Evaluation or summary failed. Inspect the mirrored full.log.")
    if not finished(state, expected):
        raise RuntimeError("Run did not finish all observations. Status and logs are on Drive.")


def main() -> None:
    from google.colab import drive, userdata

    drive.mount("/content/drive")
    bundle = Path("/content/drive/MyDrive/mnemos-eval") / BUNDLE_NAME
    mirror = bundle / "run"
    local = Path("/content") / BUNDLE_NAME
    source = local / "source"
    worker = local / "judged-worker.py"
    local.mkdir(parents=True, exist_ok=True)
    mirror.mkdir(parents=True, exist_ok=True)
    prep = verify_inputs(bundle, source)
    expected = prep["heldout_sessions"] * prep["repetitions"]
    if active_runner(bundle, worker):
        print("Existing runner found. Watching it without restarting setup.")
        return wait_for_run(bundle, worker, local, mirror, expected)
    state = read_json(mirror / "status" / "full.json")
    if finished(state, expected) and (mirror / "summary.json").is_file():
        print("All observations already attempted. No compute started.")
        return wait_for_run(bundle, worker, local, mirror, expected)

    (mirror / "launcher-status.json").write_text(
        json.dumps(
            {
                "status": "starting",
                "phase": "setup",
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
        )
    )

    try:
        api_key = userdata.get("TYPESAFE_API_KEY")
    except Exception:
        raise RuntimeError(
            "Add TYPESAFE_API_KEY to Colab Secrets and enable notebook access."
        ) from None
    if not api_key:
        raise RuntimeError("TYPESAFE_API_KEY is empty in Colab Secrets.")
    gpu_info = (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
        )
        .strip()
        .splitlines()[0]
    )
    gpu, memory = gpu_info.rsplit(",", 1)
    gpu = gpu.strip()
    if float(memory) < 38000:
        raise RuntimeError("Choose a GPU with at least 40 GB VRAM; A100 is recommended.")
    verify_resume(state, gpu, prep)
    print("GPU:", gpu_info, "MiB; source:", prep["source_commit"][:12])

    # Keep Colab's Python version, but do not depend on its ensurepip package.
    print("Preparing isolated dependencies with uv; details in setup.log", flush=True)
    python = prepare_environment(local, sys.executable)
    requirements = local / "pinned-requirements.txt"
    setup_log = local / "setup.log"
    shutil.copyfile(requirements, mirror / "pinned-requirements.txt")
    env = dict(
        os.environ,
        PYTHONPATH=str(source),
        MNEMOS_AUTO_START="0",
        PYTHONUNBUFFERED="1",
        MNEMOS_TYPESAFE_API_KEY=api_key,
        OLLAMA_CONTEXT_LENGTH=str(prep["ollama_context_length"]),
        OLLAMA_NUM_PARALLEL=NUM_PARALLEL,
    )
    probe = (
        "import os; from benchmarks.local_memory.heldout_run import _live_typesafe_model; "
        "m = _live_typesafe_model('https://api.typesafe.ai/v1', "
        "os.environ['MNEMOS_TYPESAFE_API_KEY'], 'jev-latest'); "
        "print('TypeSafe probe passed:', m['model'])"
    )
    result = subprocess.run(
        [str(python), "-c", probe], cwd=source, env=env, capture_output=True, text=True
    )
    probe_log = (result.stdout + result.stderr).replace(api_key, "[redacted]")
    with setup_log.open("a") as log:
        log.write(probe_log)
    if result.returncode:
        raise RuntimeError("TypeSafe startup probe failed. Details are saved in logs/setup.log.")
    print(result.stdout.replace(api_key, "[redacted]").strip())

    version = prep["ollama_version"]
    installed = subprocess.run(
        ["bash", "-lc", "ollama --version 2>/dev/null"], capture_output=True, text=True
    ).stdout
    if version not in installed:
        print("Installing Ollama", version, flush=True)
        subprocess.run(["apt-get", "-qq", "update"], check=True)
        subprocess.run(["apt-get", "-qq", "install", "-y", "zstd", "pciutils"], check=True)
        installer = local / "install-ollama.sh"
        urllib.request.urlretrieve("https://ollama.com/install.sh", installer)
        subprocess.run(
            ["sh", str(installer)], env=dict(os.environ, OLLAMA_VERSION=version), check=True
        )
    server_env = dict(
        os.environ,
        OLLAMA_CONTEXT_LENGTH=str(prep["ollama_context_length"]),
        OLLAMA_NUM_PARALLEL=NUM_PARALLEL,
        OLLAMA_MAX_LOADED_MODELS="2",
        OLLAMA_KEEP_ALIVE="24h",
        OLLAMA_MODELS="/content/ollama-models",
    )
    try:
        live_version = request("/api/version")["version"]
    except OSError:
        live_version = None
    if live_version is None:
        with (local / "ollama.log").open("a") as log:
            subprocess.Popen(
                ["ollama", "serve"],
                env=server_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        for _ in range(120):
            try:
                live_version = request("/api/version", timeout=2)["version"]
                break
            except OSError:
                time.sleep(1)
    if live_version != version:
        raise RuntimeError("Ollama server version differs. Use a fresh Colab runtime.")
    verify_server_settings(server_env)
    for name in (prep["model"], prep["embedding_model"]):
        subprocess.run(["ollama", "pull", name], env=server_env, check=True)
    live = {item["name"]: item["digest"] for item in request("/api/tags")["models"]}
    for name, record in prep["models"].items():
        if live.get(name) != record["digest"]:
            raise RuntimeError(f"Model weights changed: {name}. Frozen evaluation was not started.")
    request("/api/embed", {"model": prep["embedding_model"], "input": "startup check"}, timeout=180)
    request(
        "/api/generate",
        {
            "model": prep["model"],
            "prompt": "Reply OK.",
            "think": False,
            "stream": False,
            "options": {"num_predict": 8, "num_ctx": prep["ollama_context_length"]},
        },
        timeout=300,
    )
    loaded = {item["name"]: item for item in request("/api/ps")["models"]}
    model = loaded.get(prep["model"], {})
    if not model.get("size") or model.get("size_vram", 0) < model["size"] * 0.9:
        raise RuntimeError("Model did not load predominantly on GPU. See Ollama log; try A100.")
    for folder in ("logs", "work", "status", "reports"):
        (local / folder).mkdir(exist_ok=True)
    worker.write_text(WORKER)
    with (local / "logs" / "full.log").open("a") as log:
        subprocess.Popen(
            [str(python), str(worker), str(bundle), str(source), str(local), str(mirror)],
            cwd=source,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    del api_key, env
    print("Judged full started: 200 sessions x 3 repetitions. Drive mirror every five minutes.")
    wait_for_run(bundle, worker, local, mirror, expected)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        # Setup errors must be visible to the Drive monitor as well as the UI.
        # Record only the exception type here, never notebook locals or secrets.
        mirror = Path("/content/drive/MyDrive/mnemos-eval") / BUNDLE_NAME / "run"
        local = Path("/content") / BUNDLE_NAME
        if mirror.is_dir():
            (mirror / "launcher-status.json").write_text(
                json.dumps(
                    {
                        "status": "failed",
                        "phase": "notebook",
                        "error_type": type(error).__name__,
                        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }
                )
            )
            for name in ("setup.log", "ollama.log"):
                if (local / name).is_file():
                    (mirror / "logs").mkdir(exist_ok=True)
                    shutil.copyfile(local / name, mirror / "logs" / name)
        raise
