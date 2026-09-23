"""Run in the existing Colab kernel to restart only the failed judged profile."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile


def recover_judged_full():
    from google.colab import userdata

    required = (
        "BUNDLES",
        "PREPS",
        "SOURCES",
        "MIRRORS",
        "LOCAL_ROOT",
        "ENDPOINT",
        "NUM_PARALLEL",
        "JOBS",
        "runner_alive",
        "show",
    )
    if any(name not in globals() for name in required):
        raise RuntimeError("Run this cell in the existing one-shot notebook kernel.")
    key = "judged_full"
    previous = Path(BUNDLES[key])
    bundle = previous.parent / "mnemos-heldout-abce821-v7-judged-typesafe-full"
    source = Path("/content/mnemos-src-judged_full-abce821")
    local = Path(LOCAL_ROOT) / key
    mirror = bundle / "run"
    preparation = bundle / "preparation.json"
    expected_preparation = "90a989cde0b73b828cad0ad6d8bc4214316cdb2fabf7b4f2beb942564f7a7dd5"
    expected_archive = "4ec4a93b3012589410210d14ec601d2023076a7e280f651eb365556a4cea7dd0"
    if hashlib.sha256(preparation.read_bytes()).hexdigest() != expected_preparation:
        raise RuntimeError("Recovery preparation hash mismatch.")
    prep = json.loads(preparation.read_text())

    def alive(path):
        for process in Path("/proc").iterdir():
            if not process.name.isdigit():
                continue
            try:
                args = (process / "cmdline").read_bytes().decode(errors="replace").split("\0")
                if "benchmarks.local_memory.colab_heldout" not in args or "run" not in args:
                    continue
                if (
                    args[args.index("--bundle") + 1] == str(path)
                    and args[args.index("--profile") + 1] == "full"
                ):
                    return True
            except (OSError, ValueError, IndexError):
                continue
        return False

    if previous != bundle and alive(previous):
        raise RuntimeError("The original judged runner is still active; no restart was made.")
    archive = bundle / "source.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected_archive:
        raise RuntimeError("Recovery source archive hash mismatch.")
    if not source.exists():
        source.mkdir()
        with zipfile.ZipFile(archive) as packaged:
            packaged.extractall(source)

    api_key = userdata.get("TYPESAFE_API_KEY")
    if not api_key:
        raise RuntimeError("TYPESAFE_API_KEY is unavailable in Colab Secrets.")
    env = dict(
        os.environ,
        PYTHONPATH=str(source),
        MNEMOS_TYPESAFE_API_KEY=api_key,
        MNEMOS_AUTO_START="0",
        PYTHONUNBUFFERED="1",
        OLLAMA_CONTEXT_LENGTH=str(prep["ollama_context_length"]),
        OLLAMA_NUM_PARALLEL=str(NUM_PARALLEL),
    )
    verification = """
import os, sys
from pathlib import Path
from benchmarks.local_memory.colab_heldout import verify_bundle
from benchmarks.local_memory.heldout_run import _live_typesafe_model
p = verify_bundle(Path(sys.argv[1]), Path.cwd())
m = _live_typesafe_model('https://api.typesafe.ai/v1', os.environ['MNEMOS_TYPESAFE_API_KEY'], p['options']['typesafe_model'])
print('TypeSafe startup probe passed:', m['model'])
"""
    subprocess.run(
        [sys.executable, "-c", verification, str(bundle)], cwd=source, env=env, check=True
    )

    # Preserve the original local failure, including traceback bytes written
    # after the old runner's final mirror. A new source never inherits its work.
    status_path = local / "status" / "full.json"
    state = json.loads(status_path.read_text()) if status_path.exists() else {}
    old_commit = state.get("binding", {}).get("source_commit")
    if local.exists() and old_commit != prep["source_commit"]:
        checkpoint = local / "work" / "full.checkpoint.json"
        if checkpoint.exists():
            raise RuntimeError("Old-source checkpoint exists; refusing to mix run identities.")
        backup = local.with_name(f"judged_full.failed-{time.time_ns()}")
        local.rename(backup)
        print("Original judged startup failure preserved at", backup)
    for folder in ("work", "reports", "status", "logs"):
        (local / folder).mkdir(parents=True, exist_ok=True)
    mirror.mkdir(exist_ok=True)

    # Existing status and aggregation cells read these dictionaries each time.
    BUNDLES[key] = bundle
    PREPS[key] = prep
    SOURCES[key] = source
    MIRRORS[key] = mirror
    if alive(bundle):
        print("Recovered judged profile is already running.")
        return
    expected = prep["heldout_sessions"] * prep["repetitions"]
    if (
        state.get("status") in {"completed", "incomplete"}
        and state.get("completed_observations") == expected
    ):
        print("Recovered judged profile already attempted every observation.")
        return
    with (local / "logs" / "full.log").open("a") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "benchmarks.local_memory.colab_heldout",
                "run",
                "--bundle",
                str(bundle),
                "--source",
                str(source),
                "--run",
                str(local),
                "--mirror",
                str(mirror),
                "--profile",
                "full",
                "--endpoint",
                str(ENDPOINT),
            ],
            cwd=source,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    print("Recovered judged full started, pid", process.pid)
    print("Source-bound profiles were not restarted. Waiting for the selected profiles.")


recover_judged_full()

while any(runner_alive(key, profile) for key, profile in JOBS):
    show()
    print(time.strftime("%H:%M:%S"), "- next update in 5 minutes")
    time.sleep(300)
show()
for key, source in SOURCES.items():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "benchmarks.local_memory.colab_heldout",
            "aggregate",
            "--mirror",
            str(MIRRORS[key]),
            "--repetitions",
            str(PREPS[key]["repetitions"]),
        ],
        cwd=source,
        check=True,
    )
    print(key, "summary:", MIRRORS[key] / "summary.json")
