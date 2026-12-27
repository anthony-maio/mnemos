"""
tests/test_docs_consistency.py — Keep docs aligned with runtime behavior.
"""

from __future__ import annotations

import ast
from hashlib import sha256
from html import unescape
import json
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MCP_SERVER_PATH = ROOT / "mnemos" / "mcp_server.py"
RUNTIME_PATH = ROOT / "mnemos" / "runtime.py"
README_PATH = ROOT / "README.md"
WEBSITE_INDEX_PATH = (
    Path(os.environ["MNEMOS_WEBSITE_INDEX"]).resolve()
    if os.environ.get("MNEMOS_WEBSITE_INDEX")
    else None
)
MCP_INTEGRATION_PATH = ROOT / "docs" / "MCP_INTEGRATION.md"
MCP_CONTRACT_PATH = ROOT / "docs" / "mcp-transport-contract.md"
ARCHITECTURE_PATH = ROOT / "ARCHITECTURE.md"
README_HERO_PATH = ROOT / "docs" / "assets" / "readme-hero.svg"
FIRST_RUN_DEMO_PATH = ROOT / "docs" / "demos" / "first-run-setup.md"
INSPECTABILITY_DEMO_PATH = ROOT / "docs" / "demos" / "inspectability-consolidation.md"
PRODUCT_HUNT_LAUNCH_PATH = ROOT / "docs" / "product-hunt-launch.md"
MNEMOS_SKILL_PATH = ROOT / "skills" / "mnemos-memory" / "SKILL.md"
MNEMOS_SKILL_HOSTS_PATH = ROOT / "skills" / "mnemos-memory" / "references" / "hosts.md"
MNEMOS_SKILL_OPERATIONS_PATH = ROOT / "skills" / "mnemos-memory" / "references" / "operations.md"
MNEMOS_CODEX_SKILL_PATH = ROOT / "skills" / "mnemos-codex" / "SKILL.md"
MNEMOS_CODEX_SKILL_INSTALL_PATH = ROOT / "skills" / "mnemos-codex" / "references" / "install.md"
MNEMOS_CODEX_SKILL_OPERATIONS_PATH = (
    ROOT / "skills" / "mnemos-codex" / "references" / "operations.md"
)
REQUIRED_OSS_DOCS = [
    ROOT / "CONTRIBUTING.md",
    ROOT / "SECURITY.md",
    ROOT / "CODE_OF_CONDUCT.md",
    ROOT / "SUPPORT.md",
]

MNEMOS_ENV_RE = re.compile(r"\bMNEMOS_[A-Z0-9_]+\b")
MNEMOS_RESOURCE_RE = re.compile(r"\bmnemos://[a-z0-9_-]+\b", re.IGNORECASE)


def _node_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _collect_env_vars_from_source(path: Path) -> set[str]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    vars_found: set[str] = set()

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "os"
            and node.func.attr == "getenv"
        ):
            name = _node_str(node.args[0]) if node.args else None
            if name and name.startswith("MNEMOS_"):
                vars_found.add(name)
            continue

        if isinstance(node.func, ast.Name) and node.func.id == "resolve_env_value":
            name = _node_str(node.args[0]) if node.args else None
            if name and name.startswith("MNEMOS_"):
                vars_found.add(name)

            for keyword in node.keywords:
                if keyword.arg != "aliases" or not isinstance(keyword.value, (ast.Tuple, ast.List)):
                    continue
                for alias in keyword.value.elts:
                    alias_name = _node_str(alias)
                    if alias_name and alias_name.startswith("MNEMOS_"):
                        vars_found.add(alias_name)

    return vars_found


def _collect_resources_from_server(path: Path) -> set[str]:
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    resources: set[str] = set()

    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for decorator in node.decorator_list:
            if (
                isinstance(decorator, ast.Call)
                and isinstance(decorator.func, ast.Attribute)
                and decorator.func.attr == "resource"
            ):
                uri = _node_str(decorator.args[0]) if decorator.args else None
                if uri and uri.startswith("mnemos://"):
                    resources.add(uri)

    return resources


def _collect_tokens(
    paths: list[Path],
    pattern: re.Pattern[str],
    *,
    normalize_lower: bool = False,
) -> set[str]:
    tokens: set[str] = set()
    for path in paths:
        text = path.read_text(encoding="utf-8")
        matches = pattern.findall(text)
        if normalize_lower:
            tokens.update(match.lower() for match in matches)
        else:
            tokens.update(matches)
    return tokens


def test_runtime_env_vars_are_documented() -> None:
    runtime_vars = _collect_env_vars_from_source(RUNTIME_PATH)
    server_vars = _collect_env_vars_from_source(MCP_SERVER_PATH)
    code_vars = runtime_vars | server_vars

    documented_vars = _collect_tokens(
        [README_PATH, MCP_INTEGRATION_PATH],
        MNEMOS_ENV_RE,
    )

    undocumented = sorted(var for var in code_vars if var not in documented_vars)
    assert undocumented == [], (
        "Document these env vars in README.md or docs/MCP_INTEGRATION.md: " f"{undocumented}"
    )


def test_mcp_resources_match_documented_contract() -> None:
    server_resources = {uri.lower() for uri in _collect_resources_from_server(MCP_SERVER_PATH)}
    documented_resources = _collect_tokens(
        [MCP_CONTRACT_PATH, README_PATH, MCP_INTEGRATION_PATH, MCP_SERVER_PATH],
        MNEMOS_RESOURCE_RE,
        normalize_lower=True,
    )

    missing_from_docs = sorted(uri for uri in server_resources if uri not in documented_resources)
    unknown_in_docs = sorted(uri for uri in documented_resources if uri not in server_resources)

    assert missing_from_docs == [], (
        "Document these MCP resources in docs/mcp-transport-contract.md: " f"{missing_from_docs}"
    )
    assert unknown_in_docs == [], (
        "Docs mention MCP resources not exposed by the server: " f"{unknown_in_docs}"
    )


def test_backend_status_labels_are_explicit() -> None:
    readme = README_PATH.read_text(encoding="utf-8")
    assert "SQLiteStore" in readme
    assert "QdrantStore" not in readme
    assert "Neo4jStore" not in readme


def test_required_oss_docs_exist() -> None:
    missing = [path.name for path in REQUIRED_OSS_DOCS if not path.exists()]
    assert missing == [], f"Add the standard OSS trust docs before release: {missing}"


def test_readme_has_checked_in_hero_asset() -> None:
    readme = README_PATH.read_text(encoding="utf-8")
    assert README_HERO_PATH.exists(), "Add a checked-in README hero asset under docs/assets/."
    assert "docs/assets/readme-hero.svg" in readme


def test_inspectability_surfaces_are_documented() -> None:
    readme = README_PATH.read_text(encoding="utf-8")
    mcp_guide = MCP_INTEGRATION_PATH.read_text(encoding="utf-8")
    codex_guide = (ROOT / "docs" / "codex.md").read_text(encoding="utf-8")

    assert "mnemos inspect" in readme.lower()
    assert "revision history" in mcp_guide.lower()
    assert "mnemos_inspect" in mcp_guide
    assert "mnemos_inspect" in codex_guide


def test_openclaw_skill_covers_install_and_capture_positioning() -> None:
    skill = MNEMOS_SKILL_PATH.read_text(encoding="utf-8")
    hosts = MNEMOS_SKILL_HOSTS_PATH.read_text(encoding="utf-8")
    operations = MNEMOS_SKILL_OPERATIONS_PATH.read_text(encoding="utf-8")

    assert "OpenClaw" in skill
    assert 'pip install "mnemos-memory[mcp]"' in hosts
    assert "mnemos ui" in hosts
    assert "hard auto-capture" in operations.lower()


def test_codex_skill_covers_install_and_honest_positioning() -> None:
    skill = MNEMOS_CODEX_SKILL_PATH.read_text(encoding="utf-8")
    install = MNEMOS_CODEX_SKILL_INSTALL_PATH.read_text(encoding="utf-8")
    operations = MNEMOS_CODEX_SKILL_OPERATIONS_PATH.read_text(encoding="utf-8")
    codex_guide = (ROOT / "docs" / "codex.md").read_text(encoding="utf-8")
    mcp_guide = MCP_INTEGRATION_PATH.read_text(encoding="utf-8")

    assert "Codex" in skill
    assert "AGENTS.md" in skill
    assert 'pip install "mnemos-memory[mcp]"' in install
    assert "mnemos-cli antigravity codex --target codex-agents" in install
    assert "hard auto-capture" in operations.lower()
    assert "recall" in skill.lower()
    assert "curator" in skill.lower()
    assert "recall workflow" in operations.lower()
    assert "curator workflow" in operations.lower()
    assert "mnemos-codex" in codex_guide
    assert "mnemos-codex" in mcp_guide


def test_readme_quick_start_is_sqlite_first() -> None:
    readme = README_PATH.read_text(encoding="utf-8")

    assert "Starter SQLite" in readme
    assert "mnemos ui" in readme
    assert "Qdrant" not in readme
    quick_start = readme.split("## Quick Start", 1)[1].split("\n## ", 1)[0]
    pin = re.search(r"mnemos-memory\[mcp\]==(\d+\.\d+\.\d+)", quick_start)
    assert pin, "Install the published version in the Quick Start"
    assert f"/blob/v{pin[1]}/examples/restart_recall.py" in quick_start
    assert "wt/backup-" not in quick_start


def test_website_quick_start_is_sqlite_first_when_available() -> None:
    if WEBSITE_INDEX_PATH is None:
        pytest.skip("Set MNEMOS_WEBSITE_INDEX to the canonical website checkout")
    website = WEBSITE_INDEX_PATH.read_text(encoding="utf-8")
    setup = re.search(r'<section\b[^>]*\bid="get-started"[^>]*>(.*?)</section>', website, re.S)
    assert setup is not None, "The website must identify its current setup instructions"
    section = setup.group(1)
    visible = " ".join(unescape(re.sub(r"<[^>]+>", " ", section)).split())
    # The published guide can lag the development branch. Bind both installers
    # to its captured PyPI result and validate the script the reader downloads.
    example_dir = WEBSITE_INDEX_PATH.parent / "examples/restart-recall"
    assert 'href="/examples/restart-recall/verification.json"' in section
    assert 'href="/examples/restart-recall/restart_recall.py"' in section
    receipt = json.loads((example_dir / "verification.json").read_text(encoding="utf-8"))
    assert receipt["example"]["status"] == "passed"
    version = receipt["example"]["version"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", version)
    assert receipt["release_tag"] == f"v{version}"
    assert f'href="https://pypi.org/project/mnemos-memory/{version}/"' in section
    # Windows Git checkouts can use CRLF even though the download uses LF.
    script = (example_dir / "restart_recall.py").read_text(encoding="utf-8")
    assert sha256(script.encode()).hexdigest() == receipt["example_script_sha256"]

    for platform, launcher, python in (
        ("win", "python", r".\.venv\Scripts\python.exe"),
        ("unix", "python3", "./.venv/bin/python"),
    ):
        block = re.search(rf'<pre id="{platform}"><code>(.*?)</code></pre>', section, re.S)
        assert block is not None, f"Missing setup commands for {platform}"
        commands = [line.strip() for line in unescape(block[1]).splitlines() if line.strip()]
        assert commands == [
            f"{launcher} -m venv .venv",
            f'{python} -m pip install "mnemos-memory[mcp]=={version}"',
            f"{python} restart_recall.py --output restart-recall.json",
        ]
    assert "mnemos ui" in visible and "Starter SQLite" in visible
    assert "mnemos doctor" in visible
    assert "Explicit memory" in visible
    assert "Move to Qdrant only when" not in website


def test_proof_demo_docs_exist_for_first_run_and_inspectability() -> None:
    first_run = FIRST_RUN_DEMO_PATH.read_text(encoding="utf-8")
    inspectability = INSPECTABILITY_DEMO_PATH.read_text(encoding="utf-8")

    assert "mnemos ui" in first_run
    assert "Starter SQLite" in first_run
    assert "day two" not in first_run.lower()
    assert "mnemos inspect" in inspectability
    assert "consolidation" in inspectability.lower()


def test_launch_docs_include_product_hunt_package() -> None:
    launch_doc = PRODUCT_HUNT_LAUNCH_PATH.read_text(encoding="utf-8")
    public_beta = (ROOT / "docs" / "public-beta-launch.md").read_text(encoding="utf-8")
    release_package = (ROOT / "docs" / "public-release-package.md").read_text(encoding="utf-8")
    release_checklist = (ROOT / "docs" / "release-checklist.md").read_text(encoding="utf-8")

    assert "Product Hunt Launch Package" in launch_doc
    assert "Recommended Tagline" in launch_doc
    assert "first comment" in launch_doc.lower()
    assert "product-hunt-launch.md" in public_beta
    assert "product-hunt-launch.md" in release_package
    assert "Product Hunt Readiness" in release_checklist
