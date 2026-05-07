#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select Switchyard validation commands from the current git diff."""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

GENERATED_PREFIXES = (
    ".mypy_cache/",
    ".pytest_cache/",
    ".ruff_cache/",
    ".venv/",
    "docs/.venv-docs/",
    "docs/_build/",
    "site/_build/",
    "switchyard.egg-info/",
    "nemo_switchyard.egg-info/",
)

FOCUSED_TESTS: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    (
        "translation",
        ("switchyard/lib/translation/", "switchyard/lib/translators/"),
        (
            "tests/test_anthropic_openai_translation.py",
            "tests/test_responses_openai_translation.py",
            "tests/test_request_translation_engine.py",
            "tests/test_response_translation_engine.py",
            "tests/test_translation_engine_chaos.py",
        ),
    ),
    (
        "endpoints/server",
        ("switchyard/lib/endpoints/", "switchyard/server/"),
        (
            "tests/test_switchyard_app_factory.py",
            "tests/test_endpoint_state_contract.py",
            "tests/test_proxy_event_loop.py",
            "tests/test_inference_e2e.py",
        ),
    ),
    (
        "cli/launchers",
        ("switchyard/cli/",),
        (
            "tests/test_launch_claude.py",
            "tests/test_launch_codex.py",
            "tests/test_launch_route_builder.py",
            "tests/test_user_config.py",
            "tests/test_model_discovery.py",
            "tests/test_verify.py",
        ),
    ),
    (
        "random-routing",
        ("random_routing", "RandomRouting", "switchyard/lib/factories/random_routing/"),
        (
            "tests/test_random_routing_config.py",
            "tests/test_random_routing_llm_backend.py",
            "tests/test_random_routing_presets.py",
            "tests/test_random_routing_recipe.py",
        ),
    ),
    (
        "routellm",
        ("routellm", "RouteLLM", "switchyard/lib/factories/routellm/"),
        (
            "tests/test_routellm_config.py",
            "tests/test_routellm_factory.py",
            "tests/test_routellm_llm_backend.py",
            "tests/test_routellm_request_processor.py",
            "tests/test_routellm_resource_cache_integration.py",
        ),
    ),
    (
        "factories/registry/recipes",
        (
            "switchyard/lib/factories/",
            "switchyard/lib/recipes.py",
            "switchyard/lib/registry.py",
            "switchyard/lib/middleware_bundle.py",
        ),
        (
            "tests/test_middleware_factory_registry.py",
            "tests/test_random_routing_recipe.py",
            "tests/test_recipes_e2e.py",
        ),
    ),
    (
        "stats/intake",
        ("stats", "intake", "switchyard/lib/live_stats_collector.py"),
        (
            "tests/test_stats_accumulator.py",
            "tests/test_live_stats_collector.py",
            "tests/test_intake_sink.py",
        ),
    ),
)


@dataclass
class Selection:
    changed: list[str]
    ignored_generated: list[str]
    categories: set[str] = field(default_factory=set)
    focused_tests: set[str] = field(default_factory=set)
    commands: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def repo_root(start: Path) -> Path:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=start,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return Path(out.strip())
    except (FileNotFoundError, subprocess.CalledProcessError):
        return start.resolve()


def git_lines(root: Path, args: list[str]) -> list[str]:
    try:
        out = subprocess.check_output(["git", *args], cwd=root, text=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return []
    return [line for line in out.splitlines() if line]


def changed_paths(root: Path) -> tuple[list[str], list[str]]:
    paths: set[str] = set()
    for args in (
        ["diff", "--name-only", "--diff-filter=ACMR", "HEAD", "--"],
        ["ls-files", "--others", "--exclude-standard"],
    ):
        paths.update(git_lines(root, args))

    included: list[str] = []
    ignored: list[str] = []
    for path in sorted(paths):
        if path.startswith(GENERATED_PREFIXES):
            ignored.append(path)
        else:
            included.append(path)
    return included, ignored


def matches(path: str, token: str) -> bool:
    return path.startswith(token) or token in path


def classify(selection: Selection) -> None:
    paths = selection.changed
    if not paths:
        selection.categories.add("no diff")
        selection.notes.append("No changed files found; use a path-specific command while exploring.")
        return

    if any(p.startswith("switchyard/") and p.endswith(".py") for p in paths):
        selection.categories.add("package code")
    if any(p.startswith("tests/") and p.endswith(".py") for p in paths):
        selection.categories.add("tests")
    if any(p in {"pyproject.toml", "uv.lock"} for p in paths):
        selection.categories.add("packaging/dependencies")
    if any(p == "switchyard/__init__.py" or p.endswith("__init__.py") for p in paths):
        selection.categories.add("public exports/import boundaries")
    if any(p.startswith(".agents/skills/") or p.startswith("docs/") or p.endswith(".md") for p in paths):
        selection.categories.add("docs/skills")
    if any(p.startswith(".github/workflows/") or p == ".pre-commit-config.yaml" for p in paths):
        selection.categories.add("CI config")

    for label, tokens, tests in FOCUSED_TESTS:
        if any(matches(path, token) for path in paths for token in tokens):
            selection.categories.add(label)
            selection.focused_tests.update(tests)


def add_commands(selection: Selection, root: Path) -> None:
    if selection.ignored_generated:
        selection.notes.append(
            "Generated docs/venv artifacts are dirty locally. Remove them or use a clean checkout "
            "before claiming CI-equivalent ruff results."
        )

    if "docs/skills" in selection.categories and selection.categories <= {"docs/skills"}:
        selection.commands.extend(
            [
                "python - <<'PY'\nfrom pathlib import Path\nimport yaml\nfor p in Path('.agents/skills').glob('*/SKILL.md'):\n    text = p.read_text(encoding='utf-8')\n    if not text.startswith('---\\n'):\n        raise SystemExit(f'{p}: missing frontmatter start')\n    end = text.find('\\n---\\n', 4)\n    if end == -1:\n        raise SystemExit(f'{p}: missing frontmatter end')\n    data = yaml.safe_load(text[4:end])\n    if not isinstance(data, dict) or not data.get('name') or not data.get('description'):\n        raise SystemExit(f'{p}: missing name/description')\nprint('OK: skill frontmatter parses')\nPY",
                "git diff --check",
            ]
        )
    else:
        selection.commands.append("uv run ruff check .")
        if "package code" in selection.categories or "public exports/import boundaries" in selection.categories:
            selection.commands.append("uv run mypy switchyard")
        if selection.focused_tests:
            focused = " ".join(sorted(test for test in selection.focused_tests if (root / test).exists()))
            if focused:
                selection.commands.append(f"uv run pytest {focused} -v --no-x")
        if "tests" in selection.categories or "package code" in selection.categories:
            selection.commands.append('uv run pytest tests/ -v -m "not integration"')
        if "packaging/dependencies" in selection.categories or "public exports/import boundaries" in selection.categories:
            selection.commands.append("# Run slim-install smoke test from the skill if default deps/imports changed")

    skill_scripts = [p for p in selection.changed if p.startswith(".agents/skills/") and p.endswith(".py")]
    if skill_scripts:
        quoted = ", ".join(repr(path) for path in skill_scripts)
        selection.commands.append(".venv/bin/ruff check --isolated " + " ".join(skill_scripts))
        selection.commands.append(
            "python - <<'PY'\n"
            "from importlib.machinery import SourceFileLoader\n"
            "from pathlib import Path\n"
            "spdx = SourceFileLoader('spdx', '.hooks/add_spdx_headers.py').load_module()\n"
            f"paths = [Path(p) for p in [{quoted}]]\n"
            "bad = [str(p) for p in paths if not spdx.has_required_header(p)]\n"
            "if bad:\n"
            "    raise SystemExit('missing SPDX header: ' + ', '.join(bad))\n"
            "print('OK: SPDX headers present')\n"
            "PY"
        )
        selection.notes.append("Skill Python helpers are excluded from repo ruff but included in SPDX CI.")

    if "git diff --check" not in selection.commands:
        selection.commands.append("git diff --check")


def render_markdown(selection: Selection) -> str:
    lines = ["# Switchyard validation selection", ""]
    if selection.changed:
        lines.append("## Changed paths")
        for path in selection.changed[:50]:
            lines.append(f"- `{path}`")
        if len(selection.changed) > 50:
            lines.append(f"- ... {len(selection.changed) - 50} more")
        lines.append("")
    if selection.categories:
        lines.append("## Categories")
        for category in sorted(selection.categories):
            lines.append(f"- {category}")
        lines.append("")
    if selection.commands:
        lines.append("## Recommended commands")
        lines.append("```bash")
        lines.extend(selection.commands)
        lines.append("```")
        lines.append("")
    if selection.notes:
        lines.append("## Notes")
        for note in selection.notes:
            lines.append(f"- {note}")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--changed", action="store_true", help="select from git changed paths")
    parser.add_argument("--path", action="append", default=[], help="extra changed path to classify")
    parser.add_argument("--format", choices=("md", "json"), default="md")
    args = parser.parse_args()

    root = repo_root(args.repo_root)
    changed, ignored = changed_paths(root) if args.changed else ([], [])
    changed.extend(args.path)
    selection = Selection(changed=sorted(dict.fromkeys(changed)), ignored_generated=ignored)
    classify(selection)
    add_commands(selection, root)

    if args.format == "json":
        print(json.dumps({
            "changed": selection.changed,
            "ignored_generated": selection.ignored_generated,
            "categories": sorted(selection.categories),
            "focused_tests": sorted(selection.focused_tests),
            "commands": selection.commands,
            "notes": selection.notes,
        }, indent=2, sort_keys=True))
    else:
        print(render_markdown(selection))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
