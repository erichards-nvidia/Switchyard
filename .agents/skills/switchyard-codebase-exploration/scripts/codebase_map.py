#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build a dynamic Switchyard codebase map for read-before-edit workflows."""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EXCLUDED_PARTS = {
    ".git",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    ".venv",
    ".worktrees",
    "__pycache__",
    "build",
    "dist",
}
SOURCE_ROOTS = ("switchyard", "tests", "examples")
CHANGED_EXCLUDE_PREFIXES = (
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
COMMON_SYMBOLS = {
    "__init__",
    "main",
    "startup",
    "shutdown",
    "call",
    "process",
    "translate",
    "validate",
    "register",
    "build_request_pipeline",
    "build_response_pipeline",
    "build_backend",
    "build_translator",
}
ROLE_BASES = {
    "RequestProcessor",
    "LLMBackend",
    "ResponseProcessor",
    "ResponseTranslator",
    "BaseMiddlewareFactory",
    "MiddlewareFactory",
    "Endpoint",
    "ChatRequest",
    "ChatResponse",
    "BaseModel",
}
AREA_ORDER = [
    "public-api",
    "chain-core",
    "wire-types",
    "translation",
    "backends",
    "processors",
    "factories-recipes",
    "http-endpoints",
    "server-app",
    "cli-launchers",
    "observability-state",
    "tests",
    "examples",
    "other",
]


@dataclass(frozen=True)
class ClassInfo:
    name: str
    bases: tuple[str, ...]
    line: int


@dataclass(frozen=True)
class FunctionInfo:
    name: str
    line: int
    is_async: bool


@dataclass
class FileInfo:
    path: str
    module: str | None
    area: str
    classes: list[ClassInfo] = field(default_factory=list)
    functions: list[FunctionInfo] = field(default_factory=list)
    imports: set[str] = field(default_factory=set)
    mentions: set[str] = field(default_factory=set)
    parse_error: str | None = None

    @property
    def symbols(self) -> list[str]:
        funcs = [f.name for f in self.functions if f.name not in COMMON_SYMBOLS]
        return [c.name for c in self.classes] + funcs

    @property
    def role_classes(self) -> list[ClassInfo]:
        return [c for c in self.classes if any(b in ROLE_BASES for b in c.bases)]


def repo_root_from(start: Path) -> Path:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=start,
            text=True,
            stderr=subprocess.DEVNULL,
        )
        return Path(out.strip())
    except (subprocess.CalledProcessError, FileNotFoundError):
        return start.resolve()


def relpath(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def module_name(path: Path, root: Path) -> str | None:
    relative = path.relative_to(root)
    if not relative.parts or relative.parts[0] != "switchyard":
        return None
    no_suffix = relative.with_suffix("")
    return ".".join(no_suffix.parts)


def iter_python_files(root: Path) -> list[Path]:
    result: list[Path] = []
    for source_root in SOURCE_ROOTS:
        base = root / source_root
        if not base.exists():
            continue
        for path in base.rglob("*.py"):
            if any(part in EXCLUDED_PARTS for part in path.parts):
                continue
            result.append(path)
    return sorted(result)


def dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = dotted_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    if isinstance(node, ast.Subscript):
        return dotted_name(node.value)
    return ""


def classify(relative: str) -> str:
    parts = relative.split("/")
    if relative == "switchyard/__init__.py":
        return "public-api"
    if relative.startswith("tests/"):
        return "tests"
    if relative.startswith("examples/"):
        return "examples"
    if len(parts) >= 3 and parts[0] == "switchyard" and parts[1] == "lib":
        sub = parts[2]
        if sub in {"roles.py", "switchyard.py", "request_pipeline.py", "response_pipeline.py"}:
            return "chain-core"
        if sub in {"chat_request", "chat_response"}:
            return "wire-types"
        if sub in {"translation", "translators"}:
            return "translation"
        if sub == "backends":
            return "backends"
        if sub == "processors":
            return "processors"
        if sub in {"factories", "recipes.py", "registry.py", "middleware_bundle.py"}:
            return "factories-recipes"
        if sub == "endpoints":
            return "http-endpoints"
        if sub in {
            "proxy_context.py",
            "request_metadata.py",
            "resource_cache.py",
            "stats_accumulator.py",
            "live_stats_collector.py",
            "cost_estimator.py",
        }:
            return "observability-state"
    if relative.startswith("switchyard/server/"):
        return "server-app"
    if relative.startswith("switchyard/cli/"):
        return "cli-launchers"
    return "other"


def parse_file(path: Path, root: Path) -> FileInfo:
    relative = relpath(path, root)
    info = FileInfo(path=relative, module=module_name(path, root), area=classify(relative))
    text = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(text, filename=relative)
    except SyntaxError as exc:
        info.parse_error = f"{exc.msg} at line {exc.lineno}"
        return info

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            bases = tuple(filter(None, (dotted_name(base).split(".")[-1] for base in node.bases)))
            info.classes.append(ClassInfo(node.name, bases, node.lineno))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            info.functions.append(
                FunctionInfo(
                    node.name,
                    node.lineno,
                    isinstance(node, ast.AsyncFunctionDef),
                )
            )

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                info.imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                info.imports.add(node.module)
                for alias in node.names:
                    info.mentions.add(alias.name)
        elif isinstance(node, ast.ClassDef):
            info.mentions.add(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            info.mentions.add(node.name)
        elif isinstance(node, ast.Name):
            info.mentions.add(node.id)
        elif isinstance(node, ast.Attribute):
            info.mentions.add(node.attr)
    return info


def changed_paths(root: Path) -> list[str]:
    commands = [
        ["git", "diff", "--name-only", "--diff-filter=ACMR", "HEAD", "--"],
        ["git", "ls-files", "--others", "--exclude-standard"],
    ]
    paths: set[str] = set()
    for command in commands:
        try:
            out = subprocess.check_output(command, cwd=root, text=True)
        except (subprocess.CalledProcessError, FileNotFoundError):
            continue
        for line in out.splitlines():
            if line.startswith(CHANGED_EXCLUDE_PREFIXES):
                continue
            if line.endswith(".py") or line.endswith(".md") or line.endswith(".toml"):
                paths.add(line)
    return sorted(paths)


def module_to_path(module: str, root: Path) -> str | None:
    if not module.startswith("switchyard"):
        return None
    candidate = root / (module.replace(".", "/") + ".py")
    if candidate.exists():
        return relpath(candidate, root)
    package_init = root / module.replace(".", "/") / "__init__.py"
    if package_init.exists():
        return relpath(package_init, root)
    parts = module.split(".")
    while len(parts) > 1:
        parts.pop()
        candidate = root / ("/".join(parts) + ".py")
        if candidate.exists():
            return relpath(candidate, root)
        package_init = root / "/".join(parts) / "__init__.py"
        if package_init.exists():
            return relpath(package_init, root)
    return None


def build_indexes(files: list[FileInfo], root: Path) -> dict[str, Any]:
    by_path = {info.path: info for info in files}
    by_area: dict[str, list[FileInfo]] = defaultdict(list)
    symbol_to_paths: dict[str, set[str]] = defaultdict(set)
    imports_by_target: dict[str, set[str]] = defaultdict(set)
    related_tests: dict[str, set[str]] = defaultdict(set)

    for info in files:
        by_area[info.area].append(info)
        for symbol in info.symbols:
            symbol_to_paths[symbol].add(info.path)
        for imported in info.imports:
            target = module_to_path(imported, root)
            if target and target != info.path:
                imports_by_target[target].add(info.path)

    test_files = [info for info in files if info.area == "tests"]
    source_files = [info for info in files if info.area != "tests"]
    for source in source_files:
        module = source.module or ""
        local_symbols = set(source.symbols)
        source_stem_tokens = set(Path(source.path).stem.split("_"))
        for test in test_files:
            score = 0
            if module and any(imported.startswith(module) for imported in test.imports):
                score += 5
            if local_symbols & test.mentions:
                score += min(3, len(local_symbols & test.mentions))
            test_stem_tokens = set(Path(test.path).stem.replace("test_", "").split("_"))
            if source_stem_tokens & test_stem_tokens:
                score += 1
            if score:
                related_tests[source.path].add(test.path)

    return {
        "by_path": by_path,
        "by_area": by_area,
        "symbol_to_paths": symbol_to_paths,
        "imports_by_target": imports_by_target,
        "related_tests": related_tests,
    }


def nearby_files(path: str, indexes: dict[str, Any], limit: int) -> dict[str, list[str]]:
    by_path: dict[str, FileInfo] = indexes["by_path"]
    symbol_to_paths: dict[str, set[str]] = indexes["symbol_to_paths"]
    imports_by_target: dict[str, set[str]] = indexes["imports_by_target"]
    related_tests: dict[str, set[str]] = indexes["related_tests"]
    info = by_path.get(path)
    if info is None:
        return {"importers": [], "symbol-users": [], "tests": []}

    symbol_users: set[str] = set()
    for symbol in info.symbols:
        for candidate in by_path.values():
            if candidate.path == path:
                continue
            if symbol in candidate.mentions:
                symbol_users.add(candidate.path)
        for owner in symbol_to_paths.get(symbol, set()):
            if owner != path:
                symbol_users.add(owner)

    def first(items: set[str]) -> list[str]:
        return sorted(items)[:limit]

    return {
        "importers": first(imports_by_target.get(path, set())),
        "symbol-users": first(symbol_users),
        "tests": first(related_tests.get(path, set())),
    }


def symbol_impact(symbol: str, indexes: dict[str, Any], limit: int) -> dict[str, list[str]]:
    by_path: dict[str, FileInfo] = indexes["by_path"]
    symbol_to_paths: dict[str, set[str]] = indexes["symbol_to_paths"]
    owners = sorted(symbol_to_paths.get(symbol, set()))[:limit]
    all_mentions = sorted(
        info.path for info in by_path.values()
        if symbol in info.mentions and info.path not in owners
    )
    mentions = [path for path in all_mentions if not path.startswith("tests/")][:limit]
    tests = [path for path in all_mentions if path.startswith("tests/")][:limit]
    return {"owners": owners, "mentions": mentions, "tests": tests}


def render_md(
    files: list[FileInfo],
    indexes: dict[str, Any],
    focus_paths: list[str],
    focus_symbols: list[str],
    limit: int,
) -> str:
    by_area: dict[str, list[FileInfo]] = indexes["by_area"]
    by_path: dict[str, FileInfo] = indexes["by_path"]
    lines: list[str] = []
    lines.append("# Switchyard dynamic codebase map")
    lines.append("")
    lines.append(f"- Python files scanned: {len(files)}")
    lines.append(f"- Production files: {sum(1 for f in files if f.area != 'tests')}")
    lines.append(f"- Test files: {sum(1 for f in files if f.area == 'tests')}")
    errors = [f for f in files if f.parse_error]
    if errors:
        lines.append(f"- Parse errors: {len(errors)}")
    lines.append("")

    lines.append("## Area coverage")
    for area in AREA_ORDER:
        area_files = by_area.get(area, [])
        if not area_files:
            continue
        roles = [c.name for f in area_files for c in f.role_classes]
        symbols = roles or [c.name for f in area_files for c in f.classes[:2]]
        sample = ", ".join(symbols[:8]) if symbols else "-"
        lines.append(f"- `{area}`: {len(area_files)} files; key symbols: {sample}")
    lines.append("")

    lines.append("## Role and factory implementations")
    role_rows: dict[str, list[str]] = defaultdict(list)
    for info in files:
        for cls in info.role_classes:
            role_rows[cls.bases[0] if cls.bases else "role"].append(
                f"`{cls.name}` (`{info.path}:{cls.line}`)"
            )
    for role in sorted(role_rows):
        lines.append(f"- *{role}*: {', '.join(sorted(role_rows[role])[:limit])}")
    lines.append("")

    if focus_paths or focus_symbols:
        lines.append("## Focus impact map")
        for symbol in focus_symbols:
            impact = symbol_impact(symbol, indexes, limit)
            lines.append(f"### symbol `{symbol}`")
            for label, paths in impact.items():
                if paths:
                    lines.append(f"- {label}: " + ", ".join(f"`{p}`" for p in paths))
            if not any(impact.values()):
                lines.append("- No AST owner/mention found; use `rg` next.")
            lines.append("")
        for path in focus_paths:
            info = by_path.get(path)
            lines.append(f"### `{path}`")
            if info is None:
                lines.append("- Not a scanned Python source file; inspect manually.")
                continue
            lines.append(f"- Area: `{info.area}`")
            if info.classes:
                lines.append("- Classes: " + ", ".join(f"`{c.name}`" for c in info.classes[:limit]))
            if info.functions:
                funcs = [f"`{'async ' if f.is_async else ''}{f.name}`" for f in info.functions[:limit]]
                lines.append("- Functions: " + ", ".join(funcs))
            near = nearby_files(path, indexes, limit)
            for label, paths in near.items():
                if paths:
                    lines.append(f"- {label}: " + ", ".join(f"`{p}`" for p in paths))
            if not any(near.values()):
                lines.append("- Direct import/test links: none found by static scan; use `rg` next.")
            lines.append("")

    lines.append("## Dynamic follow-up commands")
    lines.append("```bash")
    lines.append("git status -sb && git diff --stat")
    lines.append("rg -n \"class |def |async def |SwitchyardRecipes|build_switchyard_app\" switchyard tests")
    lines.append("rg -n \"<symbol-or-path-you-will-touch>\" switchyard tests docs AGENTS.md")
    lines.append("uv run pytest tests/ -v -m \"not integration\"")
    lines.append("```")
    return "\n".join(lines)


def render_json(
    files: list[FileInfo],
    indexes: dict[str, Any],
    focus_paths: list[str],
    focus_symbols: list[str],
    limit: int,
) -> str:
    by_area: dict[str, list[FileInfo]] = indexes["by_area"]
    payload = {
        "areas": {
            area: [info.path for info in infos]
            for area, infos in sorted(by_area.items())
        },
        "files": {
            info.path: {
                "module": info.module,
                "area": info.area,
                "classes": [c.__dict__ for c in info.classes],
                "functions": [f.__dict__ for f in info.functions],
                "imports": sorted(info.imports),
                "related": nearby_files(info.path, indexes, limit),
            }
            for info in files
        },
        "focus": {
            path: nearby_files(path, indexes, limit)
            for path in focus_paths
        },
        "focus_symbols": {
            symbol: symbol_impact(symbol, indexes, limit)
            for symbol in focus_symbols
        },
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def normalize_focus(paths: list[str], root: Path) -> list[str]:
    result: list[str] = []
    for raw in paths:
        path = Path(raw)
        if path.is_absolute():
            try:
                result.append(relpath(path, root))
            except ValueError:
                result.append(raw)
        else:
            result.append(path.as_posix())
    return sorted(dict.fromkeys(result))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--changed", action="store_true", help="focus on git-changed paths")
    parser.add_argument("--path", action="append", default=[], help="focus path; repeatable")
    parser.add_argument("--symbol", action="append", default=[], help="focus class/function/symbol; repeatable")
    parser.add_argument("--format", choices=("md", "json"), default="md")
    parser.add_argument("--limit", type=int, default=12, help="max related paths per section")
    args = parser.parse_args()

    root = repo_root_from(args.repo_root)
    files = [parse_file(path, root) for path in iter_python_files(root)]
    indexes = build_indexes(files, root)

    focus: list[str] = []
    if args.changed:
        focus.extend(changed_paths(root))
    focus.extend(args.path)
    focus_paths = [p for p in normalize_focus(focus, root) if p in indexes["by_path"] or p]
    focus_symbols = sorted(dict.fromkeys(args.symbol))

    if args.format == "json":
        print(render_json(files, indexes, focus_paths, focus_symbols, args.limit))
    else:
        print(render_md(files, indexes, focus_paths, focus_symbols, args.limit))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
