#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Add a dataset from harbor-datasets (or any git repo) to registry.json.

Clones the repo shallowly, enumerates task subdirectories under the given
path, and either appends a new entry or replaces an existing one in registry.json.

Examples:
    # Add bfcl dataset (uses harbor-datasets defaults):
    uv run scripts/add_harbor_dataset.py bfcl \
        --version 1.0 \
        --description "Berkeley Function Calling Leaderboard"

    # Pin to a specific commit instead of HEAD:
    uv run scripts/add_harbor_dataset.py bfcl \
        --version 1.0 \
        --description "BFCL" \
        --commit abc123def456

    # Custom repo path (for nested datasets like reasoning-gym/easy):
    uv run scripts/add_harbor_dataset.py reasoning-gym-easy \
        --version 1.0 \
        --description "Reasoning Gym (easy)" \
        --repo-path datasets/reasoning-gym/easy

    # Non-harbor-datasets repo:
    uv run scripts/add_harbor_dataset.py binary-audit \
        --version 1.0 \
        --description "Binary Audit" \
        --git-url https://github.com/QuesmaOrg/BinaryAudit.git \
        --repo-path tasks

    # Dry-run: preview the JSON entry without modifying registry.json:
    uv run scripts/add_harbor_dataset.py bfcl \
        --version 1.0 \
        --description "BFCL" \
        --dry-run
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HARBOR_GIT_URL = "https://github.com/laude-institute/harbor-datasets.git"
REGISTRY_FILE = "benchmark/registry.json"


def resolve_commit(git_url: str, ref: str = "HEAD") -> str:
    """Resolve a ref (branch name, tag, HEAD) to a full commit hash via ls-remote."""
    result = subprocess.run(
        ["git", "ls-remote", git_url, ref],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = result.stdout.strip().splitlines()
    if not lines:
        # Try resolving HEAD explicitly
        result = subprocess.run(
            ["git", "ls-remote", git_url, "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        lines = result.stdout.strip().splitlines()

    if not lines:
        raise ValueError(f"Could not resolve ref {ref!r} for {git_url}")

    return lines[0].split("\t")[0]


def list_task_dirs(git_url: str, commit: str, dataset_path: str) -> list[str]:
    """List immediate subdirectory paths under dataset_path at the given commit.

    Uses a shallow bare clone with blob filter so only tree objects are fetched
    (no file contents are downloaded).
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        subprocess.run(
            [
                "git",
                "clone",
                "--bare",
                "--depth=1",
                "--filter=blob:none",
                git_url,
                tmpdir,
            ],
            check=True,
            capture_output=True,
            text=True,
        )

        # If commit isn't the shallow tip, fetch that specific commit
        if commit != "HEAD":
            try:
                subprocess.run(
                    ["git", "-C", tmpdir, "cat-file", "-t", commit],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            except subprocess.CalledProcessError:
                subprocess.run(
                    [
                        "git",
                        "-C",
                        tmpdir,
                        "fetch",
                        "--depth=1",
                        "--filter=blob:none",
                        "origin",
                        commit,
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )

        ls_ref = commit if commit != "HEAD" else "HEAD"
        result = subprocess.run(
            [
                "git",
                "-C",
                tmpdir,
                "ls-tree",
                "-d",
                "--name-only",
                ls_ref,
                f"{dataset_path}/",
            ],
            capture_output=True,
            text=True,
            check=True,
        )

    dirs = [line for line in result.stdout.strip().splitlines() if line]
    dirs.sort()
    return dirs


def build_registry_entry(
    name: str,
    version: str,
    description: str,
    git_url: str,
    commit: str,
    task_paths: list[str],
) -> dict:
    tasks = []
    for path in task_paths:
        task_name = path.rsplit("/", 1)[-1]
        tasks.append(
            {
                "name": task_name,
                "git_url": git_url,
                "git_commit_id": commit,
                "path": path,
            }
        )
    return {
        "name": name,
        "version": version,
        "description": description,
        "tasks": tasks,
    }


def load_registry(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return json.load(f)


def save_registry(path: Path, data: list[dict]) -> None:
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def find_existing_index(registry: list[dict], name: str, version: str) -> int | None:
    for i, entry in enumerate(registry):
        if entry["name"] == name and entry.get("version") == version:
            return i
    return None


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add a harbor-datasets dataset to registry.json",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "dataset_name",
        help="Name for the dataset entry in registry.json (e.g. 'bfcl')",
    )
    parser.add_argument(
        "--version",
        default="1.0",
        help="Dataset version (default: 1.0)",
    )
    parser.add_argument(
        "--description",
        default="",
        help="Human-readable description of the dataset",
    )
    parser.add_argument(
        "--git-url",
        default=HARBOR_GIT_URL,
        help=f"Git repository URL (default: {HARBOR_GIT_URL})",
    )
    parser.add_argument(
        "--repo-path",
        default=None,
        help=(
            "Path within the repo to the dataset directory. "
            "Defaults to 'datasets/<dataset_name>'. "
            "Use this for nested paths like 'datasets/reasoning-gym/easy'."
        ),
    )
    parser.add_argument(
        "--commit",
        default=None,
        help=(
            "Git commit to pin to. If omitted, resolves HEAD to a full hash. "
            "Use --commit HEAD to store the literal string 'HEAD' (not recommended)."
        ),
    )
    parser.add_argument(
        "--registry",
        default=REGISTRY_FILE,
        help=f"Path to registry.json (default: {REGISTRY_FILE})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the generated entry as JSON without modifying registry.json",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace an existing entry with the same name+version instead of erroring",
    )

    args = parser.parse_args()

    repo_path = args.repo_path or f"datasets/{args.dataset_name}"

    # Resolve commit
    if args.commit and args.commit != "HEAD":
        commit = args.commit
        print(f"Using pinned commit: {commit}")
    elif args.commit == "HEAD":
        commit = "HEAD"
        print("Using literal 'HEAD' as commit (entry will track latest)")
    else:
        print(f"Resolving HEAD for {args.git_url} ...")
        commit = resolve_commit(args.git_url)
        print(f"Resolved to: {commit}")

    # Enumerate task directories
    clone_commit = commit if commit != "HEAD" else "HEAD"
    print(f"Listing task directories under '{repo_path}/' ...")
    task_paths = list_task_dirs(args.git_url, clone_commit, repo_path)

    if not task_paths:
        print(f"ERROR: No subdirectories found under '{repo_path}/'.", file=sys.stderr)
        print(
            "Check that the path exists in the repo. "
            "Use --repo-path to specify a different path.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"Found {len(task_paths)} tasks")

    entry = build_registry_entry(
        name=args.dataset_name,
        version=args.version,
        description=args.description,
        git_url=args.git_url,
        commit=commit,
        task_paths=task_paths,
    )

    if args.dry_run:
        print("\n--- Dry-run: generated registry entry ---")
        print(json.dumps(entry, indent=2))
        print(f"\nTotal tasks: {len(entry['tasks'])}")
        return

    # Load, merge, save
    registry_path = Path(args.registry)
    registry = load_registry(registry_path)

    existing_idx = find_existing_index(registry, args.dataset_name, args.version)
    if existing_idx is not None:
        if not args.replace:
            print(
                f"ERROR: Entry '{args.dataset_name}' v{args.version} already exists "
                f"at index {existing_idx}. Use --replace to overwrite.",
                file=sys.stderr,
            )
            sys.exit(1)
        old_count = len(registry[existing_idx].get("tasks", []))
        registry[existing_idx] = entry
        print(
            f"Replaced existing entry at index {existing_idx} "
            f"({old_count} -> {len(entry['tasks'])} tasks)"
        )
    else:
        registry.append(entry)
        print(f"Appended new entry (index {len(registry) - 1})")

    save_registry(registry_path, registry)
    print(f"Saved {registry_path} ({len(registry)} total datasets)")


if __name__ == "__main__":
    main()
