#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) NVIDIA Corporation

"""Add SPDX headers to Python files."""
import sys
from pathlib import Path

SPDX_HEADER = """# SPDX-License-Identifier: Apache-2.0
# Copyright (c) NVIDIA Corporation
"""

def has_spdx_header(filepath: Path) -> bool:
    """Check if file already has SPDX header."""
    try:
        with open(filepath, encoding='utf-8') as f:
            content = f.read(200)
            return 'SPDX-License-Identifier' in content
    except Exception:
        return False

def add_spdx_header(filepath: Path) -> bool:
    """Add SPDX header to file if missing. Returns True if file was modified."""
    if has_spdx_header(filepath):
        return False

    try:
        with open(filepath, encoding='utf-8') as f:
            content = f.read()

        # Skip if file is empty or only has newlines
        if not content.strip():
            return False

        # Check if file starts with shebang
        if content.startswith('#!'):
            # Keep shebang, add header after
            lines = content.split('\n', 1)
            new_content = lines[0] + '\n' + SPDX_HEADER + '\n' + lines[1] if len(lines) > 1 else lines[0] + '\n' + SPDX_HEADER
        elif content.startswith('"""') or content.startswith("'''"):
            # Keep docstring, add header before
            new_content = SPDX_HEADER + '\n' + content
        else:
            new_content = SPDX_HEADER + '\n' + content

        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(new_content)
        return True
    except Exception as e:
        print(f"Error processing {filepath}: {e}", file=sys.stderr)
        return False

def main(argv=None):
    """Process files passed as arguments or find all Python files."""
    if argv is None:
        argv = sys.argv[1:]

    # If specific files provided (pre-commit hook), process them
    if argv:
        files = [Path(f) for f in argv if f.endswith('.py')]
    else:
        # Otherwise find all Python files
        root = Path('.')
        files = list(root.rglob('*.py'))

    count = 0
    for filepath in files:
        # Skip venv, .git, __pycache__, etc.
        if any(part in filepath.parts for part in {'.git', '.venv', '__pycache__', '.pytest_cache', 'node_modules', '.eggs'}):
            continue

        if filepath.is_file() and add_spdx_header(filepath):
            count += 1
            print(f"Added SPDX header to: {filepath}")

    if argv:
        # When run as pre-commit hook, exit 0 to allow commit (we fixed the files)
        return 0
    else:
        # When run standalone, report count
        print(f"\nTotal files updated: {count}")
        return 0

if __name__ == '__main__':
    sys.exit(main())
