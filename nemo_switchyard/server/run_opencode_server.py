#!/usr/bin/env python3
"""CLI entry point for running the NemoSwitchyard server for OpenCode trace collection.

Backward-compatible wrapper — delegates to the V1 unified CLI:
    nemo-switchyard-v1 opencode [args...]
"""

import sys


def main() -> None:
    """Run the NemoSwitchyard server for OpenCode with RL logging enabled by default."""
    from nemo_switchyard.server.run_server import main as unified_main

    original = sys.argv[1:]
    sys.argv = ["nemo-switchyard-v1", "opencode"] + original
    try:
        unified_main()
    finally:
        sys.argv = [sys.argv[0]] + original


if __name__ == "__main__":
    main()
