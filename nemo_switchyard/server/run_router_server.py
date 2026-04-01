#!/usr/bin/env python3
"""CLI entry point for running the NemoSwitchyard server with RouteLLM routing.

Backward-compatible wrapper — delegates to the unified CLI:
    nemo-switchyard routellm [args...]
"""

import sys


def main() -> None:
    """Run the NemoSwitchyard server with RouteLLM routing."""
    from nemo_switchyard.server.run_server import main as unified_main

    original = sys.argv[1:]
    sys.argv = ["nemo-switchyard", "routellm"] + original
    try:
        unified_main()
    finally:
        sys.argv = [sys.argv[0]] + original


if __name__ == "__main__":
    main()
