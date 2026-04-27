#!/usr/bin/env python3
"""CLI entry point for running the NemoSwitchyard server with OpenAI format.

Backward-compatible wrapper — delegates to the V1 unified CLI:
    nemo-switchyard-v1 passthrough --inbound openai [args...]
"""

import sys


def main() -> None:
    """Run the NemoSwitchyard server with OpenAI-compatible API format."""
    from nemo_switchyard.server.run_server import main as unified_main

    # Rewrite argv so the unified parser sees:
    # nemo-switchyard-v1 passthrough --inbound openai ...
    original = sys.argv[1:]
    sys.argv = ["nemo-switchyard-v1", "passthrough", "--inbound", "openai"] + original
    try:
        unified_main()
    finally:
        sys.argv = [sys.argv[0]] + original


if __name__ == "__main__":
    main()
