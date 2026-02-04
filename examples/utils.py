"""
Utility functions for NemoSwitchyard examples.

This module provides common configuration loading for all examples.
"""

import json
import os
from pathlib import Path

# Repository root (parent of examples folder)
REPO_ROOT = Path(__file__).parent.parent

# Path to secrets file
SECRETS_FILE = REPO_ROOT / "secrets" / "secrets.json"

# Defaults for NVIDIA inference API
DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_MODEL = "meta/llama-3.1-8b-instruct"


def load_secrets() -> dict:
    """
    Load secrets from secrets/secrets.json if it exists.

    Returns:
        Dictionary with secrets, or empty dict if file doesn't exist.
    """
    if SECRETS_FILE.exists():
        with open(SECRETS_FILE) as f:
            return json.load(f)
    return {}


def get_config() -> dict:
    """
    Get API configuration from environment variables or secrets file.

    Priority:
        1. Environment variables (NVIDIA_API_KEY, NVIDIA_BASE_URL, NVIDIA_MODEL)
        2. Secrets file (secrets/secrets.json)
        3. Defaults for base_url and model

    Returns:
        Dictionary with api_key, base_url, and model.
    """
    secrets = load_secrets()
    nvidia_secrets = secrets.get("nvidia", {})

    return {
        "api_key": os.environ.get("NVIDIA_API_KEY") or nvidia_secrets.get("api_key"),
        "base_url": (
            os.environ.get("NVIDIA_BASE_URL")
            or nvidia_secrets.get("base_url")
            or DEFAULT_BASE_URL
        ),
        "model": (
            os.environ.get("NVIDIA_MODEL")
            or nvidia_secrets.get("model")
            or DEFAULT_MODEL
        ),
    }


def print_config(config: dict) -> None:
    """Print configuration in a consistent format."""
    api_key = config["api_key"]
    print("Configuration:")
    if api_key:
        print(f"  API Key: {'*' * 8}...{api_key[-4:]}")
    else:
        print("  API Key: Not set")
    print(f"  Base URL: {config['base_url']}")
    print(f"  Model: {config['model']}")
    print()


def check_api_key(config: dict) -> bool:
    """
    Check if API key is available and print error message if not.

    Returns:
        True if API key is available, False otherwise.
    """
    if config["api_key"]:
        return True

    print("Error: API key not found.")
    print()
    print("Set it via environment variable:")
    print("    export NVIDIA_API_KEY='your-api-key'")
    print()
    print("Or create secrets/secrets.json (copy from secrets/secrets.template.json)")
    return False
