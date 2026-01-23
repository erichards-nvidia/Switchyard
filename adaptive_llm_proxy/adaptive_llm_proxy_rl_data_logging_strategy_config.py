"""Configuration for the RL Data Logging strategy."""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Union

import yaml

from adaptive_llm_proxy.adaptive_llm_proxy_exceptions import AdaptiveLLMProxyYAMLError


class RLDataFormat(str, Enum):
    """Output format for RL training data."""
    SFT = "sft"  # Supervised fine-tuning: prompt + completion pairs
    PREFERENCE = "preference"  # DPO/preference pairs: prompt + chosen + rejected
    CONVERSATIONAL = "conversational"  # Full conversation format with all metadata


@dataclass
class AdaptiveLLMProxyRLDataLoggingStrategyConfig:
    """
    Configuration for AdaptiveLLMProxyRLDataLoggingStrategy.

    This config controls how RL training data is logged and stored.

    Attributes:
        log_dir: Directory to store JSONL log files.
        format: Output format (sft, preference, conversational).
        buffer_size: Number of entries to buffer before flushing to disk.
        flush_interval: Seconds between periodic flushes.
        include_system_prompt: Whether to include system prompts in logs.
        max_content_length: Max content length before truncation (None = unlimited).
        daily_rotation: Whether to rotate log files daily.
        log_tool_calls: Whether to log tool/function calls.
        log_tool_results: Whether to log tool results.
        include_request_metadata: Whether to include request metadata (model, tokens, etc.).
    """

    log_dir: str = "./logs/rl_data"
    format: str = "conversational"  # sft, preference, conversational
    buffer_size: int = 50
    flush_interval: float = 10.0
    include_system_prompt: bool = True
    max_content_length: int | None = None
    daily_rotation: bool = True
    log_tool_calls: bool = True
    log_tool_results: bool = True
    include_request_metadata: bool = True

    def get_format_enum(self) -> RLDataFormat:
        """Convert string format to enum."""
        format_map = {
            "sft": RLDataFormat.SFT,
            "preference": RLDataFormat.PREFERENCE,
            "conversational": RLDataFormat.CONVERSATIONAL,
        }
        return format_map.get(self.format.lower(), RLDataFormat.CONVERSATIONAL)

    @classmethod
    def from_yaml(cls, path: Union[str, Path]) -> "AdaptiveLLMProxyRLDataLoggingStrategyConfig":
        """
        Load configuration from a YAML file.

        Args:
            path: Path to the YAML configuration file.

        Returns:
            AdaptiveLLMProxyRLDataLoggingStrategyConfig instance.

        Raises:
            AdaptiveLLMProxyYAMLError: If the file cannot be read or parsed.
        """
        path = Path(path)

        try:
            with open(path, "r") as f:
                data = yaml.safe_load(f)
        except FileNotFoundError:
            raise AdaptiveLLMProxyYAMLError(f"Configuration file not found: {path}")
        except yaml.YAMLError as e:
            raise AdaptiveLLMProxyYAMLError(f"Error parsing YAML file {path}: {e}")

        if data is None:
            data = {}

        return cls(**data)
