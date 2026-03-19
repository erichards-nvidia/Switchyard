# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for SwitchyardHandler._ensure_max_tokens."""

import pytest

from dynamo.nemo_switchyard.handler import SwitchyardHandler
from dynamo.nemo_switchyard.backend_args import SwitchyardBaseConfig


def _make_config(**overrides):
    """Build a minimal SwitchyardBaseConfig for testing."""
    cfg = SwitchyardBaseConfig.__new__(SwitchyardBaseConfig)
    defaults = {
        "pool_max_tokens": {},
        "default_max_tokens": 0,
        "pool_endpoints": {"strong": "ns.comp.gen", "weak": "ns.comp.gen"},
        "pool_tokenizer_paths": {},
        "model_path": "dummy",
        "model_name": "dummy",
        "namespace": "dynamo",
        "component_name": "sw",
        "model_router": "routellm",
        "router_block_size": 128,
    }
    defaults.update(overrides)
    for k, v in defaults.items():
        setattr(cfg, k, v)
    return cfg


def _make_handler(config):
    """Build a SwitchyardHandler without runtime/router (just for _ensure_max_tokens)."""
    handler = SwitchyardHandler.__new__(SwitchyardHandler)
    handler.config = config
    return handler


class TestEnsureMaxTokens:
    def test_request_has_max_tokens_preserved(self):
        """Request's own max_tokens should not be overridden."""
        handler = _make_handler(_make_config(
            pool_max_tokens={"strong": 16384},
        ))
        stop = {"max_tokens": 4096}
        result = handler._ensure_max_tokens(stop, "strong")
        assert result["max_tokens"] == 4096

    def test_pool_override_applied_when_missing(self):
        """Per-pool max_tokens applied when request has none."""
        handler = _make_handler(_make_config(
            pool_max_tokens={"strong": 16384, "weak": 4096},
        ))
        stop = {}
        result = handler._ensure_max_tokens(stop, "strong")
        assert result["max_tokens"] == 16384

    def test_pool_override_applied_when_zero(self):
        """Per-pool max_tokens applied when request has 0."""
        handler = _make_handler(_make_config(
            pool_max_tokens={"weak": 4096},
        ))
        stop = {"max_tokens": 0}
        result = handler._ensure_max_tokens(stop, "weak")
        assert result["max_tokens"] == 4096

    def test_different_pools_get_different_max(self):
        """Each pool gets its own configured max_tokens."""
        handler = _make_handler(_make_config(
            pool_max_tokens={"strong": 16384, "weak": 2048},
        ))
        strong_stop = handler._ensure_max_tokens({}, "strong")
        weak_stop = handler._ensure_max_tokens({}, "weak")
        assert strong_stop["max_tokens"] == 16384
        assert weak_stop["max_tokens"] == 2048

    def test_global_fallback_when_no_pool_override(self):
        """Global default_max_tokens used when pool has no specific override."""
        handler = _make_handler(_make_config(
            pool_max_tokens={},
            default_max_tokens=8192,
        ))
        result = handler._ensure_max_tokens({}, "strong")
        assert result["max_tokens"] == 8192

    def test_pool_override_takes_priority_over_global(self):
        """Per-pool max_tokens wins over global default."""
        handler = _make_handler(_make_config(
            pool_max_tokens={"strong": 16384},
            default_max_tokens=8192,
        ))
        result = handler._ensure_max_tokens({}, "strong")
        assert result["max_tokens"] == 16384

    def test_no_override_when_nothing_configured(self):
        """No max_tokens set anywhere — don't add one."""
        handler = _make_handler(_make_config(
            pool_max_tokens={},
            default_max_tokens=0,
        ))
        stop = {"stop": ["END"]}
        result = handler._ensure_max_tokens(stop, "strong")
        assert "max_tokens" not in result

    def test_original_dict_not_mutated(self):
        """_ensure_max_tokens should not mutate the input dict."""
        handler = _make_handler(_make_config(
            pool_max_tokens={"strong": 16384},
        ))
        original = {"stop": ["END"]}
        result = handler._ensure_max_tokens(original, "strong")
        assert "max_tokens" not in original
        assert result["max_tokens"] == 16384
