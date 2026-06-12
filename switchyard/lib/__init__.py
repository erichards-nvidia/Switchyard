# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Core library — Rust-backed chat request/response values, routing, and recipes.

This subpackage holds the protocol-agnostic building blocks used across the rest
of the library:

- ``ChatRequest`` — Rust-backed request values (OpenAI, Responses, Anthropic)
- ``chat_response`` — Rust-backed response values plus Python stream adapters
- ``translation`` — pure format-conversion functions and typed translation engines
- ``processors`` — request/response middleware chain (routing, stats, intake, translation)
- ``backends`` — LLM backend implementations (OpenAI, Anthropic, multi-tier routing)
- ``profiles`` — profile-owned runtime/config abstractions for the flatter v2 shape
- ``roles`` — protocol definitions (RequestProcessor, LLMBackend, ResponseProcessor, TranslationEngine)
"""
