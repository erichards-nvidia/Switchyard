# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Interactive launcher configuration wizard."""

from __future__ import annotations

from dataclasses import dataclass

from switchyard.cli.tui.choice_selector import (
    ChoiceOption,
    ChoiceSelector,
)
from switchyard.cli.tui.model_selector import (
    ModelCandidate,
    ModelSelector,
    build_model_candidates,
)
from switchyard.cli.tui.tui_session import TuiSession


@dataclass(frozen=True)
class LaunchConfigWizard:
    """Prompt orchestration for provider and per-launcher defaults."""

    session: TuiSession

    def start(self, *, target: str) -> None:
        self.session.print_header(
            "Switchyard setup",
            f"Configuring {target} defaults. Existing values are preselected.",
        )

    def prompt_default_base_url(self, default: str) -> str:
        return self.session.prompt_text("Default base URL", default)

    def prompt_default_api_key(
        self,
        existing_api_key: str | None,
        *,
        default_source: str | None = None,
    ) -> str:
        label = "Default API key"
        if existing_api_key and default_source:
            label = f"{label} (default: {default_source})"
        return self.session.prompt_secret(label, existing_api_key)

    def select_endpoint_mode(self, label: str, *, default: str) -> str:
        return ChoiceSelector(
            title=f"{label} endpoint",
            options=[
                ChoiceOption(value="default", label="Use default endpoint"),
                ChoiceOption(value="custom", label="Customize endpoint"),
            ],
            default=default,
        ).select(self.session)

    def prompt_endpoint_base_url(self, label: str, default: str) -> str:
        return self.session.prompt_text(f"{label} base URL", default)

    def prompt_endpoint_api_key(
        self, label: str, existing_api_key: str | None,
    ) -> str:
        return self.session.prompt_secret(f"{label} API key", existing_api_key)

    def select_model(
        self,
        label: str,
        *,
        preferred_model_ids: list[str],
        all_model_ids: list[str],
        default: str | None,
    ) -> str:
        return ModelSelector(
            title=f"{label} model",
            candidates=build_model_candidates(
                preferred_model_ids=preferred_model_ids,
                all_model_ids=all_model_ids,
                default=default,
            ),
            default=default,
            allow_manual=True,
            prompt_label=f"{label} model",
            manual_entry_label="model id",
            cycle_label_plural="models",
        ).select(self.session)

    def select_reasoning_effort(
        self,
        *,
        default: str,
        choices: list[str],
    ) -> str:
        candidates = [
            ModelCandidate(
                model_id=choice,
                group="default" if choice == default else "available",
            )
            for choice in choices
        ]
        return ModelSelector(
            title="Claude reasoning effort",
            candidates=candidates,
            default=default,
            allow_manual=False,
            prompt_label="reasoning",
            manual_entry_label="reasoning effort",
            cycle_label_plural="reasoning levels",
        ).select(self.session)

    def select_routing_mode(self, *, default: str) -> str:
        return ChoiceSelector(
            title="Routing mode",
            options=[
                ChoiceOption(value="single", label="No routing"),
                ChoiceOption(value="random", label="Random between two models"),
            ],
            default=default,
        ).select(self.session)

    def prompt_strong_probability(self, default: float) -> float:
        value = self.session.prompt_text("Strong model probability", str(default))
        try:
            parsed = float(value)
        except ValueError as exc:
            raise SystemExit("Strong model probability must be a number.") from exc
        if not 0.0 <= parsed <= 1.0:
            raise SystemExit("Strong model probability must be between 0.0 and 1.0.")
        return parsed
