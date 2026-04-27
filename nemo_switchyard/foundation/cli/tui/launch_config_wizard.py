"""Interactive launcher configuration wizard."""

from __future__ import annotations

from dataclasses import dataclass

from nemo_switchyard.foundation.cli.tui.model_selector import (
    ModelCandidate,
    ModelSelector,
    build_model_candidates,
)
from nemo_switchyard.foundation.cli.tui.tui_session import TuiSession


@dataclass(frozen=True)
class LaunchConfigWizard:
    """Prompt orchestration for provider and per-launcher defaults."""

    session: TuiSession

    def start(self, *, target: str) -> None:
        self.session.print_header(
            "Switchyard setup",
            f"Configuring {target} defaults. Existing values are preselected.",
        )

    def prompt_base_url(self, default: str) -> str:
        return self.session.prompt_text("Base URL", default)

    def prompt_api_key(self, existing_api_key: str | None) -> str:
        return self.session.prompt_secret("NVIDIA API key", existing_api_key)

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
        ).select(self.session)
