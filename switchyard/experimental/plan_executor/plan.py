# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Typed execution plan contract for experimental deterministic routing."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator

#: ``ProxyContext.metadata`` key for the latest typed execution plan.
CTX_DETERMINISTIC_EXECUTION_PLAN = "_deterministic_execution_plan"

#: ``ProxyContext.metadata`` key for the text injected into the downstream prompt.
CTX_DETERMINISTIC_EXECUTION_PLAN_TEXT = "_deterministic_execution_plan_text"


class PlanStepKind(str, Enum):
    """Coarse type for one step in an execution plan."""

    INSPECT = "inspect"
    EDIT = "edit"
    TEST = "test"
    VERIFY = "verify"
    COMMUNICATE = "communicate"


class PlanStep(BaseModel):
    """One ordered step in an execution plan."""

    model_config = ConfigDict(frozen=True)

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    kind: PlanStepKind
    details: str = ""


class ExecutionPlan(BaseModel):
    """Structured plan produced by a planner LLM."""

    model_config = ConfigDict(frozen=True)

    task_summary: str = Field(min_length=1)
    steps: tuple[PlanStep, ...] = Field(min_length=1)
    risks: tuple[str, ...] = ()
    test_strategy: tuple[str, ...] = ()
    confidence: float = Field(ge=0.0, le=1.0)

    @field_validator("risks", "test_strategy")
    @classmethod
    def _drop_empty_strings(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(item for item in value if item)


def render_execution_plan(plan: ExecutionPlan) -> str:
    """Render a typed plan into prompt text for the downstream LLM."""
    lines = [
        "Use this precomputed execution plan as guidance. Revise it if the "
        "request or available context contradicts it.",
        "",
        f"Task summary: {plan.task_summary}",
        "",
        "Plan:",
    ]
    for index, step in enumerate(plan.steps, start=1):
        suffix = f" ({step.kind.value})"
        lines.append(f"{index}. {step.title}{suffix}")
        if step.details:
            lines.append(f"   {step.details}")

    if plan.risks:
        lines.extend(["", "Risks:"])
        lines.extend(f"- {risk}" for risk in plan.risks)

    if plan.test_strategy:
        lines.extend(["", "Test strategy:"])
        lines.extend(f"- {item}" for item in plan.test_strategy)

    lines.extend(["", f"Planner confidence: {plan.confidence:.2f}"])
    return "\n".join(lines)


__all__ = [
    "CTX_DETERMINISTIC_EXECUTION_PLAN",
    "CTX_DETERMINISTIC_EXECUTION_PLAN_TEXT",
    "ExecutionPlan",
    "PlanStep",
    "PlanStepKind",
    "render_execution_plan",
]
