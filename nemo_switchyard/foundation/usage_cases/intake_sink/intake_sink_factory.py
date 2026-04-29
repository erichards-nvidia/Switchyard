"""Middleware factory for the V2 intake sink."""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import BaseModel

from nemo_switchyard.foundation.infra.registry import BaseMiddlewareFactory, register
from nemo_switchyard.foundation.infra.request_pipeline import RequestPipeline
from nemo_switchyard.foundation.infra.response_pipeline import ResponsePipeline
from nemo_switchyard.foundation.usage_cases.intake_sink.intake_client import IntakeClient
from nemo_switchyard.foundation.usage_cases.intake_sink.intake_request_processor import (
    IntakeRequestProcessor,
)
from nemo_switchyard.foundation.usage_cases.intake_sink.intake_response_processor import (
    IntakeResponseProcessor,
)
from nemo_switchyard.foundation.usage_cases.intake_sink.intake_sink_config import (
    IntakeSinkConfig,
)


class IntakeSinkFactory(BaseMiddlewareFactory[IntakeSinkConfig]):
    """Build the processor-only middleware bundle for Intake export."""

    name: ClassVar[str] = "intake_sink"
    config_class: ClassVar[type[BaseModel]] = IntakeSinkConfig

    def validate(self, raw: Any) -> IntakeSinkConfig:
        """Coerce a dict or Pydantic model into ``IntakeSinkConfig``."""
        if isinstance(raw, IntakeSinkConfig):
            return raw
        if isinstance(raw, BaseModel):
            return IntakeSinkConfig(**raw.model_dump())
        if isinstance(raw, dict):
            return IntakeSinkConfig(**raw)
        raise TypeError(
            "IntakeSinkFactory.validate() expected dict or IntakeSinkConfig, "
            f"got {type(raw).__name__}"
        )

    def build_request_pipeline(self, config: IntakeSinkConfig) -> RequestPipeline:
        return RequestPipeline([IntakeRequestProcessor()])

    def build_response_pipeline(self, config: IntakeSinkConfig) -> ResponsePipeline:
        client = IntakeClient(config)
        return ResponsePipeline([IntakeResponseProcessor(config, client)])


register(IntakeSinkFactory())
