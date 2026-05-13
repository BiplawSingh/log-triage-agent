"""Pydantic models for structured root-cause analysis (Phase 5)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class Hypothesis(BaseModel):
    description: str
    confidence: float = Field(ge=0.0, le=1.0)
    supporting_evidence: list[str]
    refuting_evidence: list[str] = Field(default_factory=list)

    @field_validator("confidence", mode="before")
    @classmethod
    def _scale_percent_confidence(cls, v: Any) -> Any:
        if isinstance(v, (int, float)) and v > 1.0:
            return min(float(v) / 100.0, 1.0)
        return v


class RootCauseReport(BaseModel):
    incident_id: str
    detected_at: datetime
    severity: Literal["P1", "P2", "P3"]
    affected_services: list[str]
    primary_hypothesis: Hypothesis
    alternate_hypotheses: list[Hypothesis] = Field(default_factory=list)
    timeline: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Each entry should include offset (e.g. '+00:00') and description/event text.",
    )
    resolution_steps: list[str]
    escalate_to: str | None = None
    estimated_mttr_saved_mins: int = Field(ge=0, default=0)
    agent_reasoning_steps: list[str] = Field(default_factory=list)
    tools_called: list[str] = Field(default_factory=list)