"""Request/response schemas for the shift rescan workflow."""
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from src.domain.rescan import DEFAULT_ANGLE_TOLERANCE_DEGREES


class ArrangementCreate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    shift_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._:-]+$")
    run_id: UUID
    quota: int = Field(ge=1, le=10000)
    angle_tolerance_degrees: float = Field(
        default=DEFAULT_ANGLE_TOLERANCE_DEGREES, ge=0, le=180, allow_inf_nan=False,
    )


class ScanStartInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    idempotency_key: str | None = Field(default=None, min_length=1, max_length=96)


class AssignmentOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID
    plan_id: UUID
    shift_id: str
    bag_id: str
    group_id: str | None
    residual_magnitude: float
    residual_vector: list[float]
    state: Literal["planned", "started", "revoked"]
    carried: bool
    scan_start_id: UUID | None
    started_at: datetime | None
    seq: int
    original_group: dict[str, Any] | None = None


class ArrangementOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID
    shift_id: str
    dataset_id: UUID
    run_id: UUID
    version: int
    state: Literal["active", "superseded", "withdrawn"]
    angle_tolerance_degrees: float
    quota: int
    grouping: dict[str, Any]
    summary: dict[str, Any]
    assignments: list[AssignmentOut]
    quota_used: int
    quota_remaining: int
    created_at: datetime
    superseded_at: datetime | None


class ScanStartOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID
    shift_id: str
    assignment_id: UUID
    plan_id: UUID
    bag_id: str
    idempotency_key: str | None
    original_group: dict[str, Any]
    residual_magnitude: float
    actor_id: UUID | None
    created_at: datetime
    reused: bool = False


class ShiftSummaryOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shift_id: str
    dataset_id: UUID
    quota: int
    angle_tolerance_degrees: float
    quota_used: int
    quota_remaining: int
    current_plan_id: UUID | None
    current_version: int | None
    current_state: Literal["active", "superseded", "withdrawn"] | None
    created_at: datetime
    updated_at: datetime
