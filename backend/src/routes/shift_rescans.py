"""HTTP API for the per-shift rescan quota and direction-grouped arrangements."""
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Query, Response

from src.cache import write_allowed
from src.enums import Role
from src.errors import Problem
from src.principal import current_user, require
from src.schemas.shift_rescans import (
    ArrangementCreate,
    ArrangementOut,
    ScanStartInput,
    ScanStartOut,
    ShiftSummaryOut,
)
from src.services import shift_rescans

router = APIRouter(prefix="/shift-rescans", tags=["Shift rescan planning"])


@router.post("/plans", response_model=ArrangementOut, status_code=201)
def create_plan(
    data: ArrangementCreate,
    user=Depends(require(Role.ANALYST)),
):
    if not write_allowed(f"rescan-plan:{user['id']}", 30):
        raise Problem(429, "rescan_plan_limited", "Rescan planning quota reached.")
    return shift_rescans.create_arrangement(data, user["id"])


@router.get("/plans/current", response_model=ArrangementOut)
def current_plan(
    shift_id: Annotated[str, Query(min_length=1, max_length=64)],
    _user=Depends(current_user),
):
    return shift_rescans.current_arrangement(shift_id)


@router.get("/plans/{plan_id}", response_model=ArrangementOut)
def get_plan(plan_id: UUID, _user=Depends(current_user)):
    return shift_rescans.get_arrangement(plan_id)


@router.post("/plans/{plan_id}/revoke", response_model=ArrangementOut)
def revoke_plan(
    plan_id: UUID,
    user=Depends(require(Role.ANALYST)),
):
    if not write_allowed(f"rescan-revoke:{user['id']}", 60):
        raise Problem(429, "rescan_revoke_limited", "Too many revoke requests.")
    return shift_rescans.revoke_arrangement(plan_id, user["id"])


@router.post("/assignments/{assignment_id}/start", response_model=ScanStartOut)
def start_scan(
    assignment_id: UUID,
    response: Response,
    data: ScanStartInput | None = None,
    key: Annotated[
        str | None, Header(alias="Idempotency-Key", min_length=1, max_length=96)
    ] = None,
    user=Depends(require(Role.ANALYST)),
):
    if not write_allowed(f"rescan-start:{user['id']}", 120):
        raise Problem(429, "rescan_start_limited", "Scan start rate limit reached.")
    idempotency_key = key or (data.idempotency_key if data is not None else None)
    result = shift_rescans.start_scan(assignment_id, user["id"], idempotency_key)
    response.status_code = 200 if result.get("reused") else 201
    return result


@router.get("/scan-starts/{start_id}", response_model=ScanStartOut)
def get_scan_start(start_id: UUID, _user=Depends(current_user)):
    return shift_rescans.get_scan_start(start_id)


@router.get("/shifts/{shift_id}", response_model=ShiftSummaryOut)
def get_shift(shift_id: str, _user=Depends(current_user)):
    return shift_rescans.shift_summary(shift_id)
