"""Transactional orchestration for shift rescan arrangements.

Concurrency model
-----------------
Every arrangement (re)compute and every scan-start takes the shift row lock
first (``SELECT ... FOR UPDATE``).  The two operations are therefore
serialized per shift:

* a start that commits first inserts its ledger row and flips its assignment to
  ``started``; the following recompute sees the confirmed scan, carries the bag
  into the new arrangement and keeps deducting quota;
* a recompute/revoke that commits first marks the old plan superseded or
  withdrawn and revokes its pending assignments; a later start re-checks the
  plan state under the lock and fails with ``arrangement_withdrawn`` without
  inserting a ledger row;
* retries of a confirmed start (same idempotency key, same bag or an already
  started assignment) return the original ledger row and never consume quota
  twice.  The ``(shift_id, bag_id)`` and
  ``(shift_id, idempotency_key)`` unique indexes are the final backstop.
"""
import logging

import numpy as np
from psycopg.errors import UniqueViolation

from src.database import pool
from src.domain import rescan
from src.errors import Problem
from src.models import audit, runs as runs_model, shift_rescans as model
from src.schemas.shift_rescans import ArrangementCreate

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Response assembly
# ---------------------------------------------------------------------------

def _assignment_dict(row, original_group=None):
    return {
        "id": row["id"],
        "plan_id": row["plan_id"],
        "shift_id": row["shift_id"],
        "bag_id": row["bag_id"],
        "group_id": row["group_id"],
        "residual_magnitude": float(row["residual_magnitude"]),
        "residual_vector": row["residual_vector"] or [],
        "state": row["state"],
        "carried": bool(row["carried"]),
        "scan_start_id": row["scan_start_id"],
        "started_at": row["started_at"],
        "seq": row["seq"],
        "original_group": original_group,
    }


def _start_dict(row, reused=False):
    return {
        "id": row["id"],
        "shift_id": row["shift_id"],
        "assignment_id": row["assignment_id"],
        "plan_id": row["plan_id"],
        "bag_id": row["bag_id"],
        "idempotency_key": row["idempotency_key"],
        "original_group": row["original_group"],
        "residual_magnitude": float(row["residual_magnitude"]),
        "actor_id": row["actor_id"],
        "created_at": row["created_at"],
        "reused": reused,
    }


def _assemble_arrangement(conn, plan, shift=None):
    if shift is None:
        shift = model.get_shift(conn, plan["shift_id"])
    used = model.count_starts(conn, plan["shift_id"])
    start_rows = model.list_starts(conn, plan["shift_id"])
    starts_by_id = {row["id"]: row for row in start_rows}
    assignments = []
    for row in model.assignments_for_plan(conn, plan["id"]):
        original_group = None
        if row["scan_start_id"] is not None:
            start = starts_by_id.get(row["scan_start_id"])
            if start is not None:
                original_group = start["original_group"]
        assignments.append(_assignment_dict(row, original_group))
    return {
        "id": plan["id"],
        "shift_id": plan["shift_id"],
        "dataset_id": plan["dataset_id"],
        "run_id": plan["run_id"],
        "version": plan["version"],
        "state": plan["state"],
        "angle_tolerance_degrees": float(plan["angle_tolerance_degrees"]),
        "quota": plan["quota"],
        "grouping": plan["grouping"],
        "summary": plan["summary"],
        "assignments": assignments,
        "quota_used": used,
        "quota_remaining": max(0, int(plan["quota"]) - used),
        "created_at": plan["created_at"],
        "superseded_at": plan["superseded_at"],
    }


# ---------------------------------------------------------------------------
# Arrangement creation / recomputation
# ---------------------------------------------------------------------------

def create_arrangement(data: ArrangementCreate, actor_id):
    try:
        with pool.connection() as conn:
            run = runs_model.retrieve(conn, data.run_id)
            if run is None:
                raise Problem(404, "run_missing", "Unmixing run was not found.")
            if run["state"] != "succeeded" or run["report"] is None:
                raise Problem(409, "run_not_ready", "A successful unmixing run is required.")
            report = run["report"]
            try:
                residuals = rescan.residual_map_from_report(report)
                bag_ids = [record["id"] for record in report["artifact"]["records"]]
            except (KeyError, ValueError, TypeError) as error:
                raise Problem(422, "residuals_unavailable", str(error)) from None
            missing = [bag_id for bag_id in bag_ids if bag_id not in residuals]
            if missing:
                raise Problem(422, "residuals_missing",
                               f"Run report lacks signed residuals for {len(missing)} bags.")
            if len(set(bag_ids)) != len(bag_ids):
                raise Problem(422, "invalid_observations", "Observation IDs must be unique.")

            magnitudes = {
                bag_id: float(np.linalg.norm(np.asarray(residuals[bag_id], dtype=float)))
                for bag_id in bag_ids
            }

            # Lock the shift row first so this recompute serializes with starts.
            shift = model.get_shift(conn, data.shift_id, lock=True)
            if shift is None:
                shift = model.insert_shift(
                    conn, data.shift_id, run["dataset_id"], data.quota,
                    data.angle_tolerance_degrees, actor_id,
                )
            else:
                if shift["dataset_id"] != run["dataset_id"]:
                    raise Problem(409, "shift_batch_conflict",
                                   "Shift is already bound to a different observation batch.")
                shift = model.update_shift_config(
                    conn, data.shift_id, run["dataset_id"], data.quota,
                    data.angle_tolerance_degrees,
                )

            starts = model.list_starts(conn, data.shift_id)
            committed_bags = [start["bag_id"] for start in starts]

            grouping = rescan.group_bags(
                bag_ids, residuals, data.angle_tolerance_degrees,
            )
            selection = rescan.optimize_selection(
                grouping, magnitudes, data.quota, committed_bags,
            )

            latest = model.latest_plan(conn, data.shift_id)
            version = int(latest["version"]) + 1 if latest is not None else 1

            old_active = model.active_plan_for_update(conn, data.shift_id)
            if old_active is not None:
                model.supersede_plan(conn, old_active["id"])
                model.revoke_pending_assignments(conn, old_active["id"])

            plan = model.insert_plan(
                conn,
                shift_id=data.shift_id,
                dataset_id=run["dataset_id"],
                run_id=run["id"],
                version=version,
                tolerance=data.angle_tolerance_degrees,
                quota=data.quota,
                grouping=grouping.to_snapshot(),
                summary=selection.to_summary(),
                actor_id=actor_id,
            )

            seq = 0
            # Already-confirmed scans are carried into the new arrangement as
            # started assignments; they keep their quota consumption.
            for start in starts:
                bag_id = start["bag_id"]
                model.insert_assignment(
                    conn,
                    plan_id=plan["id"],
                    shift_id=data.shift_id,
                    bag_id=bag_id,
                    group_id=grouping.group_for(bag_id),
                    magnitude=magnitudes.get(bag_id, 0.0),
                    vector=residuals.get(bag_id, [0.0] * len(rescan.BANDS)),
                    state="started",
                    carried=True,
                    seq=seq,
                    scan_start_id=start["id"],
                    started_at=start["created_at"],
                )
                seq += 1

            for bag_id in selection.selected_bags:
                model.insert_assignment(
                    conn,
                    plan_id=plan["id"],
                    shift_id=data.shift_id,
                    bag_id=bag_id,
                    group_id=grouping.group_for(bag_id),
                    magnitude=magnitudes[bag_id],
                    vector=residuals[bag_id],
                    state="planned",
                    carried=False,
                    seq=seq,
                )
                seq += 1

            audit.record(
                conn, actor_id,
                "rescan.arrangement_created" if version == 1 else "rescan.arrangement_recomputed",
                plan["id"],
                {
                    "shift_id": data.shift_id,
                    "run_id": str(run["id"]),
                    "version": version,
                    "quota": data.quota,
                    "committed_scans": len(starts),
                    "new_assignments": len(selection.selected_bags),
                    "groups_total": selection.group_count,
                    "groups_covered": selection.covered_group_count,
                },
            )
            return _assemble_arrangement(conn, plan, shift)
    except UniqueViolation:
        # Concurrent creation for the same shift/version is impossible through
        # the shift lock; a unique violation here indicates a raced retry.
        logger.exception("Unique violation while creating arrangement %s", data.shift_id)
        raise Problem(409, "arrangement_conflict", "An arrangement for this shift already exists.") from None


def current_arrangement(shift_id):
    with pool.connection() as conn:
        shift = model.get_shift(conn, shift_id)
        if shift is None:
            raise Problem(404, "shift_missing", "The shift has no rescan arrangement.")
        plan = model.latest_plan(conn, shift_id)
        if plan is None:
            raise Problem(404, "arrangement_missing", "The shift has no rescan arrangement.")
        return _assemble_arrangement(conn, plan, shift)


def get_arrangement(plan_id):
    with pool.connection() as conn:
        plan = model.plan_by_id(conn, plan_id)
        if plan is None:
            raise Problem(404, "arrangement_missing", "Rescan arrangement was not found.")
        return _assemble_arrangement(conn, plan)


def revoke_arrangement(plan_id, actor_id):
    with pool.connection() as conn:
        plan = model.plan_by_id(conn, plan_id)
        if plan is None:
            raise Problem(404, "arrangement_missing", "Rescan arrangement was not found.")
        # Acquire the shift lock first so revoke serializes with starts and
        # recomputes in the same global lock order (shift -> plan -> rows).
        model.get_shift(conn, plan["shift_id"], lock=True)
        plan = model.plan_by_id(conn, plan_id, lock=True)
        if plan["state"] == "active":
            withdrawn = model.withdraw_active_plan(conn, plan_id)
            model.revoke_pending_assignments(conn, plan_id)
            audit.record(
                conn, actor_id, "rescan.arrangement_revoked", plan_id,
                {"shift_id": plan["shift_id"], "version": plan["version"]},
            )
            plan = withdrawn or plan
        return _assemble_arrangement(conn, plan)


def shift_summary(shift_id):
    with pool.connection() as conn:
        shift = model.get_shift(conn, shift_id)
        if shift is None:
            raise Problem(404, "shift_missing", "The shift has no rescan arrangement.")
        used = model.count_starts(conn, shift_id)
        latest = model.latest_plan(conn, shift_id)
        current = latest
        return {
            "shift_id": shift["shift_id"],
            "dataset_id": shift["dataset_id"],
            "quota": shift["quota"],
            "angle_tolerance_degrees": float(shift["angle_tolerance_degrees"]),
            "quota_used": used,
            "quota_remaining": max(0, int(shift["quota"]) - used),
            "current_plan_id": current["id"] if current else None,
            "current_version": int(current["version"]) if current else None,
            "current_state": current["state"] if current else None,
            "created_at": shift["created_at"],
            "updated_at": shift["updated_at"],
        }


# ---------------------------------------------------------------------------
# Scan start (confirmation) with idempotency and race safety
# ---------------------------------------------------------------------------

def start_scan(assignment_id, actor_id, idempotency_key):
    try:
        return _start_scan_transaction(assignment_id, actor_id, idempotency_key)
    except UniqueViolation:
        logger.warning("Concurrent scan start hit a unique constraint for assignment %s", assignment_id)
        return _replay_conflicting_start(assignment_id, idempotency_key)


def _replay_conflicting_start(assignment_id, idempotency_key):
    with pool.connection() as conn:
        assignment = model.assignment_by_id(conn, assignment_id)
        existing = None
        if assignment is not None:
            existing = model.start_by_bag(conn, assignment["shift_id"], assignment["bag_id"])
        if existing is None and idempotency_key is not None and assignment is not None:
            existing = model.start_by_key(conn, assignment["shift_id"], idempotency_key)
        if existing is None:
            existing = model.start_for_assignment(conn, assignment_id)
        if existing is None:
            raise Problem(409, "scan_start_conflict", "Scan start could not be confirmed.")
        return _start_dict(existing, reused=True)


def _start_scan_transaction(assignment_id, actor_id, idempotency_key):
    with pool.connection() as conn:
        # Unlocked lookup only to learn the shift; all locks follow in order.
        assignment = model.assignment_by_id(conn, assignment_id)
        if assignment is None:
            raise Problem(404, "assignment_missing", "Rescan assignment was not found.")
        shift_id = assignment["shift_id"]

        model.get_shift(conn, shift_id, lock=True)
        plan = model.plan_by_id(conn, assignment["plan_id"], lock=True)
        assignment = model.assignment_by_id(conn, assignment_id, lock=True)
        if plan is None:
            raise Problem(404, "arrangement_missing", "The arrangement for this assignment was not found.")

        # Idempotent replay by client key.
        if idempotency_key is not None:
            prior = model.start_by_key(conn, shift_id, idempotency_key)
            if prior is not None:
                return _start_dict(prior, reused=True)

        # Retry of an already confirmed assignment (including a carried row in
        # a newer arrangement) returns the original ledger entry.
        if assignment["state"] == "started" and assignment["scan_start_id"] is not None:
            prior = model.start_by_id(conn, assignment["scan_start_id"])
            if prior is not None:
                return _start_dict(prior, reused=True)

        prior = model.start_by_bag(conn, shift_id, assignment["bag_id"])
        if prior is not None:
            return _start_dict(prior, reused=True)

        # A withdrawn/superseded arrangement or revoked assignment cannot start.
        if plan["state"] != "active" or assignment["state"] == "revoked":
            raise Problem(
                409, "arrangement_withdrawn",
                "该安排已撤销或已被新安排取代，不能开扫；请回读当班最新安排。",
            )
        if assignment["state"] != "planned":
            raise Problem(409, "assignment_state_conflict",
                           f"Assignment is {assignment['state']} and cannot be started.")

        used = model.count_starts(conn, shift_id)
        if used >= int(plan["quota"]):
            raise Problem(409, "quota_exhausted",
                           "This shift's rescan quota is fully committed.")

        grouping = plan["grouping"]
        group_snapshot = None
        if assignment["group_id"]:
            group_snapshot = next(
                (group for group in grouping.get("groups", [])
                 if group.get("id") == assignment["group_id"]),
                None,
            )
        # Faithful snapshot of the original grouping at the moment of start.
        original_group = {
            "plan_id": str(plan["id"]),
            "run_id": str(plan["run_id"]),
            "version": plan["version"],
            "angle_tolerance_degrees": float(plan["angle_tolerance_degrees"]),
            "group_id": assignment["group_id"],
            "group": group_snapshot,
            "groups": grouping.get("groups", []),
            "zero_residual_bags": grouping.get("zero_residual_bags", []),
        }

        start = model.insert_start(
            conn,
            shift_id=shift_id,
            assignment_id=assignment["id"],
            plan_id=plan["id"],
            bag_id=assignment["bag_id"],
            idempotency_key=idempotency_key,
            original_group=original_group,
            magnitude=float(assignment["residual_magnitude"]),
            actor_id=actor_id,
        )
        model.mark_assignment_started(conn, assignment["id"], start["id"])
        audit.record(
            conn, actor_id, "rescan.scan_started", start["id"],
            {
                "shift_id": shift_id,
                "plan_id": str(plan["id"]),
                "assignment_id": str(assignment["id"]),
                "bag_id": assignment["bag_id"],
                "group_id": assignment["group_id"],
                "idempotency_key": idempotency_key,
            },
        )
        return _start_dict(start, reused=False)


def get_scan_start(start_id):
    with pool.connection() as conn:
        start = model.start_by_id(conn, start_id)
    if start is None:
        raise Problem(404, "scan_start_missing", "Scan start record was not found.")
    return _start_dict(start, reused=False)
