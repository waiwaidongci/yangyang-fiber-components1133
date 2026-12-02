"""Integration and concurrency tests for shift rescan persistence and races.

These run against the PostgreSQL pointed to by ``DATABASE_URL`` (default
``127.0.0.1:17735``, matching the compose mapping).  The module skips itself
when no database is reachable; the pure rule tests live in
``test_rescan_domain.py``.
"""
import threading
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from src.app import app
from src.database import migrate, pool
from src.errors import Problem
from src.models import shift_rescans as model
from src.schemas.shift_rescans import ArrangementCreate
from src.security import issue_token, password_digest
from src.services import shift_rescans


def _db_available() -> bool:
    try:
        pool.open(wait=True)
        with pool.connection() as conn:
            conn.execute("SELECT 1").fetchone()
        migrate()
        return True
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"[shift-rescan tests] PostgreSQL unavailable: {exc}")
        return False


pytestmark = pytest.mark.skipif(not _db_available(), reason="PostgreSQL not available")

TAG = uuid4().hex[:10]

BAGS = ["t1", "t2", "t3", "t4", "t5", "t6"]


def _vec(direction, magnitude):
    import numpy as np
    unit = np.asarray(direction, dtype=float)
    unit = unit / np.linalg.norm(unit)
    return [round(float(x), 6) for x in (unit * magnitude)]


# Run A grouping at tolerance 15: {t1,t2}, {t3(opposite)}, {t4,t5}, t6 zero.
RESIDUALS_A = {
    "t1": _vec([1, 0, 0, 0, 0], 10.0),
    "t2": _vec([0.985, 0.174, 0, 0, 0], 9.0),
    "t3": _vec([-1, 0, 0, 0, 0], 8.0),
    "t4": _vec([0, 0, 1, 0, 0], 7.0),
    "t5": _vec([0, 0.0998, 0.995, 0, 0], 6.0),
    "t6": [0.0, 0.0, 0.0, 0.0, 0.0],
}

# Run B (new unmixing result): t3's signed residual flipped to +x, so the new
# grouping is {t1,t2,t3}, {t4,t5}, t6 zero.
RESIDUALS_B = dict(RESIDUALS_A, t3=_vec([1, 0, 0, 0, 0], 8.0))


def _report(residuals):
    return {
        "dataset_sha256": "test-sha",
        "observations": len(BAGS),
        "metrics": {"relative_error": 0.05},
        "diagnostics": {"bands": ["nir_940", "nir_1050", "nir_1200", "nir_1450", "nir_1650"]},
        "handoff": {"eligible": True},
        "artifact": {
            "columns": ["id", "residual_vector", "residual_magnitude"],
            "records": [
                {
                    "id": bag,
                    "residual_vector": residuals[bag],
                    "residual_magnitude": round(sum(x * x for x in residuals[bag]) ** 0.5, 6),
                    "spectral_residual": round(sum(x * x for x in residuals[bag]) ** 0.5, 6),
                    "review": False,
                }
                for bag in BAGS
            ],
        },
    }


@pytest.fixture()
def stack():
    suffix = uuid4().hex[:8]
    user_id = uuid4()
    reader_id = uuid4()
    dataset_id = uuid4()
    run_a = uuid4()
    run_b = uuid4()
    username = f"rescan_tester_{TAG}_{suffix}"
    reader_name = f"rescan_reader_{TAG}_{suffix}"
    dataset_name = f"rescan-batch-{TAG}-{suffix}"
    with pool.connection() as conn:
        conn.execute(
            "INSERT INTO users(id, username, role, password_hash) VALUES (%s,%s,'analyst',%s)",
            (user_id, username, password_digest("Local-fiber-2026!")),
        )
        conn.execute(
            "INSERT INTO users(id, username, role, password_hash) VALUES (%s,%s,'reader',%s)",
            (reader_id, reader_name, password_digest("Local-fiber-2026!")),
        )
        conn.execute(
            "INSERT INTO datasets(id, name, checksum, rows, row_count, created_by) "
            "VALUES (%s,%s,%s,%s,%s,%s)",
            (dataset_id, dataset_name, "a" * 64,
             Jsonb([{"id": b} for b in BAGS]), len(BAGS), user_id),
        )
        for run_id, residuals in ((run_a, RESIDUALS_A), (run_b, RESIDUALS_B)):
            conn.execute(
                "INSERT INTO runs(id, dataset_id, created_by, state, parameters, report, finished_at) "
                "VALUES (%s,%s,%s,'succeeded',%s,%s,now())",
                (run_id, dataset_id, user_id,
                 Jsonb({"components": 2}), Jsonb(_report(residuals))),
            )
    stack = {
        "suffix": suffix, "user_id": user_id, "reader_id": reader_id,
        "dataset_id": dataset_id, "run_a": run_a, "run_b": run_b,
        "prefix": f"pytest-{TAG}-{suffix}",
    }
    yield stack
    with pool.connection() as conn:
        # Clean up every shift created under this fixture prefix.  The
        # assignments<->starts foreign keys form a cycle, so detach the
        # assignment side first.
        shift_ids = [row["shift_id"] for row in conn.execute(
            "SELECT shift_id FROM shift_rescan_shifts WHERE shift_id LIKE %s",
            (f"{stack['prefix']}-%",),
        ).fetchall()]
        for shift_id in shift_ids:
            conn.execute(
                "UPDATE shift_rescan_assignments SET scan_start_id=NULL WHERE shift_id=%s",
                (shift_id,),
            )
            conn.execute("DELETE FROM shift_scan_starts WHERE shift_id=%s", (shift_id,))
            conn.execute("DELETE FROM shift_rescan_assignments WHERE shift_id=%s", (shift_id,))
            conn.execute("DELETE FROM shift_rescan_plans WHERE shift_id=%s", (shift_id,))
            conn.execute("DELETE FROM shift_rescan_shifts WHERE shift_id=%s", (shift_id,))
        conn.execute("DELETE FROM audit_events WHERE actor_id IN (%s,%s)", (user_id, reader_id))
        conn.execute("DELETE FROM runs WHERE id IN (%s,%s)", (run_a, run_b))
        conn.execute("DELETE FROM datasets WHERE id=%s", (dataset_id,))
        conn.execute("DELETE FROM users WHERE id IN (%s,%s)", (user_id, reader_id))


def _create(stack, shift_name, run_key="run_a", quota=4, tolerance=15.0):
    return shift_rescans.create_arrangement(
        ArrangementCreate(
            shift_id=f"{stack['prefix']}-{shift_name}",
            run_id=stack[run_key],
            quota=quota,
            angle_tolerance_degrees=tolerance,
        ),
        stack["user_id"],
    )


def _assignment_by_bag(plan, bag_id):
    return next(a for a in plan["assignments"] if a["bag_id"] == bag_id)


# ---------------------------------------------------------------------------
# Lifecycle, quota accounting and idempotent retries
# ---------------------------------------------------------------------------

def test_plan_groups_and_selects(stack):
    plan = _create(stack, "life", quota=4)
    assert plan["version"] == 1
    assert plan["state"] == "active"
    assert plan["grouping"]["angle_tolerance_degrees"] == 15.0
    group_members = [set(g["members"]) for g in plan["grouping"]["groups"]]
    assert {"t1", "t2"} in group_members
    assert {"t3"} in group_members
    assert {"t4", "t5"} in group_members
    assert plan["grouping"]["zero_residual_bags"] == ["t6"]
    # Quota 4 with 3 groups: all groups covered; one extra strongest bag.
    assert plan["summary"]["groups_total"] == 3
    assert plan["summary"]["groups_covered"] == 3
    assert plan["quota_used"] == 0
    assert plan["quota_remaining"] == 4
    assert all(a["state"] == "planned" for a in plan["assignments"])
    selected_bags = {a["bag_id"] for a in plan["assignments"]}
    assert "t6" not in selected_bags  # zero residual never assigned
    assert len(plan["assignments"]) == 4


def test_start_consumes_quota_and_retry_is_idempotent(stack):
    plan = _create(stack, "start", quota=4)
    t3 = _assignment_by_bag(plan, "t3")
    t4 = _assignment_by_bag(plan, "t4")

    first = shift_rescans.start_scan(t3["id"], stack["user_id"], "key-t3-1")
    assert first["reused"] is False
    assert first["bag_id"] == "t3"
    assert first["original_group"]["group_id"] == t3["group_id"]
    t3_old_group = first["original_group"]["group"]
    assert t3_old_group["members"] == ["t3"]  # run A: t3 is its own group

    # Same Idempotency-Key replay returns the same ledger row, no extra quota.
    retry_key = shift_rescans.start_scan(t3["id"], stack["user_id"], "key-t3-1")
    assert retry_key["reused"] is True
    assert retry_key["id"] == first["id"]

    # Retry without a key against the now-started assignment is also idempotent.
    retry_assignment = shift_rescans.start_scan(t3["id"], stack["user_id"], None)
    assert retry_assignment["reused"] is True
    assert retry_assignment["id"] == first["id"]

    second = shift_rescans.start_scan(t4["id"], stack["user_id"], "key-t4-1")
    assert second["reused"] is False

    current = shift_rescans.current_arrangement(plan["shift_id"])
    assert current["quota_used"] == 2
    assert current["quota_remaining"] == 2
    t3_now = _assignment_by_bag(current, "t3")
    assert t3_now["state"] == "started"
    assert t3_now["scan_start_id"] == first["id"]
    # Readback embeds the original grouping captured at scan start.
    assert t3_now["original_group"]["group_id"] == "g2"
    assert t3_now["original_group"]["group"]["members"] == ["t3"]

    summary = shift_rescans.shift_summary(plan["shift_id"])
    assert summary["quota_used"] == 2
    assert summary["quota_remaining"] == 2
    assert summary["current_plan_id"] == plan["id"]

    fetched = shift_rescans.get_scan_start(first["id"])
    assert fetched["id"] == first["id"]


def test_concurrent_storm_charges_quota_once_per_bag(stack):
    # Run A has five non-zero residual bags; quota 5 assigns all of them.
    plan = _create(stack, "storm", quota=5)
    planned = [a for a in plan["assignments"] if a["state"] == "planned"]
    assert len(planned) == 5
    outcomes = []
    keys = {}
    barrier = threading.Barrier(5)

    def start_once(index, assignment):
        key = f"storm-key-{TAG}-{index}"
        keys[assignment["id"]] = key
        barrier.wait()
        try:
            out = shift_rescans.start_scan(assignment["id"], stack["user_id"], key)
            outcomes.append(("ok", out["reused"], out["id"]))
        except Problem as exc:
            outcomes.append((exc.code, exc.status, None))

    threads = [threading.Thread(target=start_once, args=(i, a)) for i, a in enumerate(planned)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
        if thread.is_alive():
            pytest.fail("storm thread did not finish")

    fresh = [o for o in outcomes if o[0] == "ok" and o[1] is False]
    assert len(fresh) == 5, outcomes
    start_ids = {o[2] for o in fresh}
    assert len(start_ids) == 5

    # Retry every confirmation with its original key: all replays, no new rows.
    replay_outcomes = []

    def retry(assignment):
        out = shift_rescans.start_scan(assignment["id"], stack["user_id"], keys[assignment["id"]])
        replay_outcomes.append((out["reused"], out["id"]))

    retry_threads = [threading.Thread(target=retry, args=(a,)) for a in planned]
    for thread in retry_threads:
        thread.start()
    for thread in retry_threads:
        thread.join(timeout=30)
    assert all(reused is True and sid in start_ids for reused, sid in replay_outcomes)

    current = shift_rescans.current_arrangement(plan["shift_id"])
    assert current["quota_used"] == 5
    assert current["quota_remaining"] == 0
    with pool.connection() as conn:
        ledger = model.list_starts(conn, plan["shift_id"])
    assert len(ledger) == 5
    assert len({row["bag_id"] for row in ledger}) == 5


def test_quota_guard_rejects_start_beyond_capacity(stack):
    plan = _create(stack, "capguard", quota=2)
    planned = [a for a in plan["assignments"] if a["state"] == "planned"]
    first, second = planned[0], planned[1]
    shift_rescans.start_scan(first["id"], stack["user_id"], "capguard-1")
    shift_rescans.start_scan(second["id"], stack["user_id"], "capguard-2")
    assert shift_rescans.shift_summary(plan["shift_id"])["quota_used"] == 2

    # A rogue extra assignment for the same full shift must be refused at the
    # quota gate instead of over-allocating the shift's finite slots.
    with pool.connection() as conn:
        extra = model.insert_assignment(
            conn,
            plan_id=plan["id"], shift_id=plan["shift_id"], bag_id="rogue-bag",
            group_id=None, magnitude=1.0, vector=[1, 0, 0, 0, 0],
            state="planned", carried=False, seq=99,
        )
    with pytest.raises(Problem) as excinfo:
        shift_rescans.start_scan(extra["id"], stack["user_id"], "capguard-extra")
    assert excinfo.value.code == "quota_exhausted"
    assert shift_rescans.shift_summary(plan["shift_id"])["quota_used"] == 2
    with pool.connection() as conn:
        assert model.start_by_bag(conn, plan["shift_id"], "rogue-bag") is None


# ---------------------------------------------------------------------------
# Recompute against a new unmixing result
# ---------------------------------------------------------------------------

def test_recompute_carries_started_and_uses_new_groups(stack):
    v1 = _create(stack, "recompute", run_key="run_a", quota=6)
    t3_v1 = _assignment_by_bag(v1, "t3")
    started = shift_rescans.start_scan(t3_v1["id"], stack["user_id"], "recompute-t3")
    assert started["reused"] is False
    old_group_id = started["original_group"]["group_id"]
    assert old_group_id == "g2"  # run A isolates opposite-sign t3

    v2 = _create(stack, "recompute", run_key="run_b", quota=6)
    assert v2["version"] == 2
    assert v2["state"] == "active"
    # New grouping merges flipped t3 into the t1/t2 group.
    new_group_members = [set(g["members"]) for g in v2["grouping"]["groups"]]
    assert {"t1", "t2", "t3"} in new_group_members
    assert v2["summary"]["committed_scans"] == 1
    assert v2["summary"]["groups_covered"] == 2  # {t1,t2,t3} covered by carried t3 + {t4,t5}
    assert v2["quota_used"] == 1
    assert v2["quota_remaining"] == 5

    t3_v2 = _assignment_by_bag(v2, "t3")
    assert t3_v2["state"] == "started"
    assert t3_v2["carried"] is True
    assert t3_v2["scan_start_id"] == started["id"]
    assert t3_v2["group_id"] == "g1"  # under the NEW grouping t3 joins g1
    # The original grouping at scan start is preserved verbatim on the ledger.
    assert t3_v2["original_group"]["group_id"] == old_group_id
    assert t3_v2["original_group"]["group"]["members"] == ["t3"]
    assert [g["members"] for g in t3_v2["original_group"]["groups"]] == [
        ["t1", "t2"], ["t3"], ["t4", "t5"],
    ]

    # The old version is superseded and its still-pending assignments revoked.
    old = shift_rescans.get_arrangement(v1["id"])
    assert old["state"] == "superseded"
    old_t1 = _assignment_by_bag(old, "t1")
    assert old_t1["state"] == "revoked"
    # The started t3 row in the old version remains started (confirmation kept).
    old_t3 = _assignment_by_bag(old, "t3")
    assert old_t3["state"] == "started"

    # Starting a revoked old assignment is rejected and charges nothing.
    with pytest.raises(Problem) as excinfo:
        shift_rescans.start_scan(old_t1["id"], stack["user_id"], "late-old-start")
    assert excinfo.value.code == "arrangement_withdrawn"
    assert shift_rescans.shift_summary(v2["shift_id"])["quota_used"] == 1

    # Starting the carried assignment of the new plan replays the same scan.
    replay = shift_rescans.start_scan(t3_v2["id"], stack["user_id"], None)
    assert replay["reused"] is True
    assert replay["id"] == started["id"]


def test_explicit_revoke_blocks_new_starts(stack):
    plan = _create(stack, "revoke", quota=4)
    target = next(a for a in plan["assignments"] if a["state"] == "planned")
    revoked = shift_rescans.revoke_arrangement(plan["id"], stack["user_id"])
    assert revoked["state"] == "withdrawn"
    with pytest.raises(Problem) as excinfo:
        shift_rescans.start_scan(target["id"], stack["user_id"], "after-revoke")
    assert excinfo.value.code == "arrangement_withdrawn"
    assert shift_rescans.shift_summary(plan["shift_id"])["quota_used"] == 0


# ---------------------------------------------------------------------------
# Concurrent reassignment vs scan start
# ---------------------------------------------------------------------------

def test_race_start_vs_recompute_invariants(stack):
    for round_index in range(6):
        shift_name = f"race-{round_index}"
        v1 = _create(stack, shift_name, run_key="run_a", quota=10)
        t2_assignment = _assignment_by_bag(v1, "t2")
        shift_id = v1["shift_id"]
        barrier = threading.Barrier(2)
        outcomes = []

        def do_start():
            barrier.wait()
            try:
                out = shift_rescans.start_scan(
                    t2_assignment["id"], stack["user_id"], f"race-key-{TAG}-{round_index}",
                )
                outcomes.append(("start-ok", out["id"], out["reused"]))
            except Problem as exc:
                outcomes.append(("start-problem", exc.code))
            except Exception as exc:  # pragma: no cover
                outcomes.append(("start-error", type(exc).__name__, str(exc)))

        def do_recompute():
            barrier.wait()
            try:
                new_plan = shift_rescans.create_arrangement(
                    ArrangementCreate(shift_id=shift_id, run_id=stack["run_b"], quota=10),
                    stack["user_id"],
                )
                outcomes.append(("plan-ok", new_plan["version"], new_plan["id"]))
            except Exception as exc:  # pragma: no cover
                outcomes.append(("plan-error", type(exc).__name__, str(exc)))

        threads = [threading.Thread(target=do_start), threading.Thread(target=do_recompute)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
            if thread.is_alive():
                pytest.fail("race thread did not finish")

        plan_outcomes = [o for o in outcomes if o[0] == "plan-ok"]
        start_outcomes = [o for o in outcomes if o[0].startswith("start")]
        assert len(plan_outcomes) == 1, outcomes
        assert len(start_outcomes) == 1, outcomes
        start_outcome = start_outcomes[0]

        current = shift_rescans.current_arrangement(shift_id)
        with pool.connection() as conn:
            ledger = model.list_starts(conn, shift_id)
        assert len(ledger) == current["quota_used"]

        if start_outcome[0] == "start-ok":
            # Start committed first: the scan is retained and carried into v2.
            assert start_outcome[2] is False
            assert len(ledger) == 1
            assert ledger[0]["bag_id"] == "t2"
            carried = _assignment_by_bag(current, "t2")
            assert carried["state"] == "started" and carried["carried"] is True
            assert current["version"] == 2
            # The confirmed start still references the arrangement under which
            # the station opened the scan (the original grouping snapshot).
            assert ledger[0]["plan_id"] == v1["id"]
        else:
            # Recompute committed first: the late start was rejected, no quota.
            assert start_outcome[1] == "arrangement_withdrawn"
            assert len(ledger) == 0
            assert current["version"] == 2
            assert _assignment_by_bag(current, "t2")["state"] == "planned"


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------

def test_http_api_full_flow(stack, monkeypatch):
    monkeypatch.setattr("src.routes.shift_rescans.write_allowed", lambda *a, **k: True)
    client = TestClient(app)
    token = issue_token(str(stack["user_id"]))
    reader_token = issue_token(str(stack["reader_id"]))
    auth = {"Authorization": f"Bearer {token}"}

    # Unauthenticated and wrong-role writes are rejected.
    assert client.get(f"/api/shift-rescans/plans/current?shift_id={stack['prefix']}-http").status_code == 401
    forbidden = client.post(
        "/api/shift-rescans/plans",
        json={"shift_id": f"{stack['prefix']}-http", "run_id": str(stack["run_a"]), "quota": 3},
        headers={"Authorization": f"Bearer {reader_token}"},
    )
    assert forbidden.status_code == 403

    created = client.post(
        "/api/shift-rescans/plans",
        json={"shift_id": f"{stack['prefix']}-http", "run_id": str(stack["run_a"]),
              "quota": 3, "angle_tolerance_degrees": 15},
        headers=auth,
    )
    assert created.status_code == 201, created.text
    plan = created.json()
    assert plan["version"] == 1
    assignment = next(a for a in plan["assignments"] if a["bag_id"] == "t3")

    started = client.post(
        f"/api/shift-rescans/assignments/{assignment['id']}/start",
        headers={**auth, "Idempotency-Key": "http-key-1"},
        json={},
    )
    assert started.status_code == 201, started.text
    start_body = started.json()
    assert start_body["reused"] is False

    retried = client.post(
        f"/api/shift-rescans/assignments/{assignment['id']}/start",
        headers={**auth, "Idempotency-Key": "http-key-1"},
        json={},
    )
    assert retried.status_code == 200
    assert retried.json()["id"] == start_body["id"]
    assert retried.json()["reused"] is True

    current = client.get(
        f"/api/shift-rescans/plans/current?shift_id={plan['shift_id']}", headers=auth,
    )
    assert current.status_code == 200
    assert current.json()["quota_used"] == 1

    fetched_start = client.get(
        f"/api/shift-rescans/scan-starts/{start_body['id']}", headers=auth,
    )
    assert fetched_start.status_code == 200
    assert fetched_start.json()["bag_id"] == "t3"

    summary = client.get(f"/api/shift-rescans/shifts/{plan['shift_id']}", headers=auth)
    assert summary.status_code == 200
    assert summary.json()["quota_remaining"] == 2

    got_plan = client.get(f"/api/shift-rescans/plans/{plan['id']}", headers=auth)
    assert got_plan.status_code == 200
    assert got_plan.json()["id"] == plan["id"]

    # Revoke over HTTP: the plan becomes withdrawn and its pending assignment
    # can no longer start (no quota charge).
    revoke_shift = f"{stack['prefix']}-http-revoke"
    revoked_create = client.post(
        "/api/shift-rescans/plans",
        json={"shift_id": revoke_shift, "run_id": str(stack["run_a"]), "quota": 2},
        headers=auth,
    )
    assert revoked_create.status_code == 201, revoked_create.text
    revoke_plan = revoked_create.json()
    revoke_target = next(a for a in revoke_plan["assignments"] if a["state"] == "planned")
    revoked_resp = client.post(f"/api/shift-rescans/plans/{revoke_plan['id']}/revoke", headers=auth)
    assert revoked_resp.status_code == 200
    assert revoked_resp.json()["state"] == "withdrawn"
    blocked_start = client.post(
        f"/api/shift-rescans/assignments/{revoke_target['id']}/start",
        headers={**auth, "Idempotency-Key": "http-revoke-start"}, json={},
    )
    assert blocked_start.status_code == 409
    assert blocked_start.json()["code"] == "arrangement_withdrawn"
    revoke_summary = client.get(f"/api/shift-rescans/shifts/{revoke_shift}", headers=auth).json()
    assert revoke_summary["quota_used"] == 0

    missing = client.get("/api/shift-rescans/plans/00000000-0000-0000-0000-000000000000", headers=auth)
    assert missing.status_code == 404

    # Workflow discovery advertises the rescan contract.
    workflow = client.get("/api/workflow")
    assert workflow.status_code == 200
    assert "shift_rescan" in workflow.json()
