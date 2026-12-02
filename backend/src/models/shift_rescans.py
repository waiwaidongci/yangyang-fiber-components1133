"""SQL access for shift rescan arrangements and the scan-start ledger.

Lock ordering inside transactions is always: shift row -> plan row ->
assignment row.  The start path takes the shift lock before checking the
arrangement state, which serializes it against recomputation/revocation and
makes the "first confirmed wins" race deterministic.
"""
from uuid import uuid4

from psycopg.types.json import Jsonb


# ---------------------------------------------------------------------------
# Shifts
# ---------------------------------------------------------------------------

def get_shift(conn, shift_id, lock=False):
    statement = "SELECT * FROM shift_rescan_shifts WHERE shift_id = %s"
    if lock:
        statement += " FOR UPDATE"
    return conn.execute(statement, (shift_id,)).fetchone()


def insert_shift(conn, shift_id, dataset_id, quota, tolerance, actor_id):
    return conn.execute(
        """INSERT INTO shift_rescan_shifts
               (shift_id, dataset_id, quota, angle_tolerance_degrees, created_by)
           VALUES (%s, %s, %s, %s, %s)
           RETURNING *""",
        (shift_id, dataset_id, quota, tolerance, actor_id),
    ).fetchone()


def update_shift_config(conn, shift_id, dataset_id, quota, tolerance):
    return conn.execute(
        """UPDATE shift_rescan_shifts
              SET dataset_id = %s, quota = %s, angle_tolerance_degrees = %s,
                  updated_at = now()
            WHERE shift_id = %s
           RETURNING *""",
        (dataset_id, quota, tolerance, shift_id),
    ).fetchone()


def count_starts(conn, shift_id):
    return conn.execute(
        "SELECT count(*) AS n FROM shift_scan_starts WHERE shift_id = %s",
        (shift_id,),
    ).fetchone()["n"]


# ---------------------------------------------------------------------------
# Arrangement plan versions
# ---------------------------------------------------------------------------

def latest_plan(conn, shift_id):
    return conn.execute(
        "SELECT * FROM shift_rescan_plans WHERE shift_id = %s ORDER BY version DESC LIMIT 1",
        (shift_id,),
    ).fetchone()


def active_plan_for_update(conn, shift_id):
    return conn.execute(
        """SELECT * FROM shift_rescan_plans
            WHERE shift_id = %s AND state = 'active'
            ORDER BY version DESC FOR UPDATE""",
        (shift_id,),
    ).fetchone()


def plan_by_id(conn, plan_id, lock=False):
    statement = "SELECT * FROM shift_rescan_plans WHERE id = %s"
    if lock:
        statement += " FOR UPDATE"
    return conn.execute(statement, (plan_id,)).fetchone()


def insert_plan(conn, *, shift_id, dataset_id, run_id, version, tolerance, quota,
                grouping, summary, actor_id):
    return conn.execute(
        """INSERT INTO shift_rescan_plans
               (id, shift_id, dataset_id, run_id, version, state,
                angle_tolerance_degrees, quota, grouping, summary, created_by)
           VALUES (%s, %s, %s, %s, %s, 'active', %s, %s, %s, %s, %s)
           RETURNING *""",
        (uuid4(), shift_id, dataset_id, run_id, version, tolerance, quota,
         Jsonb(grouping), Jsonb(summary), actor_id),
    ).fetchone()


def supersede_plan(conn, plan_id):
    conn.execute(
        """UPDATE shift_rescan_plans
              SET state = 'superseded', superseded_at = now()
            WHERE id = %s AND state = 'active'""",
        (plan_id,),
    )


def withdraw_active_plan(conn, plan_id):
    return conn.execute(
        """UPDATE shift_rescan_plans
              SET state = 'withdrawn', superseded_at = now()
            WHERE id = %s AND state = 'active'
           RETURNING *""",
        (plan_id,),
    ).fetchone()


# ---------------------------------------------------------------------------
# Assignments
# ---------------------------------------------------------------------------

def insert_assignment(conn, *, plan_id, shift_id, bag_id, group_id, magnitude,
                      vector, state, carried, seq, scan_start_id=None, started_at=None):
    return conn.execute(
        """INSERT INTO shift_rescan_assignments
               (id, plan_id, shift_id, bag_id, group_id, residual_magnitude,
                residual_vector, state, carried, seq, scan_start_id, started_at)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
           RETURNING *""",
        (uuid4(), plan_id, shift_id, bag_id, group_id, magnitude, Jsonb(vector),
         state, carried, seq, scan_start_id, started_at),
    ).fetchone()


def assignments_for_plan(conn, plan_id):
    return conn.execute(
        "SELECT * FROM shift_rescan_assignments WHERE plan_id = %s ORDER BY seq, created_at, id",
        (plan_id,),
    ).fetchall()


def assignment_by_id(conn, assignment_id, lock=False):
    statement = "SELECT * FROM shift_rescan_assignments WHERE id = %s"
    if lock:
        statement += " FOR UPDATE"
    return conn.execute(statement, (assignment_id,)).fetchone()


def revoke_pending_assignments(conn, plan_id):
    conn.execute(
        "UPDATE shift_rescan_assignments SET state = 'revoked' "
        "WHERE plan_id = %s AND state = 'planned'",
        (plan_id,),
    )


def mark_assignment_started(conn, assignment_id, start_id):
    conn.execute(
        "UPDATE shift_rescan_assignments SET state = 'started', "
        "scan_start_id = %s, started_at = now() WHERE id = %s",
        (start_id, assignment_id),
    )


# ---------------------------------------------------------------------------
# Scan-start ledger
# ---------------------------------------------------------------------------

def list_starts(conn, shift_id):
    return conn.execute(
        "SELECT * FROM shift_scan_starts WHERE shift_id = %s ORDER BY created_at, id",
        (shift_id,),
    ).fetchall()


def start_by_id(conn, start_id):
    return conn.execute(
        "SELECT * FROM shift_scan_starts WHERE id = %s", (start_id,),
    ).fetchone()


def start_by_key(conn, shift_id, idempotency_key):
    if idempotency_key is None:
        return None
    return conn.execute(
        "SELECT * FROM shift_scan_starts WHERE shift_id = %s AND idempotency_key = %s",
        (shift_id, idempotency_key),
    ).fetchone()


def start_by_bag(conn, shift_id, bag_id):
    return conn.execute(
        "SELECT * FROM shift_scan_starts WHERE shift_id = %s AND bag_id = %s",
        (shift_id, bag_id),
    ).fetchone()


def start_for_assignment(conn, assignment_id):
    return conn.execute(
        "SELECT * FROM shift_scan_starts WHERE assignment_id = %s ORDER BY created_at LIMIT 1",
        (assignment_id,),
    ).fetchone()


def insert_start(conn, *, shift_id, assignment_id, plan_id, bag_id,
                 idempotency_key, original_group, magnitude, actor_id):
    return conn.execute(
        """INSERT INTO shift_scan_starts
               (id, shift_id, assignment_id, plan_id, bag_id, idempotency_key,
                original_group, residual_magnitude, actor_id)
           VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
           RETURNING *""",
        (uuid4(), shift_id, assignment_id, plan_id, bag_id, idempotency_key,
         Jsonb(original_group), magnitude, actor_id),
    ).fetchone()
