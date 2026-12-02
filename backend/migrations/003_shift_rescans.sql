-- Shift rescan planning: quota-bearing shift arrangements, versioned plans,
-- bag assignments and the idempotent scan-start ledger.

CREATE TABLE shift_rescan_shifts (
    shift_id text PRIMARY KEY CHECK (char_length(shift_id) BETWEEN 1 AND 64),
    dataset_id uuid NOT NULL REFERENCES datasets(id),
    quota integer NOT NULL CHECK (quota BETWEEN 1 AND 10000),
    angle_tolerance_degrees double precision NOT NULL DEFAULT 15.0
        CHECK (angle_tolerance_degrees >= 0 AND angle_tolerance_degrees <= 180),
    created_by uuid REFERENCES users(id),
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE shift_rescan_plans (
    id uuid PRIMARY KEY,
    shift_id text NOT NULL REFERENCES shift_rescan_shifts(shift_id),
    dataset_id uuid NOT NULL REFERENCES datasets(id),
    run_id uuid NOT NULL REFERENCES runs(id),
    version integer NOT NULL CHECK (version >= 1),
    state text NOT NULL DEFAULT 'active'
        CHECK (state IN ('active', 'superseded', 'withdrawn')),
    angle_tolerance_degrees double precision NOT NULL,
    quota integer NOT NULL CHECK (quota >= 1),
    grouping jsonb NOT NULL CHECK (jsonb_typeof(grouping) = 'object'),
    summary jsonb NOT NULL CHECK (jsonb_typeof(summary) = 'object'),
    created_by uuid REFERENCES users(id),
    created_at timestamptz NOT NULL DEFAULT now(),
    superseded_at timestamptz,
    UNIQUE (shift_id, version)
);

-- At most one live arrangement version per shift.
CREATE UNIQUE INDEX shift_rescan_plans_active
    ON shift_rescan_plans(shift_id) WHERE state = 'active';
CREATE INDEX shift_rescan_plans_recent
    ON shift_rescan_plans(shift_id, version DESC);
CREATE INDEX shift_rescan_plans_run ON shift_rescan_plans(run_id);

CREATE TABLE shift_rescan_assignments (
    id uuid PRIMARY KEY,
    plan_id uuid NOT NULL REFERENCES shift_rescan_plans(id),
    shift_id text NOT NULL REFERENCES shift_rescan_shifts(shift_id),
    bag_id text NOT NULL CHECK (char_length(bag_id) BETWEEN 1 AND 48),
    group_id text,
    residual_magnitude double precision NOT NULL DEFAULT 0 CHECK (residual_magnitude >= 0),
    residual_vector jsonb NOT NULL DEFAULT '[]'::jsonb
        CHECK (jsonb_typeof(residual_vector) = 'array'),
    state text NOT NULL DEFAULT 'planned'
        CHECK (state IN ('planned', 'started', 'revoked')),
    carried boolean NOT NULL DEFAULT false,
    seq integer NOT NULL DEFAULT 0,
    scan_start_id uuid,
    started_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (plan_id, bag_id)
);

CREATE INDEX shift_rescan_assignments_plan ON shift_rescan_assignments(plan_id);
CREATE INDEX shift_rescan_assignments_shift_state
    ON shift_rescan_assignments(shift_id, state);
CREATE INDEX shift_rescan_assignments_bag ON shift_rescan_assignments(shift_id, bag_id);

CREATE TABLE shift_scan_starts (
    id uuid PRIMARY KEY,
    shift_id text NOT NULL REFERENCES shift_rescan_shifts(shift_id),
    assignment_id uuid NOT NULL REFERENCES shift_rescan_assignments(id),
    plan_id uuid NOT NULL REFERENCES shift_rescan_plans(id),
    bag_id text NOT NULL CHECK (char_length(bag_id) BETWEEN 1 AND 48),
    idempotency_key text CHECK (idempotency_key IS NULL OR char_length(idempotency_key) BETWEEN 1 AND 96),
    original_group jsonb NOT NULL CHECK (jsonb_typeof(original_group) = 'object'),
    residual_magnitude double precision NOT NULL DEFAULT 0 CHECK (residual_magnitude >= 0),
    actor_id uuid REFERENCES users(id),
    created_at timestamptz NOT NULL DEFAULT now()
);

-- One confirmed scan per bag per shift: a retry can never charge quota twice.
CREATE UNIQUE INDEX shift_scan_starts_bag ON shift_scan_starts(shift_id, bag_id);
-- Idempotency-Key replay (NULL keys are distinct and do not conflict).
CREATE UNIQUE INDEX shift_scan_starts_key
    ON shift_scan_starts(shift_id, idempotency_key)
    WHERE idempotency_key IS NOT NULL;
CREATE INDEX shift_scan_starts_shift ON shift_scan_starts(shift_id, created_at, id);
CREATE INDEX shift_scan_starts_assignment ON shift_scan_starts(assignment_id);

ALTER TABLE shift_rescan_assignments
    ADD CONSTRAINT shift_rescan_assignments_scan_start_fk
    FOREIGN KEY (scan_start_id) REFERENCES shift_scan_starts(id);
