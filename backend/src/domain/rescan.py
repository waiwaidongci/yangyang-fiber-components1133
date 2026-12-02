"""Shift rescan planning for the paper-fiber unmixing line.

The shift has a finite quota of re-scan slots for bags of one batch.  The
planner works from the *signed* per-band unmixing residual vectors
``observed - reconstructed`` of the newest unmixing result:

1. Each bag with a non-zero residual gets a signed direction (its residual
   vector normalized to unit length; signs across bands are preserved).
2. Two bags are linked when the angle between their directions is within the
   agreed tolerance.  Linked bags are connected into groups (connected
   components of the threshold graph, so links may chain transitively).
3. Under the shift quota the planner first maximizes the number of groups
   covered by selected bags; among all coverage-maximal plans it maximizes
   the sum of residual magnitudes of the selected bags.
4. Recomputing against a new unmixing result re-runs steps 1-3 under the new
   groups.  Bags whose scans already started are fixed: they keep running and
   keep consuming quota.  Coverage is counted under the new groups, and bags
   without a residual (zero vector) never cover a group.

The module is deliberately framework-free (numpy only) so the grouping and
selection rules can be exercised directly by tests.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from src.domain.algorithm import BANDS

METHOD = "signed_residual_direction_connected_components"
DEFAULT_ANGLE_TOLERANCE_DEGREES = 15.0
ZERO_NORM_EPS = 1e-12
ANGLE_EPS_DEGREES = 1e-9

#: JSON / API resource paths for the shift rescan workflow.
CONTRACT = {
    "resource": "shift-rescans",
    "paths": {
        "create_arrangement": "POST /api/shift-rescans/plans",
        "current_arrangement": "GET /api/shift-rescans/plans/current?shift_id=",
        "arrangement": "GET /api/shift-rescans/plans/{plan_id}",
        "revoke_arrangement": "POST /api/shift-rescans/plans/{plan_id}/revoke",
        "start_scan": "POST /api/shift-rescans/assignments/{assignment_id}/start",
        "scan_start": "GET /api/shift-rescans/scan-starts/{start_id}",
        "shift": "GET /api/shift-rescans/shifts/{shift_id}",
    },
    "grouping_rule": "signed per-band residual direction; pairwise angle <= tolerance links bags; connected components are groups",
    "selection_rule": "maximize covered groups first, then maximize sum of selected residual magnitudes",
    "rescan_quota_rule": "confirmed scan starts consume the shift quota permanently; retries are idempotent",
}


def round6(value: float) -> float:
    return round(float(value), 6)


def residual_vector_from_record(record: Mapping[str, object]) -> list[float] | None:
    """Extract the signed five-band residual vector from a run artifact row."""
    vector = record.get("residual_vector")
    if vector is None:
        return None
    values = [float(component) for component in vector]
    if len(values) != len(BANDS):
        raise ValueError("residual_vector must contain one signed value per band.")
    return values


def residual_map_from_report(report: Mapping[str, object]) -> dict[str, list[float]]:
    """Collect ``bag_id -> signed residual vector`` from a succeeded run report."""
    artifact = report.get("artifact") if isinstance(report, Mapping) else None
    records = artifact.get("records") if isinstance(artifact, Mapping) else None
    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise ValueError("Run report has no artifact records with residuals.")
    residuals: dict[str, list[float]] = {}
    for record in records:
        if not isinstance(record, Mapping):
            continue
        bag_id = record.get("id")
        vector = residual_vector_from_record(record)
        if isinstance(bag_id, str) and vector is not None:
            residuals[bag_id] = vector
    return residuals


def direction_of(vector: Sequence[float]) -> np.ndarray | None:
    """Unit signed direction of a residual vector, or ``None`` for zero residual."""
    array = np.asarray(vector, dtype=float)
    if array.shape != (len(BANDS),):
        raise ValueError(f"Residual vector must have {len(BANDS)} bands.")
    if not np.all(np.isfinite(array)):
        raise ValueError("Residual vectors must be finite.")
    norm = float(np.linalg.norm(array))
    if norm <= ZERO_NORM_EPS:
        return None
    return array / norm


def angle_degrees(left: np.ndarray, right: np.ndarray) -> float:
    """Included angle in degrees between two unit signed directions."""
    cosine = float(np.clip(np.dot(left, right), -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def pairwise_angles_deg(directions: np.ndarray, block: int = 256) -> np.ndarray:
    """Symmetric angle matrix (degrees) for rows of unit directions, chunked."""
    count = directions.shape[0]
    angles = np.empty((count, count), dtype=float)
    for start in range(0, count, block):
        end = min(start + block, count)
        cosine = np.clip(directions[start:end] @ directions.T, -1.0, 1.0)
        angles[start:end, :] = np.degrees(np.arccos(cosine))
    return angles


class _UnionFind:
    __slots__ = ("parent", "size")

    def __init__(self, count: int) -> None:
        self.parent = list(range(count))
        self.size = [1] * count

    def find(self, index: int) -> int:
        parent = self.parent
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(self, left: int, right: int) -> None:
        root_left = self.find(left)
        root_right = self.find(right)
        if root_left == root_right:
            return
        if self.size[root_left] < self.size[root_right]:
            root_left, root_right = root_right, root_left
        self.parent[root_right] = root_left
        self.size[root_left] += self.size[root_right]


@dataclass(frozen=True)
class Group:
    id: str
    members: tuple[str, ...]
    direction: tuple[float, ...]
    max_magnitude_bag: str

    def to_snapshot(self) -> dict[str, object]:
        return {
            "id": self.id,
            "members": list(self.members),
            "size": len(self.members),
            "direction": list(self.direction),
            "max_magnitude_bag": self.max_magnitude_bag,
        }


@dataclass(frozen=True)
class Grouping:
    tolerance_degrees: float
    groups: tuple[Group, ...]
    zero_residual_bags: tuple[str, ...]
    bag_group: Mapping[str, str] = field(default_factory=dict)

    def group_for(self, bag_id: str) -> str | None:
        return self.bag_group.get(bag_id)

    def group_snapshot(self, group_id: str) -> dict[str, object] | None:
        for group in self.groups:
            if group.id == group_id:
                return group.to_snapshot()
        return None

    def to_snapshot(self) -> dict[str, object]:
        return {
            "method": METHOD,
            "bands": list(BANDS),
            "angle_tolerance_degrees": round6(self.tolerance_degrees),
            "angle_rule": "angle_between_signed_directions_degrees <= tolerance",
            "groups": [group.to_snapshot() for group in self.groups],
            "zero_residual_bags": list(self.zero_residual_bags),
        }


def group_bags(
    bag_ids: Sequence[str],
    residuals: Mapping[str, Sequence[float]],
    angle_tolerance_degrees: float = DEFAULT_ANGLE_TOLERANCE_DEGREES,
) -> Grouping:
    """Group bags by signed residual direction with the agreed angle tolerance.

    ``bag_ids`` fixes the deterministic input order; every id must have a
    residual entry (use an all-zero vector for a bag without residual).  Bags
    whose vector is zero are reported in ``zero_residual_bags`` and do not
    participate in any group.
    """
    tolerance = float(angle_tolerance_degrees)
    if not math.isfinite(tolerance) or tolerance < 0.0 or tolerance > 180.0:
        raise ValueError("angle_tolerance_degrees must be within [0, 180].")

    magnitudes: dict[str, float] = {}
    directions: dict[str, np.ndarray] = {}
    zero_bags: list[str] = []
    for bag_id in bag_ids:
        if bag_id not in residuals:
            raise ValueError(f"Missing residual vector for bag {bag_id!r}.")
        vector = np.asarray(residuals[bag_id], dtype=float)
        if vector.shape != (len(BANDS),) or not np.all(np.isfinite(vector)):
            raise ValueError(f"Residual vector for bag {bag_id!r} is invalid.")
        magnitude = float(np.linalg.norm(vector))
        magnitudes[bag_id] = magnitude
        direction = direction_of(vector)
        if direction is None:
            zero_bags.append(bag_id)
        else:
            directions[bag_id] = direction

    active_ids = [bag_id for bag_id in bag_ids if bag_id in directions]
    if active_ids:
        matrix = np.vstack([directions[bag_id] for bag_id in active_ids])
        angles = pairwise_angles_deg(matrix)
        dsu = _UnionFind(len(active_ids))
        limit = tolerance + ANGLE_EPS_DEGREES
        for i in range(len(active_ids)):
            for j in range(i + 1, len(active_ids)):
                if angles[i, j] <= limit:
                    dsu.union(i, j)
        roots: dict[int, list[str]] = {}
        for index, bag_id in enumerate(active_ids):
            roots.setdefault(dsu.find(index), []).append(bag_id)
        # Order groups by the first appearance of their members in input order.
        ordered_members = sorted(roots.values(), key=lambda members: bag_ids.index(members[0]))
        groups: list[Group] = []
        bag_group: dict[str, str] = {}
        for ordinal, members in enumerate(ordered_members, start=1):
            group_id = f"g{ordinal}"
            member_vectors = np.vstack([directions[bag_id] for bag_id in members])
            mean_direction = member_vectors.mean(axis=0)
            norm = float(np.linalg.norm(mean_direction))
            if norm <= ZERO_NORM_EPS:
                # Degenerate case only at the 180-degree tolerance boundary.
                mean_direction = member_vectors[0]
            else:
                mean_direction = mean_direction / norm
            strongest = min(members, key=lambda bag_id: (-magnitudes[bag_id], bag_id))
            groups.append(Group(
                id=group_id,
                members=tuple(members),
                direction=tuple(round6(component) for component in mean_direction),
                max_magnitude_bag=strongest,
            ))
            for bag_id in members:
                bag_group[bag_id] = group_id
    else:
        groups = []
        bag_group = {}

    return Grouping(
        tolerance_degrees=tolerance,
        groups=tuple(groups),
        zero_residual_bags=tuple(zero_bags),
        bag_group=bag_group,
    )


def group_order_index(grouping: Grouping, group_id: str) -> int:
    for index, candidate in enumerate(grouping.groups):
        if candidate.id == group_id:
            return index
    return 1 << 30


@dataclass(frozen=True)
class Selection:
    selected_bags: tuple[str, ...]
    carried_bags: tuple[str, ...]
    covered_group_ids: tuple[str, ...]
    group_count: int
    covered_group_count: int
    quota: int
    committed_count: int
    remaining_slots: int
    selected_magnitude_sum: float
    total_magnitude_sum: float
    zero_residual_bags: tuple[str, ...]

    def to_summary(self) -> dict[str, object]:
        return {
            "rule": "cover_max_groups_then_max_residual_magnitude",
            "quota": self.quota,
            "committed_scans": self.committed_count,
            "remaining_slots": self.remaining_slots,
            "selected_bag_count": len(self.selected_bags),
            "selected_bags": list(self.selected_bags),
            "carried_bags": list(self.carried_bags),
            "groups_total": self.group_count,
            "groups_covered": self.covered_group_count,
            "covered_group_ids": list(self.covered_group_ids),
            "selected_magnitude_sum": round6(self.selected_magnitude_sum),
            "total_magnitude_sum": round6(self.total_magnitude_sum),
            "zero_residual_bags": list(self.zero_residual_bags),
        }


def optimize_selection(
    grouping: Grouping,
    magnitudes: Mapping[str, float],
    quota: int,
    committed_bags: Sequence[str] = (),
) -> Selection:
    """Choose new bags under ``quota`` with the lexicographic objective.

    ``committed_bags`` are already-confirmed scans of this shift; they keep
    their slots and their (new-group) coverage.  Only the remaining slots are
    allocated to newly selected bags.  Zero-residual bags never cover a group
    and are never newly selected.
    """
    quota = int(quota)
    if quota < 0:
        raise ValueError("quota must be non-negative.")
    committed = tuple(dict.fromkeys(committed_bags))
    committed_set = set(committed)
    committed_count = len(committed)
    remaining = max(0, quota - committed_count)

    committed_covered: set[str] = set()
    uncovered: list[Group] = []
    for group in grouping.groups:
        if any(bag_id in committed_set for bag_id in group.members):
            committed_covered.add(group.id)
        else:
            uncovered.append(group)

    def magnitude(bag_id: str) -> float:
        return float(magnitudes.get(bag_id, 0.0) or 0.0)

    def bag_sort_key(bag_id: str) -> tuple[float, str]:
        # Largest magnitude first; deterministic lexicographic tie-break by id.
        return (-magnitude(bag_id), bag_id)

    new_selected: list[str] = []
    if remaining > 0:
        if remaining < len(uncovered):
            # Cover exactly ``remaining`` of the uncovered groups with one
            # representative each; pick the groups with the strongest reps.
            ranked_groups = sorted(
                uncovered,
                key=lambda group: (
                    -max(magnitude(bag) for bag in group.members),
                    group_order_index(grouping, group.id),
                ),
            )
            for group in ranked_groups[:remaining]:
                new_selected.append(min(group.members, key=bag_sort_key))
        else:
            # Every uncovered group gets its strongest representative.  This
            # also runs when every group is already covered by committed
            # scans (``uncovered`` empty): then no mandatory reps are added.
            for group in sorted(uncovered, key=lambda g: group_order_index(grouping, g.id)):
                new_selected.append(min(group.members, key=bag_sort_key))
            # Fill leftover slots with the strongest remaining bags overall,
            # including bags in groups already covered by committed scans.
            chosen = set(new_selected)
            pool = [
                bag_id
                for group in grouping.groups
                for bag_id in group.members
                if bag_id not in chosen and bag_id not in committed_set
            ]
            pool.sort(key=bag_sort_key)
            leftover = remaining - len(new_selected)
            new_selected.extend(pool[: max(0, leftover)])

    covered = set(committed_covered)
    for bag_id in new_selected:
        group_id = grouping.group_for(bag_id)
        if group_id is not None:
            covered.add(group_id)
    # Deterministic covered-group ordering follows the grouping order.
    covered_ordered = tuple(group.id for group in grouping.groups if group.id in covered)

    selected_sum = sum(magnitude(bag_id) for bag_id in new_selected)
    total_sum = sum(magnitude(bag_id) for bag_id in committed) + selected_sum
    return Selection(
        selected_bags=tuple(new_selected),
        carried_bags=committed,
        covered_group_ids=covered_ordered,
        group_count=len(grouping.groups),
        covered_group_count=len(covered_ordered),
        quota=quota,
        committed_count=committed_count,
        remaining_slots=remaining,
        selected_magnitude_sum=selected_sum,
        total_magnitude_sum=total_sum,
        zero_residual_bags=grouping.zero_residual_bags,
    )


def plan_shift(
    bag_ids: Sequence[str],
    residuals: Mapping[str, Sequence[float]],
    magnitudes: Mapping[str, float] | None = None,
    angle_tolerance_degrees: float = DEFAULT_ANGLE_TOLERANCE_DEGREES,
    quota: int = 1,
    committed_bags: Sequence[str] = (),
) -> tuple[Grouping, Selection]:
    """Convenience entry point: group then optimize in one call."""
    grouping = group_bags(bag_ids, residuals, angle_tolerance_degrees)
    if magnitudes is None:
        magnitudes = {
            bag_id: float(np.linalg.norm(np.asarray(residuals[bag_id], dtype=float)))
            for bag_id in bag_ids
        }
    selection = optimize_selection(grouping, magnitudes, quota, committed_bags)
    return grouping, selection
