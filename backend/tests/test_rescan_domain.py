"""Specification tests for the signed-direction grouping and quota optimizer.

These tests exercise only ``src.domain.rescan`` (numpy), so they run without
PostgreSQL or Redis.
"""
import numpy as np
import pytest

from src.domain.rescan import (
    DEFAULT_ANGLE_TOLERANCE_DEGREES,
    group_bags,
    optimize_selection,
    plan_shift,
    residual_map_from_report,
)


def _vec(direction, magnitude):
    unit = np.asarray(direction, dtype=float)
    unit = unit / np.linalg.norm(unit)
    return (unit * magnitude).tolist()


FIVE = 5


@pytest.fixture
def scenario():
    """Three direction clusters, one opposite pair and one zero-residual bag."""
    residuals = {
        # ~0 / ~10 / ~20 degrees from +band-0; chained at tolerance 15.
        "a1": _vec([1.0, 0.0, 0.0, 0.0, 0.0], 1.0),
        "a2": _vec([0.985, 0.174, 0.0, 0.0, 0.0], 5.0),
        "a3": _vec([0.940, 0.342, 0.0, 0.0, 0.0], 3.0),
        # Exact opposite of the a-cluster: signed directions must not merge.
        "b1": _vec([-1.0, 0.0, 0.0, 0.0, 0.0], 8.0),
        "c1": _vec([0.0, 0.0, 1.0, 0.0, 0.0], 2.0),
        # No residual -> no direction, no coverage.
        "z1": [0.0] * FIVE,
    }
    return list(residuals), residuals


def test_signed_opposite_directions_are_separate():
    def at_angle(degrees, magnitude=1.0):
        radians = np.radians(degrees)
        return _vec([np.cos(radians), np.sin(radians), 0.0, 0.0, 0.0], magnitude)

    residuals = {
        "p0": at_angle(0.0, 1.0),
        "p8": at_angle(8.0, 5.0),      # within 10 deg of p0
        "p18": at_angle(18.0, 3.0),    # within 10 deg of p8, ~18 from p0
        "neg": at_angle(180.0, 8.0),  # exact opposite of p0: never groups
        "z": [0.0] * FIVE,
    }
    grouping = group_bags(["p0", "p8", "p18", "neg", "z"], residuals,
                          angle_tolerance_degrees=10.0)
    members = {group.id: set(group.members) for group in grouping.groups}
    # Chain p0-p8-p18 (p0 vs p18 is 18 deg > 10).
    assert members["g1"] == {"p0", "p8", "p18"}
    assert members["g2"] == {"neg"}
    assert grouping.zero_residual_bags == ("z",)
    assert grouping.group_for("z") is None
    # The opposite direction stays its own group even at a wide tolerance.
    wide = group_bags(["p0", "neg"], {"p0": residuals["p0"], "neg": residuals["neg"]},
                      angle_tolerance_degrees=170.0)
    assert len(wide.groups) == 2


def test_links_chain_transitively_into_one_group(scenario):
    ids, residuals = scenario
    grouping = group_bags(ids, residuals, angle_tolerance_degrees=15.0)
    groups = [set(group.members) for group in grouping.groups]
    assert {"a1", "a2", "a3"} in groups  # a1-a3 direct angle ~20 > 15
    assert {"b1"} in groups
    assert {"c1"} in groups
    assert len(grouping.groups) == 3
    # Group ids follow first-appearance order of members in the input.
    assert grouping.groups[0].id == "g1"
    assert grouping.groups[0].members == ("a1", "a2", "a3")


def test_tolerance_boundary_is_inclusive():
    residuals = {
        "p": _vec([1.0, 0.0, 0.0, 0.0, 0.0], 1.0),
        "q": _vec([np.cos(np.radians(30)), np.sin(np.radians(30)), 0, 0, 0], 1.0),
    }
    assert {g.id: g.members for g in group_bags(["p", "q"], residuals, 30.0).groups}["g1"] == ("p", "q")
    assert len(group_bags(["p", "q"], residuals, 29.999).groups) == 2


def test_invalid_tolerance_rejected(scenario):
    ids, residuals = scenario
    with pytest.raises(ValueError):
        group_bags(ids, residuals, -1.0)
    with pytest.raises(ValueError):
        group_bags(ids, residuals, 181.0)


def test_missing_residual_rejected(scenario):
    ids, residuals = scenario
    with pytest.raises(ValueError):
        group_bags(["a1", "nope"], residuals, 15.0)


def test_quota_covers_as_many_groups_as_possible(scenario):
    ids, residuals = scenario
    grouping = group_bags(ids, residuals, 15.0)
    magnitudes = {bag: float(np.linalg.norm(residuals[bag])) for bag in ids}

    q1 = optimize_selection(grouping, magnitudes, quota=1)
    assert q1.selected_bags == ("b1",)          # strongest group representative
    assert q1.covered_group_count == 1
    assert q1.covered_group_ids == ("g2",)
    assert q1.selected_magnitude_sum == pytest.approx(8.0)

    q2 = optimize_selection(grouping, magnitudes, quota=2)
    # Two slots -> two groups; chosen groups are g2 (best rep 8) and g1 (best 5).
    assert set(q2.selected_bags) == {"b1", "a2"}
    assert q2.covered_group_count == 2
    assert q2.selected_magnitude_sum == pytest.approx(13.0)

    q3 = optimize_selection(grouping, magnitudes, quota=3)
    assert set(q3.selected_bags) == {"a2", "b1", "c1"}
    assert q3.covered_group_count == 3
    assert q3.selected_magnitude_sum == pytest.approx(15.0)


def test_equal_coverage_prefers_larger_magnitude_sum():
    # Two groups each with one candidate; quota=1 must pick the stronger group.
    residuals = {
        "weak": _vec([1, 0, 0, 0, 0], 1.0),
        "strong": _vec([0, 1, 0, 0, 0], 9.0),
    }
    grouping = group_bags(["weak", "strong"], residuals, 5.0)
    magnitudes = {"weak": 1.0, "strong": 9.0}
    selection = optimize_selection(grouping, magnitudes, quota=1)
    assert selection.selected_bags == ("strong",)
    assert selection.selected_magnitude_sum == 9.0


def test_leftover_slots_fill_with_strongest_bags_after_full_coverage(scenario):
    ids, residuals = scenario
    grouping = group_bags(ids, residuals, 15.0)
    magnitudes = {bag: float(np.linalg.norm(residuals[bag])) for bag in ids}
    # 3 groups need 3 representatives; quota 5 leaves 2 extra slots.
    selection = optimize_selection(grouping, magnitudes, quota=5)
    assert selection.covered_group_count == 3
    assert len(selection.selected_bags) == 5
    # Representatives are a2(5), b1(8), c1(2); remaining candidates ranked:
    # a3(3), a1(1), z1 excluded (zero residual). Extras = a3 then a1.
    assert selection.selected_bags == ("a2", "b1", "c1", "a3", "a1")
    assert selection.selected_magnitude_sum == pytest.approx(1 + 3 + 5 + 8 + 2)


def test_zero_residual_bag_is_never_newly_selected(scenario):
    ids, residuals = scenario
    grouping = group_bags(ids, residuals, 15.0)
    magnitudes = {bag: float(np.linalg.norm(residuals[bag])) for bag in ids}
    selection = optimize_selection(grouping, magnitudes, quota=10)
    assert "z1" not in selection.selected_bags
    assert selection.covered_group_count == 3


def test_committed_scans_keep_quota_and_coverage_under_new_groups(scenario):
    ids, residuals = scenario
    grouping = group_bags(ids, residuals, 15.0)
    magnitudes = {bag: float(np.linalg.norm(residuals[bag])) for bag in ids}
    # b1 already started: it occupies one slot and already covers g2.
    selection = optimize_selection(grouping, magnitudes, quota=3, committed_bags=["b1"])
    assert selection.committed_count == 1
    assert selection.remaining_slots == 2
    assert selection.selected_bags == ("a2", "c1")
    assert selection.covered_group_ids == ("g1", "g2", "g3")
    assert selection.total_magnitude_sum == pytest.approx(8 + 5 + 2)


def test_committed_zero_residual_still_consumes_slot_but_no_coverage():
    residuals = {
        "d1": _vec([1, 0, 0, 0, 0], 4.0),
        "d2": _vec([0, 1, 0, 0, 0], 4.0),
        "z": [0.0] * 5,
    }
    ids = ["d1", "d2", "z"]
    grouping = group_bags(ids, residuals, 5.0)
    magnitudes = {k: float(np.linalg.norm(v)) for k, v in residuals.items()}
    # Quota 3, z already scanning (zero residual): 2 slots remain for 2 groups.
    selection = optimize_selection(grouping, magnitudes, quota=3, committed_bags=["z"])
    assert selection.committed_count == 1
    assert selection.remaining_slots == 2
    assert selection.covered_group_count == 2
    assert set(selection.selected_bags) == {"d1", "d2"}
    assert selection.total_magnitude_sum == pytest.approx(8.0)  # z contributes 0


def test_over_committed_quota_allocates_nothing_new(scenario):
    ids, residuals = scenario
    grouping = group_bags(ids, residuals, 15.0)
    magnitudes = {bag: float(np.linalg.norm(residuals[bag])) for bag in ids}
    selection = optimize_selection(
        grouping, magnitudes, quota=1, committed_bags=["b1", "c1"],
    )
    assert selection.remaining_slots == 0
    assert selection.selected_bags == ()
    assert selection.covered_group_count == 2


def test_committed_covering_all_groups_still_fills_spare_slots():
    # Regression: when committed scans already cover every group, leftover
    # quota slots must still go to the strongest remaining bags (magnitude
    # tie-break) instead of being left unused.
    residuals = {
        "c1": _vec([1.0, 0.0, 0.0, 0.0, 0.0], 1.0),
        "x1": _vec([1.0, 0.0, 0.0, 0.0, 0.0], 9.0),
        "c2": _vec([0.0, 1.0, 0.0, 0.0, 0.0], 2.0),
        "x2": _vec([0.0, 1.0, 0.0, 0.0, 0.0], 8.0),
        "c3": _vec([0.0, 0.0, 1.0, 0.0, 0.0], 3.0),
    }
    ids = list(residuals)
    grouping = group_bags(ids, residuals, angle_tolerance_degrees=5.0)
    magnitudes = {bag: float(np.linalg.norm(residuals[bag])) for bag in ids}
    selection = optimize_selection(
        grouping, magnitudes, quota=5, committed_bags=["c1", "c2", "c3"],
    )
    assert selection.group_count == 3
    assert selection.covered_group_count == 3
    assert selection.remaining_slots == 2
    assert set(selection.selected_bags) == {"x1", "x2"}
    assert selection.selected_magnitude_sum == pytest.approx(17.0)
    assert selection.total_magnitude_sum == pytest.approx(23.0)


def test_plan_shift_convenience_matches(scenario):
    ids, residuals = scenario
    grouping, selection = plan_shift(ids, residuals, angle_tolerance_degrees=15, quota=2)
    assert len(grouping.groups) == 3
    assert selection.covered_group_count == 2


def test_report_residual_extraction():
    report = {
        "artifact": {
            "records": [
                {"id": "bag-1", "residual_vector": [0.1, -0.2, 0.3, 0.0, 0.5]},
                {"id": "bag-2", "residual_vector": [0.0] * 5},
                {"id": "old", "spectral_residual": 0.1},
            ]
        }
    }
    residuals = residual_map_from_report(report)
    assert set(residuals) == {"bag-1", "bag-2"}
    assert residuals["bag-1"] == [0.1, -0.2, 0.3, 0.0, 0.5]


def test_default_tolerance_is_positive():
    assert 0 < DEFAULT_ANGLE_TOLERANCE_DEGREES <= 180
