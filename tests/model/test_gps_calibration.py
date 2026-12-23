"""Task 14 part 1: the 8 GPS cells and their offset-logistic calibration (pure core)."""

from __future__ import annotations

import json
import math

import pytest

from hrp_core.evidence import CLASS_NAMES, NEAR_DISTANCE_M
from hrp_core.gps_calibration import (
    A10_CELLS,
    BUFFER_SIZE,
    CELL_DEFAULT_LR,
    CELLS,
    INTERCEPT_BOUND,
    PRIOR_VARIANCE,
    SILENT_CELLS,
    SILENT_PRIOR_VARIANCE,
    CellCalibration,
    calibrations_from_dict,
    calibrations_to_dict,
    cell_of,
    default_calibrations,
    habit_offset,
    posterior,
)

LOGIT_02 = math.log(0.2 / 0.8)


def _b0(cell: str) -> float:
    return math.log(CELL_DEFAULT_LR[cell])


# ----------------------------------------------------------------------- cells
def test_eight_cells_motion_by_band() -> None:
    assert len(CELLS) == 8
    assert set(CELLS) == {
        f"{m}_{b}" for m in ("approach", "still", "receding", "silent") for b in ("near", "far")
    }
    assert set(CELL_DEFAULT_LR) == set(CELLS)


@pytest.mark.parametrize(
    ("motion", "cell"),
    [
        ("away_fast", "receding"),
        ("away", "receding"),
        ("still", "still"),
        ("approach_slow", "approach"),
        ("approach", "approach"),
        ("approach_fast", "approach"),
        ("receding", "receding"),
        ("silent", "silent"),
        (None, "silent"),
    ],
)
def test_cell_of_maps_motion_and_band(motion: str | None, cell: str) -> None:
    assert cell_of(motion, 1_000.0) == f"{cell}_near"
    assert cell_of(motion, NEAR_DISTANCE_M) == f"{cell}_near"  # 15 km is near
    assert cell_of(motion, NEAR_DISTANCE_M + 1.0) == f"{cell}_far"


def test_cell_of_covers_every_legacy_motion_class() -> None:
    assert all(cell_of(m, 0.0) in CELLS for m in CLASS_NAMES)


def test_cell_of_without_evidence_is_none() -> None:
    assert cell_of(None, None) is None
    assert cell_of("teleport", 100.0) is None
    assert cell_of("approach", float("nan")) is None


def test_cell_of_motion_without_distance_is_far() -> None:
    assert cell_of("approach", None) == "approach_far"


def test_defaults_are_the_legacy_lrs() -> None:
    assert CELL_DEFAULT_LR["approach_near"] == 8.0
    assert CELL_DEFAULT_LR["approach_far"] == 4.0
    assert CELL_DEFAULT_LR["still_far"] == 1.0
    assert CELL_DEFAULT_LR["silent_near"] == 2.0
    cals = default_calibrations()
    assert set(cals) == set(CELLS)
    for cell, cal in cals.items():
        assert cal.intercept() == pytest.approx(_b0(cell))


# ----------------------------------------------------------------- calibration
def test_no_observation_gives_b0() -> None:
    assert CellCalibration(1.5).intercept() == pytest.approx(1.5)


def test_b0_is_bounded() -> None:
    assert CellCalibration(10.0).intercept() == pytest.approx(INTERCEPT_BOUND)


def test_forty_positives_raise_approach_near_but_never_beyond_ln50() -> None:
    cal = CellCalibration(_b0("approach_near"))
    previous = cal.intercept()
    for _ in range(40):
        cal.observe(LOGIT_02, True)
        b = cal.intercept()
        assert b >= previous - 1e-12
        assert b <= math.log(50.0) + 1e-12
        previous = b
    assert cal.intercept() > _b0("approach_near")


def test_many_positives_stop_at_ln50() -> None:
    cal = CellCalibration(_b0("approach_near"))
    for _ in range(BUFFER_SIZE):
        cal.observe(LOGIT_02, True)
    assert cal.intercept() == pytest.approx(math.log(50.0))


def test_forty_negatives_drive_approach_near_below_zero() -> None:
    cal = CellCalibration(_b0("approach_near"))
    for _ in range(40):
        cal.observe(LOGIT_02, False)
    assert cal.intercept() < 0.0
    assert cal.intercept() >= -math.log(50.0) - 1e-12


def test_intercept_is_the_map_estimate() -> None:
    """Gradient of the log posterior is zero at the returned (interior) intercept."""
    b0 = _b0("still_near")
    cal = CellCalibration(b0)
    data = [(-1.3863, True), (0.5, False), (-2.0, True), (1.0, True), (-0.3, False)]
    for z, o in data:
        cal.observe(z, o)
    b = cal.intercept()
    sig = lambda x: 1.0 / (1.0 + math.exp(-x))  # noqa: E731
    grad = -(b - b0) / PRIOR_VARIANCE + sum((1.0 if o else 0.0) - sig(z + b) for z, o in data)
    assert grad == pytest.approx(0.0, abs=1e-8)


def test_buffer_keeps_the_last_200() -> None:
    assert BUFFER_SIZE == 200
    cal = CellCalibration(0.0)
    for _ in range(BUFFER_SIZE):
        cal.observe(-1.0, False)  # the oldest: all negatives
    for i in range(BUFFER_SIZE):
        cal.observe(float(i % 3) - 1.0, True)
    state = cal.to_dict()
    assert len(state["z"]) == len(state["o"]) == BUFFER_SIZE
    assert state["o"] == [1] * BUFFER_SIZE  # every negative has been pushed out
    assert state["z"] == [float(i % 3) - 1.0 for i in range(BUFFER_SIZE)]


def test_non_finite_prior_is_ignored() -> None:
    cal = CellCalibration(0.5)
    cal.observe(float("nan"), True)
    cal.observe(float("inf"), False)
    assert cal.to_dict() == {"z": [], "o": []}
    assert cal.intercept() == pytest.approx(0.5)


def test_extreme_prior_is_clamped_to_the_habit_clamp() -> None:
    cal = CellCalibration(0.0)
    cal.observe(-40.0, True)
    assert cal.to_dict()["z"][0] == pytest.approx(habit_offset(0.0), abs=1e-4)


# ------------------------------------------------------------------- posterior
def test_posterior_is_offset_logistic() -> None:
    cal = CellCalibration(math.log(8.0))
    expected = 1.0 / (1.0 + math.exp(-(LOGIT_02 + math.log(8.0))))
    assert posterior(0.2, cal) == pytest.approx(expected)


def test_posterior_without_cell_equals_habits() -> None:
    for p in (0.0, 0.001, 0.2, 0.7, 1.0):
        assert posterior(p, None) == p


def test_huge_b0_does_not_raise() -> None:
    assert CellCalibration(10**400).intercept() == 0.0
    cal = CellCalibration(0.0)
    cal.observe(10**400, True)  # not a finite number: ignored
    assert cal.to_dict() == {"z": [], "o": []}


def test_posterior_with_non_finite_habit_is_unchanged() -> None:
    cal = CellCalibration(1.0)
    assert math.isnan(posterior(float("nan"), cal))
    assert posterior(float("inf"), cal) == float("inf")


def test_posterior_monotone_in_intercept() -> None:
    low, high = CellCalibration(-1.0), CellCalibration(1.0)
    assert posterior(0.3, low) < 0.3 < posterior(0.3, high)


# ----------------------------------------------------------------- persistence
def test_round_trip_is_json_safe() -> None:
    cal = CellCalibration(_b0("approach_near"))
    for z, o in [(LOGIT_02, True), (0.4, False), (-1.1, True)]:
        cal.observe(z, o)
    state = json.loads(json.dumps(cal.to_dict()))
    back = CellCalibration.from_dict(state, _b0("approach_near"))
    assert back.to_dict() == cal.to_dict()
    assert back.intercept() == cal.intercept()


@pytest.mark.parametrize(
    "corrupt",
    [
        None,
        "x",
        [],
        {},
        {"z": [0.1]},
        {"z": [0.1, 0.2], "o": [1]},
        {"z": "ab", "o": "ab"},
        {"z": [0.1, "a"], "o": [1, 0]},
        {"z": [0.1, float("nan")], "o": [1, 0]},
        {"z": [0.1, True], "o": [1, 0]},
        {"z": [0.1, 0.2], "o": [1, 2]},
        {"z": [0.1, 0.2], "o": [1, 0.5]},
        {"z": [10**400], "o": [1]},
        {"z": [0.1], "o": [10**400]},
    ],
)
def test_corrupt_cell_falls_back_to_defaults(corrupt: object) -> None:
    b0 = _b0("approach_near")
    cal = CellCalibration.from_dict(corrupt, b0)
    assert cal.to_dict() == {"z": [], "o": []}
    assert cal.intercept() == pytest.approx(b0)


def test_over_long_buffer_keeps_the_last_200() -> None:
    n = BUFFER_SIZE + 50
    data = {"z": [float(i) / n for i in range(n)], "o": [i % 2 for i in range(n)]}
    cal = CellCalibration.from_dict(data, 0.0)
    assert cal.to_dict()["z"] == data["z"][-BUFFER_SIZE:]
    assert cal.to_dict()["o"] == data["o"][-BUFFER_SIZE:]


def test_block_round_trip_and_corrupt_block() -> None:
    cals = default_calibrations()
    cals["approach_near"].observe(LOGIT_02, False)
    block = json.loads(json.dumps(calibrations_to_dict(cals)))
    assert set(block) == set(CELLS)
    back = calibrations_from_dict(block)
    assert back["approach_near"].to_dict() == cals["approach_near"].to_dict()

    for corrupt in (
        None,
        "x",
        [1, 2],
        {"approach_near": "bad", "unknown_cell": {"z": [], "o": []}},
    ):
        restored = calibrations_from_dict(corrupt)
        assert set(restored) == set(CELLS)
        for cell, cal in restored.items():
            assert cal.to_dict() == {"z": [], "o": []}
            assert cal.intercept() == pytest.approx(_b0(cell))


def test_one_corrupt_cell_keeps_the_others() -> None:
    cals = default_calibrations()
    cals["still_near"].observe(0.0, True)
    block = calibrations_to_dict(cals)
    block["approach_near"] = {"z": [1.0], "o": []}
    back = calibrations_from_dict(block)
    assert back["still_near"].to_dict() == cals["still_near"].to_dict()
    assert back["approach_near"].to_dict() == {"z": [], "o": []}


# ------------------------------------------------------------------------ A10
@pytest.mark.parametrize("outcome", [False, True])
def test_a10_one_observation_moves_any_cell_at_most_0_3(outcome: bool) -> None:
    """Worst case over every cell A10 binds (moving and approach cells, PRIOR_VARIANCE
    0.3 ruling; thin margin) and every prior."""
    # Empty buffer here. With a full buffer (200) one observation also evicts the oldest,
    # which can double the move; the part 2 A10 scenario runs with a non-full buffer.
    moves = []
    assert set(A10_CELLS) == set(CELLS) - set(SILENT_CELLS) and len(A10_CELLS) == 6
    for cell in A10_CELLS:
        for p_habit in (0.02, 0.2, 0.5, 0.8, 0.98):
            cal = default_calibrations()[cell]
            before = cal.intercept()
            cal.observe(habit_offset(p_habit), outcome)
            moves.append(abs(cal.intercept() - before))
    assert max(moves) <= 0.3


# ------------------------------------------------------------------ C1 (silent cells)
@pytest.mark.parametrize("outcome", [False, True])
def test_one_silent_observation_moves_b_at_most_1(outcome: bool) -> None:
    """C1 ruling: the silent cells keep the spec's N(b0, 1) prior; one observation moves
    them by at most 1.0, and more than A10 allows the moving cells."""
    assert SILENT_CELLS == ("silent_near", "silent_far") and SILENT_PRIOR_VARIANCE == 1.0
    moves = []
    for cell in SILENT_CELLS:
        for p_habit in (0.02, 0.2, 0.5, 0.8, 0.98):
            cal = default_calibrations()[cell]
            before = cal.intercept()
            cal.observe(habit_offset(p_habit), outcome)
            moves.append(abs(cal.intercept() - before))
    assert 0.3 < max(moves) <= 1.0


@pytest.mark.parametrize("cell", ["silent_near", "silent_far"])
@pytest.mark.parametrize("outcome", [False, True])
def test_five_consistent_silent_outcomes_move_b_their_way(cell: str, outcome: bool) -> None:
    cal = default_calibrations()[cell]
    b = [cal.intercept()]
    for _ in range(5):
        cal.observe(habit_offset(0.2), outcome)
        b.append(cal.intercept())
    steps = [after - before for before, after in zip(b, b[1:], strict=False)]
    assert all(step > 0 for step in steps) if outcome else all(step < 0 for step in steps)
    narrow = CellCalibration(_b0(cell), PRIOR_VARIANCE)  # a moving cell's prior
    for _ in range(5):
        narrow.observe(habit_offset(0.2), outcome)
    assert abs(b[-1] - b[0]) > 1.5 * abs(narrow.intercept() - _b0(cell))  # faster
    restored = calibrations_from_dict(calibrations_to_dict({cell: cal}))[cell]
    assert restored.intercept() == pytest.approx(cal.intercept())  # the variance survives
