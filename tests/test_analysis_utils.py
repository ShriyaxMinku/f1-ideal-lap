import os

import numpy as np
import pytest

from analysis_utils import (
    allowed_switch_mask,
    detect_brake_complexes,
    detection_rate,
    holdout_noise_scale,
    integrate_speed_distance,
    penalised_cyclic_selection,
)


def test_holdout_noise_scale_recovers_known_k():
    rng = np.random.default_rng(7)
    sample_count = 2_000
    reference_m = np.arange(sample_count, dtype=float)
    base_elapsed = 0.1 * reference_m
    known_k = 0.03

    # On an even reference grid, a leave-one-out residual from iid timestamp
    # noise has standard deviation sqrt(1.5) * sigma_t. Choose sigma_t so the
    # expected residual divided by the two-sample gap is known_k.
    timestamp_sigma = known_k * 0.2 / np.sqrt(1.5)
    elapsed = base_elapsed + rng.normal(
        0.0, timestamp_sigma, sample_count
    )

    estimated_k, used = holdout_noise_scale(elapsed, reference_m)

    assert used == sample_count - 2
    assert estimated_k == pytest.approx(known_k, rel=0.15)


def test_injection_above_mdg_is_detected_and_below_is_not():
    base_boundaries = np.array([
        [0.0, 1.0, 2.0, 3.0, 4.0],
        [0.0, 1.5, 3.0, 4.5, 6.0],
    ])
    sigma = np.full_like(base_boundaries, 0.01)
    sigma[:, [0, -1]] = 0.0
    allowed = np.ones(4, dtype=bool)
    official = np.array([True, False, False, False, True])

    below_rate, below_total = detection_rate(
        base_boundaries,
        sigma,
        allowed=allowed,
        lam=0.20,
        pieces=[1],
        injected_lap=1,
        delta_s=0.10,
        n=200,
        rng=np.random.default_rng(11),
        official_anchor_mask=official,
        cyclic=False,
    )
    above_rate, above_total = detection_rate(
        base_boundaries,
        sigma,
        allowed=allowed,
        lam=0.20,
        pieces=[1],
        injected_lap=1,
        delta_s=0.60,
        n=200,
        rng=np.random.default_rng(12),
        official_anchor_mask=official,
        cyclic=False,
    )

    assert below_total > 4.0
    assert above_total > 4.0
    assert below_rate < 0.10
    assert above_rate > 0.90


def test_complex_detection_finds_expected_count():
    elapsed = np.arange(0.0, 20.0, 0.1)
    reference_m = elapsed * 50.0
    speed = np.full_like(elapsed, 300.0)
    throttle = np.full_like(elapsed, 100.0)
    brake = np.zeros_like(elapsed, dtype=bool)

    for start, end, apex, minimum in [
        (2.0, 2.4, 3.1, 90.0),
        (3.0, 3.2, 3.1, 90.0),
        (8.0, 8.5, 8.4, 140.0),
        (14.0, 14.5, 14.4, 160.0),
    ]:
        active = (elapsed >= start) & (elapsed <= end)
        brake[active] = True
        throttle[active] = 0.0
        speed -= (300.0 - minimum) * np.exp(
            -0.5 * ((elapsed - apex) / 0.25) ** 2
        )

    complexes = detect_brake_complexes(
        elapsed,
        reference_m,
        speed,
        throttle,
        brake,
        merge_gap_s=2.0,
    )

    assert complexes.shape == (3, 3)
    assert np.all(complexes[:, 0] <= complexes[:, 1])
    assert np.all(complexes[:, 1] <= complexes[:, 2])


def test_allowed_switch_mask_is_respected():
    times = np.array([
        [1.0, 10.0, 10.0, 1.0],
        [10.0, 1.0, 1.0, 10.0],
    ])
    allowed = np.array([False, True, False, True])

    _, path, _ = penalised_cyclic_selection(times, allowed, lam=0.10)
    internal_switches = np.flatnonzero(path[1:] != path[:-1]) + 1

    assert np.all(allowed[internal_switches])
    assert np.array_equal(path, np.array([0, 1, 1, 0]))


def test_high_penalty_produces_no_switches():
    times = np.array([
        [1.0, 3.0, 1.0, 3.0],
        [3.0, 1.0, 3.0, 1.0],
    ])
    allowed = np.ones(4, dtype=bool)

    _, path, switches = penalised_cyclic_selection(
        times, allowed, lam=100.0
    )

    assert switches == 0
    assert len(np.unique(path)) == 1


def test_speed_integration_uses_kmh_and_exact_edges():
    sample_time = np.array([-1.0, 0.0, 5.0, 10.0, 11.0])
    speed_kmh = np.full_like(sample_time, 360.0)

    lap_time, lap_speed, distance_m = integrate_speed_distance(
        sample_time, speed_kmh, duration_s=10.0
    )

    assert lap_time[0] == 0.0
    assert lap_time[-1] == 10.0
    assert np.all(lap_speed == 360.0)
    assert distance_m[-1] == pytest.approx(1_000.0)


def test_switch_locations_snap_to_piece_starts():
    boundaries = np.array([0.0, 100.0, 200.0, 300.0])
    allowed, snapped = allowed_switch_mask(boundaries, [90.0, 260.0])

    assert np.array_equal(allowed, np.array([False, True, True]))
    assert snapped[0, 2] == pytest.approx(10.0)
    assert snapped[1, 2] == pytest.approx(-60.0)


@pytest.mark.integration
def test_real_cache_contains_norris_lap20():
    if os.environ.get("RUN_FASTF1_INTEGRATION") != "1":
        pytest.skip("set RUN_FASTF1_INTEGRATION=1 to use the real cache")

    import fastf1

    fastf1.Cache.configure()
    fastf1.Cache.offline_mode(True)
    session = fastf1.get_session(2025, "Monza", "Q")
    session.load()
    norris = session.laps.pick_drivers("NOR")
    lap20 = norris.loc[norris["LapNumber"].eq(20)].iloc[0]

    assert lap20["LapTime"].total_seconds() == pytest.approx(78.869)
