"""Pure numerical helpers for the Monza ideal-lap analysis.

The functions in this module do not import FastF1 and do not read global
notebook state. Arrays, parameters and random generators are passed explicitly
so the statistical pipeline can be tested on small synthetic fixtures.
"""

from __future__ import annotations

import numpy as np


def integrate_speed_distance(sample_time_s, speed_kmh, duration_s):
    """Interpolate exact lap edges and integrate speed with trapezoids."""
    time_s = np.asarray(sample_time_s, dtype=float)
    speed = np.asarray(speed_kmh, dtype=float)
    if time_s.ndim != 1 or speed.ndim != 1 or len(time_s) != len(speed):
        raise ValueError("time and speed must be equal-length 1D arrays")
    if not np.all(np.diff(time_s) > 0):
        raise ValueError("sample times must increase strictly")
    if time_s[0] > 0 or time_s[-1] < duration_s:
        raise ValueError("samples must bracket the lap")
    inside = (time_s > 0) & (time_s < duration_s)
    lap_time = np.r_[0.0, time_s[inside], duration_s]
    lap_speed = np.interp(lap_time, time_s, speed)
    increments = (
        0.5
        * (lap_speed[:-1] + lap_speed[1:])
        * np.diff(lap_time)
        / 3.6
    )
    distance_m = np.r_[0.0, np.cumsum(increments)]
    return lap_time, lap_speed, distance_m


def project_trace_to_reference(
    points,
    reference_points,
    reference_distance_m,
    *,
    max_segment_advance=12,
):
    """Project ordered XY points onto an ordered reference polyline."""
    points = np.asarray(points, dtype=float)
    reference = np.asarray(reference_points, dtype=float)
    distance = np.asarray(reference_distance_m, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must have shape (n, 2)")
    if reference.ndim != 2 or reference.shape[1] != 2:
        raise ValueError("reference_points must have shape (m, 2)")
    if len(distance) != len(reference):
        raise ValueError("reference distance must match reference points")

    starts = reference[:-1]
    vectors = reference[1:] - starts
    lengths_squared = np.sum(vectors * vectors, axis=1)
    if np.any(lengths_squared <= 0):
        raise ValueError("reference segments must have positive length")

    offsets = points[:, None, :] - starts[None, :, :]
    fractions = (
        np.sum(offsets * vectors[None, :, :], axis=2)
        / lengths_squared
    )
    fractions = np.clip(fractions, 0.0, 1.0)
    projections = starts[None, :, :] + fractions[:, :, None] * vectors
    residuals = np.linalg.norm(points[:, None, :] - projections, axis=2)

    segment_index = np.empty(len(points), dtype=int)
    segment_index[0] = 0
    for row in range(1, len(points) - 1):
        first = segment_index[row - 1]
        last = min(first + max_segment_advance + 1, len(starts))
        segment_index[row] = first + residuals[row, first:last].argmin()
    segment_index[-1] = len(starts) - 1

    row_index = np.arange(len(points))
    chosen_fraction = fractions[row_index, segment_index]
    mapped_distance = (
        distance[segment_index]
        + chosen_fraction
        * (distance[segment_index + 1] - distance[segment_index])
    )
    mapped_distance[0] = distance[0]
    mapped_distance[-1] = distance[-1]
    chosen_residual = residuals[row_index, segment_index]
    return mapped_distance, chosen_residual, segment_index


def holdout_noise_scale(elapsed_s, reference_m):
    """Robustly fit sigma = k * bracket_gap by leave-one-out interpolation."""
    elapsed = np.asarray(elapsed_s, dtype=float)
    distance = np.asarray(reference_m, dtype=float)
    if elapsed.shape != distance.shape or elapsed.ndim != 1:
        raise ValueError("elapsed and reference distance must match 1D arrays")
    errors = []
    gaps = []
    for index in range(1, len(elapsed) - 1):
        distance_span = distance[index + 1] - distance[index - 1]
        if distance_span <= 0:
            continue
        fraction = (
            (distance[index] - distance[index - 1]) / distance_span
        )
        predicted = (
            elapsed[index - 1]
            + fraction * (elapsed[index + 1] - elapsed[index - 1])
        )
        errors.append(abs(predicted - elapsed[index]))
        gaps.append(elapsed[index + 1] - elapsed[index - 1])
    if not errors:
        raise ValueError("no positive-distance holdout samples")
    ratios = np.asarray(errors) / np.asarray(gaps)
    return float(1.4826 * np.median(ratios)), len(ratios)


def merge_boolean_events(elapsed_s, active, max_gap_s):
    """Return inclusive index pairs for active events merged by time gap."""
    elapsed = np.asarray(elapsed_s, dtype=float)
    flag = np.asarray(active, dtype=bool)
    if elapsed.shape != flag.shape:
        raise ValueError("elapsed and active must have the same shape")
    starts = np.flatnonzero(flag & ~np.r_[False, flag[:-1]])
    ends = np.flatnonzero(flag & ~np.r_[flag[1:], False])
    groups = []
    for start, end in zip(starts, ends):
        if not groups:
            groups.append([int(start), int(end)])
        elif elapsed[start] - elapsed[groups[-1][1]] <= max_gap_s:
            groups[-1][1] = int(end)
        else:
            groups.append([int(start), int(end)])
    return np.asarray(groups, dtype=int)


def detect_brake_complexes(
    elapsed_s,
    reference_m,
    speed_kmh,
    throttle,
    brake,
    *,
    merge_gap_s=2.0,
    full_throttle=95.0,
    sustained_samples=2,
):
    """Detect lift/apex/exit indices from one reference lap."""
    elapsed = np.asarray(elapsed_s, dtype=float)
    distance = np.asarray(reference_m, dtype=float)
    speed = np.asarray(speed_kmh, dtype=float)
    throttle = np.asarray(throttle, dtype=float)
    brake = np.asarray(brake, dtype=bool)
    shapes = {array.shape for array in (elapsed, distance, speed, throttle, brake)}
    if len(shapes) != 1:
        raise ValueError("all channel arrays must have the same shape")

    groups = merge_boolean_events(elapsed, brake, merge_gap_s)
    full = (~brake) & (throttle >= full_throttle)
    rows = []
    for start, end in groups:
        preceding = np.flatnonzero(full[:start])
        lift = 0 if len(preceding) == 0 else min(preceding[-1] + 1, start)
        exit_index = len(elapsed) - 1
        for index in range(end + 1, len(elapsed) - sustained_samples + 1):
            if full[index:index + sustained_samples].all():
                exit_index = index
                break
        apex = lift + int(np.argmin(speed[lift:exit_index + 1]))
        rows.append((lift, apex, exit_index))
    return np.asarray(rows, dtype=int)


def allowed_switch_mask(boundaries_m, switch_locations_m):
    """Snap switch locations to nearest piece-start boundaries."""
    boundaries = np.asarray(boundaries_m, dtype=float)
    locations = np.asarray(switch_locations_m, dtype=float)
    allowed = np.zeros(len(boundaries) - 1, dtype=bool)
    snapped = []
    for location in locations:
        index = int(np.argmin(np.abs(boundaries[:-1] - location)))
        allowed[index] = True
        snapped.append((index, boundaries[index], boundaries[index] - location))
    return allowed, np.asarray(snapped, dtype=float)


def penalised_cyclic_selection(times_s, allowed, lam):
    """Minimise raw section time plus switch penalties on a cyclic lap."""
    times = np.asarray(times_s, dtype=float)
    allowed = np.asarray(allowed, dtype=bool)
    if times.ndim != 2 or times.shape[1] != len(allowed):
        raise ValueError("times must have shape (laps, pieces)")
    lap_count, piece_count = times.shape
    best = None
    for starting_lap in range(lap_count):
        cost = np.full(lap_count, np.inf)
        cost[starting_lap] = times[starting_lap, 0]
        back = np.zeros((piece_count, lap_count), dtype=int)
        for piece in range(1, piece_count):
            if allowed[piece]:
                best_previous = int(np.argmin(cost))
                switch_cost = cost[best_previous] + lam
                stay = cost <= switch_cost
                new_cost = np.minimum(cost, switch_cost)
                back[piece] = np.where(
                    stay, np.arange(lap_count), best_previous
                )
            else:
                new_cost = cost.copy()
                back[piece] = np.arange(lap_count)
            cost = new_cost + times[:, piece]

        if allowed[0]:
            closure_cost = cost + lam * (
                np.arange(lap_count) != starting_lap
            )
            ending_lap = int(np.argmin(closure_cost))
            final_cost = closure_cost[ending_lap]
        else:
            ending_lap = starting_lap
            final_cost = cost[ending_lap]

        path = np.empty(piece_count, dtype=int)
        path[-1] = ending_lap
        for piece in range(piece_count - 1, 0, -1):
            path[piece - 1] = back[piece, path[piece]]
        raw_time = float(times[path, np.arange(piece_count)].sum())
        switches = int(np.sum(path[1:] != path[:-1]))
        if path[-1] != path[0]:
            switches += 1
        candidate = (float(final_cost), raw_time, path, switches)
        if best is None or candidate[0] < best[0]:
            best = candidate
    _, raw_time, path, switches = best
    return raw_time, path, switches


def noisy_boundary_trials(
    base_boundaries_s,
    sigma_s,
    *,
    n,
    rng,
    official_anchor_mask=None,
    cyclic=False,
    max_attempt_factor=30,
):
    """Draw positive noisy piece-time arrays with an explicit RNG."""
    base = np.asarray(base_boundaries_s, dtype=float)
    sigma = np.asarray(sigma_s, dtype=float)
    if base.shape != sigma.shape:
        raise ValueError("base boundaries and sigma must have equal shape")
    if official_anchor_mask is None:
        official = np.zeros(base.shape[1], dtype=bool)
    else:
        official = np.asarray(official_anchor_mask, dtype=bool)
    trials = []
    attempts = 0
    while len(trials) < n and attempts < n * max_attempt_factor:
        attempts += 1
        noise = rng.normal(0.0, 1.0, size=base.shape) * sigma
        if cyclic:
            noise[:, -1] = noise[:, 0]
        else:
            noise[:, official] = 0.0
        piece_times = np.diff(base + noise, axis=1)
        if np.all(piece_times > 0):
            trials.append(piece_times)
    if len(trials) < n:
        raise RuntimeError("insufficient positive noise trials")
    return trials


def inject_block_gain(piece_times_s, injected_lap, pieces, delta_s):
    """Make one lap beat the best existing block by exactly delta seconds."""
    times = np.asarray(piece_times_s, dtype=float).copy()
    pieces = np.asarray(pieces, dtype=int)
    block_totals = times[:, pieces].sum(axis=1)
    best_lap = int(np.argmin(block_totals))
    best_vector = times[best_lap, pieces]
    target_total = block_totals[best_lap] - delta_s
    if target_total <= 0:
        raise ValueError("injected gain makes block time non-positive")
    times[injected_lap, pieces] = (
        best_vector * target_total / best_vector.sum()
    )
    return times


def detection_rate(
    base_boundaries_s,
    sigma_s,
    *,
    allowed,
    lam,
    pieces,
    injected_lap,
    delta_s,
    n,
    rng,
    official_anchor_mask=None,
    cyclic=False,
):
    """Return the probability that a known injected block is selected."""
    base = np.asarray(base_boundaries_s, dtype=float)
    injected_times = inject_block_gain(
        np.diff(base, axis=1), injected_lap, pieces, delta_s
    )
    injected_boundaries = np.concatenate([
        base[:, [0]],
        base[:, [0]] + np.cumsum(injected_times, axis=1),
    ], axis=1)
    trials = noisy_boundary_trials(
        injected_boundaries,
        sigma_s,
        n=n,
        rng=rng,
        official_anchor_mask=official_anchor_mask,
        cyclic=cyclic,
    )
    hits = 0
    pieces = np.asarray(pieces, dtype=int)
    for times in trials:
        _, path, _ = penalised_cyclic_selection(times, allowed, lam)
        hits += int(np.all(path[pieces] == injected_lap))
    return hits / n, injected_times[injected_lap].sum()
