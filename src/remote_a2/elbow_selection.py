#!/usr/bin/env python3
"""Scale-invariant multiscale elbow selection for descending score curves."""

from __future__ import annotations

import math
import statistics


ELBOW_WINDOWS = (128, 256, 512, 1024)


def _linear_sse(x: list[float], y: list[float]) -> float:
    x_mean = sum(x) / len(x)
    y_mean = sum(y) / len(y)
    denominator = sum((value - x_mean) ** 2 for value in x)
    slope = (
        sum(
            (x_value - x_mean) * (y_value - y_mean)
            for x_value, y_value in zip(x, y)
        )
        / denominator
        if denominator
        else 0.0
    )
    return sum(
        (y_value - (y_mean + slope * (x_value - x_mean))) ** 2
        for x_value, y_value in zip(x, y)
    )


def _piecewise_elbow(
    values: list[float],
    min_segment: int = 5,
) -> dict | None:
    """Fit two lines to a descending curve and return the split rank."""
    if len(values) < 2 * min_segment:
        return None
    high, low = values[0], values[-1]
    if not math.isfinite(high) or not math.isfinite(low) or high <= low:
        return None

    count = len(values)
    x = [index / (count - 1) for index in range(count)]
    y = [(value - low) / (high - low) for value in values]
    one_line_sse = _linear_sse(x, y)
    if one_line_sse <= 1e-15:
        return None

    candidates = []
    for split in range(min_segment, count - min_segment + 1):
        error = _linear_sse(x[:split], y[:split])
        error += _linear_sse(x[split:], y[split:])
        candidates.append((error, split))
    two_line_sse, split = min(candidates)
    return {
        "window": count,
        "cutoff_rank": split,
        "one_line_sse": one_line_sse,
        "two_line_sse": two_line_sse,
        "fit_improvement": 1.0 - two_line_sse / one_line_sse,
    }


def select_elbow_cutoff(
    values: list[float],
    windows: tuple[int, ...] = ELBOW_WINDOWS,
    min_segment: int = 5,
    min_improvement: float = 0.5,
) -> tuple[int | None, dict]:
    """Return the stable elbow rank for a descending positive score prefix."""
    positive = [
        float(value)
        for value in values
        if math.isfinite(float(value)) and float(value) > 0
    ]
    diagnostics = {
        "method": "multiscale_piecewise_linear",
        "positive_targets": len(positive),
        "windows_requested": list(windows),
        "min_segment": min_segment,
        "min_fit_improvement": min_improvement,
    }
    if len(positive) < 2 * min_segment:
        diagnostics.update(
            status="no_significant_elbow",
            reason="too_few_positive_targets",
        )
        return None, diagnostics
    if any(left < right for left, right in zip(positive, positive[1:])):
        raise ValueError("elbow scores must be sorted descending")

    usable_windows = [window for window in windows if window <= len(positive)]
    if not usable_windows:
        usable_windows = [len(positive)]
    fits = [
        fit
        for window in usable_windows
        if (
            fit := _piecewise_elbow(
                positive[:window],
                min_segment,
            )
        )
        is not None
    ]
    strong_fits = [
        fit for fit in fits if fit["fit_improvement"] >= min_improvement
    ]
    diagnostics["fits"] = fits
    if not strong_fits:
        diagnostics.update(
            status="no_significant_elbow",
            reason="piecewise_fit_not_better_than_single_line",
        )
        return None, diagnostics

    cutoff = int(
        statistics.median_low(
            sorted(fit["cutoff_rank"] for fit in strong_fits)
        )
    )
    diagnostics.update(
        status="selected",
        cutoff_rank=cutoff,
        cutoff_score=positive[cutoff - 1],
        next_score=positive[cutoff] if cutoff < len(positive) else None,
        contributing_windows=[fit["window"] for fit in strong_fits],
        breakpoint_spread=[
            min(fit["cutoff_rank"] for fit in strong_fits),
            max(fit["cutoff_rank"] for fit in strong_fits),
        ],
    )
    return cutoff, diagnostics


def select_cumulative_knee(
    values: list[float],
    min_distance: float = 0.05,
) -> tuple[int | None, dict]:
    """Find the knee of cumulative positive contribution versus rank."""
    positive = [
        float(value)
        for value in values
        if math.isfinite(float(value)) and float(value) > 0
    ]
    diagnostics = {
        "method": "cumulative_contribution_knee",
        "positive_targets": len(positive),
        "min_knee_distance": min_distance,
    }
    if len(positive) < 2:
        diagnostics.update(
            status="no_significant_elbow",
            reason="too_few_positive_targets",
        )
        return None, diagnostics
    if any(left < right for left, right in zip(positive, positive[1:])):
        raise ValueError("cumulative-knee scores must be sorted descending")

    total = sum(positive)
    if not math.isfinite(total) or total <= 0:
        diagnostics.update(
            status="no_significant_elbow",
            reason="non_positive_total_contribution",
        )
        return None, diagnostics

    cumulative = 0.0
    candidates = []
    count = len(positive)
    for index, value in enumerate(positive, 1):
        cumulative += value
        share = cumulative / total
        distance = share - index / count
        candidates.append((distance, index, share))
    distance, cutoff, share = max(candidates)
    if distance < min_distance:
        diagnostics.update(
            status="no_significant_elbow",
            reason="cumulative_curve_too_close_to_uniform",
            max_knee_distance=distance,
        )
        return None, diagnostics

    diagnostics.update(
        status="selected",
        cutoff_rank=cutoff,
        cutoff_score=positive[cutoff - 1],
        next_score=positive[cutoff] if cutoff < count else None,
        cumulative_positive_share=share,
        max_knee_distance=distance,
    )
    return cutoff, diagnostics
