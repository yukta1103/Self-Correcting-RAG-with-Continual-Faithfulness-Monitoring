"""Drift detection over the feedback log's faithfulness scores.

Deliberately simple (rolling-window mean comparison, not a full statistical test like PSI
or KL-divergence) — the point of a portfolio-scale drift detector isn't statistical rigor,
it's demonstrating the PATTERN: compare a recent window against a historical baseline and
flag when it degrades beyond a threshold. Swap in a more rigorous test if you have enough
real production volume for one to be meaningful (a few hundred+ data points per window).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class DriftReport:
    baseline_mean: float
    recent_mean: float
    delta: float                # recent - baseline (negative = degradation)
    is_drifting: bool
    baseline_n: int
    recent_n: int


def detect_faithfulness_drift(
    faithfulness_scores: list[float],
    window_size: int = 20,
    drift_threshold: float = 0.15,
) -> DriftReport | None:
    """Compare the most recent `window_size` faithfulness scores against the
    `window_size` scores immediately before that, in chronological order (oldest first).

    Returns None if there isn't enough history yet (need at least 2 full windows).
    Flags drift if the recent window's mean has dropped by more than `drift_threshold`
    compared to the baseline window's mean.
    """
    if len(faithfulness_scores) < window_size * 2:
        return None

    baseline_window = faithfulness_scores[-window_size * 2:-window_size]
    recent_window = faithfulness_scores[-window_size:]

    baseline_mean = sum(baseline_window) / len(baseline_window)
    recent_mean = sum(recent_window) / len(recent_window)
    delta = recent_mean - baseline_mean

    return DriftReport(
        baseline_mean=baseline_mean,
        recent_mean=recent_mean,
        delta=delta,
        is_drifting=delta < -drift_threshold,
        baseline_n=len(baseline_window),
        recent_n=len(recent_window),
    )


def detect_unsupported_rate_spike(
    is_supported_flags: list[bool],
    window_size: int = 20,
    spike_threshold: float = 0.20,
) -> DriftReport | None:
    """Same pattern as detect_faithfulness_drift, but tracking the unsupported-answer RATE
    rather than the average score. A rate-based view catches a different failure mode:
    faithfulness scores could stay high on average while a growing minority of answers
    fail outright — averages can hide that, rates surface it directly.
    """
    if len(is_supported_flags) < window_size * 2:
        return None

    baseline_window = is_supported_flags[-window_size * 2:-window_size]
    recent_window = is_supported_flags[-window_size:]

    baseline_unsupported_rate = 1 - (sum(baseline_window) / len(baseline_window))
    recent_unsupported_rate = 1 - (sum(recent_window) / len(recent_window))
    delta = recent_unsupported_rate - baseline_unsupported_rate

    return DriftReport(
        baseline_mean=baseline_unsupported_rate,
        recent_mean=recent_unsupported_rate,
        delta=delta,
        is_drifting=delta > spike_threshold,
        baseline_n=len(baseline_window),
        recent_n=len(recent_window),
    )