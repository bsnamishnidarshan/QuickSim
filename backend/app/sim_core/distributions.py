from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from app.sim_core.topology import diurnal_demand_multiplier

# Simulation physical constants shared between Naive and Numba engines
HORIZON_MINUTES: float = 60.0
SUB_INTERVALS: int = 4
# Intra-hour inhomogeneous Poisson burst weights (sum == 4.0)
INTRA_HOUR_WEIGHTS: tuple[float, float, float, float] = (0.82, 1.18, 1.14, 0.86)

PREP_GAMMA_SHAPE: float = 3.2
PREP_GAMMA_BASE_SCALE: float = 0.92
ROAD_WINDING_FACTOR: float = 1.35
HANDOVER_FIXED_MIN: float = 0.80
RETURN_TRIP_RATIO: float = 0.85

# Order-level ETA histogram configuration (0.25 min = 15 sec bins up to 60 min)
HIST_NUM_BINS: int = 240
HIST_BIN_WIDTH_MIN: float = 0.25


@dataclass(frozen=True, slots=True)
class SimulationParams:
    """Scenario parameters controlling stochastic demand, prep, traffic, and fleet."""

    num_paths: int = 50_000
    rain_severity: float = 0.2
    surge_multiplier: float = 1.0
    rider_dropout: float = 0.0
    hour_of_day: int = 19
    sla_threshold_min: float = 15.0
    seed: int = 42
    shock_profile: str = "uniform"  # "uniform" | "cbd_hotspot"


def compute_effective_zone_rates(
    base_demand: np.ndarray,
    base_riders: np.ndarray,
    base_speed_kmh: np.ndarray,
    congestion_factor: np.ndarray,
    params: SimulationParams,
    zone_tiers: tuple[str, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute deterministic scenario-adjusted rates before Monte Carlo shock sampling."""
    diurnal = diurnal_demand_multiplier(params.hour_of_day)

    if params.shock_profile == "cbd_hotspot" and zone_tiers is not None:
        surge_vec = np.ones(len(base_demand), dtype=np.float64)
        rain_vec = np.ones(len(base_demand), dtype=np.float64) * params.rain_severity
        drop_vec = np.ones(len(base_demand), dtype=np.float64) * params.rider_dropout
        for i, tier in enumerate(zone_tiers):
            if "CBD" in tier or "Tech" in tier:
                surge_vec[i] = params.surge_multiplier
                rain_vec[i] = params.rain_severity
                drop_vec[i] = params.rider_dropout
            elif "Residential" in tier:
                surge_vec[i] = 1.0 + 0.30 * (params.surge_multiplier - 1.0)
                rain_vec[i] = 0.45 * params.rain_severity
                drop_vec[i] = 0.35 * params.rider_dropout
            else:
                surge_vec[i] = 0.90 if params.surge_multiplier >= 1.0 else params.surge_multiplier
                rain_vec[i] = 0.20 * params.rain_severity
                drop_vec[i] = 0.0
    else:
        surge_vec = np.full(len(base_demand), params.surge_multiplier, dtype=np.float64)
        rain_vec = np.full(len(base_demand), params.rain_severity, dtype=np.float64)
        drop_vec = np.full(len(base_demand), params.rider_dropout, dtype=np.float64)

    rain_demand_lift = 1.0 + 0.18 * rain_vec
    effective_lambda = base_demand * diurnal * surge_vec * rain_demand_lift

    effective_riders = np.maximum(
        1,
        np.rint(base_riders.astype(np.float64) * (1.0 - drop_vec)).astype(np.int32),
    )

    rain_speed_penalty = 1.0 + 0.45 * rain_vec
    effective_base_speed = base_speed_kmh / (congestion_factor * rain_speed_penalty)
    prep_scale = PREP_GAMMA_BASE_SCALE * (1.0 + 0.16 * max(0.0, float(surge_vec.mean()) - 1.0))

    return effective_lambda, effective_riders, effective_base_speed, prep_scale


def sample_poisson_knuth(lam: float, rng: random.Random) -> int:
    """Sample Poisson(lam) using Knuth/Gaussian-approximation in pure Python."""
    if lam <= 0.0:
        return 0
    if lam < 30.0:
        limit = math.exp(-lam)
        k = 0
        p = 1.0
        while p > limit:
            k += 1
            p *= rng.random()
        return k - 1
    # Ahrens-Dieter / normal approximation with continuity for larger rates
    # Using exact rejection-free PTRS algorithm for high accuracy
    slam = math.sqrt(lam)
    loglam = math.log(lam)
    b = 0.931 + 2.53 * slam
    a = -0.059 + 0.02483 * b
    invalpha = 1.1239 + 1.1328 / (b - 3.4)
    vr = 0.9277 - 3.6224 / (b - 2.0)
    while True:
        u = rng.random() - 0.5
        v = rng.random()
        us = 0.5 - abs(u)
        k = int(math.floor((2.0 * a / us + b) * u + lam + 0.43))
        if k < 0:
            continue
        if us >= 0.07 and v <= vr:
            return k
        if us < 0.013 and v > us:
            continue
        if (math.log(v) + math.log(invalpha) - math.log(a / (us * us) + b)) <= (
            -lam + k * loglam - math.lgamma(k + 1.0)
        ):
            return k


def percentiles_from_histogram(hist: np.ndarray) -> tuple[float, float, float, float, float]:
    """Compute (p10, p50, p90, p99, var95) in minutes from an order ETA histogram."""
    total = float(hist.sum())
    if total <= 0.0:
        return (0.0, 0.0, 0.0, 0.0, 0.0)
    cdf = np.cumsum(hist) / total
    targets = (0.10, 0.50, 0.90, 0.99, 0.95)
    out: list[float] = []
    for q in targets:
        idx = int(np.searchsorted(cdf, q, side="left"))
        idx = min(idx, len(hist) - 1)
        prev_cdf = float(cdf[idx - 1]) if idx > 0 else 0.0
        curr_cdf = float(cdf[idx])
        frac = (q - prev_cdf) / max(curr_cdf - prev_cdf, 1e-12)
        val = (idx + max(0.0, min(1.0, frac))) * HIST_BIN_WIDTH_MIN
        out.append(round(val, 3))
    return (out[0], out[1], out[2], out[3], out[4])
