from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass

import numpy as np

from app.sim_core.distributions import (
    HANDOVER_FIXED_MIN,
    HIST_BIN_WIDTH_MIN,
    HIST_NUM_BINS,
    HORIZON_MINUTES,
    INTRA_HOUR_WEIGHTS,
    PREP_GAMMA_SHAPE,
    RETURN_TRIP_RATIO,
    ROAD_WINDING_FACTOR,
    SUB_INTERVALS,
    SimulationParams,
    compute_effective_zone_rates,
    percentiles_from_histogram,
    sample_poisson_knuth,
)
from app.sim_core.topology import CityTopology


@dataclass(slots=True)
class ZoneSimulationResult:
    """Aggregated Monte Carlo statistics for a single dark-store zone."""

    zone_id: str
    zone_name: str
    tier: str
    lat: float
    lon: float
    x_km: float
    y_km: float
    active_riders: int
    demand_rate: float
    breach_prob: float
    eta_p10: float
    eta_p50: float
    eta_p90: float
    eta_p99: float
    eta_mean: float
    var_95: float
    rider_utilization: float


@dataclass(slots=True)
class SimulationResult:
    """Full city-wide simulation output."""

    engine_used: str
    num_paths: int
    duration_ms: float
    city_breach_prob: float
    city_eta_p10: float
    city_eta_p50: float
    city_eta_p90: float
    city_eta_p99: float
    city_eta_mean: float
    city_var_95: float
    total_orders_simulated: int
    zones: list[ZoneSimulationResult]


def run_simulation_naive(
    topology: CityTopology,
    params: SimulationParams,
    rider_overrides: np.ndarray | None = None,
) -> SimulationResult:
    """Pure Python baseline Monte Carlo engine for speedup benchmarking and cross-verification."""
    t0 = time.perf_counter()
    arrays = topology.to_arrays(rider_overrides=rider_overrides)
    effective_lambda, effective_riders, effective_base_speed, prep_scale = (
        compute_effective_zone_rates(
            arrays["base_demand"],
            arrays["base_riders"],
            arrays["base_speed_kmh"],
            arrays["congestion_factor"],
            params,
            zone_tiers=tuple(z.tier for z in topology.zones),
        )
    )

    n_zones = topology.num_zones
    base_pickers = arrays["base_pickers"]
    radius_km = arrays["radius_km"]

    zone_hist = np.zeros((n_zones, HIST_NUM_BINS), dtype=np.float64)
    zone_orders = [0] * n_zones
    zone_breaches = [0] * n_zones
    zone_eta_sum = [0.0] * n_zones
    zone_busy_sum = [0.0] * n_zones

    traffic_sigma = 0.14 + 0.12 * params.rain_severity
    sub_duration = HORIZON_MINUTES / SUB_INTERVALS

    for path_idx in range(params.num_paths):
        rng = random.Random(params.seed * 1_000_003 + path_idx + 17)
        # Correlated city-wide traffic shock per Monte Carlo path
        xi_traffic = math.exp(rng.gauss(0.0, traffic_sigma))

        for z in range(n_zones):
            n_riders = int(effective_riders[z])
            n_pickers = int(base_pickers[z])
            rider_free = [0.0] * n_riders
            picker_free = [0.0] * n_pickers
            zone_speed = float(effective_base_speed[z]) / xi_traffic
            zone_rad = float(radius_km[z])
            lam_hr = float(effective_lambda[z])

            # Sample inhomogeneous Poisson arrivals across 4 15-minute buckets
            arrivals: list[float] = []
            for b_idx in range(SUB_INTERVALS):
                lam_bucket = (lam_hr / SUB_INTERVALS) * INTRA_HOUR_WEIGHTS[b_idx]
                k = sample_poisson_knuth(lam_bucket, rng)
                t_start = b_idx * sub_duration
                for _ in range(k):
                    arrivals.append(t_start + rng.random() * sub_duration)
            arrivals.sort()

            for t_arr in arrivals:
                # 1. Earliest available picker
                p_idx = 0
                min_p = picker_free[0]
                for pi in range(1, n_pickers):
                    if picker_free[pi] < min_p:
                        min_p = picker_free[pi]
                        p_idx = pi
                prep_start = t_arr if t_arr > min_p else min_p
                prep_time = rng.gammavariate(PREP_GAMMA_SHAPE, prep_scale)
                ready_time = prep_start + prep_time
                picker_free[p_idx] = ready_time

                # 2. Earliest available rider
                r_idx = 0
                min_r = rider_free[0]
                for ri in range(1, n_riders):
                    if rider_free[ri] < min_r:
                        min_r = rider_free[ri]
                        r_idx = ri
                dispatch_time = ready_time if ready_time > min_r else min_r

                # 3. Delivery distance + micro-traffic jitter
                dist = (0.35 + 0.65 * rng.random()) * zone_rad * ROAD_WINDING_FACTOR
                micro_jitter = math.exp(rng.gauss(0.0, 0.15))
                out_min = (dist / zone_speed) * 60.0 * micro_jitter + HANDOVER_FIXED_MIN
                ret_min = RETURN_TRIP_RATIO * out_min
                rider_free[r_idx] = dispatch_time + out_min + ret_min

                eta = (dispatch_time - t_arr) + out_min
                zone_orders[z] += 1
                zone_eta_sum[z] += eta
                zone_busy_sum[z] += out_min + ret_min
                if eta > params.sla_threshold_min:
                    zone_breaches[z] += 1

                b = int(eta / HIST_BIN_WIDTH_MIN)
                if b < 0:
                    b = 0
                elif b >= HIST_NUM_BINS:
                    b = HIST_NUM_BINS - 1
                zone_hist[z, b] += 1.0

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    zone_results: list[ZoneSimulationResult] = []
    total_orders = 0
    total_breaches = 0
    total_eta_sum = 0.0
    city_hist = zone_hist.sum(axis=0)

    for z_idx, z_spec in enumerate(topology.zones):
        orders = zone_orders[z_idx]
        total_orders += orders
        total_breaches += zone_breaches[z_idx]
        total_eta_sum += zone_eta_sum[z_idx]
        n_riders = int(effective_riders[z_idx])
        p10, p50, p90, p99, var95 = percentiles_from_histogram(zone_hist[z_idx])
        util = min(
            1.0,
            zone_busy_sum[z_idx] / max(1.0, params.num_paths * n_riders * HORIZON_MINUTES),
        )
        zone_results.append(
            ZoneSimulationResult(
                zone_id=z_spec.zone_id,
                zone_name=z_spec.name,
                tier=z_spec.tier,
                lat=z_spec.lat,
                lon=z_spec.lon,
                x_km=z_spec.x_km,
                y_km=z_spec.y_km,
                active_riders=n_riders,
                demand_rate=round(float(effective_lambda[z_idx]), 3),
                breach_prob=round(zone_breaches[z_idx] / max(1, orders), 5),
                eta_p10=p10,
                eta_p50=p50,
                eta_p90=p90,
                eta_p99=p99,
                eta_mean=round(zone_eta_sum[z_idx] / max(1, orders), 3),
                var_95=var95,
                rider_utilization=round(util, 4),
            )
        )

    c_p10, c_p50, c_p90, c_p99, c_var95 = percentiles_from_histogram(city_hist)
    return SimulationResult(
        engine_used="naive_python",
        num_paths=params.num_paths,
        duration_ms=round(elapsed_ms, 2),
        city_breach_prob=round(total_breaches / max(1, total_orders), 5),
        city_eta_p10=c_p10,
        city_eta_p50=c_p50,
        city_eta_p90=c_p90,
        city_eta_p99=c_p99,
        city_eta_mean=round(total_eta_sum / max(1, total_orders), 3),
        city_var_95=c_var95,
        total_orders_simulated=total_orders,
        zones=zone_results,
    )
