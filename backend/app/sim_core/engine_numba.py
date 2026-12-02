from __future__ import annotations

import math
import time
from collections.abc import Callable

import numpy as np
from numba import get_num_threads, get_thread_id, njit, prange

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
)
from app.sim_core.engine_naive import SimulationResult, ZoneSimulationResult
from app.sim_core.topology import CityTopology

_MAX_RIDERS_CAP = 128
_MAX_PICKERS_CAP = 32
_MAX_ORDERS_PER_ZONE_PATH = 512


@njit(inline="always")
def _splitmix64(state: np.uint64) -> tuple[np.uint64, np.uint64]:
    state = np.uint64(state + np.uint64(0x9E3779B97F4A7C15))
    z = state
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    z = z ^ (z >> np.uint64(31))
    return state, z


@njit(inline="always")
def _rand_uniform(state: np.uint64) -> tuple[np.uint64, float]:
    state, z = _splitmix64(state)
    # Use top 53 bits for double in (0, 1)
    u = ((z >> np.uint64(11)) + np.uint64(1)) * (1.0 / 9007199254740993.0)
    return state, float(u)


@njit(inline="always")
def _rand_normal(state: np.uint64) -> tuple[np.uint64, float]:
    state, u1 = _rand_uniform(state)
    state, u2 = _rand_uniform(state)
    r = math.sqrt(-2.0 * math.log(u1))
    theta = 6.283185307179586 * u2
    return state, r * math.cos(theta)


@njit(inline="always")
def _rand_gamma(state: np.uint64, shape: float, scale: float) -> tuple[np.uint64, float]:
    """Marsaglia-Tsang Gamma sampler for shape >= 1.0."""
    d = shape - 1.0 / 3.0
    c = 1.0 / math.sqrt(9.0 * d)
    while True:
        state, x = _rand_normal(state)
        v = 1.0 + c * x
        if v <= 0.0:
            continue
        v = v * v * v
        state, u = _rand_uniform(state)
        if u < 1.0 - 0.0331 * x * x * x * x:
            return state, d * v * scale
        if math.log(u) < 0.5 * x * x + d * (1.0 - v + math.log(v)):
            return state, d * v * scale


@njit(inline="always")
def _rand_poisson(state: np.uint64, lam: float) -> tuple[np.uint64, int]:
    """Sample Poisson(lam) using Knuth for small lambda and PTRS for large lambda."""
    if lam <= 0.0:
        return state, 0
    if lam < 30.0:
        limit = math.exp(-lam)
        k = 0
        p = 1.0
        while p > limit:
            k += 1
            state, u = _rand_uniform(state)
            p *= u
        return state, k - 1

    slam = math.sqrt(lam)
    loglam = math.log(lam)
    b = 0.931 + 2.53 * slam
    a = -0.059 + 0.02483 * b
    invalpha = 1.1239 + 1.1328 / (b - 3.4)
    vr = 0.9277 - 3.6224 / (b - 2.0)
    while True:
        state, u_raw = _rand_uniform(state)
        u = u_raw - 0.5
        state, v = _rand_uniform(state)
        us = 0.5 - abs(u)
        k = int(math.floor((2.0 * a / us + b) * u + lam + 0.43))
        if k < 0:
            continue
        if us >= 0.07 and v <= vr:
            return state, k
        if us < 0.013 and v > us:
            continue
        if (math.log(v) + math.log(invalpha) - math.log(a / (us * us) + b)) <= (
            -lam + k * loglam - math.lgamma(k + 1.0)
        ):
            return state, k


@njit(inline="always")
def _insertion_sort(arr: np.ndarray, n: int) -> None:
    for i in range(1, n):
        key = arr[i]
        j = i - 1
        while j >= 0 and arr[j] > key:
            arr[j + 1] = arr[j]
            j -= 1
        arr[j + 1] = key


@njit(parallel=True, fastmath=False, cache=True)
def _simulate_chunk_numba(
    n_paths: int,
    path_offset: int,
    seed: int,
    effective_lambda: np.ndarray,
    effective_riders: np.ndarray,
    base_pickers: np.ndarray,
    radius_km: np.ndarray,
    effective_base_speed: np.ndarray,
    prep_scale: float,
    traffic_sigma: float,
    sla_threshold_min: float,
    intra_weights: np.ndarray,
    n_threads: int,
    hist_buf: np.ndarray,
    orders_buf: np.ndarray,
    breaches_buf: np.ndarray,
    eta_sum_buf: np.ndarray,
    busy_sum_buf: np.ndarray,
) -> None:
    n_zones = effective_lambda.shape[0]
    sub_duration = HORIZON_MINUTES / SUB_INTERVALS

    for p in prange(n_paths):
        tid = get_thread_id() % n_threads
        # Deterministic per-path state independent of thread scheduling
        state = np.uint64(seed) * np.uint64(6364136223846793005) + np.uint64(
            path_offset + p + 1
        ) * np.uint64(1442695040888963407)
        state, _ = _splitmix64(state)

        state, z_traffic = _rand_normal(state)
        xi_traffic = math.exp(traffic_sigma * z_traffic)

        rider_free = np.zeros(_MAX_RIDERS_CAP, dtype=np.float64)
        picker_free = np.zeros(_MAX_PICKERS_CAP, dtype=np.float64)
        arrivals = np.zeros(_MAX_ORDERS_PER_ZONE_PATH, dtype=np.float64)

        for z in range(n_zones):
            n_riders = int(effective_riders[z])
            if n_riders > _MAX_RIDERS_CAP:
                n_riders = _MAX_RIDERS_CAP
            n_pickers = int(base_pickers[z])
            if n_pickers > _MAX_PICKERS_CAP:
                n_pickers = _MAX_PICKERS_CAP

            for ri in range(n_riders):
                rider_free[ri] = 0.0
            for pi in range(n_pickers):
                picker_free[pi] = 0.0

            zone_speed = effective_base_speed[z] / xi_traffic
            zone_rad = radius_km[z]
            lam_hr = effective_lambda[z]

            n_arr = 0
            for b_idx in range(SUB_INTERVALS):
                lam_bucket = (lam_hr / SUB_INTERVALS) * intra_weights[b_idx]
                state, k = _rand_poisson(state, lam_bucket)
                t_start = b_idx * sub_duration
                for _ in range(k):
                    state, u = _rand_uniform(state)
                    if n_arr < _MAX_ORDERS_PER_ZONE_PATH:
                        arrivals[n_arr] = t_start + u * sub_duration
                        n_arr += 1

            if n_arr > 1:
                _insertion_sort(arrivals, n_arr)

            local_breaches = 0
            local_eta_sum = 0.0
            local_busy_sum = 0.0

            for oi in range(n_arr):
                t_arr = arrivals[oi]

                p_idx = 0
                min_p = picker_free[0]
                for pi in range(1, n_pickers):
                    if picker_free[pi] < min_p:
                        min_p = picker_free[pi]
                        p_idx = pi
                prep_start = t_arr if t_arr > min_p else min_p
                state, prep_time = _rand_gamma(state, PREP_GAMMA_SHAPE, prep_scale)
                ready_time = prep_start + prep_time
                picker_free[p_idx] = ready_time

                r_idx = 0
                min_r = rider_free[0]
                for ri in range(1, n_riders):
                    if rider_free[ri] < min_r:
                        min_r = rider_free[ri]
                        r_idx = ri
                dispatch_time = ready_time if ready_time > min_r else min_r

                state, u_dist = _rand_uniform(state)
                dist = (0.35 + 0.65 * u_dist) * zone_rad * ROAD_WINDING_FACTOR
                state, z_micro = _rand_normal(state)
                micro_jitter = math.exp(0.15 * z_micro)

                out_min = (dist / zone_speed) * 60.0 * micro_jitter + HANDOVER_FIXED_MIN
                ret_min = RETURN_TRIP_RATIO * out_min
                rider_free[r_idx] = dispatch_time + out_min + ret_min

                eta = (dispatch_time - t_arr) + out_min
                local_eta_sum += eta
                local_busy_sum += out_min + ret_min
                if eta > sla_threshold_min:
                    local_breaches += 1

                b = int(eta / HIST_BIN_WIDTH_MIN)
                if b < 0:
                    b = 0
                elif b >= HIST_NUM_BINS:
                    b = HIST_NUM_BINS - 1
                hist_buf[tid, z, b] += 1.0

            orders_buf[tid, z] += n_arr
            breaches_buf[tid, z] += local_breaches
            eta_sum_buf[tid, z] += local_eta_sum
            busy_sum_buf[tid, z] += local_busy_sum


def warmup_numba(topology: CityTopology) -> None:
    """Compile Numba JIT kernels with a tiny 8-path run so steady-state timing is accurate."""
    run_simulation_numba(
        topology,
        SimulationParams(num_paths=8, seed=1),
    )


def run_simulation_numba(
    topology: CityTopology,
    params: SimulationParams,
    rider_overrides: np.ndarray | None = None,
    chunk_size: int | None = None,
    progress_callback: Callable[[int, int, float], None] | None = None,
) -> SimulationResult:
    """Run parallelized Numba Monte Carlo simulation, optionally chunked with progress callbacks."""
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
    n_threads = max(1, int(get_num_threads()))
    traffic_sigma = 0.14 + 0.12 * params.rain_severity
    intra_weights = np.array(INTRA_HOUR_WEIGHTS, dtype=np.float64)

    hist_buf = np.zeros((n_threads, n_zones, HIST_NUM_BINS), dtype=np.float64)
    orders_buf = np.zeros((n_threads, n_zones), dtype=np.int64)
    breaches_buf = np.zeros((n_threads, n_zones), dtype=np.int64)
    eta_sum_buf = np.zeros((n_threads, n_zones), dtype=np.float64)
    busy_sum_buf = np.zeros((n_threads, n_zones), dtype=np.float64)

    step = chunk_size if chunk_size and chunk_size > 0 else params.num_paths
    completed = 0
    while completed < params.num_paths:
        batch = min(step, params.num_paths - completed)
        _simulate_chunk_numba(
            n_paths=batch,
            path_offset=completed,
            seed=params.seed,
            effective_lambda=effective_lambda,
            effective_riders=effective_riders,
            base_pickers=arrays["base_pickers"],
            radius_km=arrays["radius_km"],
            effective_base_speed=effective_base_speed,
            prep_scale=prep_scale,
            traffic_sigma=traffic_sigma,
            sla_threshold_min=params.sla_threshold_min,
            intra_weights=intra_weights,
            n_threads=n_threads,
            hist_buf=hist_buf,
            orders_buf=orders_buf,
            breaches_buf=breaches_buf,
            eta_sum_buf=eta_sum_buf,
            busy_sum_buf=busy_sum_buf,
        )
        completed += batch
        if progress_callback is not None:
            curr_orders = int(orders_buf.sum())
            curr_breaches = int(breaches_buf.sum())
            interim_breach = curr_breaches / max(1, curr_orders)
            progress_callback(completed, params.num_paths, round(interim_breach, 5))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    zone_hist = hist_buf.sum(axis=0)
    zone_orders = orders_buf.sum(axis=0)
    zone_breaches = breaches_buf.sum(axis=0)
    zone_eta_sum = eta_sum_buf.sum(axis=0)
    zone_busy_sum = busy_sum_buf.sum(axis=0)

    zone_results: list[ZoneSimulationResult] = []
    for z_idx, z_spec in enumerate(topology.zones):
        orders = int(zone_orders[z_idx])
        breaches = int(zone_breaches[z_idx])
        n_riders = int(effective_riders[z_idx])
        p10, p50, p90, p99, var95 = percentiles_from_histogram(zone_hist[z_idx])
        util = min(
            1.0,
            float(zone_busy_sum[z_idx]) / max(1.0, params.num_paths * n_riders * HORIZON_MINUTES),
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
                breach_prob=round(breaches / max(1, orders), 5),
                eta_p10=p10,
                eta_p50=p50,
                eta_p90=p90,
                eta_p99=p99,
                eta_mean=round(float(zone_eta_sum[z_idx]) / max(1, orders), 3),
                var_95=var95,
                rider_utilization=round(util, 4),
            )
        )

    total_orders = int(zone_orders.sum())
    total_breaches = int(zone_breaches.sum())
    total_eta_sum = float(zone_eta_sum.sum())
    city_hist = zone_hist.sum(axis=0)
    c_p10, c_p50, c_p90, c_p99, c_var95 = percentiles_from_histogram(city_hist)

    return SimulationResult(
        engine_used="numba_parallel",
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


@njit(parallel=True, fastmath=False, cache=True)
def _eval_zone_curve_kernel(
    n_paths: int,
    seed: int,
    lam_hr: float,
    candidate_riders: np.ndarray,
    n_pickers: int,
    zone_rad: float,
    zone_base_speed: float,
    prep_scale: float,
    traffic_sigma: float,
    sla_threshold_min: float,
    intra_weights: np.ndarray,
    orders_out: np.ndarray,
    breaches_out: np.ndarray,
) -> None:
    n_cands = candidate_riders.shape[0]
    sub_duration = HORIZON_MINUTES / SUB_INTERVALS
    n_pick = n_pickers if n_pickers <= _MAX_PICKERS_CAP else _MAX_PICKERS_CAP

    for c_idx in prange(n_cands):
        n_riders = int(candidate_riders[c_idx])
        if n_riders < 1:
            n_riders = 1
        elif n_riders > _MAX_RIDERS_CAP:
            n_riders = _MAX_RIDERS_CAP

        rider_free = np.zeros(_MAX_RIDERS_CAP, dtype=np.float64)
        picker_free = np.zeros(_MAX_PICKERS_CAP, dtype=np.float64)
        arrivals = np.zeros(_MAX_ORDERS_PER_ZONE_PATH, dtype=np.float64)

        tot_orders = 0
        tot_breaches = 0
        for p in range(n_paths):
            # Common random numbers across candidate rider counts for smooth monotone curves!
            state = np.uint64(seed) * np.uint64(6364136223846793005) + np.uint64(p + 1) * np.uint64(
                1442695040888963407
            )
            state, _ = _splitmix64(state)
            state, z_traffic = _rand_normal(state)
            xi_traffic = math.exp(traffic_sigma * z_traffic)
            zone_speed = zone_base_speed / xi_traffic

            for ri in range(n_riders):
                rider_free[ri] = 0.0
            for pi in range(n_pick):
                picker_free[pi] = 0.0

            n_arr = 0
            for b_idx in range(SUB_INTERVALS):
                lam_bucket = (lam_hr / SUB_INTERVALS) * intra_weights[b_idx]
                state, k = _rand_poisson(state, lam_bucket)
                t_start = b_idx * sub_duration
                for _ in range(k):
                    state, u = _rand_uniform(state)
                    if n_arr < _MAX_ORDERS_PER_ZONE_PATH:
                        arrivals[n_arr] = t_start + u * sub_duration
                        n_arr += 1
            if n_arr > 1:
                _insertion_sort(arrivals, n_arr)

            for oi in range(n_arr):
                t_arr = arrivals[oi]
                p_idx = 0
                min_p = picker_free[0]
                for pi in range(1, n_pick):
                    if picker_free[pi] < min_p:
                        min_p = picker_free[pi]
                        p_idx = pi
                prep_start = t_arr if t_arr > min_p else min_p
                state, prep_time = _rand_gamma(state, PREP_GAMMA_SHAPE, prep_scale)
                ready_time = prep_start + prep_time
                picker_free[p_idx] = ready_time

                r_idx = 0
                min_r = rider_free[0]
                for ri in range(1, n_riders):
                    if rider_free[ri] < min_r:
                        min_r = rider_free[ri]
                        r_idx = ri
                dispatch_time = ready_time if ready_time > min_r else min_r

                state, u_dist = _rand_uniform(state)
                dist = (0.35 + 0.65 * u_dist) * zone_rad * ROAD_WINDING_FACTOR
                state, z_micro = _rand_normal(state)
                micro_jitter = math.exp(0.15 * z_micro)

                out_min = (dist / zone_speed) * 60.0 * micro_jitter + HANDOVER_FIXED_MIN
                ret_min = RETURN_TRIP_RATIO * out_min
                rider_free[r_idx] = dispatch_time + out_min + ret_min

                eta = (dispatch_time - t_arr) + out_min
                tot_orders += 1
                if eta > sla_threshold_min:
                    tot_breaches += 1

        orders_out[c_idx] = tot_orders
        breaches_out[c_idx] = tot_breaches


def evaluate_zone_breach_curve_numba(
    topology: CityTopology,
    zone_idx: int,
    candidate_riders: list[int],
    params: SimulationParams,
    n_paths: int = 350,
) -> np.ndarray:
    """Evaluate smooth CRN Monte Carlo breach probability curve for one zone across rider counts."""
    arrays = topology.to_arrays()
    zone_tiers = tuple(z.tier for z in topology.zones)
    eff_lambda, _eff_riders, eff_speed, prep_scale = compute_effective_zone_rates(
        arrays["base_demand"],
        arrays["base_riders"],
        arrays["base_speed_kmh"],
        arrays["congestion_factor"],
        params,
        zone_tiers=zone_tiers,
    )

    # Apply same tier dropout scaling as compute_effective_zone_rates
    tier = zone_tiers[zone_idx]
    if params.shock_profile == "cbd_hotspot":
        if "CBD" in tier or "Tech" in tier:
            drop_rate = params.rider_dropout
        elif "Residential" in tier:
            drop_rate = 0.35 * params.rider_dropout
        else:
            drop_rate = 0.0
    else:
        drop_rate = params.rider_dropout

    cand_arr = np.array(
        [max(1, round(r * (1.0 - drop_rate))) for r in candidate_riders],
        dtype=np.int32,
    )
    orders_out = np.zeros(len(candidate_riders), dtype=np.int64)
    breaches_out = np.zeros(len(candidate_riders), dtype=np.int64)
    intra_weights = np.array(INTRA_HOUR_WEIGHTS, dtype=np.float64)
    traffic_sigma = 0.14 + 0.12 * params.rain_severity

    _eval_zone_curve_kernel(
        n_paths=n_paths,
        seed=params.seed + zone_idx * 101,
        lam_hr=float(eff_lambda[zone_idx]),
        candidate_riders=cand_arr,
        n_pickers=int(arrays["base_pickers"][zone_idx]),
        zone_rad=float(arrays["radius_km"][zone_idx]),
        zone_base_speed=float(eff_speed[zone_idx]),
        prep_scale=prep_scale,
        traffic_sigma=traffic_sigma,
        sla_threshold_min=params.sla_threshold_min,
        intra_weights=intra_weights,
        orders_out=orders_out,
        breaches_out=breaches_out,
    )
    probs = breaches_out.astype(np.float64) / np.maximum(1, orders_out).astype(np.float64)
    return np.minimum.accumulate(probs)
