from __future__ import annotations

import numpy as np
from app.sim_core.distributions import SimulationParams
from app.sim_core.engine_naive import run_simulation_naive
from app.sim_core.engine_numba import run_simulation_numba
from app.sim_core.topology import build_default_topology


def test_numba_determinism_same_seed() -> None:
    topo = build_default_topology()
    params = SimulationParams(num_paths=800, rain_severity=0.35, surge_multiplier=1.3, seed=1234)
    res_a = run_simulation_numba(topo, params)
    res_b = run_simulation_numba(topo, params)

    assert res_a.total_orders_simulated == res_b.total_orders_simulated
    assert res_a.city_breach_prob == res_b.city_breach_prob
    assert res_a.city_eta_p90 == res_b.city_eta_p90
    for za, zb in zip(res_a.zones, res_b.zones, strict=True):
        assert za.breach_prob == zb.breach_prob
        assert za.eta_p50 == zb.eta_p50


def test_chunked_execution_matches_single_shot() -> None:
    topo = build_default_topology()
    params = SimulationParams(num_paths=1000, rain_severity=0.2, surge_multiplier=1.1, seed=99)
    progress_calls: list[tuple[int, int]] = []

    res_single = run_simulation_numba(topo, params)
    res_chunked = run_simulation_numba(
        topo,
        params,
        chunk_size=250,
        progress_callback=lambda c, t, _b: progress_calls.append((c, t)),
    )

    assert progress_calls == [(250, 1000), (500, 1000), (750, 1000), (1000, 1000)]
    assert res_single.total_orders_simulated == res_chunked.total_orders_simulated
    assert res_single.city_breach_prob == res_chunked.city_breach_prob


def test_monotonicity_under_rain_surge_and_dropout() -> None:
    topo = build_default_topology()
    baseline = run_simulation_numba(
        topo,
        SimulationParams(num_paths=3000, rain_severity=0.0, surge_multiplier=1.0, rider_dropout=0.0, seed=7),
    )
    heavy_rain = run_simulation_numba(
        topo,
        SimulationParams(num_paths=3000, rain_severity=0.85, surge_multiplier=1.0, rider_dropout=0.0, seed=7),
    )
    high_surge = run_simulation_numba(
        topo,
        SimulationParams(num_paths=3000, rain_severity=0.0, surge_multiplier=2.1, rider_dropout=0.0, seed=7),
    )
    high_dropout = run_simulation_numba(
        topo,
        SimulationParams(num_paths=3000, rain_severity=0.0, surge_multiplier=1.0, rider_dropout=0.40, seed=7),
    )

    assert heavy_rain.city_breach_prob > baseline.city_breach_prob
    assert heavy_rain.city_eta_p90 > baseline.city_eta_p90

    assert high_surge.city_breach_prob > baseline.city_breach_prob
    assert high_surge.total_orders_simulated > baseline.total_orders_simulated

    assert high_dropout.city_breach_prob > baseline.city_breach_prob
    assert sum(z.active_riders for z in high_dropout.zones) < sum(z.active_riders for z in baseline.zones)


def test_naive_and_numba_statistical_agreement() -> None:
    topo = build_default_topology()
    params = SimulationParams(num_paths=2000, rain_severity=0.25, surge_multiplier=1.2, seed=42)
    naive_res = run_simulation_naive(topo, params)
    numba_res = run_simulation_numba(topo, params)

    assert abs(naive_res.city_breach_prob - numba_res.city_breach_prob) < 0.03
    assert abs(naive_res.city_eta_mean - numba_res.city_eta_mean) < 0.6
    assert abs(naive_res.city_eta_p50 - numba_res.city_eta_p50) < 0.6


def test_rider_override_conservation() -> None:
    topo = build_default_topology()
    overrides = np.array([z.base_riders + 1 for z in topo.zones], dtype=np.int32)
    res = run_simulation_numba(
        topo,
        SimulationParams(num_paths=500, rider_dropout=0.0, seed=11),
        rider_overrides=overrides,
    )
    assert sum(z.active_riders for z in res.zones) == int(overrides.sum())


def test_cbd_hotspot_profile_concentrates_risk() -> None:
    topo = build_default_topology()
    res = run_simulation_numba(
        topo,
        SimulationParams(
            num_paths=1000,
            rain_severity=0.3,
            surge_multiplier=1.6,
            rider_dropout=0.15,
            hour_of_day=20,
            shock_profile="cbd_hotspot",
            seed=21,
        ),
    )
    cbd_avg = sum(z.breach_prob for z in res.zones if "CBD" in z.tier) / sum(
        1 for z in res.zones if "CBD" in z.tier
    )
    outer_avg = sum(z.breach_prob for z in res.zones if "Outer" in z.tier) / sum(
        1 for z in res.zones if "Outer" in z.tier
    )
    assert cbd_avg > outer_avg + 0.15
