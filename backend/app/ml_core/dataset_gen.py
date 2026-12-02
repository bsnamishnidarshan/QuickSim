from __future__ import annotations

import math

import numpy as np
import pandas as pd

from app.sim_core.distributions import SimulationParams, compute_effective_zone_rates
from app.sim_core.engine_numba import run_simulation_numba
from app.sim_core.topology import CityTopology, build_topology

FEATURE_COLUMNS: list[str] = [
    "hour_sin",
    "hour_cos",
    "rain_severity",
    "surge_multiplier",
    "rider_dropout",
    "base_demand",
    "effective_lambda",
    "active_riders",
    "pickers",
    "radius_km",
    "effective_speed_kmh",
    "congestion_factor",
    "demand_per_rider",
    "demand_per_picker",
    "sla_threshold_min",
]

TARGET_COLUMNS: list[str] = [
    "breach_prob",
    "eta_p10",
    "eta_p50",
    "eta_p90",
    "eta_p99",
    "eta_mean",
    "var_95",
]


def extract_zone_features(
    topology: CityTopology,
    params: SimulationParams,
    rider_overrides: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build deterministic tabular feature matrix (one row per city zone) for ML inference."""
    arrays = topology.to_arrays(rider_overrides=rider_overrides)
    effective_lambda, effective_riders, effective_speed, _ = compute_effective_zone_rates(
        arrays["base_demand"],
        arrays["base_riders"],
        arrays["base_speed_kmh"],
        arrays["congestion_factor"],
        params,
        zone_tiers=tuple(z.tier for z in topology.zones),
    )

    angle = 2.0 * math.pi * (params.hour_of_day % 24) / 24.0
    hour_sin = math.sin(angle)
    hour_cos = math.cos(angle)

    rows: list[dict[str, float]] = []
    for idx, z in enumerate(topology.zones):
        riders_i = float(effective_riders[idx])
        pickers_i = float(arrays["base_pickers"][idx])
        lam_i = float(effective_lambda[idx])
        rows.append(
            {
                "hour_sin": hour_sin,
                "hour_cos": hour_cos,
                "rain_severity": float(params.rain_severity),
                "surge_multiplier": float(params.surge_multiplier),
                "rider_dropout": float(params.rider_dropout),
                "base_demand": float(z.base_demand_per_hr),
                "effective_lambda": lam_i,
                "active_riders": riders_i,
                "pickers": pickers_i,
                "radius_km": float(z.radius_km),
                "effective_speed_kmh": float(effective_speed[idx]),
                "congestion_factor": float(z.congestion_factor),
                "demand_per_rider": lam_i / max(1.0, riders_i),
                "demand_per_picker": lam_i / max(1.0, pickers_i),
                "sla_threshold_min": float(params.sla_threshold_min),
            }
        )
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def generate_zone_hour_dataset(
    num_scenarios: int = 120,
    paths_per_scenario: int = 400,
    seed: int = 42,
    topology: CityTopology | None = None,
) -> pd.DataFrame:
    """Generate labeled zone-hour dataset across Bengaluru, Chennai, and Mumbai rollouts."""
    city_topologies = (
        [topology]
        if topology is not None
        else [build_topology("bengaluru"), build_topology("chennai"), build_topology("mumbai")]
    )
    rng = np.random.default_rng(seed)

    all_frames: list[pd.DataFrame] = []
    for s_idx in range(num_scenarios):
        topo = city_topologies[s_idx % len(city_topologies)]
        base_riders = np.array([z.base_riders for z in topo.zones], dtype=np.int32)
        max_riders = np.array([z.max_riders for z in topo.zones], dtype=np.int32)
        hour = int(rng.integers(0, 24))
        rain = float(np.round(rng.uniform(0.0, 1.0), 3))
        surge = float(np.round(rng.uniform(0.8, 2.8), 3))
        dropout = float(np.round(rng.uniform(0.0, 0.45), 3))
        sla_thresh = float(rng.choice([12.0, 15.0, 18.0, 20.0], p=[0.15, 0.60, 0.15, 0.10]))

        # Perturb zone rider counts and alternate uniform vs localized CBD hotspot shocks
        deltas = rng.integers(-4, 7, size=topo.num_zones)
        rider_overrides = np.clip(base_riders + deltas, 3, max_riders).astype(np.int32)
        shock_profile = "cbd_hotspot" if (s_idx % 2 == 1) else "uniform"

        params = SimulationParams(
            num_paths=paths_per_scenario,
            rain_severity=rain,
            surge_multiplier=surge,
            rider_dropout=dropout,
            hour_of_day=hour,
            sla_threshold_min=sla_thresh,
            seed=seed + s_idx * 97,
            shock_profile=shock_profile,
        )

        feat_df = extract_zone_features(topo, params, rider_overrides=rider_overrides)
        sim_res = run_simulation_numba(topo, params, rider_overrides=rider_overrides)

        feat_df["zone_id"] = [zr.zone_id for zr in sim_res.zones]
        feat_df["scenario_idx"] = s_idx
        feat_df["hour_of_day"] = hour
        feat_df["breach_prob"] = [zr.breach_prob for zr in sim_res.zones]
        feat_df["eta_p10"] = [zr.eta_p10 for zr in sim_res.zones]
        feat_df["eta_p50"] = [zr.eta_p50 for zr in sim_res.zones]
        feat_df["eta_p90"] = [zr.eta_p90 for zr in sim_res.zones]
        feat_df["eta_p99"] = [zr.eta_p99 for zr in sim_res.zones]
        feat_df["eta_mean"] = [zr.eta_mean for zr in sim_res.zones]
        feat_df["var_95"] = [zr.var_95 for zr in sim_res.zones]
        all_frames.append(feat_df)

    return pd.concat(all_frames, ignore_index=True)
