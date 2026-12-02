from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from app.ml_core.inference import SurrogatePredictor
from app.sim_core.distributions import SimulationParams, compute_effective_zone_rates
from app.sim_core.engine_numba import evaluate_zone_breach_curve_numba, run_simulation_numba
from app.sim_core.topology import CityTopology


@dataclass(slots=True)
class RiderMove:
    """Recommended rider relocation from an over-provisioned zone to a bottleneck zone."""

    from_zone_id: str
    from_zone_name: str
    to_zone_id: str
    to_zone_name: str
    riders_moved: int
    travel_time_min: float


@dataclass(slots=True)
class ZoneRebalanceComparison:
    """Before vs After comparison for a single dark-store zone."""

    zone_id: str
    zone_name: str
    demand_rate: float
    before_riders: int
    after_riders: int
    rider_delta: int
    before_breach_prob: float
    after_breach_prob: float
    breach_prob_delta: float
    before_expected_breaches: float
    after_expected_breaches: float


@dataclass(slots=True)
class RebalancePlanResult:
    """Full MILP rebalancing output with moves and city-wide SLA recovery metrics."""

    solver_status: str
    solve_time_ms: float
    max_moves_budget: int
    total_riders_moved: int
    total_riders_conserved: int
    before_breach_prob: float
    after_breach_prob: float
    sla_reduction_pct: float
    before_expected_breaches: float
    after_expected_breaches: float
    moves: list[RiderMove]
    zone_comparisons: list[ZoneRebalanceComparison]


def optimize_rider_rebalance(
    topology: CityTopology,
    params: SimulationParams,
    predictor: SurrogatePredictor | None = None,
    max_moves: int = 12,
    min_zone_riders: int = 4,
    max_relocation_min: float = 45.0,
    current_riders: np.ndarray | None = None,
    verify_with_mc: bool = False,
    mc_verify_paths: int = 2000,
    use_mc_curves: bool = True,
) -> RebalancePlanResult:
    """Solve exact MILP over discrete fleet levels to minimize expected city-wide SLA breaches."""
    t0 = time.perf_counter()
    n_zones = topology.num_zones
    arrays = topology.to_arrays(rider_overrides=current_riders)
    orig_riders = arrays["base_riders"].astype(np.int32)
    max_cap = arrays["max_riders"].astype(np.int32)
    zone_tiers = tuple(z.tier for z in topology.zones)
    eff_lambda, _, _, _ = compute_effective_zone_rates(
        arrays["base_demand"],
        orig_riders,
        arrays["base_speed_kmh"],
        arrays["congestion_factor"],
        params,
        zone_tiers=zone_tiers,
    )

    # 1. Build candidate rider levels and evaluate smooth CRN Numba MC or surrogate curves per zone
    zone_candidates: list[list[int]] = []
    zone_breach_curves: list[np.ndarray] = []
    for z_idx in range(n_zones):
        lo = min(int(orig_riders[z_idx]), max(min_zone_riders, 3))
        hi = max(int(orig_riders[z_idx]), int(max_cap[z_idx]))
        cands = list(range(lo, hi + 1))
        if use_mc_curves or predictor is None:
            curve = evaluate_zone_breach_curve_numba(
                topology=topology,
                zone_idx=z_idx,
                candidate_riders=cands,
                params=params,
                n_paths=200,
            )
        else:
            curve = predictor.predict_breach_curve_for_zone(
                topology=topology,
                zone_idx=z_idx,
                candidate_riders=cands,
                params=params,
            )
        zone_candidates.append(cands)
        zone_breach_curves.append(curve)

    # 2. Build MILP decision variables:
    #    [y_{z,k} binary selection variables] + [x_{i,j} integer transfer variables]
    y_offsets: list[int] = []
    y_total = 0
    for cands in zone_candidates:
        y_offsets.append(y_total)
        y_total += len(cands)

    edges: list[tuple[int, int, float]] = []
    for i in range(n_zones):
        for j in range(n_zones):
            if i == j:
                continue
            tt = float(topology.travel_time_min[i, j])
            if tt <= max_relocation_min:
                edges.append((i, j, tt))

    n_edges = len(edges)
    n_vars = y_total + n_edges

    c = np.zeros(n_vars, dtype=np.float64)
    integrality = np.ones(n_vars, dtype=np.int32)
    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.ones(n_vars, dtype=np.float64)

    for z_idx, (cands, curve) in enumerate(zip(zone_candidates, zone_breach_curves, strict=True)):
        off = y_offsets[z_idx]
        lam_z = float(eff_lambda[z_idx])
        for k_idx in range(len(cands)):
            c[off + k_idx] = lam_z * float(curve[k_idx])

    # Small relocation travel cost tie-breaker (keeps moves local & avoids zero-gain churn)
    for e_idx, (i, _j, tt) in enumerate(edges):
        var_idx = y_total + e_idx
        c[var_idx] = 0.005 * (tt / 10.0)
        ub[var_idx] = float(orig_riders[i])

    # Constraints matrix
    rows: list[np.ndarray] = []
    con_lb: list[float] = []
    con_ub: list[float] = []

    # (a) One-hot selection: sum_k y_{z,k} == 1
    for z_idx, cands in enumerate(zone_candidates):
        row = np.zeros(n_vars, dtype=np.float64)
        off = y_offsets[z_idx]
        row[off : off + len(cands)] = 1.0
        rows.append(row)
        con_lb.append(1.0)
        con_ub.append(1.0)

    # (b) Flow conservation per zone:
    #     sum_k k * y_{z,k} + sum_j x_{z,j} - sum_i x_{i,z} == orig_riders[z]
    for z_idx, cands in enumerate(zone_candidates):
        row = np.zeros(n_vars, dtype=np.float64)
        off = y_offsets[z_idx]
        for k_idx, r_val in enumerate(cands):
            row[off + k_idx] = float(r_val)
        for e_idx, (i, j, _tt) in enumerate(edges):
            if i == z_idx:
                row[y_total + e_idx] += 1.0
            if j == z_idx:
                row[y_total + e_idx] -= 1.0
        rows.append(row)
        con_lb.append(float(orig_riders[z_idx]))
        con_ub.append(float(orig_riders[z_idx]))

    # (c) Outflow capacity: sum_j x_{z,j} <= max(0, orig_riders[z] - zone_candidates[z][0])
    for z_idx, cands in enumerate(zone_candidates):
        row = np.zeros(n_vars, dtype=np.float64)
        for e_idx, (i, _j, _tt) in enumerate(edges):
            if i == z_idx:
                row[y_total + e_idx] = 1.0
        rows.append(row)
        con_lb.append(0.0)
        con_ub.append(float(max(0, int(orig_riders[z_idx]) - cands[0])))

    # (d) Global move budget: sum_{i,j} x_{i,j} <= max_moves
    budget_row = np.zeros(n_vars, dtype=np.float64)
    if n_edges > 0:
        budget_row[y_total:] = 1.0
    rows.append(budget_row)
    con_lb.append(0.0)
    con_ub.append(float(max(0, max_moves)))

    a_mat = np.vstack(rows)
    constraints = LinearConstraint(a_mat, lb=np.array(con_lb), ub=np.array(con_ub))
    bounds = Bounds(lb=lb, ub=ub)

    res = milp(c=c, integrality=integrality, bounds=bounds, constraints=constraints)
    solve_ms = (time.perf_counter() - t0) * 1000.0

    if not res.success or res.x is None:
        # Safe identity fallback if solver hits unexpected status
        new_riders = orig_riders.copy()
        moves: list[RiderMove] = []
        solver_status = f"fallback:{res.message}"
    else:
        sol = np.rint(res.x).astype(np.int64)
        new_riders = np.zeros(n_zones, dtype=np.int32)
        for z_idx, cands in enumerate(zone_candidates):
            off = y_offsets[z_idx]
            chosen_idx = int(np.argmax(sol[off : off + len(cands)]))
            new_riders[z_idx] = cands[chosen_idx]

        moves = []
        for e_idx, (i, j, tt) in enumerate(edges):
            cnt = int(sol[y_total + e_idx])
            if cnt > 0:
                moves.append(
                    RiderMove(
                        from_zone_id=topology.zones[i].zone_id,
                        from_zone_name=topology.zones[i].name,
                        to_zone_id=topology.zones[j].zone_id,
                        to_zone_name=topology.zones[j].name,
                        riders_moved=cnt,
                        travel_time_min=round(tt, 2),
                    )
                )
        solver_status = "optimal"

    # 3. Evaluate Before vs After metrics (CRN curve / Surrogate + optional full-city MC verification)
    if verify_with_mc:
        mc_params = SimulationParams(
            num_paths=mc_verify_paths,
            rain_severity=params.rain_severity,
            surge_multiplier=params.surge_multiplier,
            rider_dropout=params.rider_dropout,
            hour_of_day=params.hour_of_day,
            sla_threshold_min=params.sla_threshold_min,
            seed=params.seed,
            shock_profile=params.shock_profile,
        )
        before_sim = run_simulation_numba(topology, mc_params, rider_overrides=orig_riders)
        after_sim = run_simulation_numba(topology, mc_params, rider_overrides=new_riders)
        before_probs = np.array([z.breach_prob for z in before_sim.zones], dtype=np.float64)
        after_probs = np.array([z.breach_prob for z in after_sim.zones], dtype=np.float64)
    elif use_mc_curves or predictor is None:
        before_probs = np.array(
            [
                float(zone_breach_curves[z_idx][zone_candidates[z_idx].index(int(orig_riders[z_idx]))])
                for z_idx in range(n_zones)
            ],
            dtype=np.float64,
        )
        after_probs = np.array(
            [
                float(zone_breach_curves[z_idx][zone_candidates[z_idx].index(int(new_riders[z_idx]))])
                for z_idx in range(n_zones)
            ],
            dtype=np.float64,
        )
    else:
        before_preds = predictor.predict_city(topology, params, rider_overrides=orig_riders)
        after_preds = predictor.predict_city(topology, params, rider_overrides=new_riders)
        before_probs = np.array([z.breach_prob_calibrated for z in before_preds], dtype=np.float64)
        after_probs = np.array([z.breach_prob_calibrated for z in after_preds], dtype=np.float64)

    before_exp_per_zone = eff_lambda * before_probs
    after_exp_per_zone = eff_lambda * after_probs
    total_lam = float(eff_lambda.sum())
    before_exp_total = float(before_exp_per_zone.sum())
    after_exp_total = float(after_exp_per_zone.sum())

    before_city_prob = before_exp_total / max(1e-6, total_lam)
    after_city_prob = after_exp_total / max(1e-6, total_lam)
    reduction_pct = (
        ((before_exp_total - after_exp_total) / before_exp_total) * 100.0
        if before_exp_total > 1e-9
        else 0.0
    )

    comparisons: list[ZoneRebalanceComparison] = []
    for idx, z in enumerate(topology.zones):
        b_r = int(orig_riders[idx])
        a_r = int(new_riders[idx])
        b_p = float(before_probs[idx])
        a_p = float(after_probs[idx])
        comparisons.append(
            ZoneRebalanceComparison(
                zone_id=z.zone_id,
                zone_name=z.name,
                demand_rate=round(float(eff_lambda[idx]), 2),
                before_riders=b_r,
                after_riders=a_r,
                rider_delta=a_r - b_r,
                before_breach_prob=round(b_p, 5),
                after_breach_prob=round(a_p, 5),
                breach_prob_delta=round(a_p - b_p, 5),
                before_expected_breaches=round(float(before_exp_per_zone[idx]), 3),
                after_expected_breaches=round(float(after_exp_per_zone[idx]), 3),
            )
        )

    return RebalancePlanResult(
        solver_status=solver_status,
        solve_time_ms=round(solve_ms, 2),
        max_moves_budget=max_moves,
        total_riders_moved=sum(m.riders_moved for m in moves),
        total_riders_conserved=int(new_riders.sum()),
        before_breach_prob=round(before_city_prob, 5),
        after_breach_prob=round(after_city_prob, 5),
        sla_reduction_pct=round(reduction_pct, 2),
        before_expected_breaches=round(before_exp_total, 2),
        after_expected_breaches=round(after_exp_total, 2),
        moves=moves,
        zone_comparisons=comparisons,
    )


def plan_to_dict(plan: RebalancePlanResult) -> dict[str, Any]:
    """Convert RebalancePlanResult into a JSON-serializable dictionary."""
    return {
        "solver_status": plan.solver_status,
        "solve_time_ms": plan.solve_time_ms,
        "max_moves_budget": plan.max_moves_budget,
        "total_riders_moved": plan.total_riders_moved,
        "total_riders_conserved": plan.total_riders_conserved,
        "before_breach_prob": plan.before_breach_prob,
        "after_breach_prob": plan.after_breach_prob,
        "sla_reduction_pct": plan.sla_reduction_pct,
        "before_expected_breaches": plan.before_expected_breaches,
        "after_expected_breaches": plan.after_expected_breaches,
        "moves": [
            {
                "from_zone_id": m.from_zone_id,
                "from_zone_name": m.from_zone_name,
                "to_zone_id": m.to_zone_id,
                "to_zone_name": m.to_zone_name,
                "riders_moved": m.riders_moved,
                "travel_time_min": m.travel_time_min,
            }
            for m in plan.moves
        ],
        "zone_comparisons": [
            {
                "zone_id": z.zone_id,
                "zone_name": z.zone_name,
                "demand_rate": z.demand_rate,
                "before_riders": z.before_riders,
                "after_riders": z.after_riders,
                "rider_delta": z.rider_delta,
                "before_breach_prob": z.before_breach_prob,
                "after_breach_prob": z.after_breach_prob,
                "breach_prob_delta": z.breach_prob_delta,
                "before_expected_breaches": z.before_expected_breaches,
                "after_expected_breaches": z.after_expected_breaches,
            }
            for z in plan.zone_comparisons
        ],
    }
