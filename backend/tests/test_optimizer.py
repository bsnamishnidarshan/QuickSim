from __future__ import annotations

from pathlib import Path

from app.ml_core.inference import SurrogatePredictor
from app.opt_core.rebalancer import optimize_rider_rebalance
from app.sim_core.distributions import SimulationParams
from app.sim_core.topology import build_default_topology


def test_milp_rebalancer_respects_budget_capacity_and_reduces_breaches(tmp_path: Path) -> None:
    topo = build_default_topology()
    predictor = SurrogatePredictor(model_dir=tmp_path / "models")
    predictor.load_or_bootstrap(bootstrap_scenarios=25, bootstrap_paths=120)

    params = SimulationParams(
        num_paths=500,
        rain_severity=0.20,
        surge_multiplier=1.45,
        rider_dropout=0.12,
        hour_of_day=20,
        sla_threshold_min=15.0,
        seed=42,
        shock_profile="cbd_hotspot",
    )
    max_moves = 20
    min_zone_riders = 5

    plan = optimize_rider_rebalance(
        topology=topo,
        params=params,
        predictor=predictor,
        max_moves=max_moves,
        min_zone_riders=min_zone_riders,
        max_relocation_min=45.0,
        verify_with_mc=True,
        mc_verify_paths=1500,
    )

    assert plan.solver_status == "optimal"
    assert plan.total_riders_moved <= max_moves
    total_orig = sum(z.base_riders for z in topo.zones)
    assert plan.total_riders_conserved == total_orig
    assert plan.sla_reduction_pct >= 5.0
    assert plan.after_expected_breaches < plan.before_expected_breaches

    for z_spec, z_comp in zip(topo.zones, plan.zone_comparisons, strict=True):
        assert z_comp.after_riders >= min(z_spec.base_riders, min_zone_riders)
        assert z_comp.after_riders <= max(z_spec.base_riders, z_spec.max_riders)
