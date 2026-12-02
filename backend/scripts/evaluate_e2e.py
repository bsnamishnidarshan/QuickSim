from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.config import get_settings
from app.ml_core.inference import SurrogatePredictor
from app.ml_core.train_pipeline import run_training_pipeline
from app.opt_core.rebalancer import optimize_rider_rebalance
from app.sim_core.distributions import SimulationParams
from app.sim_core.engine_numba import warmup_numba
from app.sim_core.topology import build_topology


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ML surrogate & evaluate E2E MILP SLA reduction")
    parser.add_argument("--scenarios", type=int, default=240)
    parser.add_argument("--paths", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--max-moves", type=int, default=24)
    args = parser.parse_args()

    settings = get_settings()
    topology = build_topology("bengaluru")
    warmup_numba(topology)

    print("1. Training LightGBM + OOF Shrunk Isotonic Calibration + PyTorch Quantile Surrogate...")
    report = run_training_pipeline(
        model_dir=settings.model_dir,
        num_scenarios=args.scenarios,
        paths_per_scenario=args.paths,
        quantile_epochs=args.epochs,
        seed=settings.default_seed,
        mlflow_tracking_uri=settings.mlflow_tracking_uri,
        mlflow_experiment_name=settings.mlflow_experiment_name,
    )
    print(
        f"   Samples: {report.num_samples} | ECE: {report.ece_before:.4f} -> {report.ece_after:.4f} | "
        f"Brier: {report.brier_before:.5f} -> {report.brier_after:.5f} | "
        f"Pinball: {report.pinball_loss:.4f} | MLflow Run: {report.mlflow_run_id}"
    )

    predictor = SurrogatePredictor(model_dir=settings.model_dir)
    predictor.load()

    print("2. Evaluating MILP Rider Rebalancer across Cities (MC-verified)...")
    eval_summary = []
    scenarios = [
        ("uniform_moderate_peak", "uniform", 0.25, 1.25, 0.10),
        ("cbd_hotspot_peak", "cbd_hotspot", 0.20, 1.45, 0.12),
    ]
    for label, profile, rain, surge, dropout in scenarios:
        for city in ("bengaluru", "chennai", "mumbai"):
            city_topo = build_topology(city)
            params = SimulationParams(
                num_paths=5000,
                rain_severity=rain,
                surge_multiplier=surge,
                rider_dropout=dropout,
                hour_of_day=20,
                sla_threshold_min=15.0,
                seed=42,
                shock_profile=profile,
            )
            plan = optimize_rider_rebalance(
                topology=city_topo,
                params=params,
                predictor=predictor,
                max_moves=args.max_moves,
                verify_with_mc=True,
                mc_verify_paths=3000,
                use_mc_curves=True,
            )
            eval_summary.append(
                {
                    "scenario": label,
                    "city": city,
                    "solve_time_ms": plan.solve_time_ms,
                    "moved": plan.total_riders_moved,
                    "conserved": plan.total_riders_conserved,
                    "before_breach_prob": plan.before_breach_prob,
                    "after_breach_prob": plan.after_breach_prob,
                    "sla_reduction_pct": plan.sla_reduction_pct,
                    "orders_saved_per_hr": round(
                        plan.before_expected_breaches - plan.after_expected_breaches, 2
                    ),
                }
            )
            print(
                f"   [{label:<21}] {city:<10} | Moved: {plan.total_riders_moved:>2}/{plan.max_moves_budget} | "
                f"Breach: {plan.before_breach_prob*100:5.2f}% -> {plan.after_breach_prob*100:5.2f}% "
                f"(-{plan.sla_reduction_pct:5.2f}% | {plan.before_expected_breaches - plan.after_expected_breaches:.1f} orders/hr saved)"
            )

    out_path = Path("artifacts/e2e_evaluation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"training": report.to_dict(), "milp_evaluations": eval_summary}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
