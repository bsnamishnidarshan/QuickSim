from __future__ import annotations

from pathlib import Path

import pandas as pd
from app.ml_core.dataset_gen import (
    FEATURE_COLUMNS,
    extract_zone_features,
    generate_zone_hour_dataset,
)
from app.ml_core.drift import DriftDetector
from app.ml_core.inference import SurrogatePredictor
from app.ml_core.train_pipeline import run_training_pipeline
from app.sim_core.distributions import SimulationParams
from app.sim_core.topology import build_default_topology


def test_dataset_generation_shape_and_bounds() -> None:
    df = generate_zone_hour_dataset(num_scenarios=10, paths_per_scenario=120, seed=42)
    assert len(df) == 10 * 16
    for col in FEATURE_COLUMNS:
        assert col in df.columns
        assert not df[col].isna().any()
    assert (df["breach_prob"] >= 0.0).all() and (df["breach_prob"] <= 1.0).all()
    assert (df["eta_p90"] >= df["eta_p50"]).all()
    assert (df["eta_p99"] >= df["eta_p90"]).all()


def test_training_calibration_shap_and_drift(tmp_path: Path) -> None:
    model_dir = tmp_path / "models"
    report = run_training_pipeline(
        model_dir=model_dir,
        num_scenarios=60,
        paths_per_scenario=150,
        quantile_epochs=15,
        seed=42,
        mlflow_tracking_uri=None,
    )
    assert 0.0 <= report.ece_after <= 0.10
    assert report.brier_after >= 0.0
    assert report.brier_after <= report.brier_before + 0.002
    assert report.pinball_loss >= 0.0

    predictor = SurrogatePredictor(model_dir=model_dir)
    predictor.load()
    topo = build_default_topology()
    preds = predictor.predict_city(
        topo,
        SimulationParams(rain_severity=0.5, surge_multiplier=1.6, rider_dropout=0.1, hour_of_day=20),
        top_k_shap=5,
    )
    assert len(preds) == 16
    for p in preds:
        assert 0.0 <= p.breach_prob_calibrated <= 1.0
        assert p.eta_p10 <= p.eta_p50 <= p.eta_p90 <= p.eta_p99
        assert len(p.top_drivers) == 5

    # Drift detection: extreme surge + rain + dropout shift should trigger drift
    detector = DriftDetector.from_model_dir(model_dir)
    shifted_frames = [
        extract_zone_features(
            topo,
            SimulationParams(
                rain_severity=0.98,
                surge_multiplier=3.2,
                rider_dropout=0.55,
                hour_of_day=20,
            ),
        )
        for _ in range(5)
    ]
    drift_report = detector.evaluate(pd.concat(shifted_frames, ignore_index=True))
    assert drift_report.overall_status in ("WARNING", "DRIFT_DETECTED")
    assert drift_report.max_psi > 0.1
    assert len(drift_report.features) == len(FEATURE_COLUMNS)
