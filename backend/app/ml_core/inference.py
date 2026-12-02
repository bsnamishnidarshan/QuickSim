from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
import torch

from app.ml_core.dataset_gen import FEATURE_COLUMNS, extract_zone_features
from app.ml_core.train_pipeline import QUANTILES, QuantileSurrogateNet, run_training_pipeline
from app.sim_core.distributions import SimulationParams
from app.sim_core.topology import CityTopology


@dataclass(slots=True)
class ShapDriver:
    """Single feature contribution explaining predicted SLA breach probability."""

    feature: str
    value: float
    shap_value: float
    direction: str


@dataclass(slots=True)
class ZoneSlaPrediction:
    """Surrogate SLA & ETA quantile prediction with SHAP explainability for one zone."""

    zone_id: str
    zone_name: str
    tier: str
    lat: float
    lon: float
    radius_km: float
    active_riders: int
    demand_rate: float
    breach_prob_raw: float
    breach_prob_calibrated: float
    eta_p10: float
    eta_p50: float
    eta_p90: float
    eta_p99: float
    shap_base_value: float
    top_drivers: list[ShapDriver]


class SurrogatePredictor:
    """Loads calibrated LightGBM + PyTorch Quantile surrogate models and computes live SHAP."""

    def __init__(self, model_dir: Path = Path("artifacts/models")) -> None:
        self.model_dir = Path(model_dir)
        self.lgbm: Any = None
        self.calibrator: Any = None
        self.q_scaler: Any = None
        self.q_net: QuantileSurrogateNet | None = None
        self.explainer: shap.TreeExplainer | None = None
        self.metadata: dict[str, Any] = {}

    @property
    def is_loaded(self) -> bool:
        return (
            self.lgbm is not None
            and self.calibrator is not None
            and self.q_scaler is not None
            and self.q_net is not None
        )

    def artifacts_exist(self) -> bool:
        required = (
            "lgbm_breach.pkl",
            "isotonic_calibrator.pkl",
            "quantile_scaler.pkl",
            "quantile_net.pt",
            "model_metadata.json",
        )
        return all((self.model_dir / name).exists() for name in required)

    def load_or_bootstrap(
        self,
        bootstrap_scenarios: int = 45,
        bootstrap_paths: int = 180,
        mlflow_tracking_uri: str | None = None,
    ) -> None:
        """Load trained artifacts from disk or run a fast Numba-backed bootstrap training."""
        if not self.artifacts_exist():
            run_training_pipeline(
                model_dir=self.model_dir,
                num_scenarios=bootstrap_scenarios,
                paths_per_scenario=bootstrap_paths,
                quantile_epochs=28,
                mlflow_tracking_uri=mlflow_tracking_uri,
            )
        self.load()

    def load(self) -> None:
        """Load serialized models from `model_dir`."""
        with open(self.model_dir / "lgbm_breach.pkl", "rb") as f:
            self.lgbm = pickle.load(f)
        with open(self.model_dir / "isotonic_calibrator.pkl", "rb") as f:
            self.calibrator = pickle.load(f)
        with open(self.model_dir / "quantile_scaler.pkl", "rb") as f:
            self.q_scaler = pickle.load(f)

        q_net = QuantileSurrogateNet(
            in_features=len(FEATURE_COLUMNS),
            hidden_dim=64,
            num_quantiles=len(QUANTILES),
        )
        state = torch.load(self.model_dir / "quantile_net.pt", map_location="cpu", weights_only=True)
        q_net.load_state_dict(state)
        q_net.eval()
        self.q_net = q_net

        self.explainer = shap.TreeExplainer(self.lgbm)
        meta_path = self.model_dir / "model_metadata.json"
        if meta_path.exists():
            self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))

    def predict_features(
        self,
        features_df: pd.DataFrame,
        top_k_shap: int = 5,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        """Return (raw_breach, cal_breach, quantiles_Nx4, shap_matrix_NxF, shap_base_value)."""
        if not self.is_loaded:
            self.load_or_bootstrap()

        x = features_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        raw_breach = np.clip(self.lgbm.predict(x), 0.0, 1.0)
        cal_breach = np.clip(self.calibrator.predict(raw_breach), 0.0, 1.0)

        assert self.q_net is not None
        x_scaled = self.q_scaler.transform(x).astype(np.float32)
        with torch.no_grad():
            quantiles = self.q_net(torch.from_numpy(x_scaled)).numpy()

        assert self.explainer is not None
        shap_vals = np.asarray(self.explainer.shap_values(x), dtype=np.float64)
        if shap_vals.ndim == 1:
            shap_vals = shap_vals.reshape(1, -1)
        ev = self.explainer.expected_value
        base_val = float(ev[0] if isinstance(ev, (list, np.ndarray)) else ev)
        _ = top_k_shap  # kept for signature clarity; caller slices top_k
        return raw_breach, cal_breach, quantiles, shap_vals, base_val

    def predict_city(
        self,
        topology: CityTopology,
        params: SimulationParams,
        rider_overrides: np.ndarray | None = None,
        top_k_shap: int = 5,
    ) -> list[ZoneSlaPrediction]:
        """Predict calibrated breach risk, ETA quantiles, and live SHAP drivers for all zones."""
        feat_df = extract_zone_features(topology, params, rider_overrides=rider_overrides)
        raw_b, cal_b, quantiles, shap_vals, base_val = self.predict_features(feat_df, top_k_shap=top_k_shap)

        results: list[ZoneSlaPrediction] = []
        for idx, z in enumerate(topology.zones):
            row_shap = shap_vals[idx]
            ranked = np.argsort(np.abs(row_shap))[::-1][:top_k_shap]
            drivers = [
                ShapDriver(
                    feature=FEATURE_COLUMNS[f_idx],
                    value=round(float(feat_df.iloc[idx][FEATURE_COLUMNS[f_idx]]), 4),
                    shap_value=round(float(row_shap[f_idx]), 5),
                    direction="increases_risk" if row_shap[f_idx] >= 0 else "reduces_risk",
                )
                for f_idx in ranked
            ]
            results.append(
                ZoneSlaPrediction(
                    zone_id=z.zone_id,
                    zone_name=z.name,
                    tier=z.tier,
                    lat=z.lat,
                    lon=z.lon,
                    radius_km=z.radius_km,
                    active_riders=int(feat_df.iloc[idx]["active_riders"]),
                    demand_rate=round(float(feat_df.iloc[idx]["effective_lambda"]), 3),
                    breach_prob_raw=round(float(raw_b[idx]), 5),
                    breach_prob_calibrated=round(float(cal_b[idx]), 5),
                    eta_p10=round(float(quantiles[idx, 0]), 3),
                    eta_p50=round(float(quantiles[idx, 1]), 3),
                    eta_p90=round(float(quantiles[idx, 2]), 3),
                    eta_p99=round(float(quantiles[idx, 3]), 3),
                    shap_base_value=round(base_val, 5),
                    top_drivers=drivers,
                )
            )
        return results

    def predict_breach_curve_for_zone(
        self,
        topology: CityTopology,
        zone_idx: int,
        candidate_riders: list[int],
        params: SimulationParams,
    ) -> np.ndarray:
        """Evaluate calibrated breach probability across candidate rider counts for MILP optimization."""
        if not self.is_loaded:
            self.load_or_bootstrap()

        base_df = extract_zone_features(topology, params)
        template_row = base_df.iloc[zone_idx].copy()
        rows: list[pd.Series] = []
        lam = float(template_row["effective_lambda"])
        for r in candidate_riders:
            row = template_row.copy()
            r_eff = max(1.0, float(r) * (1.0 - params.rider_dropout))
            row["active_riders"] = r_eff
            row["demand_per_rider"] = lam / r_eff
            rows.append(row)

        batch_df = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
        x = batch_df.to_numpy(dtype=np.float64)
        raw = np.clip(self.lgbm.predict(x), 0.0, 1.0)
        cal = np.clip(self.calibrator.predict(raw), 0.0, 1.0)
        # Enforce physical non-increasing monotonicity as riders increase (handles small tree step noise)
        return np.minimum.accumulate(cal)
