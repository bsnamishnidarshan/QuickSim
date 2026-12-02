from __future__ import annotations

import json
import pickle
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from app.ml_core.dataset_gen import FEATURE_COLUMNS, generate_zone_hour_dataset

QUANTILES: tuple[float, ...] = (0.10, 0.50, 0.90, 0.99)


def _is_mlflow_reachable(tracking_uri: str, timeout_s: float = 0.5) -> bool:
    """Fast TCP probe so offline runs skip MLflow instead of stalling on HTTP retries."""
    parsed = urlparse(tracking_uri)
    if parsed.scheme in ("", "file", "sqlite"):
        return True
    host = parsed.hostname
    if not host:
        return False
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


class QuantileSurrogateNet(nn.Module):
    """Multi-head PyTorch MLP predicting monotonic P10/P50/P90/P99 ETA quantiles."""

    def __init__(self, in_features: int, hidden_dim: int = 64, num_quantiles: int = 4) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_quantiles),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.backbone(x)
        # Enforce non-crossing quantiles via cumulative positive increments after P10
        base = raw[:, :1]
        deltas = torch.nn.functional.softplus(raw[:, 1:])
        return torch.cat([base, base + torch.cumsum(deltas, dim=1)], dim=1)


def _pinball_loss(preds: torch.Tensor, targets: torch.Tensor, quantiles: tuple[float, ...]) -> torch.Tensor:
    losses: list[torch.Tensor] = []
    for idx, q in enumerate(quantiles):
        err = targets[:, idx] - preds[:, idx]
        losses.append(torch.maximum(q * err, (q - 1.0) * err).mean())
    return torch.stack(losses).mean()


def compute_ece(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) and reliability diagram bins for soft probabilities."""
    y_true_c = np.clip(y_true, 0.0, 1.0)
    y_pred_c = np.clip(y_pred, 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = max(1, len(y_true_c))
    bins_out: list[dict[str, float]] = []

    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (y_pred_c >= lo) & (y_pred_c <= hi)
        else:
            mask = (y_pred_c >= lo) & (y_pred_c < hi)
        count = int(mask.sum())
        if count > 0:
            mean_pred = float(y_pred_c[mask].mean())
            mean_true = float(y_true_c[mask].mean())
            ece += (count / n_total) * abs(mean_pred - mean_true)
        else:
            mean_pred = 0.5 * (lo + hi)
            mean_true = 0.5 * (lo + hi)
        bins_out.append(
            {
                "bin_low": round(lo, 2),
                "bin_high": round(hi, 2),
                "mean_predicted": round(mean_pred, 4),
                "mean_empirical": round(mean_true, 4),
                "count": count,
            }
        )
    return round(float(ece), 5), bins_out


def compute_brier_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute continuous Brier score E[(p_hat - p_true)^2]."""
    return round(float(np.mean((np.clip(y_pred, 0.0, 1.0) - np.clip(y_true, 0.0, 1.0)) ** 2)), 6)


@dataclass(slots=True)
class TrainingReport:
    """Summary metrics and artifact paths from the ML training & calibration pipeline."""

    model_name: str
    version: str
    num_samples: int
    ece_before: float
    ece_after: float
    brier_before: float
    brier_after: float
    rmse_breach: float
    pinball_loss: float
    reliability_before: list[dict[str, float]]
    reliability_after: list[dict[str, float]]
    mlflow_run_id: str | None
    model_dir: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "version": self.version,
            "num_samples": self.num_samples,
            "ece_before": self.ece_before,
            "ece_after": self.ece_after,
            "brier_before": self.brier_before,
            "brier_after": self.brier_after,
            "rmse_breach": self.rmse_breach,
            "pinball_loss": self.pinball_loss,
            "reliability_before": self.reliability_before,
            "reliability_after": self.reliability_after,
            "mlflow_run_id": self.mlflow_run_id,
            "model_dir": self.model_dir,
        }


class ShrunkIsotonicCalibrator:
    """Out-of-fold Isotonic calibrator with CV-selected shrinkage to prevent Brier overfitting."""

    def __init__(self, alpha: float = 0.5) -> None:
        self.alpha = alpha
        self.iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")

    def fit(
        self,
        raw_probs: np.ndarray,
        y_true: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> ShrunkIsotonicCalibrator:
        n = len(raw_probs)
        cv_iso_preds = np.copy(raw_probs)
        n_splits = 5 if groups is None else min(5, len(np.unique(groups)))
        if n_splits >= 2 and n >= n_splits:
            splitter = (
                GroupKFold(n_splits=n_splits).split(raw_probs, y_true, groups=groups)
                if groups is not None
                else np.array_split(np.arange(n), n_splits)
            )
            if groups is not None:
                for tr_idx, va_idx in splitter:
                    fold_iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                    fold_iso.fit(raw_probs[tr_idx], y_true[tr_idx])
                    cv_iso_preds[va_idx] = np.clip(fold_iso.predict(raw_probs[va_idx]), 0.0, 1.0)
            else:
                all_idx = np.arange(n)
                for va_idx in splitter:
                    tr_mask = np.ones(n, dtype=bool)
                    tr_mask[va_idx] = False
                    fold_iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
                    fold_iso.fit(raw_probs[tr_mask], y_true[tr_mask])
                    cv_iso_preds[all_idx[va_idx]] = np.clip(
                        fold_iso.predict(raw_probs[va_idx]), 0.0, 1.0
                    )

        best_alpha = 0.0
        best_score = float("inf")
        for cand_alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
            blended = np.clip(
                (1.0 - cand_alpha) * raw_probs + cand_alpha * cv_iso_preds, 0.0, 1.0
            )
            brier = float(np.mean((blended - y_true) ** 2))
            ece, _ = compute_ece(y_true, blended)
            score = brier + 0.05 * ece
            if score < best_score:
                best_score = score
                best_alpha = cand_alpha
        self.alpha = best_alpha
        self.iso.fit(raw_probs, y_true)
        return self

    def predict(self, raw_probs: np.ndarray) -> np.ndarray:
        raw_c = np.clip(raw_probs, 0.0, 1.0)
        iso_p = np.clip(self.iso.predict(raw_c), 0.0, 1.0)
        blended = np.clip((1.0 - self.alpha) * raw_c + self.alpha * iso_p, 0.0, 1.0)
        return np.asarray(blended, dtype=np.float64)


def _train_quantile_net(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    epochs: int = 45,
    seed: int = 42,
) -> tuple[QuantileSurrogateNet, StandardScaler, float]:
    torch.manual_seed(seed)
    scaler = StandardScaler()
    x_train_s = scaler.fit_transform(x_train).astype(np.float32)
    x_test_s = scaler.transform(x_test).astype(np.float32)

    ds = TensorDataset(
        torch.from_numpy(x_train_s),
        torch.from_numpy(y_train.astype(np.float32)),
    )
    loader = DataLoader(ds, batch_size=64, shuffle=True)

    net = QuantileSurrogateNet(in_features=x_train.shape[1], hidden_dim=64, num_quantiles=len(QUANTILES))
    optimizer = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)

    net.train()
    for _ in range(epochs):
        for bx, by in loader:
            optimizer.zero_grad()
            pred = net(bx)
            loss = _pinball_loss(pred, by, QUANTILES)
            loss.backward()
            optimizer.step()

    net.eval()
    with torch.no_grad():
        test_pred = net(torch.from_numpy(x_test_s))
        test_loss = float(_pinball_loss(test_pred, torch.from_numpy(y_test.astype(np.float32)), QUANTILES))
    return net, scaler, round(test_loss, 5)


def run_training_pipeline(
    model_dir: Path = Path("artifacts/models"),
    num_scenarios: int = 120,
    paths_per_scenario: int = 400,
    quantile_epochs: int = 45,
    seed: int = 42,
    mlflow_tracking_uri: str | None = None,
    mlflow_experiment_name: str = "quicksim-sla-surrogate",
    dataset: pd.DataFrame | None = None,
) -> TrainingReport:
    """Train LightGBM + Isotonic Calibration + PyTorch Quantile Surrogate and log to MLflow."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    df = (
        dataset
        if dataset is not None
        else generate_zone_hour_dataset(
            num_scenarios=num_scenarios,
            paths_per_scenario=paths_per_scenario,
            seed=seed,
        )
    )

    x_all = df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_breach = df["breach_prob"].to_numpy(dtype=np.float64)
    y_quant = df[["eta_p10", "eta_p50", "eta_p90", "eta_p99"]].to_numpy(dtype=np.float64)
    groups = (
        df["scenario_idx"].to_numpy()
        if "scenario_idx" in df.columns
        else np.arange(len(df))
    )

    # Group by scenario_idx so all 16 zones of a scenario stay together (zero scenario leakage)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    idx_train_val, idx_test = next(gss.split(x_all, y_breach, groups=groups))

    lgbm_params: dict[str, Any] = {
        "n_estimators": 220,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "subsample_for_bin": 5000,
        "min_child_samples": 12,
        "random_state": seed,
        "verbose": -1,
    }

    # 1. Out-of-Fold (5-fold GroupKFold) predictions for leakage-free calibration
    n_splits = min(5, len(np.unique(groups[idx_train_val])))
    oof_raw = np.zeros(len(idx_train_val), dtype=np.float64)
    if n_splits >= 2:
        gkf = GroupKFold(n_splits=n_splits)
        for tr_sub, val_sub in gkf.split(
            x_all[idx_train_val], y_breach[idx_train_val], groups=groups[idx_train_val]
        ):
            fold_model = LGBMRegressor(**lgbm_params)
            fold_model.fit(x_all[idx_train_val][tr_sub], y_breach[idx_train_val][tr_sub])
            oof_raw[val_sub] = np.clip(fold_model.predict(x_all[idx_train_val][val_sub]), 0.0, 1.0)
    else:
        oof_raw[:] = y_breach[idx_train_val]

    calibrator = ShrunkIsotonicCalibrator().fit(
        oof_raw,
        y_breach[idx_train_val],
        groups=groups[idx_train_val],
    )

    # Fit final LightGBM on all train_val scenarios
    lgbm = LGBMRegressor(**lgbm_params)
    lgbm.fit(x_all[idx_train_val], y_breach[idx_train_val])

    test_raw = np.clip(lgbm.predict(x_all[idx_test]), 0.0, 1.0)
    test_cal = np.clip(calibrator.predict(test_raw), 0.0, 1.0)
    y_test = y_breach[idx_test]

    ece_before, rel_before = compute_ece(y_test, test_raw)
    ece_after, rel_after = compute_ece(y_test, test_cal)
    brier_before = compute_brier_score(y_test, test_raw)
    brier_after = compute_brier_score(y_test, test_cal)
    rmse_breach = round(float(np.sqrt(mean_squared_error(y_test, test_cal))), 5)

    # 2. PyTorch Quantile Surrogate
    q_net, q_scaler, pinball_loss = _train_quantile_net(
        x_train=x_all[idx_train_val],
        y_train=y_quant[idx_train_val],
        x_test=x_all[idx_test],
        y_test=y_quant[idx_test],
        epochs=quantile_epochs,
        seed=seed,
    )

    # 3. Save Model Artifacts & Drift Reference Stats
    with open(model_dir / "lgbm_breach.pkl", "wb") as f:
        pickle.dump(lgbm, f)
    with open(model_dir / "isotonic_calibrator.pkl", "wb") as f:
        pickle.dump(calibrator, f)
    with open(model_dir / "quantile_scaler.pkl", "wb") as f:
        pickle.dump(q_scaler, f)
    torch.save(q_net.state_dict(), model_dir / "quantile_net.pt")

    ref_sample_idx = idx_train_val[: min(300, len(idx_train_val))]
    ref_stats: dict[str, Any] = {
        "features": FEATURE_COLUMNS,
        "reference_matrix": x_all[ref_sample_idx].tolist(),
        "feature_summary": {
            col: {
                "mean": float(df[col].iloc[idx_train_val].mean()),
                "std": float(max(1e-6, df[col].iloc[idx_train_val].std())),
                "quantiles": [
                    float(np.quantile(df[col].iloc[idx_train_val], q))
                    for q in np.linspace(0.0, 1.0, 11)
                ],
            }
            for col in FEATURE_COLUMNS
        },
    }
    (model_dir / "reference_stats.json").write_text(json.dumps(ref_stats, indent=2), encoding="utf-8")

    # 4. Optional MLflow Logging (fast TCP check so offline runs never hang on HTTP retries)
    mlflow_run_id: str | None = None
    version = f"v1-{len(df)}"
    if mlflow_tracking_uri and _is_mlflow_reachable(mlflow_tracking_uri):
        try:
            import mlflow

            mlflow.set_tracking_uri(mlflow_tracking_uri)
            mlflow.set_experiment(mlflow_experiment_name)
            with mlflow.start_run(run_name=f"quicksim-{version}") as run:
                mlflow.log_params(
                    {
                        "num_scenarios": num_scenarios,
                        "paths_per_scenario": paths_per_scenario,
                        "num_samples": len(df),
                        "lgbm_n_estimators": 220,
                        "quantile_epochs": quantile_epochs,
                        "seed": seed,
                    }
                )
                mlflow.log_metrics(
                    {
                        "ece_before": ece_before,
                        "ece_after": ece_after,
                        "brier_before": brier_before,
                        "brier_after": brier_after,
                        "rmse_breach": rmse_breach,
                        "pinball_loss": pinball_loss,
                    }
                )
                mlflow.log_artifacts(str(model_dir))
                mlflow_run_id = run.info.run_id
        except Exception:
            mlflow_run_id = None

    report = TrainingReport(
        model_name="lgbm_isotonic_plus_pytorch_quantile",
        version=version,
        num_samples=int(len(df)),
        ece_before=ece_before,
        ece_after=ece_after,
        brier_before=brier_before,
        brier_after=brier_after,
        rmse_breach=rmse_breach,
        pinball_loss=pinball_loss,
        reliability_before=rel_before,
        reliability_after=rel_after,
        mlflow_run_id=mlflow_run_id,
        model_dir=str(model_dir),
    )
    (model_dir / "model_metadata.json").write_text(
        json.dumps(report.to_dict(), indent=2), encoding="utf-8"
    )
    return report
