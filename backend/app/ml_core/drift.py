from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from app.ml_core.dataset_gen import FEATURE_COLUMNS


@dataclass(slots=True)
class FeatureDriftMetric:
    """PSI and KS-test statistics for a single model input feature."""

    feature: str
    psi: float
    ks_stat: float
    ks_p_value: float
    status: str  # "OK" | "WARNING" | "DRIFT_DETECTED"


@dataclass(slots=True)
class DriftReport:
    """Aggregated feature drift report across all model features."""

    overall_status: str
    drifted_features: list[str]
    max_psi: float
    sample_size: int
    features: list[FeatureDriftMetric]

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_status": self.overall_status,
            "drifted_features": self.drifted_features,
            "max_psi": self.max_psi,
            "sample_size": self.sample_size,
            "features": [
                {
                    "feature": f.feature,
                    "psi": f.psi,
                    "ks_stat": f.ks_stat,
                    "ks_p_value": f.ks_p_value,
                    "status": f.status,
                }
                for f in self.features
            ],
        }


def compute_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
    eps: float = 1e-4,
) -> float:
    """Compute Population Stability Index (PSI) between reference and incoming arrays."""
    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.quantile(expected, quantiles)
    # Deduplicate constant edges (e.g., if a feature has low cardinality)
    unique_edges = np.unique(edges)
    if len(unique_edges) < 3:
        # Fallback to slight range jitter or binary split
        if float(np.std(expected)) < 1e-9 and float(np.std(actual)) < 1e-9:
            return 0.0 if abs(float(np.mean(expected)) - float(np.mean(actual))) < 1e-6 else 1.0
        lo = min(float(expected.min()), float(actual.min())) - 1e-6
        hi = max(float(expected.max()), float(actual.max())) + 1e-6
        unique_edges = np.linspace(lo, hi, min(n_bins + 1, 6))

    unique_edges[0] = -np.inf
    unique_edges[-1] = np.inf

    exp_counts, _ = np.histogram(expected, bins=unique_edges)
    act_counts, _ = np.histogram(actual, bins=unique_edges)

    exp_pct = np.maximum(exp_counts / max(1, len(expected)), eps)
    act_pct = np.maximum(act_counts / max(1, len(actual)), eps)

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(max(0.0, psi), 5)


class DriftDetector:
    """Detects covariate shift on zone-hour features using PSI and two-sample KS tests."""

    def __init__(self, reference_matrix: np.ndarray, feature_names: list[str] | None = None) -> None:
        self.feature_names = feature_names or list(FEATURE_COLUMNS)
        self.reference_matrix = np.asarray(reference_matrix, dtype=np.float64)
        if self.reference_matrix.ndim != 2 or self.reference_matrix.shape[1] != len(self.feature_names):
            raise ValueError("reference_matrix shape does not match feature_names")

    @classmethod
    def from_model_dir(cls, model_dir: Path) -> DriftDetector:
        ref_path = Path(model_dir) / "reference_stats.json"
        if not ref_path.exists():
            raise FileNotFoundError(f"Drift reference file not found: {ref_path}")
        payload = json.loads(ref_path.read_text(encoding="utf-8"))
        return cls(
            reference_matrix=np.asarray(payload["reference_matrix"], dtype=np.float64),
            feature_names=payload["features"],
        )

    def evaluate(self, current_df: pd.DataFrame) -> DriftReport:
        """Compare incoming dataframe against training reference distribution."""
        if current_df.empty:
            raise ValueError("current_df must contain at least one row")

        metrics: list[FeatureDriftMetric] = []
        drifted: list[str] = []
        max_psi = 0.0

        for idx, col in enumerate(self.feature_names):
            ref_col = self.reference_matrix[:, idx]
            cur_col = current_df[col].to_numpy(dtype=np.float64)

            psi = compute_psi(ref_col, cur_col)
            ks_res = ks_2samp(ref_col, cur_col)
            ks_stat = round(float(ks_res.statistic), 5)
            ks_p = round(float(ks_res.pvalue), 6)

            if psi >= 0.25 or (psi >= 0.12 and ks_p < 0.01):
                status = "DRIFT_DETECTED"
                drifted.append(col)
            elif psi >= 0.10 or ks_p < 0.05:
                status = "WARNING"
            else:
                status = "OK"

            max_psi = max(max_psi, psi)
            metrics.append(
                FeatureDriftMetric(
                    feature=col,
                    psi=psi,
                    ks_stat=ks_stat,
                    ks_p_value=ks_p,
                    status=status,
                )
            )

        if drifted:
            overall = "DRIFT_DETECTED"
        elif any(m.status == "WARNING" for m in metrics):
            overall = "WARNING"
        else:
            overall = "OK"

        return DriftReport(
            overall_status=overall,
            drifted_features=drifted,
            max_psi=round(max_psi, 5),
            sample_size=len(current_df),
            features=metrics,
        )
