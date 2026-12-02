from __future__ import annotations

import asyncio
import json
import time

from fastapi import APIRouter, HTTPException, Request, status

from app.config import get_settings
from app.db.schemas import (
    DriftCheckRequest,
    DriftReportResponse,
    ModelMetricsResponse,
    PredictSlaRequest,
    PredictSlaResponse,
    ShapDriverSchema,
    ZoneSlaPredictionSchema,
)
from app.ml_core.dataset_gen import extract_zone_features
from app.ml_core.drift import DriftDetector
from app.ml_core.inference import SurrogatePredictor
from app.sim_core.distributions import SimulationParams
from app.sim_core.topology import build_topology

router = APIRouter(prefix="/api/v1", tags=["ml"])


def get_predictor_from_request(request: Request) -> SurrogatePredictor:
    predictor: SurrogatePredictor | None = getattr(request.app.state, "predictor", None)
    if predictor is None:
        settings = get_settings()
        predictor = SurrogatePredictor(model_dir=settings.model_dir)
        predictor.load_or_bootstrap(mlflow_tracking_uri=settings.mlflow_tracking_uri)
        request.app.state.predictor = predictor
    elif not predictor.is_loaded:
        settings = get_settings()
        predictor.load_or_bootstrap(mlflow_tracking_uri=settings.mlflow_tracking_uri)
    return predictor


@router.post("/predict/sla", response_model=PredictSlaResponse)
async def predict_sla(
    payload: PredictSlaRequest,
    request: Request,
) -> PredictSlaResponse:
    """Predict calibrated SLA breach probabilities, ETA quantiles, and live SHAP drivers."""
    t0 = time.perf_counter()
    predictor = get_predictor_from_request(request)
    try:
        topology = build_topology(payload.city)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    params = SimulationParams(
        num_paths=1,
        rain_severity=payload.rain_severity,
        surge_multiplier=payload.surge_multiplier,
        rider_dropout=payload.rider_dropout,
        hour_of_day=payload.hour_of_day,
        sla_threshold_min=payload.sla_threshold_min,
        seed=payload.seed,
        shock_profile=payload.shock_profile,
    )

    preds = await asyncio.to_thread(
        predictor.predict_city,
        topology,
        params,
        None,
        payload.top_k_shap,
    )
    if payload.zone_id:
        target = payload.zone_id.upper()
        preds = [p for p in preds if p.zone_id.upper() == target]
        if not preds:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown zone_id '{payload.zone_id}'",
            )

    total_lam = sum(p.demand_rate for p in preds)
    city_breach = (
        sum(p.demand_rate * p.breach_prob_calibrated for p in preds) / max(1e-6, total_lam)
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return PredictSlaResponse(
        city=topology.city_key,
        inference_time_ms=elapsed_ms,
        city_breach_prob=round(city_breach, 5),
        model_version=str(predictor.metadata.get("version", "bootstrap")),
        zones=[
            ZoneSlaPredictionSchema(
                zone_id=p.zone_id,
                zone_name=p.zone_name,
                tier=p.tier,
                lat=p.lat,
                lon=p.lon,
                radius_km=p.radius_km,
                active_riders=p.active_riders,
                demand_rate=p.demand_rate,
                breach_prob_raw=p.breach_prob_raw,
                breach_prob_calibrated=p.breach_prob_calibrated,
                eta_p10=p.eta_p10,
                eta_p50=p.eta_p50,
                eta_p90=p.eta_p90,
                eta_p99=p.eta_p99,
                shap_base_value=p.shap_base_value,
                top_drivers=[
                    ShapDriverSchema(
                        feature=d.feature,
                        value=d.value,
                        shap_value=d.shap_value,
                        direction=d.direction,
                    )
                    for d in p.top_drivers
                ],
            )
            for p in preds
        ],
    )


@router.get("/model/metrics", response_model=ModelMetricsResponse)
async def get_model_metrics(request: Request) -> ModelMetricsResponse:
    """Return active surrogate calibration metrics (ECE, Brier, RMSE, Pinball loss)."""
    predictor = get_predictor_from_request(request)
    meta = predictor.metadata
    if not meta:
        meta_path = predictor.model_dir / "model_metadata.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
    return ModelMetricsResponse(
        model_name=meta["model_name"],
        version=meta["version"],
        num_samples=meta["num_samples"],
        ece_before=meta["ece_before"],
        ece_after=meta["ece_after"],
        brier_before=meta["brier_before"],
        brier_after=meta["brier_after"],
        rmse_breach=meta["rmse_breach"],
        pinball_loss=meta["pinball_loss"],
        mlflow_run_id=meta.get("mlflow_run_id"),
        reliability_before=meta["reliability_before"],
        reliability_after=meta["reliability_after"],
    )


@router.post("/model/drift", response_model=DriftReportResponse)
async def check_model_drift(
    payload: DriftCheckRequest,
    request: Request,
) -> DriftReportResponse:
    """Run PSI and two-sample KS feature drift checks against training reference stats."""
    import pandas as pd

    predictor = get_predictor_from_request(request)
    try:
        topology = build_topology(payload.city)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    detector = DriftDetector.from_model_dir(predictor.model_dir)

    frames = []
    for idx in range(payload.sample_scenarios):
        params = SimulationParams(
            num_paths=1,
            rain_severity=min(1.0, max(0.0, payload.rain_severity + (idx % 3 - 1) * 0.03)),
            surge_multiplier=min(3.5, max(0.5, payload.surge_multiplier + (idx % 3 - 1) * 0.05)),
            rider_dropout=payload.rider_dropout,
            hour_of_day=(payload.hour_of_day + (idx % 3 - 1)) % 24,
            sla_threshold_min=payload.sla_threshold_min,
            seed=payload.seed + idx,
        )
        frames.append(extract_zone_features(topology, params))

    current_df = pd.concat(frames, ignore_index=True)
    report = await asyncio.to_thread(detector.evaluate, current_df)
    return DriftReportResponse(**report.to_dict())
