from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ScenarioParametersSchema(BaseModel):
    """Shared scenario inputs for Monte Carlo simulation, ML surrogate, and MILP optimizer."""

    city: str = Field(default="bengaluru", description="City key: bengaluru, chennai, or mumbai")
    rain_severity: float = Field(default=0.2, ge=0.0, le=1.0)
    surge_multiplier: float = Field(default=1.0, ge=0.5, le=3.5)
    rider_dropout: float = Field(default=0.0, ge=0.0, le=0.6)
    hour_of_day: int = Field(default=19, ge=0, le=23)
    sla_threshold_min: float = Field(default=15.0, ge=5.0, le=45.0)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)
    shock_profile: Literal["uniform", "cbd_hotspot"] = Field(
        default="uniform",
        description="uniform applies city-wide shocks; cbd_hotspot concentrates surge/rain on CBD corridors",
    )


class SimulationCreateRequest(ScenarioParametersSchema):
    """Request payload for POST /api/v1/simulations."""

    num_paths: int = Field(default=50_000, ge=100, le=500_000)


class ZoneMetricSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    zone_id: str
    zone_name: str
    tier: str = "CBD / Tech Corridor"
    lat: float = 12.9716
    lon: float = 77.5946
    x_km: float
    y_km: float
    active_riders: int
    demand_rate: float
    breach_prob: float
    eta_p10: float
    eta_p50: float
    eta_p90: float
    eta_p99: float
    eta_mean: float
    var_95: float
    rider_utilization: float


class SimulationRunResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    city: str = "bengaluru"
    status: str
    num_paths: int
    rain_severity: float
    surge_multiplier: float
    rider_dropout: float
    hour_of_day: int
    sla_threshold_min: float
    seed: int
    progress_pct: float
    completed_paths: int
    engine_used: str
    duration_ms: float | None = None
    city_breach_prob: float | None = None
    city_eta_p10: float | None = None
    city_eta_p50: float | None = None
    city_eta_p90: float | None = None
    city_eta_p99: float | None = None
    city_eta_mean: float | None = None
    city_var_95: float | None = None
    total_orders_simulated: int | None = None
    error_message: str | None = None
    created_at: datetime
    completed_at: datetime | None = None
    zone_metrics: list[ZoneMetricSchema] = []


class SimulationProgressEvent(BaseModel):
    """WebSocket payload published as Monte Carlo chunks complete."""

    run_id: str
    status: Literal["queued", "running", "completed", "failed"]
    completed_paths: int
    total_paths: int
    progress_pct: float
    interim_breach_prob: float | None = None
    duration_ms: float | None = None
    error_message: str | None = None


class PredictSlaRequest(ScenarioParametersSchema):
    """Request payload for fast surrogate SLA + SHAP prediction."""

    zone_id: str | None = Field(default=None, description="Optional single zone filter")
    top_k_shap: int = Field(default=5, ge=1, le=15)


class ShapDriverSchema(BaseModel):
    feature: str
    value: float
    shap_value: float
    direction: str


class ZoneSlaPredictionSchema(BaseModel):
    zone_id: str
    zone_name: str
    tier: str = "CBD / Tech Corridor"
    lat: float = 12.9716
    lon: float = 77.5946
    radius_km: float = 1.6
    active_riders: int
    demand_rate: float
    breach_prob_raw: float
    breach_prob_calibrated: float
    eta_p10: float
    eta_p50: float
    eta_p90: float
    eta_p99: float
    shap_base_value: float
    top_drivers: list[ShapDriverSchema]


class PredictSlaResponse(BaseModel):
    city: str = "bengaluru"
    inference_time_ms: float
    city_breach_prob: float
    model_version: str
    zones: list[ZoneSlaPredictionSchema]


class ReliabilityBinSchema(BaseModel):
    bin_low: float
    bin_high: float
    mean_predicted: float
    mean_empirical: float
    count: int


class ModelMetricsResponse(BaseModel):
    model_name: str
    version: str
    num_samples: int
    ece_before: float
    ece_after: float
    brier_before: float
    brier_after: float
    rmse_breach: float
    pinball_loss: float
    mlflow_run_id: str | None = None
    reliability_before: list[ReliabilityBinSchema]
    reliability_after: list[ReliabilityBinSchema]


class DriftCheckRequest(ScenarioParametersSchema):
    """Simulate a shifted operational window or accept custom scenario to check feature drift."""

    sample_scenarios: int = Field(default=12, ge=1, le=50)


class FeatureDriftMetricSchema(BaseModel):
    feature: str
    psi: float
    ks_stat: float
    ks_p_value: float
    status: str


class DriftReportResponse(BaseModel):
    overall_status: str
    drifted_features: list[str]
    max_psi: float
    sample_size: int
    features: list[FeatureDriftMetricSchema]


class OptimizeRebalanceRequest(ScenarioParametersSchema):
    run_id: str | None = Field(default=None, description="Optional existing simulation run ID")
    max_moves: int = Field(default=12, ge=1, le=60)
    min_zone_riders: int = Field(default=4, ge=1, le=15)
    max_relocation_min: float = Field(default=45.0, ge=5.0, le=90.0)
    verify_with_mc: bool = Field(default=False)


class RiderMoveSchema(BaseModel):
    from_zone_id: str
    from_zone_name: str
    to_zone_id: str
    to_zone_name: str
    riders_moved: int
    travel_time_min: float


class ZoneRebalanceComparisonSchema(BaseModel):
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


class OptimizeRebalanceResponse(BaseModel):
    plan_id: str
    run_id: str | None = None
    city: str = "bengaluru"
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
    moves: list[RiderMoveSchema]
    zone_comparisons: list[ZoneRebalanceComparisonSchema]
