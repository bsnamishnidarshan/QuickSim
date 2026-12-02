export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

export function getWsBaseUrl(): string {
  if (process.env.NEXT_PUBLIC_WS_URL) {
    return process.env.NEXT_PUBLIC_WS_URL;
  }
  return API_BASE_URL.replace(/^http/, "ws");
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
    this.name = "ApiError";
  }
}

export interface ScenarioParams {
  city: string;
  num_paths: number;
  rain_severity: number;
  surge_multiplier: number;
  rider_dropout: number;
  hour_of_day: number;
  sla_threshold_min: number;
  seed: number;
  shock_profile?: "uniform" | "cbd_hotspot";
}

export interface CityInfo {
  city_key: string;
  name: string;
  center_lat: number;
  center_lon: number;
  num_zones: number;
  tiers: string[];
}

export interface TopologyZone {
  index: number;
  zone_id: string;
  name: string;
  tier: string;
  lat: number;
  lon: number;
  x_km: number;
  y_km: number;
  base_demand_per_hr: number;
  base_riders: number;
  base_pickers: number;
  max_riders: number;
  radius_km: number;
  base_speed_kmh: number;
  congestion_factor: number;
}

export interface TopologyEdge {
  source: string;
  target: string;
  source_lat: number;
  source_lon: number;
  target_lat: number;
  target_lon: number;
  travel_time_min: number;
}

export interface TopologyResponse {
  city_key: string;
  city_name: string;
  center_lat: number;
  center_lon: number;
  num_zones: number;
  tiers: string[];
  zones: TopologyZone[];
  edges: TopologyEdge[];
}

export interface ZoneMetric {
  zone_id: string;
  zone_name: string;
  tier: string;
  lat: number;
  lon: number;
  x_km: number;
  y_km: number;
  active_riders: number;
  demand_rate: number;
  breach_prob: number;
  eta_p10: number;
  eta_p50: number;
  eta_p90: number;
  eta_p99: number;
  eta_mean: number;
  var_95: number;
  rider_utilization: number;
}

export interface SimulationRun {
  id: string;
  city: string;
  status: "queued" | "running" | "completed" | "failed";
  num_paths: number;
  rain_severity: number;
  surge_multiplier: number;
  rider_dropout: number;
  hour_of_day: number;
  sla_threshold_min: number;
  seed: number;
  progress_pct: number;
  completed_paths: number;
  engine_used: string;
  duration_ms: number | null;
  city_breach_prob: number | null;
  city_eta_p10: number | null;
  city_eta_p50: number | null;
  city_eta_p90: number | null;
  city_eta_p99: number | null;
  city_eta_mean: number | null;
  city_var_95: number | null;
  total_orders_simulated: number | null;
  error_message: string | null;
  created_at: string;
  completed_at: string | null;
  zone_metrics: ZoneMetric[];
}

export interface ShapDriver {
  feature: string;
  value: number;
  shap_value: number;
  direction: "increases_risk" | "reduces_risk" | string;
}

export interface ZoneSlaPrediction {
  zone_id: string;
  zone_name: string;
  tier: string;
  lat: number;
  lon: number;
  radius_km: number;
  active_riders: number;
  demand_rate: number;
  breach_prob_raw: number;
  breach_prob_calibrated: number;
  eta_p10: number;
  eta_p50: number;
  eta_p90: number;
  eta_p99: number;
  shap_base_value: number;
  top_drivers: ShapDriver[];
}

export interface PredictSlaResponse {
  city: string;
  inference_time_ms: number;
  city_breach_prob: number;
  model_version: string;
  zones: ZoneSlaPrediction[];
}

export interface ReliabilityBin {
  bin_low: number;
  bin_high: number;
  mean_predicted: number;
  mean_empirical: number;
  count: number;
}

export interface ModelMetricsResponse {
  model_name: string;
  version: string;
  num_samples: number;
  ece_before: number;
  ece_after: number;
  brier_before: number;
  brier_after: number;
  rmse_breach: number;
  pinball_loss: number;
  mlflow_run_id: string | null;
  reliability_before: ReliabilityBin[];
  reliability_after: ReliabilityBin[];
}

export interface BenchmarkRow {
  num_paths: number;
  naive_ms: number;
  numba_ms: number;
  speedup_x: number;
  naive_breach_prob: number;
  numba_breach_prob: number;
}

export interface BenchmarksResponse {
  source: string;
  results: BenchmarkRow[];
}

export interface FeatureDriftMetric {
  feature: string;
  psi: number;
  ks_stat: number;
  ks_p_value: number;
  status: "OK" | "WARNING" | "DRIFT_DETECTED";
}

export interface DriftReport {
  overall_status: string;
  drifted_features: string[];
  max_psi: number;
  sample_size: number;
  features: FeatureDriftMetric[];
}

export interface RiderMove {
  from_zone_id: string;
  from_zone_name: string;
  to_zone_id: string;
  to_zone_name: string;
  riders_moved: number;
  travel_time_min: number;
}

export interface ZoneRebalanceComparison {
  zone_id: string;
  zone_name: string;
  demand_rate: number;
  before_riders: number;
  after_riders: number;
  rider_delta: number;
  before_breach_prob: number;
  after_breach_prob: number;
  breach_prob_delta: number;
  before_expected_breaches: number;
  after_expected_breaches: number;
}

export interface OptimizeRebalanceResponse {
  plan_id: string;
  run_id: string | null;
  city: string;
  solver_status: string;
  solve_time_ms: number;
  max_moves_budget: number;
  total_riders_moved: number;
  total_riders_conserved: number;
  before_breach_prob: number;
  after_breach_prob: number;
  sla_reduction_pct: number;
  before_expected_breaches: number;
  after_expected_breaches: number;
  moves: RiderMove[];
  zone_comparisons: ZoneRebalanceComparison[];
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
    cache: "no-store",
  });
  if (!res.ok) {
    const text = await res.text();
    throw new ApiError(res.status, text || `Request failed with ${res.status}`);
  }
  return (await res.json()) as T;
}

export const api = {
  getCities: () => requestJson<CityInfo[]>("/api/v1/cities"),

  getTopology: (city = "bengaluru") =>
    requestJson<TopologyResponse>(`/api/v1/topology?city=${encodeURIComponent(city)}`),

  createSimulation: (params: ScenarioParams) =>
    requestJson<SimulationRun>("/api/v1/simulations", {
      method: "POST",
      body: JSON.stringify(params),
    }),

  getSimulation: (runId: string) =>
    requestJson<SimulationRun>(`/api/v1/simulations/${runId}`),

  listSimulations: (limit = 8) =>
    requestJson<SimulationRun[]>(`/api/v1/simulations?limit=${limit}`),

  predictSla: (params: Omit<ScenarioParams, "num_paths"> & { zone_id?: string; top_k_shap?: number }) =>
    requestJson<PredictSlaResponse>("/api/v1/predict/sla", {
      method: "POST",
      body: JSON.stringify(params),
    }),

  getModelMetrics: () =>
    requestJson<ModelMetricsResponse>("/api/v1/model/metrics"),

  getBenchmarks: () =>
    requestJson<BenchmarksResponse>("/api/v1/benchmarks/latest"),

  checkDrift: (params: Omit<ScenarioParams, "num_paths"> & { sample_scenarios?: number }) =>
    requestJson<DriftReport>("/api/v1/model/drift", {
      method: "POST",
      body: JSON.stringify(params),
    }),

  optimizeRebalance: (payload: {
    run_id?: string;
    city: string;
    rain_severity: number;
    surge_multiplier: number;
    rider_dropout: number;
    hour_of_day: number;
    sla_threshold_min: number;
    seed: number;
    max_moves: number;
    verify_with_mc?: boolean;
    shock_profile?: "uniform" | "cbd_hotspot";
  }) =>
    requestJson<OptimizeRebalanceResponse>("/api/v1/optimize/rebalance", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
};
