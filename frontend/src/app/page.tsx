"use client";

import { useCallback, useEffect, useState } from "react";
import Link from "next/link";
import { ArrowUpRight, AlertTriangle, Cpu, ShieldAlert, Timer } from "lucide-react";
import {
  api,
  type PredictSlaResponse,
  type ScenarioParams,
  type SimulationRun,
  type TopologyResponse,
  type ZoneMetric,
} from "@/lib/api";
import { useSimulationSocket } from "@/lib/ws";
import { SimulationControls } from "@/components/SimulationControls";
import { ZoneHeatmap } from "@/components/ZoneHeatmap";
import { EtaFanChart } from "@/components/EtaFanChart";
import { ShapDriversCard } from "@/components/ShapDriversCard";

const DEFAULT_PARAMS: ScenarioParams = {
  city: "bengaluru",
  num_paths: 50000,
  rain_severity: 0.35,
  surge_multiplier: 1.45,
  rider_dropout: 0.1,
  hour_of_day: 20,
  sla_threshold_min: 15,
  seed: 42,
};

export default function CommandCenterPage() {
  const [params, setParams] = useState<ScenarioParams>(DEFAULT_PARAMS);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [simRun, setSimRun] = useState<SimulationRun | null>(null);
  const [topology, setTopology] = useState<TopologyResponse | null>(null);
  const [mlPred, setMlPred] = useState<PredictSlaResponse | null>(null);
  const [selectedZoneId, setSelectedZoneId] = useState<string>("BLR02");
  const [isSimulating, setIsSimulating] = useState(false);
  const [isPredicting, setIsPredicting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const handleSimCompleted = useCallback(async (runId: string) => {
    try {
      const completed = await api.getSimulation(runId);
      setSimRun(completed);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load simulation results");
    } finally {
      setIsSimulating(false);
    }
  }, []);

  const { event: progressEvent } = useSimulationSocket(activeRunId, handleSimCompleted);

  const loadCityState = useCallback(async (currentParams: ScenarioParams) => {
    setIsPredicting(true);
    setErrorMsg(null);
    try {
      const [topoRes, predRes] = await Promise.all([
        api.getTopology(currentParams.city),
        api.predictSla({
          city: currentParams.city,
          rain_severity: currentParams.rain_severity,
          surge_multiplier: currentParams.surge_multiplier,
          rider_dropout: currentParams.rider_dropout,
          hour_of_day: currentParams.hour_of_day,
          sla_threshold_min: currentParams.sla_threshold_min,
          seed: currentParams.seed,
          top_k_shap: 5,
        }),
      ]);
      setTopology(topoRes);
      setMlPred(predRes);
      if (predRes.zones.length > 0 && !predRes.zones.some((z) => z.zone_id === selectedZoneId)) {
        setSelectedZoneId(predRes.zones[0].zone_id);
      }
    } catch (err) {
      setErrorMsg(
        err instanceof Error ? err.message : "Unable to reach QuickSim API for city predictions"
      );
    } finally {
      setIsPredicting(false);
    }
  }, [selectedZoneId]);

  useEffect(() => {
    void loadCityState(DEFAULT_PARAMS);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleCityChange = (nextCity: string) => {
    const nextParams = { ...params, city: nextCity };
    setParams(nextParams);
    setSimRun(null);
    setActiveRunId(null);
    void loadCityState(nextParams);
  };

  const handleRunSimulation = async () => {
    setIsSimulating(true);
    setErrorMsg(null);
    try {
      const created = await api.createSimulation(params);
      setSimRun(created);
      setActiveRunId(created.id);
      void loadCityState(params);
    } catch (err) {
      setIsSimulating(false);
      setErrorMsg(err instanceof Error ? err.message : "Failed to start Monte Carlo simulation");
    }
  };

  // Prefer completed Monte Carlo zone metrics for the active city; fall back to ML surrogate
  const useSimZones =
    simRun && simRun.city === params.city && simRun.zone_metrics.length > 0;

  const displayZones: ZoneMetric[] = useSimZones
    ? simRun.zone_metrics
    : (mlPred?.zones ?? []).map((z) => ({
        zone_id: z.zone_id,
        zone_name: z.zone_name,
        tier: z.tier,
        lat: z.lat,
        lon: z.lon,
        x_km: 0,
        y_km: 0,
        active_riders: z.active_riders,
        demand_rate: z.demand_rate,
        breach_prob: z.breach_prob_calibrated,
        eta_p10: z.eta_p10,
        eta_p50: z.eta_p50,
        eta_p90: z.eta_p90,
        eta_p99: z.eta_p99,
        eta_mean: z.eta_p50,
        var_95: z.eta_p90 + 1.2,
        rider_utilization: Math.min(0.99, z.demand_rate / Math.max(1, z.active_riders * 4.5)),
      }));

  const selectedShapZone =
    mlPred?.zones.find((z) => z.zone_id === selectedZoneId) ?? mlPred?.zones[0] ?? null;

  const cityBreach = useSimZones
    ? simRun.city_breach_prob
    : mlPred?.city_breach_prob ?? null;
  const cityP90 = useSimZones ? simRun.city_eta_p90 : null;
  const simLatency = useSimZones ? simRun.duration_ms : null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">
            Dark-Store SLA Risk Command Center
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Real-world high-traffic dark-store networks (Bengaluru, Chennai, Mumbai) with area
            segregation, live Leaflet geo-risk map, and SHAP explainability.
          </p>
        </div>
        <Link
          href={`/optimizer?city=${params.city}`}
          className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/10 px-3.5 py-2 text-xs font-semibold text-emerald-300 transition hover:bg-emerald-500/20"
        >
          <span>Optimize {params.city.charAt(0).toUpperCase() + params.city.slice(1)} Fleet</span>
          <ArrowUpRight className="h-3.5 w-3.5" />
        </Link>
      </div>

      {errorMsg && (
        <div className="flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-xs text-rose-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
          <span>{errorMsg}</span>
        </div>
      )}

      <SimulationControls
        params={params}
        onChange={setParams}
        onCityChange={handleCityChange}
        onRunSimulation={handleRunSimulation}
        onPredictSurrogate={() => void loadCityState(params)}
        isSimulating={isSimulating}
        isPredicting={isPredicting}
        progressEvent={progressEvent}
      />

      {/* KPI Summary Strip */}
      <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-[#0d1424] p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>City SLA Breach Risk</span>
            <ShieldAlert className="h-4 w-4 text-rose-400" />
          </div>
          <div className="mt-2 font-mono text-2xl font-bold text-white">
            {cityBreach != null ? `${(cityBreach * 100).toFixed(2)}%` : "—"}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            {useSimZones ? "Exact MC Rollout" : "Calibrated ML Surrogate"}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#0d1424] p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>City P90 / VaR 95% ETA</span>
            <Timer className="h-4 w-4 text-amber-400" />
          </div>
          <div className="mt-2 font-mono text-2xl font-bold text-white">
            {cityP90 != null ? `${cityP90.toFixed(1)}m` : "—"}
            <span className="ml-2 text-sm font-normal text-amber-300">
              {useSimZones && simRun?.city_var_95 != null ? `/ ${simRun.city_var_95.toFixed(1)}m` : ""}
            </span>
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            Threshold: {params.sla_threshold_min} min
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#0d1424] p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Engine Throughput</span>
            <Cpu className="h-4 w-4 text-cyan-400" />
          </div>
          <div className="mt-2 font-mono text-2xl font-bold text-white">
            {simLatency != null ? `${simLatency.toFixed(0)} ms` : "—"}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            {useSimZones && simRun?.total_orders_simulated
              ? `${simRun.total_orders_simulated.toLocaleString()} orders simulated`
              : `${params.num_paths.toLocaleString()} paths configured`}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-[#0d1424] p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Surrogate Inference</span>
            <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-semibold text-amber-300">
              SHAP
            </span>
          </div>
          <div className="mt-2 font-mono text-2xl font-bold text-white">
            {mlPred ? `${mlPred.inference_time_ms.toFixed(1)} ms` : "—"}
          </div>
          <div className="mt-1 text-[11px] text-slate-500">
            Model: {mlPred?.model_version ?? "loading"}
          </div>
        </div>
      </div>

      {/* Main Grid: Interactive City Geo Map + Live SHAP */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-7">
          <ZoneHeatmap
            zones={displayZones}
            topology={topology}
            selectedZoneId={selectedZoneId}
            onSelectZone={setSelectedZoneId}
            slaThresholdMin={params.sla_threshold_min}
          />
        </div>
        <div className="lg:col-span-5">
          <ShapDriversCard prediction={selectedShapZone} loading={isPredicting && !mlPred} />
        </div>
      </div>

      {/* Tail Distribution Fan Chart */}
      <EtaFanChart
        zones={displayZones}
        selectedZoneId={selectedZoneId}
        slaThresholdMin={params.sla_threshold_min}
      />
    </div>
  );
}
