"use client";

import { Play, Sparkles, CloudRain, Zap, Users, Clock, MapPin } from "lucide-react";
import type { ScenarioParams } from "@/lib/api";
import type { SimulationProgressEvent } from "@/lib/ws";

const CITY_OPTIONS = [
  { key: "bengaluru", label: "Bengaluru", subtitle: "Koramangala · ORR · Whitefield" },
  { key: "chennai", label: "Chennai", subtitle: "T. Nagar · OMR · Velachery" },
  { key: "mumbai", label: "Mumbai", subtitle: "BKC · Lower Parel · Andheri" },
];

interface SimulationControlsProps {
  params: ScenarioParams;
  onChange: (next: ScenarioParams) => void;
  onCityChange: (city: string) => void;
  onRunSimulation: () => void;
  onPredictSurrogate: () => void;
  isSimulating: boolean;
  isPredicting: boolean;
  progressEvent: SimulationProgressEvent | null;
}

export function SimulationControls({
  params,
  onChange,
  onCityChange,
  onRunSimulation,
  onPredictSurrogate,
  isSimulating,
  isPredicting,
  progressEvent,
}: SimulationControlsProps) {
  const update = <K extends keyof ScenarioParams>(key: K, val: ScenarioParams[K]) => {
    onChange({ ...params, [key]: val });
  };

  return (
    <section className="rounded-xl border border-slate-800 bg-[#0d1424] p-5 shadow-lg">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold uppercase tracking-wider text-cyan-300">
            High-Traffic City & Scenario Controls
          </h2>
          <p className="text-xs text-slate-400">
            Select a real-world metro topology, configure shock intensity, and run Monte Carlo or
            ML surrogate predictions.
          </p>
        </div>

        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={onPredictSurrogate}
            disabled={isPredicting}
            className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3.5 py-2 text-xs font-semibold text-amber-300 transition hover:bg-amber-500/20 disabled:opacity-50"
          >
            <Sparkles className="h-3.5 w-3.5" />
            {isPredicting ? "Predicting..." : "Instant ML Surrogate"}
          </button>

          <button
            type="button"
            onClick={onRunSimulation}
            disabled={isSimulating}
            className="inline-flex items-center gap-1.5 rounded-lg bg-cyan-500 px-4 py-2 text-xs font-semibold text-slate-950 shadow-sm transition hover:bg-cyan-400 disabled:opacity-60"
          >
            <Play className="h-3.5 w-3.5 fill-current" />
            {isSimulating ? "Simulating..." : "Run Monte Carlo"}
          </button>
        </div>
      </div>

      {/* City Selector */}
      <div className="mb-4 grid grid-cols-1 gap-2.5 sm:grid-cols-3">
        {CITY_OPTIONS.map((c) => {
          const active = params.city === c.key;
          return (
            <button
              key={c.key}
              type="button"
              onClick={() => onCityChange(c.key)}
              disabled={isSimulating}
              className={`flex items-center justify-between rounded-lg border px-3.5 py-2.5 text-left transition ${
                active
                  ? "border-cyan-400/70 bg-cyan-500/15 text-white ring-1 ring-cyan-400/40"
                  : "border-slate-800 bg-slate-900/50 text-slate-300 hover:border-slate-700 hover:bg-slate-900"
              }`}
            >
              <div>
                <div className="flex items-center gap-1.5 text-xs font-semibold">
                  <MapPin className={`h-3.5 w-3.5 ${active ? "text-cyan-400" : "text-slate-500"}`} />
                  {c.label}
                </div>
                <div className="mt-0.5 text-[11px] text-slate-400">{c.subtitle}</div>
              </div>
              {active && (
                <span className="rounded bg-cyan-400/20 px-1.5 py-0.5 text-[10px] font-semibold uppercase text-cyan-300">
                  Active
                </span>
              )}
            </button>
          );
        })}
      </div>

      <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-5">
        {/* Monte Carlo Paths */}
        <div className="rounded-lg border border-slate-800/80 bg-slate-900/50 p-3">
          <div className="mb-1.5 flex items-center justify-between text-xs">
            <span className="font-medium text-slate-300">MC Paths</span>
            <span className="font-mono font-semibold text-cyan-300">
              {params.num_paths.toLocaleString()}
            </span>
          </div>
          <input
            type="range"
            min={1000}
            max={250000}
            step={1000}
            value={params.num_paths}
            onChange={(e) => update("num_paths", Number(e.target.value))}
            className="w-full accent-cyan-400"
          />
          <div className="mt-1 flex justify-between text-[10px] text-slate-500">
            <span>1k</span>
            <span>125k</span>
            <span>250k</span>
          </div>
        </div>

        {/* Rain Severity */}
        <div className="rounded-lg border border-slate-800/80 bg-slate-900/50 p-3">
          <div className="mb-1.5 flex items-center justify-between text-xs">
            <span className="flex items-center gap-1 font-medium text-slate-300">
              <CloudRain className="h-3.5 w-3.5 text-sky-400" />
              Rain Severity
            </span>
            <span className="font-mono font-semibold text-sky-300">
              {(params.rain_severity * 100).toFixed(0)}%
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={params.rain_severity}
            onChange={(e) => update("rain_severity", Number(e.target.value))}
            className="w-full accent-sky-400"
          />
          <div className="mt-1 flex justify-between text-[10px] text-slate-500">
            <span>Dry</span>
            <span>Moderate</span>
            <span>Monsoon</span>
          </div>
        </div>

        {/* Surge Multiplier */}
        <div className="rounded-lg border border-slate-800/80 bg-slate-900/50 p-3">
          <div className="mb-1.5 flex items-center justify-between text-xs">
            <span className="flex items-center gap-1 font-medium text-slate-300">
              <Zap className="h-3.5 w-3.5 text-amber-400" />
              Demand Surge
            </span>
            <span className="font-mono font-semibold text-amber-300">
              {params.surge_multiplier.toFixed(2)}x
            </span>
          </div>
          <input
            type="range"
            min={0.8}
            max={3.0}
            step={0.05}
            value={params.surge_multiplier}
            onChange={(e) => update("surge_multiplier", Number(e.target.value))}
            className="w-full accent-amber-400"
          />
          <div className="mt-1 flex justify-between text-[10px] text-slate-500">
            <span>0.8x</span>
            <span>1.9x</span>
            <span>3.0x</span>
          </div>
        </div>

        {/* Rider Dropout */}
        <div className="rounded-lg border border-slate-800/80 bg-slate-900/50 p-3">
          <div className="mb-1.5 flex items-center justify-between text-xs">
            <span className="flex items-center gap-1 font-medium text-slate-300">
              <Users className="h-3.5 w-3.5 text-rose-400" />
              Rider Dropout
            </span>
            <span className="font-mono font-semibold text-rose-300">
              {(params.rider_dropout * 100).toFixed(0)}%
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={0.5}
            step={0.02}
            value={params.rider_dropout}
            onChange={(e) => update("rider_dropout", Number(e.target.value))}
            className="w-full accent-rose-400"
          />
          <div className="mt-1 flex justify-between text-[10px] text-slate-500">
            <span>0%</span>
            <span>25%</span>
            <span>50%</span>
          </div>
        </div>

        {/* Hour of Day */}
        <div className="rounded-lg border border-slate-800/80 bg-slate-900/50 p-3">
          <div className="mb-1.5 flex items-center justify-between text-xs">
            <span className="flex items-center gap-1 font-medium text-slate-300">
              <Clock className="h-3.5 w-3.5 text-violet-400" />
              Hour of Day
            </span>
            <span className="font-mono font-semibold text-violet-300">
              {String(params.hour_of_day).padStart(2, "0")}:00
            </span>
          </div>
          <input
            type="range"
            min={0}
            max={23}
            step={1}
            value={params.hour_of_day}
            onChange={(e) => update("hour_of_day", Number(e.target.value))}
            className="w-full accent-violet-400"
          />
          <div className="mt-1 flex justify-between text-[10px] text-slate-500">
            <span>00:00</span>
            <span>12:00</span>
            <span>23:00</span>
          </div>
        </div>
      </div>

      {progressEvent && (isSimulating || progressEvent.status === "running") && (
        <div className="mt-4 rounded-lg border border-cyan-500/30 bg-cyan-950/20 p-3">
          <div className="mb-1.5 flex items-center justify-between text-xs">
            <span className="font-medium text-cyan-200">
              Numba Parallel Rollout ({progressEvent.completed_paths.toLocaleString()} /{" "}
              {progressEvent.total_paths.toLocaleString()} paths)
            </span>
            <span className="font-mono font-semibold text-cyan-300">
              {progressEvent.progress_pct.toFixed(1)}%
              {progressEvent.interim_breach_prob != null
                ? ` · Est. Breach ${(progressEvent.interim_breach_prob * 100).toFixed(1)}%`
                : ""}
            </span>
          </div>
          <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className="h-full bg-gradient-to-r from-cyan-500 to-emerald-400 transition-all duration-200"
              style={{ width: `${Math.min(100, progressEvent.progress_pct)}%` }}
            />
          </div>
        </div>
      )}
    </section>
  );
}
