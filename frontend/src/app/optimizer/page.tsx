"use client";

import { useCallback, useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, MapPin, Play, ShieldCheck } from "lucide-react";
import { api, type OptimizeRebalanceResponse } from "@/lib/api";
import { RebalanceDiffTable } from "@/components/RebalanceDiffTable";

const CITIES = [
  { key: "bengaluru", label: "Bengaluru" },
  { key: "chennai", label: "Chennai" },
  { key: "mumbai", label: "Mumbai" },
];

export default function OptimizerPage() {
  const [city, setCity] = useState("bengaluru");
  const [shockProfile, setShockProfile] = useState<"uniform" | "cbd_hotspot">("cbd_hotspot");
  const [rainSeverity, setRainSeverity] = useState(0.2);
  const [surgeMultiplier, setSurgeMultiplier] = useState(1.45);
  const [riderDropout, setRiderDropout] = useState(0.12);
  const hourOfDay = 20;
  const [maxMoves, setMaxMoves] = useState(24);
  const [verifyMc, setVerifyMc] = useState(true);
  const [plan, setPlan] = useState<OptimizeRebalanceResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const runOptimize = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const res = await api.optimizeRebalance({
        city,
        rain_severity: rainSeverity,
        surge_multiplier: surgeMultiplier,
        rider_dropout: riderDropout,
        hour_of_day: hourOfDay,
        sla_threshold_min: 15.0,
        seed: 42,
        max_moves: maxMoves,
        verify_with_mc: verifyMc,
        shock_profile: shockProfile,
      });
      setPlan(res);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "MILP optimization request failed");
    } finally {
      setLoading(false);
    }
  }, [city, hourOfDay, maxMoves, rainSeverity, riderDropout, shockProfile, surgeMultiplier, verifyMc]);

  useEffect(() => {
    void runOptimize();
  }, [runOptimize]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">
            MILP Fleet Rider Rebalancer
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Reallocates riders from low-risk outer zones into congested CBD / tech corridors using
            HiGHS MILP over real city road travel times.
          </p>
        </div>

        <div className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/70 p-1">
          {CITIES.map((c) => (
            <button
              key={c.key}
              type="button"
              onClick={() => setCity(c.key)}
              className={`inline-flex items-center gap-1 rounded px-3 py-1.5 text-xs font-semibold transition ${
                city === c.key
                  ? "bg-emerald-500/20 text-emerald-300"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              <MapPin className="h-3.5 w-3.5" />
              {c.label}
            </button>
          ))}
        </div>
      </div>

      {errorMsg && (
        <div className="flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-xs text-rose-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* Controls */}
      <section className="rounded-xl border border-slate-800 bg-[#0d1424] p-5 shadow-lg">
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
          <div>
            <div className="mb-1 flex justify-between text-xs">
              <span className="text-slate-300">Rain Severity</span>
              <span className="font-mono text-sky-300">{(rainSeverity * 100).toFixed(0)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={rainSeverity}
              onChange={(e) => setRainSeverity(Number(e.target.value))}
              className="w-full accent-sky-400"
            />
          </div>

          <div>
            <div className="mb-1 flex justify-between text-xs">
              <span className="text-slate-300">Demand Surge</span>
              <span className="font-mono text-amber-300">{surgeMultiplier.toFixed(2)}x</span>
            </div>
            <input
              type="range"
              min={0.8}
              max={3.0}
              step={0.05}
              value={surgeMultiplier}
              onChange={(e) => setSurgeMultiplier(Number(e.target.value))}
              className="w-full accent-amber-400"
            />
          </div>

          <div>
            <div className="mb-1 flex justify-between text-xs">
              <span className="text-slate-300">Rider Dropout</span>
              <span className="font-mono text-rose-300">{(riderDropout * 100).toFixed(0)}%</span>
            </div>
            <input
              type="range"
              min={0}
              max={0.5}
              step={0.05}
              value={riderDropout}
              onChange={(e) => setRiderDropout(Number(e.target.value))}
              className="w-full accent-rose-400"
            />
          </div>

          <div>
            <div className="mb-1 flex justify-between text-xs">
              <span className="text-slate-300">Max Move Budget</span>
              <span className="font-mono text-emerald-300">{maxMoves} riders</span>
            </div>
            <input
              type="range"
              min={2}
              max={30}
              step={1}
              value={maxMoves}
              onChange={(e) => setMaxMoves(Number(e.target.value))}
              className="w-full accent-emerald-400"
            />
          </div>

          <div className="flex flex-col justify-between gap-2">
            <select
              value={shockProfile}
              onChange={(e) => setShockProfile(e.target.value as "uniform" | "cbd_hotspot")}
              className="rounded border border-slate-700 bg-slate-900 px-2 py-1 text-xs text-slate-200"
            >
              <option value="cbd_hotspot">CBD Hotspot Surge</option>
              <option value="uniform">Uniform City-Wide</option>
            </select>
            <label className="flex items-center gap-2 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={verifyMc}
                onChange={(e) => setVerifyMc(e.target.checked)}
                className="rounded accent-cyan-400"
              />
              Verify with Numba MC (2k paths)
            </label>
            <button
              type="button"
              onClick={() => void runOptimize()}
              disabled={loading}
              className="inline-flex items-center justify-center gap-1.5 rounded-lg bg-emerald-500 px-4 py-2 text-xs font-semibold text-slate-950 transition hover:bg-emerald-400 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5 fill-current" />
              {loading ? "Solving MILP..." : "Solve Rebalance"}
            </button>
          </div>
        </div>
      </section>

      {/* Before vs After KPI Cards */}
      {plan && (
        <>
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-xl border border-slate-800 bg-[#0d1424] p-4">
              <div className="text-xs text-slate-400">Before Breach Rate</div>
              <div className="mt-1 font-mono text-2xl font-bold text-rose-400">
                {(plan.before_breach_prob * 100).toFixed(2)}%
              </div>
              <div className="mt-1 text-[11px] text-slate-500">
                {plan.before_expected_breaches.toFixed(1)} expected breaches/hr
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#0d1424] p-4">
              <div className="text-xs text-slate-400">After MILP Breach Rate</div>
              <div className="mt-1 font-mono text-2xl font-bold text-emerald-400">
                {(plan.after_breach_prob * 100).toFixed(2)}%
              </div>
              <div className="mt-1 text-[11px] text-slate-500">
                {plan.after_expected_breaches.toFixed(1)} expected breaches/hr
              </div>
            </div>

            <div className="rounded-xl border border-emerald-500/30 bg-emerald-950/20 p-4">
              <div className="flex items-center justify-between text-xs text-emerald-300">
                <span>SLA Breach Reduction</span>
                <ShieldCheck className="h-4 w-4" />
              </div>
              <div className="mt-1 font-mono text-2xl font-bold text-emerald-300">
                -{plan.sla_reduction_pct.toFixed(1)}%
              </div>
              <div className="mt-1 text-[11px] text-emerald-400/80">
                {(plan.before_expected_breaches - plan.after_expected_breaches).toFixed(1)} orders
                saved/hr
              </div>
            </div>

            <div className="rounded-xl border border-slate-800 bg-[#0d1424] p-4">
              <div className="flex items-center justify-between text-xs text-slate-400">
                <span>Fleet Conservation</span>
                <CheckCircle2 className="h-4 w-4 text-cyan-400" />
              </div>
              <div className="mt-1 font-mono text-2xl font-bold text-white">
                {plan.total_riders_conserved} riders
              </div>
              <div className="mt-1 text-[11px] text-slate-500">
                {plan.total_riders_moved} / {plan.max_moves_budget} moves used
              </div>
            </div>
          </div>

          <RebalanceDiffTable plan={plan} />
        </>
      )}
    </div>
  );
}
