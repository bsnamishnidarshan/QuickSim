"use client";

import { useEffect, useState } from "react";
import { Activity, AlertTriangle, CheckCircle2, RefreshCw } from "lucide-react";
import {
  api,
  type BenchmarksResponse,
  type DriftReport,
  type ModelMetricsResponse,
} from "@/lib/api";

export default function BenchmarksPage() {
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse | null>(null);
  const [metrics, setMetrics] = useState<ModelMetricsResponse | null>(null);
  const [drift, setDrift] = useState<DriftReport | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const loadAll = async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const [bRes, mRes, dRes] = await Promise.all([
        api.getBenchmarks(),
        api.getModelMetrics(),
        api.checkDrift({
          city: "bengaluru",
          rain_severity: 0.75,
          surge_multiplier: 2.1,
          rider_dropout: 0.2,
          hour_of_day: 20,
          sla_threshold_min: 15,
          seed: 42,
          sample_scenarios: 8,
        }),
      ]);
      setBenchmarks(bRes);
      setMetrics(mRes);
      setDrift(dRes);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load benchmarks & ML telemetry");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadAll();
  }, []);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-white">
            Engine Benchmarks & ML Calibration
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Pure Python vs. Numba parallel Monte Carlo throughput, Isotonic ECE calibration, and
            PSI / KS-test covariate drift.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void loadAll()}
          disabled={loading}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/80 px-3.5 py-2 text-xs font-semibold text-slate-200 transition hover:bg-slate-700 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Refresh Telemetry
        </button>
      </div>

      {errorMsg && (
        <div className="flex items-center gap-2 rounded-lg border border-rose-500/40 bg-rose-950/40 px-4 py-3 text-xs text-rose-200">
          <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* Naive vs Numba Speedup Table */}
      <section className="rounded-xl border border-slate-800 bg-[#0d1424] p-5 shadow-lg">
        <div className="mb-4 flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold uppercase tracking-wider text-cyan-300">
              Naive Python vs. Numba @njit(parallel=True)
            </h2>
            <p className="text-xs text-slate-400">
              Source: {benchmarks?.source ?? "loading..."} · Same stochastic physics & Poisson/Gamma
              distributions
            </p>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-900/80 text-[11px] uppercase tracking-wider text-slate-400">
              <tr>
                <th className="px-4 py-3">Monte Carlo Paths</th>
                <th className="px-4 py-3 text-right">Naive Python (ms)</th>
                <th className="px-4 py-3 text-right">Numba Parallel (ms)</th>
                <th className="px-4 py-3 text-right">Speedup</th>
                <th className="px-4 py-3 text-right">Naive Breach</th>
                <th className="px-4 py-3 text-right">Numba Breach</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {(benchmarks?.results ?? []).map((row) => (
                <tr key={row.num_paths} className="hover:bg-slate-900/40">
                  <td className="px-4 py-3 font-mono font-semibold text-white">
                    {row.num_paths.toLocaleString()}
                  </td>
                  <td className="px-4 py-3 text-right font-mono text-rose-300">
                    {row.naive_ms.toLocaleString(undefined, { maximumFractionDigits: 1 })} ms
                  </td>
                  <td className="px-4 py-3 text-right font-mono text-emerald-300">
                    {row.numba_ms.toLocaleString(undefined, { maximumFractionDigits: 1 })} ms
                  </td>
                  <td className="px-4 py-3 text-right">
                    <span className="rounded-full bg-cyan-500/15 px-2.5 py-0.5 font-mono font-bold text-cyan-300">
                      {row.speedup_x.toFixed(1)}x
                    </span>
                  </td>
                  <td className="px-4 py-3 text-right font-mono text-slate-300">
                    {(row.naive_breach_prob * 100).toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 text-right font-mono text-slate-300">
                    {(row.numba_breach_prob * 100).toFixed(2)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* ML Calibration Metrics + Reliability Curve */}
      {metrics && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <section className="rounded-xl border border-slate-800 bg-[#0d1424] p-5 lg:col-span-5">
            <h2 className="text-sm font-semibold uppercase tracking-wider text-amber-300">
              Surrogate Calibration Quality
            </h2>
            <p className="mt-1 text-xs text-slate-400">
              {metrics.model_name} ({metrics.num_samples.toLocaleString()} zone-hour samples)
            </p>

            <div className="mt-4 grid grid-cols-2 gap-3">
              <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-[11px] text-slate-400">ECE (Before → After)</div>
                <div className="mt-1 font-mono text-base font-bold text-white">
                  {metrics.ece_before.toFixed(4)} →{" "}
                  <span className="text-emerald-400">{metrics.ece_after.toFixed(4)}</span>
                </div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-[11px] text-slate-400">Brier Score</div>
                <div className="mt-1 font-mono text-base font-bold text-white">
                  {metrics.brier_before.toFixed(4)} →{" "}
                  <span className="text-emerald-400">{metrics.brier_after.toFixed(4)}</span>
                </div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-[11px] text-slate-400">Calibrated RMSE</div>
                <div className="mt-1 font-mono text-base font-bold text-cyan-300">
                  {metrics.rmse_breach.toFixed(4)}
                </div>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-3">
                <div className="text-[11px] text-slate-400">PyTorch Pinball Loss</div>
                <div className="mt-1 font-mono text-base font-bold text-violet-300">
                  {metrics.pinball_loss.toFixed(4)}
                </div>
              </div>
            </div>
          </section>

          <section className="rounded-xl border border-slate-800 bg-[#0d1424] p-5 lg:col-span-7">
            <div className="mb-3 flex items-center justify-between">
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
                Reliability Diagram (Isotonic Calibration)
              </h2>
              <div className="flex gap-3 text-[11px] text-slate-400">
                <span className="flex items-center gap-1">
                  <span className="h-2 w-2 rounded-full bg-rose-400" /> Uncalibrated
                </span>
                <span className="flex items-center gap-1">
                  <span className="h-2 w-2 rounded-full bg-emerald-400" /> Calibrated
                </span>
              </div>
            </div>

            <svg viewBox="0 0 420 220" className="h-52 w-full">
              <line x1="40" y1="190" x2="390" y2="190" stroke="#334155" strokeWidth="1" />
              <line x1="40" y1="20" x2="40" y2="190" stroke="#334155" strokeWidth="1" />
              {/* Ideal diagonal */}
              <line
                x1="40"
                y1="190"
                x2="390"
                y2="20"
                stroke="#64748b"
                strokeDasharray="4 4"
                strokeWidth="1"
              />
              {(() => {
                const toX = (p: number) => 40 + p * 350;
                const toY = (p: number) => 190 - p * 170;
                const rawPts = metrics.reliability_before
                  .filter((b) => b.count > 0)
                  .map((b) => `${toX(b.mean_predicted)},${toY(b.mean_empirical)}`)
                  .join(" ");
                const calPts = metrics.reliability_after
                  .filter((b) => b.count > 0)
                  .map((b) => `${toX(b.mean_predicted)},${toY(b.mean_empirical)}`)
                  .join(" ");
                return (
                  <g>
                    <polyline fill="none" stroke="#fb7185" strokeWidth="2" points={rawPts} />
                    <polyline fill="none" stroke="#34d399" strokeWidth="2.5" points={calPts} />
                  </g>
                );
              })()}
              <text x="215" y="212" textAnchor="middle" className="fill-slate-400 text-[10px]">
                Predicted Breach Probability
              </text>
            </svg>
          </section>
        </div>
      )}

      {/* Drift Monitor */}
      {drift && (
        <section className="rounded-xl border border-slate-800 bg-[#0d1424] p-5 shadow-lg">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
                Feature Drift Detector (Stress Window vs. Training Reference)
              </h2>
              <p className="text-xs text-slate-400">
                Evaluates Population Stability Index (PSI) & two-sample KS test across{" "}
                {drift.sample_size} zone-hour observations.
              </p>
            </div>
            <span
              className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold ${
                drift.overall_status === "OK"
                  ? "bg-emerald-500/15 text-emerald-300"
                  : drift.overall_status === "WARNING"
                  ? "bg-amber-500/15 text-amber-300"
                  : "bg-rose-500/15 text-rose-300"
              }`}
            >
              {drift.overall_status === "OK" ? (
                <CheckCircle2 className="h-3.5 w-3.5" />
              ) : (
                <Activity className="h-3.5 w-3.5" />
              )}
              {drift.overall_status} (Max PSI {drift.max_psi.toFixed(3)})
            </span>
          </div>

          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
            {drift.features.slice(0, 9).map((f) => (
              <div
                key={f.feature}
                className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900/50 px-3 py-2 text-xs"
              >
                <span className="font-mono text-slate-300">{f.feature}</span>
                <div className="flex items-center gap-2 font-mono">
                  <span className="text-slate-400">PSI {f.psi.toFixed(3)}</span>
                  <span
                    className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                      f.status === "OK"
                        ? "bg-emerald-500/15 text-emerald-300"
                        : f.status === "WARNING"
                        ? "bg-amber-500/15 text-amber-300"
                        : "bg-rose-500/15 text-rose-300"
                    }`}
                  >
                    {f.status}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </section>
      )}
    </div>
  );
}
