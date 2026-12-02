"use client";

import type { ZoneSlaPrediction } from "@/lib/api";

interface ShapDriversCardProps {
  prediction: ZoneSlaPrediction | null;
  loading?: boolean;
}

export function ShapDriversCard({ prediction, loading }: ShapDriversCardProps) {
  return (
    <section className="rounded-xl border border-slate-800 bg-[#0d1424] p-5 shadow-lg">
      <div className="mb-3 flex items-center justify-between">
        <div>
          <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
            Live SHAP Risk Drivers
          </h3>
          <p className="text-xs text-slate-400">
            {prediction
              ? `${prediction.zone_id} · ${prediction.zone_name} (Calibrated Risk ${(
                  prediction.breach_prob_calibrated * 100
                ).toFixed(1)}%)`
              : "Select a zone to inspect feature attributions"}
          </p>
        </div>
        {prediction && (
          <span className="rounded bg-slate-800 px-2 py-1 font-mono text-[11px] text-slate-300">
            Base {(prediction.shap_base_value * 100).toFixed(1)}%
          </span>
        )}
      </div>

      {loading ? (
        <div className="space-y-2.5 py-4">
          {[1, 2, 3, 4, 5].map((i) => (
            <div key={i} className="h-7 animate-pulse rounded bg-slate-800/70" />
          ))}
        </div>
      ) : !prediction ? (
        <p className="py-6 text-center text-xs text-slate-500">
          No SHAP prediction loaded yet.
        </p>
      ) : (
        <div className="space-y-2.5">
          {(() => {
            const maxAbs = Math.max(
              0.01,
              ...prediction.top_drivers.map((d) => Math.abs(d.shap_value))
            );
            return prediction.top_drivers.map((driver) => {
              const isRiskUp = driver.shap_value >= 0;
              const barPct = Math.min(100, (Math.abs(driver.shap_value) / maxAbs) * 100);
              return (
                <div
                  key={driver.feature}
                  className="rounded-lg border border-slate-800/70 bg-slate-900/50 px-3 py-2"
                >
                  <div className="mb-1 flex items-center justify-between text-xs">
                    <span className="font-mono font-medium text-slate-200">
                      {driver.feature}{" "}
                      <span className="text-slate-500">= {driver.value.toFixed(2)}</span>
                    </span>
                    <span
                      className={`font-mono font-semibold ${
                        isRiskUp ? "text-rose-400" : "text-emerald-400"
                      }`}
                    >
                      {isRiskUp ? "+" : ""}
                      {(driver.shap_value * 100).toFixed(2)}%
                    </span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className={`h-full rounded-full ${
                        isRiskUp ? "bg-rose-500" : "bg-emerald-500"
                      }`}
                      style={{ width: `${barPct}%` }}
                    />
                  </div>
                </div>
              );
            });
          })()}
        </div>
      )}
    </section>
  );
}
