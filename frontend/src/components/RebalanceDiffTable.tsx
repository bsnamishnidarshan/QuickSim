"use client";

import { ArrowRight } from "lucide-react";
import type { OptimizeRebalanceResponse } from "@/lib/api";

interface RebalanceDiffTableProps {
  plan: OptimizeRebalanceResponse;
}

export function RebalanceDiffTable({ plan }: RebalanceDiffTableProps) {
  return (
    <div className="space-y-6">
      {/* Recommended Rider Transfers */}
      <section className="rounded-xl border border-slate-800 bg-[#0d1424] p-5 shadow-lg">
        <div className="mb-3 flex items-center justify-between">
          <div>
            <h3 className="text-sm font-semibold uppercase tracking-wider text-emerald-300">
              MILP Dispatch Transfers ({plan.moves.length} routes · {plan.total_riders_moved} riders)
            </h3>
            <p className="text-xs text-slate-400">
              Optimal integer rider shifts within {plan.max_moves_budget}-move budget (solved in{" "}
              {plan.solve_time_ms.toFixed(1)} ms).
            </p>
          </div>
          <span className="rounded-full bg-emerald-500/15 px-3 py-1 text-xs font-semibold text-emerald-300">
            {plan.solver_status}
          </span>
        </div>

        {plan.moves.length === 0 ? (
          <p className="rounded-lg border border-slate-800 bg-slate-900/50 p-4 text-xs text-slate-400">
            Current fleet allocation is already optimal under the active scenario constraints.
          </p>
        ) : (
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
            {plan.moves.map((m, idx) => (
              <div
                key={`${m.from_zone_id}-${m.to_zone_id}-${idx}`}
                className="flex items-center justify-between rounded-lg border border-slate-800 bg-slate-900/60 px-3.5 py-2.5 text-xs"
              >
                <div className="flex items-center gap-2">
                  <span className="rounded bg-rose-500/15 px-1.5 py-0.5 font-mono font-semibold text-rose-300">
                    {m.from_zone_id}
                  </span>
                  <ArrowRight className="h-3.5 w-3.5 text-slate-500" />
                  <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 font-mono font-semibold text-emerald-300">
                    {m.to_zone_id}
                  </span>
                </div>
                <div className="text-right">
                  <div className="font-semibold text-white">+{m.riders_moved} riders</div>
                  <div className="text-[10px] text-slate-400">{m.travel_time_min} min hop</div>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Per-Zone Before vs After Table */}
      <section className="overflow-hidden rounded-xl border border-slate-800 bg-[#0d1424] shadow-lg">
        <div className="border-b border-slate-800 px-5 py-3.5">
          <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
            Zone-Level Before vs. After SLA Recovery
          </h3>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="bg-slate-900/80 text-[11px] uppercase tracking-wider text-slate-400">
              <tr>
                <th className="px-4 py-3">Zone</th>
                <th className="px-4 py-3 text-right">Demand/hr</th>
                <th className="px-4 py-3 text-right">Before Riders</th>
                <th className="px-4 py-3 text-right">After Riders</th>
                <th className="px-4 py-3 text-right">Shift</th>
                <th className="px-4 py-3 text-right">Before Breach</th>
                <th className="px-4 py-3 text-right">After Breach</th>
                <th className="px-4 py-3 text-right">Risk Delta</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {plan.zone_comparisons.map((z) => {
                const deltaPos = z.rider_delta > 0;
                const deltaNeg = z.rider_delta < 0;
                const riskImproved = z.breach_prob_delta < -0.001;
                return (
                  <tr key={z.zone_id} className="hover:bg-slate-900/40">
                    <td className="px-4 py-2.5">
                      <span className="font-mono font-semibold text-cyan-300">{z.zone_id}</span>{" "}
                      <span className="text-slate-300">{z.zone_name}</span>
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-slate-300">
                      {z.demand_rate.toFixed(1)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-slate-400">
                      {z.before_riders}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono font-semibold text-white">
                      {z.after_riders}
                    </td>
                    <td
                      className={`px-4 py-2.5 text-right font-mono font-semibold ${
                        deltaPos
                          ? "text-emerald-400"
                          : deltaNeg
                          ? "text-amber-400"
                          : "text-slate-500"
                      }`}
                    >
                      {deltaPos ? `+${z.rider_delta}` : z.rider_delta}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-slate-300">
                      {(z.before_breach_prob * 100).toFixed(1)}%
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono font-semibold text-white">
                      {(z.after_breach_prob * 100).toFixed(1)}%
                    </td>
                    <td
                      className={`px-4 py-2.5 text-right font-mono font-semibold ${
                        riskImproved ? "text-emerald-400" : "text-slate-400"
                      }`}
                    >
                      {(z.breach_prob_delta * 100).toFixed(2)}%
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
