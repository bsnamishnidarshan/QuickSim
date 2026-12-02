"use client";

import type { ZoneMetric } from "@/lib/api";

interface EtaFanChartProps {
  zones: ZoneMetric[];
  selectedZoneId: string;
  slaThresholdMin: number;
}

export function EtaFanChart({
  zones,
  selectedZoneId,
  slaThresholdMin,
}: EtaFanChartProps) {
  if (zones.length === 0) {
    return (
      <section className="rounded-xl border border-slate-800 bg-[#0d1424] p-5">
        <p className="text-sm text-slate-400">Run a simulation to view ETA tail quantiles.</p>
      </section>
    );
  }

  const maxEta = Math.max(
    slaThresholdMin + 6,
    ...zones.map((z) => z.eta_p99)
  );
  const yMax = Math.ceil(maxEta / 5) * 5;
  const width = 680;
  const height = 270;
  const pad = { top: 20, right: 20, bottom: 38, left: 42 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const xPos = (idx: number) =>
    pad.left + (idx / Math.max(1, zones.length - 1)) * plotW;
  const yPos = (val: number) =>
    pad.top + plotH - (Math.min(yMax, Math.max(0, val)) / yMax) * plotH;

  const buildArea = (upperKey: "eta_p99" | "eta_p90", lowerKey: "eta_p10") => {
    const topPts = zones.map((z, i) => `${xPos(i)},${yPos(z[upperKey])}`).join(" ");
    const botPts = [...zones]
      .reverse()
      .map((z, ri) => `${xPos(zones.length - 1 - ri)},${yPos(z[lowerKey])}`)
      .join(" ");
    return `${topPts} ${botPts}`;
  };

  const p50Line = zones.map((z, i) => `${xPos(i)},${yPos(z.eta_p50)}`).join(" ");
  const p90Line = zones.map((z, i) => `${xPos(i)},${yPos(z.eta_p90)}`).join(" ");
  const slaY = yPos(slaThresholdMin);
  const selectedIdx = zones.findIndex((z) => z.zone_id === selectedZoneId);
  const selectedZone = selectedIdx >= 0 ? zones[selectedIdx] : zones[0];

  return (
    <section className="rounded-xl border border-slate-800 bg-[#0d1424] p-5 shadow-lg">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
            ETA Fan Chart (P10 / P50 / P90 / P99 & VaR Breach)
          </h3>
          <p className="text-xs text-slate-400">
            Selected: <span className="font-semibold text-cyan-300">{selectedZone.zone_id}</span>{" "}
            — VaR 95%: <span className="font-mono text-amber-300">{selectedZone.var_95.toFixed(1)}m</span>
          </p>
        </div>

        <div className="flex items-center gap-3 text-[11px] text-slate-400">
          <span className="flex items-center gap-1">
            <span className="h-2 w-3 rounded-sm bg-cyan-400/20 ring-1 ring-cyan-400/40" /> P10–P99
          </span>
          <span className="flex items-center gap-1">
            <span className="h-0.5 w-3 bg-cyan-400" /> P50
          </span>
          <span className="flex items-center gap-1">
            <span className="h-0.5 w-3 bg-amber-400" /> P90
          </span>
          <span className="flex items-center gap-1">
            <span className="h-0.5 w-3 border-t border-dashed border-rose-400" /> SLA ({slaThresholdMin}m)
          </span>
        </div>
      </div>

      <div className="w-full overflow-x-auto">
        <svg viewBox={`0 0 ${width} ${height}`} className="h-auto w-full min-w-[520px]">
          {[0, 0.25, 0.5, 0.75, 1].map((frac) => {
            const val = frac * yMax;
            const y = yPos(val);
            return (
              <g key={frac}>
                <line
                  x1={pad.left}
                  y1={y}
                  x2={width - pad.right}
                  y2={y}
                  stroke="#1e293b"
                  strokeWidth="1"
                />
                <text
                  x={pad.left - 8}
                  y={y + 4}
                  textAnchor="end"
                  className="fill-slate-500 text-[10px]"
                >
                  {val.toFixed(0)}m
                </text>
              </g>
            );
          })}

          {/* P10-P99 outer fan */}
          <polygon points={buildArea("eta_p99", "eta_p10")} fill="rgba(34, 211, 238, 0.10)" />
          {/* P10-P90 inner fan */}
          <polygon points={buildArea("eta_p90", "eta_p10")} fill="rgba(34, 211, 238, 0.16)" />

          {/* SLA threshold */}
          <line
            x1={pad.left}
            y1={slaY}
            x2={width - pad.right}
            y2={slaY}
            stroke="#fb7185"
            strokeWidth="1.5"
            strokeDasharray="5 4"
          />

          {/* P90 & P50 curves */}
          <polyline fill="none" stroke="#fbbf24" strokeWidth="2" points={p90Line} />
          <polyline fill="none" stroke="#22d3ee" strokeWidth="2.5" points={p50Line} />

          {/* Selected zone highlight */}
          {selectedIdx >= 0 && (
            <g>
              <line
                x1={xPos(selectedIdx)}
                y1={pad.top}
                x2={xPos(selectedIdx)}
                y2={height - pad.bottom}
                stroke="#38bdf8"
                strokeWidth="1"
                strokeDasharray="3 3"
              />
              <circle
                cx={xPos(selectedIdx)}
                cy={yPos(selectedZone.eta_p50)}
                r={4.5}
                fill="#22d3ee"
                stroke="#0f172a"
                strokeWidth="1.5"
              />
              <circle
                cx={xPos(selectedIdx)}
                cy={yPos(selectedZone.eta_p90)}
                r={4.5}
                fill="#fbbf24"
                stroke="#0f172a"
                strokeWidth="1.5"
              />
            </g>
          )}

          {/* Zone labels */}
          {zones.map((z, i) => (
            <text
              key={z.zone_id}
              x={xPos(i)}
              y={height - 14}
              textAnchor="middle"
              className={`text-[10px] ${
                z.zone_id === selectedZoneId
                  ? "fill-cyan-300 font-bold"
                  : "fill-slate-500"
              }`}
            >
              {z.zone_id}
            </text>
          ))}
        </svg>
      </div>
    </section>
  );
}
