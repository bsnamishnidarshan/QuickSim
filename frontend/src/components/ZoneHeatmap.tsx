"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { Layers, LayoutGrid, Map as MapIcon } from "lucide-react";
import type { TopologyResponse, ZoneMetric } from "@/lib/api";

interface ZoneHeatmapProps {
  zones: ZoneMetric[];
  topology: TopologyResponse | null;
  selectedZoneId: string;
  onSelectZone: (zoneId: string) => void;
  slaThresholdMin: number;
}

function getRiskPalette(breachProb: number): {
  hex: string;
  bg: string;
  border: string;
  badge: string;
  label: string;
} {
  if (breachProb >= 0.35) {
    return {
      hex: "#f43f5e",
      bg: "bg-rose-950/60 hover:bg-rose-900/70",
      border: "border-rose-500/60",
      badge: "bg-rose-500/20 text-rose-300",
      label: "CRITICAL",
    };
  }
  if (breachProb >= 0.18) {
    return {
      hex: "#f59e0b",
      bg: "bg-amber-950/50 hover:bg-amber-900/60",
      border: "border-amber-500/50",
      badge: "bg-amber-500/20 text-amber-300",
      label: "ELEVATED",
    };
  }
  if (breachProb >= 0.08) {
    return {
      hex: "#22d3ee",
      bg: "bg-cyan-950/40 hover:bg-cyan-900/50",
      border: "border-cyan-500/40",
      badge: "bg-cyan-500/20 text-cyan-300",
      label: "MODERATE",
    };
  }
  return {
    hex: "#10b981",
    bg: "bg-emerald-950/40 hover:bg-emerald-900/50",
    border: "border-emerald-500/40",
    badge: "bg-emerald-500/20 text-emerald-300",
    label: "HEALTHY",
  };
}

export function ZoneHeatmap({
  zones,
  topology,
  selectedZoneId,
  onSelectZone,
  slaThresholdMin,
}: ZoneHeatmapProps) {
  const [viewMode, setViewMode] = useState<"map" | "grid">("map");
  const [activeTier, setActiveTier] = useState<string>("ALL");
  const [hoveredZone, setHoveredZone] = useState<ZoneMetric | null>(null);

  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const leafletMapRef = useRef<import("leaflet").Map | null>(null);
  const layerGroupRef = useRef<import("leaflet").LayerGroup | null>(null);
  const lastCityKeyRef = useRef<string | null>(null);

  const tiers = useMemo(() => {
    const set = new Set<string>(zones.map((z) => z.tier).filter(Boolean));
    return ["ALL", ...Array.from(set)];
  }, [zones]);

  const filteredZones = useMemo(
    () => (activeTier === "ALL" ? zones : zones.filter((z) => z.tier === activeTier)),
    [zones, activeTier]
  );

  // Segregated tier stats summary
  const tierSummaries = useMemo(() => {
    const grouped = new Map<string, ZoneMetric[]>();
    for (const z of zones) {
      const key = z.tier || "General";
      const list = grouped.get(key) ?? [];
      list.push(z);
      grouped.set(key, list);
    }
    return Array.from(grouped.entries()).map(([tierName, items]) => {
      const avgBreach = items.reduce((acc, i) => acc + i.breach_prob, 0) / Math.max(1, items.length);
      const totalDemand = items.reduce((acc, i) => acc + i.demand_rate, 0);
      const totalRiders = items.reduce((acc, i) => acc + i.active_riders, 0);
      return {
        tierName,
        count: items.length,
        avgBreach,
        totalDemand,
        totalRiders,
      };
    });
  }, [zones]);

  // Initialize Leaflet map when in "map" view
  useEffect(() => {
    if (viewMode !== "map" || !mapContainerRef.current) {
      return;
    }

    let cancelled = false;

    const syncMap = async () => {
      const L = (await import("leaflet")).default;
      if (cancelled || !mapContainerRef.current) return;

      const centerLat = topology?.center_lat ?? zones[0]?.lat ?? 12.955;
      const centerLon = topology?.center_lon ?? zones[0]?.lon ?? 77.625;

      if (!leafletMapRef.current) {
        const map = L.map(mapContainerRef.current, {
          center: [centerLat, centerLon],
          zoom: 12,
          zoomControl: true,
          attributionControl: true,
        });

        L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
          attribution: "&copy; OpenStreetMap contributors",
          maxZoom: 19,
        }).addTo(map);

        layerGroupRef.current = L.layerGroup().addTo(map);
        leafletMapRef.current = map;
        lastCityKeyRef.current = topology?.city_key ?? null;
      }

      const map = leafletMapRef.current;
      const layerGroup = layerGroupRef.current;
      if (!map || !layerGroup) return;

      if (topology?.city_key && topology.city_key !== lastCityKeyRef.current) {
        map.flyTo([topology.center_lat, topology.center_lon], 12, { duration: 0.7 });
        lastCityKeyRef.current = topology.city_key;
      }

      layerGroup.clearLayers();

      // Draw arterial links between neighboring hubs
      const visibleIds = new Set(filteredZones.map((z) => z.zone_id));
      for (const edge of topology?.edges ?? []) {
        if (!visibleIds.has(edge.source) && !visibleIds.has(edge.target)) continue;
        const involvesSelected =
          edge.source === selectedZoneId || edge.target === selectedZoneId;
        L.polyline(
          [
            [edge.source_lat, edge.source_lon],
            [edge.target_lat, edge.target_lon],
          ],
          {
            color: involvesSelected ? "#38bdf8" : "#334155",
            weight: involvesSelected ? 2.2 : 1,
            opacity: involvesSelected ? 0.85 : 0.45,
            dashArray: "4 4",
          }
        ).addTo(layerGroup);
      }

      // Build radius lookup from topology
      const radiusById = new Map<string, number>();
      for (const tz of topology?.zones ?? []) {
        radiusById.set(tz.zone_id, tz.radius_km);
      }

      for (const z of filteredZones) {
        const palette = getRiskPalette(z.breach_prob);
        const isSelected = z.zone_id === selectedZoneId;
        const radiusKm = radiusById.get(z.zone_id) ?? 1.6;

        // Coverage catchment circle (in meters)
        L.circle([z.lat, z.lon], {
          radius: radiusKm * 1000,
          color: palette.hex,
          weight: isSelected ? 2.5 : 1,
          opacity: isSelected ? 0.95 : 0.55,
          fillColor: palette.hex,
          fillOpacity: isSelected ? 0.28 : 0.16,
        }).addTo(layerGroup);

        // Hub marker
        const marker = L.circleMarker([z.lat, z.lon], {
          radius: isSelected ? 10 : 7.5,
          color: isSelected ? "#ffffff" : "#0f172a",
          weight: isSelected ? 2.5 : 1.5,
          fillColor: palette.hex,
          fillOpacity: 0.95,
        });

        marker.bindTooltip(
          `<div style="font-size:11px;line-height:1.4">
            <div style="font-weight:700;color:#fff">${z.zone_id} · ${z.zone_name}</div>
            <div style="color:#94a3b8">${z.tier}</div>
            <div style="margin-top:3px">
              Breach: <strong style="color:${palette.hex}">${(z.breach_prob * 100).toFixed(1)}%</strong>
              · P90: <strong>${z.eta_p90.toFixed(1)}m</strong>
            </div>
            <div>Riders: ${z.active_riders} · Demand: ${z.demand_rate.toFixed(0)}/hr</div>
          </div>`,
          { className: "quicksim-tooltip", direction: "top", offset: [0, -6] }
        );

        marker.on("click", () => {
          onSelectZone(z.zone_id);
        });
        marker.on("mouseover", () => {
          setHoveredZone(z);
        });
        marker.on("mouseout", () => {
          setHoveredZone(null);
        });

        marker.addTo(layerGroup);
      }
    };

    void syncMap();

    return () => {
      cancelled = true;
    };
  }, [viewMode, filteredZones, topology, selectedZoneId, onSelectZone, zones]);

  // Destroy map cleanly when toggling away or unmounting
  useEffect(() => {
    if (viewMode !== "map" && leafletMapRef.current) {
      leafletMapRef.current.remove();
      leafletMapRef.current = null;
      layerGroupRef.current = null;
    }
  }, [viewMode]);

  useEffect(() => {
    return () => {
      if (leafletMapRef.current) {
        leafletMapRef.current.remove();
        leafletMapRef.current = null;
        layerGroupRef.current = null;
      }
    };
  }, []);

  return (
    <section className="rounded-xl border border-slate-800 bg-[#0d1424] p-5 shadow-lg">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
            {topology?.city_name ?? "Metro Dark-Store Risk Map"}
          </h3>
          <p className="text-xs text-slate-400">
            Click any dark-store hub on the map or filter by segregated area tier to inspect local
            SLA breach risk.
          </p>
        </div>

        <div className="flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900/70 p-1">
          <button
            type="button"
            onClick={() => setViewMode("map")}
            className={`inline-flex items-center gap-1 rounded px-2.5 py-1 text-xs font-medium transition ${
              viewMode === "map"
                ? "bg-cyan-500/20 text-cyan-300"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <MapIcon className="h-3.5 w-3.5" />
            Geo Map
          </button>
          <button
            type="button"
            onClick={() => setViewMode("grid")}
            className={`inline-flex items-center gap-1 rounded px-2.5 py-1 text-xs font-medium transition ${
              viewMode === "grid"
                ? "bg-cyan-500/20 text-cyan-300"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <LayoutGrid className="h-3.5 w-3.5" />
            Segregated Grid
          </button>
        </div>
      </div>

      {/* Area Segregation Filter Pills */}
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 flex items-center gap-1 text-[11px] font-medium text-slate-400">
            <Layers className="h-3.5 w-3.5 text-cyan-400" />
            Segregate Areas:
          </span>
          {tiers.map((tier) => {
            const active = activeTier === tier;
            return (
              <button
                key={tier}
                type="button"
                onClick={() => setActiveTier(tier)}
                className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition ${
                  active
                    ? "border-cyan-400/60 bg-cyan-500/15 text-cyan-200"
                    : "border-slate-800 bg-slate-900/60 text-slate-400 hover:border-slate-700 hover:text-slate-200"
                }`}
              >
                {tier === "ALL" ? `All (${zones.length})` : tier}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-3 text-[11px] text-slate-400">
          <span className="flex items-center gap-1">
            <span className="h-2.5 w-2.5 rounded-sm bg-emerald-500/80" /> &lt;8%
          </span>
          <span className="flex items-center gap-1">
            <span className="h-2.5 w-2.5 rounded-sm bg-cyan-400/80" /> 8–18%
          </span>
          <span className="flex items-center gap-1">
            <span className="h-2.5 w-2.5 rounded-sm bg-amber-500/80" /> 18–35%
          </span>
          <span className="flex items-center gap-1">
            <span className="h-2.5 w-2.5 rounded-sm bg-rose-500/80" /> &gt;35%
          </span>
        </div>
      </div>

      {viewMode === "map" ? (
        <div className="overflow-hidden rounded-lg border border-slate-800">
          <div ref={mapContainerRef} className="h-[370px] w-full" />
        </div>
      ) : (
        <div className="space-y-4">
          {Array.from(
            filteredZones.reduce((acc, z) => {
              const key = z.tier || "General";
              const arr = acc.get(key) ?? [];
              arr.push(z);
              acc.set(key, arr);
              return acc;
            }, new Map<string, ZoneMetric[]>())
          ).map(([tierName, tierZones]) => (
            <div key={tierName}>
              <div className="mb-2 text-[11px] font-semibold uppercase tracking-wider text-cyan-300">
                {tierName} ({tierZones.length} hubs)
              </div>
              <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-4">
                {tierZones.map((zone) => {
                  const style = getRiskPalette(zone.breach_prob);
                  const isSelected = zone.zone_id === selectedZoneId;
                  return (
                    <button
                      key={zone.zone_id}
                      type="button"
                      onClick={() => onSelectZone(zone.zone_id)}
                      onMouseEnter={() => setHoveredZone(zone)}
                      onMouseLeave={() => setHoveredZone(null)}
                      className={`group relative rounded-lg border p-3 text-left transition ${style.bg} ${
                        isSelected
                          ? "ring-2 ring-cyan-400 ring-offset-1 ring-offset-[#0d1424] " + style.border
                          : style.border
                      }`}
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-mono text-xs font-bold text-slate-200">
                          {zone.zone_id}
                        </span>
                        <span className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${style.badge}`}>
                          {(zone.breach_prob * 100).toFixed(1)}%
                        </span>
                      </div>
                      <div className="mt-1 truncate text-xs font-medium text-slate-300">
                        {zone.zone_name}
                      </div>
                      <div className="mt-2 flex items-center justify-between text-[11px] text-slate-400">
                        <span>P90: {zone.eta_p90.toFixed(1)}m</span>
                        <span>{zone.active_riders} riders</span>
                      </div>
                      <div className="mt-1.5 h-1 w-full overflow-hidden rounded-full bg-slate-800">
                        <div
                          className={`h-full ${
                            zone.rider_utilization > 0.85 ? "bg-rose-400" : "bg-cyan-400"
                          }`}
                          style={{ width: `${Math.min(100, zone.rider_utilization * 100)}%` }}
                        />
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          ))}
        </div>
      )}

      {/* Segregated Area Breakdown Strip */}
      <div className="mt-3 grid grid-cols-1 gap-2 sm:grid-cols-3">
        {tierSummaries.map((ts) => (
          <button
            key={ts.tierName}
            type="button"
            onClick={() => setActiveTier(activeTier === ts.tierName ? "ALL" : ts.tierName)}
            className={`rounded-lg border px-3 py-2 text-left text-xs transition ${
              activeTier === ts.tierName
                ? "border-cyan-400/60 bg-cyan-950/30"
                : "border-slate-800 bg-slate-900/50 hover:border-slate-700"
            }`}
          >
            <div className="flex items-center justify-between">
              <span className="font-semibold text-slate-200">{ts.tierName}</span>
              <span className="font-mono text-[11px] font-bold text-amber-300">
                {(ts.avgBreach * 100).toFixed(1)}% avg
              </span>
            </div>
            <div className="mt-1 flex justify-between text-[11px] text-slate-400">
              <span>{ts.count} dark stores</span>
              <span>
                {ts.totalDemand.toFixed(0)} ord/hr · {ts.totalRiders} riders
              </span>
            </div>
          </button>
        ))}
      </div>

      {hoveredZone && (
        <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800 bg-slate-900/90 px-3.5 py-2 text-xs text-slate-300">
          <div>
            <span className="font-semibold text-white">
              {hoveredZone.zone_id} · {hoveredZone.zone_name}
            </span>{" "}
            <span className="text-slate-400">
              [{hoveredZone.tier}] ({hoveredZone.demand_rate.toFixed(1)} orders/hr, SLA &gt;{" "}
              {slaThresholdMin}m)
            </span>
          </div>
          <div className="flex gap-4 font-mono text-[11px]">
            <span>P50: {hoveredZone.eta_p50.toFixed(1)}m</span>
            <span>P90: {hoveredZone.eta_p90.toFixed(1)}m</span>
            <span>P99: {hoveredZone.eta_p99.toFixed(1)}m</span>
            <span>Util: {(hoveredZone.rider_utilization * 100).toFixed(0)}%</span>
          </div>
        </div>
      )}
    </section>
  );
}
