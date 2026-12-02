from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np


@dataclass(frozen=True, slots=True)
class ZoneSpec:
    """Static definition of a real-world urban dark-store delivery zone."""

    index: int
    zone_id: str
    name: str
    tier: str
    lat: float
    lon: float
    x_km: float
    y_km: float
    base_demand_per_hr: float
    base_riders: int
    base_pickers: int
    max_riders: int
    radius_km: float
    base_speed_kmh: float
    congestion_factor: float


@dataclass(frozen=True, slots=True)
class CityTopology:
    """Graph and parameters representing a multi-zone quick-commerce city."""

    city_key: str
    name: str
    center_lat: float
    center_lon: float
    zones: tuple[ZoneSpec, ...]
    travel_time_min: np.ndarray  # shape (N, N), inter-zone rider relocation time (min)
    adjacency: np.ndarray  # shape (N, N), 1 if arterial neighbor link else 0

    @property
    def num_zones(self) -> int:
        return len(self.zones)

    def to_arrays(
        self,
        rider_overrides: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        """Pack zone properties into contiguous NumPy arrays for Numba/vectorized engines."""
        n = self.num_zones
        base_demand = np.array([z.base_demand_per_hr for z in self.zones], dtype=np.float64)
        base_riders = np.array([z.base_riders for z in self.zones], dtype=np.int32)
        if rider_overrides is not None:
            if rider_overrides.shape != (n,):
                raise ValueError(
                    f"rider_overrides must have shape ({n},), got {rider_overrides.shape}"
                )
            base_riders = rider_overrides.astype(np.int32)
        base_pickers = np.array([z.base_pickers for z in self.zones], dtype=np.int32)
        max_riders = np.array([z.max_riders for z in self.zones], dtype=np.int32)
        radius_km = np.array([z.radius_km for z in self.zones], dtype=np.float64)
        base_speed_kmh = np.array([z.base_speed_kmh for z in self.zones], dtype=np.float64)
        congestion = np.array([z.congestion_factor for z in self.zones], dtype=np.float64)
        return {
            "base_demand": base_demand,
            "base_riders": base_riders,
            "base_pickers": base_pickers,
            "max_riders": max_riders,
            "radius_km": radius_km,
            "base_speed_kmh": base_speed_kmh,
            "congestion_factor": congestion,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize topology graph for REST API / interactive Leaflet map rendering."""
        edges: list[dict[str, Any]] = []
        n = self.num_zones
        for i in range(n):
            for j in range(i + 1, n):
                if self.adjacency[i, j] == 1:
                    edges.append(
                        {
                            "source": self.zones[i].zone_id,
                            "target": self.zones[j].zone_id,
                            "source_lat": self.zones[i].lat,
                            "source_lon": self.zones[i].lon,
                            "target_lat": self.zones[j].lat,
                            "target_lon": self.zones[j].lon,
                            "travel_time_min": round(float(self.travel_time_min[i, j]), 2),
                        }
                    )
        tiers = sorted({z.tier for z in self.zones})
        return {
            "city_key": self.city_key,
            "city_name": self.name,
            "center_lat": self.center_lat,
            "center_lon": self.center_lon,
            "num_zones": n,
            "tiers": tiers,
            "zones": [
                {
                    "index": z.index,
                    "zone_id": z.zone_id,
                    "name": z.name,
                    "tier": z.tier,
                    "lat": z.lat,
                    "lon": z.lon,
                    "x_km": z.x_km,
                    "y_km": z.y_km,
                    "base_demand_per_hr": z.base_demand_per_hr,
                    "base_riders": z.base_riders,
                    "base_pickers": z.base_pickers,
                    "max_riders": z.max_riders,
                    "radius_km": z.radius_km,
                    "base_speed_kmh": z.base_speed_kmh,
                    "congestion_factor": z.congestion_factor,
                }
                for z in self.zones
            ],
            "edges": edges,
        }


ZoneBlueprint = tuple[str, str, str, float, float, float, int, int, int, float, float, float]

CITY_DEFINITIONS: dict[str, dict[str, Any]] = {
    "bengaluru": {
        "name": "Bengaluru (High-Traffic Quick-Commerce)",
        "center_lat": 12.955,
        "center_lon": 77.625,
        "zones": [
            ("BLR00", "MG Road / CBD", "CBD / Tech Corridor", 12.9756, 77.6066, 54.0, 19, 8, 36, 1.5, 19.0, 1.38),
            ("BLR01", "Indiranagar 100ft Rd", "CBD / Tech Corridor", 12.9784, 77.6408, 60.0, 20, 8, 38, 1.5, 20.0, 1.32),
            ("BLR02", "Koramangala 4th Block", "CBD / Tech Corridor", 12.9352, 77.6245, 64.0, 21, 9, 40, 1.4, 18.5, 1.40),
            ("BLR03", "HSR Layout Sector 2", "Dense Residential", 12.9121, 77.6446, 50.0, 18, 7, 34, 1.7, 21.5, 1.24),
            ("BLR04", "Bellandur ORR", "CBD / Tech Corridor", 12.9260, 77.6762, 58.0, 19, 8, 38, 1.6, 17.5, 1.48),
            ("BLR05", "Marathahalli Bridge", "CBD / Tech Corridor", 12.9592, 77.6974, 52.0, 18, 7, 34, 1.7, 18.0, 1.44),
            ("BLR06", "Whitefield ITPL", "CBD / Tech Corridor", 12.9850, 77.7366, 48.0, 18, 7, 34, 2.0, 20.5, 1.30),
            ("BLR07", "BTM / Silk Board", "Dense Residential", 12.9166, 77.6101, 56.0, 19, 8, 36, 1.5, 16.8, 1.52),
            ("BLR08", "Jayanagar 4th Block", "Dense Residential", 12.9250, 77.5938, 40.0, 17, 6, 30, 1.7, 22.5, 1.18),
            ("BLR09", "JP Nagar 7th Phase", "Dense Residential", 12.8918, 77.5858, 36.0, 16, 6, 28, 1.9, 23.0, 1.16),
            ("BLR10", "Electronic City Ph1", "Outer Arterial", 12.8452, 77.6602, 34.0, 16, 6, 28, 2.2, 25.0, 1.12),
            ("BLR11", "Sarjapur Road", "Outer Arterial", 12.9010, 77.7050, 38.0, 16, 6, 30, 2.1, 21.0, 1.26),
            ("BLR12", "Malleshwaram", "Dense Residential", 13.0031, 77.5643, 35.0, 16, 6, 28, 1.7, 23.0, 1.15),
            ("BLR13", "Rajajinagar", "Dense Residential", 12.9982, 77.5530, 32.0, 15, 5, 26, 1.8, 23.5, 1.14),
            ("BLR14", "Hebbal Flyover", "Outer Arterial", 13.0358, 77.5970, 30.0, 15, 5, 26, 2.1, 22.0, 1.28),
            ("BLR15", "Yelahanka New Town", "Outer Arterial", 13.1007, 77.5963, 24.0, 14, 5, 24, 2.3, 26.5, 1.05),
        ],
    },
    "chennai": {
        "name": "Chennai (OMR & Core Arterial Grid)",
        "center_lat": 13.020,
        "center_lon": 80.220,
        "zones": [
            ("CHN00", "T. Nagar Pondy Bazaar", "CBD / Tech Corridor", 13.0418, 80.2341, 62.0, 20, 8, 38, 1.4, 18.0, 1.44),
            ("CHN01", "Nungambakkam", "CBD / Tech Corridor", 13.0569, 80.2425, 52.0, 18, 8, 34, 1.5, 19.5, 1.34),
            ("CHN02", "Egmore / Central", "CBD / Tech Corridor", 13.0732, 80.2609, 46.0, 17, 7, 32, 1.6, 19.0, 1.36),
            ("CHN03", "Guindy Industrial", "CBD / Tech Corridor", 13.0067, 80.2206, 54.0, 19, 8, 36, 1.6, 18.5, 1.40),
            ("CHN04", "Adyar", "Dense Residential", 13.0012, 80.2565, 44.0, 17, 7, 32, 1.7, 22.0, 1.18),
            ("CHN05", "Mylapore", "Dense Residential", 13.0368, 80.2676, 38.0, 16, 6, 30, 1.6, 21.5, 1.22),
            ("CHN06", "Anna Nagar", "Dense Residential", 13.0850, 80.2101, 48.0, 18, 7, 34, 1.8, 23.0, 1.16),
            ("CHN07", "Vadapalani", "Dense Residential", 13.0500, 80.2121, 45.0, 17, 6, 30, 1.6, 19.8, 1.30),
            ("CHN08", "Velachery", "Dense Residential", 12.9815, 80.2180, 52.0, 18, 7, 34, 1.8, 19.2, 1.35),
            ("CHN09", "Thiruvanmiyur", "Dense Residential", 12.9830, 80.2594, 34.0, 15, 6, 28, 1.9, 23.5, 1.12),
            ("CHN10", "OMR Thoraipakkam", "CBD / Tech Corridor", 12.9380, 80.2377, 56.0, 19, 8, 36, 1.8, 21.0, 1.28),
            ("CHN11", "OMR Sholinganallur", "CBD / Tech Corridor", 12.9010, 80.2279, 50.0, 18, 7, 34, 2.0, 22.0, 1.25),
            ("CHN12", "Porur Junction", "Outer Arterial", 13.0382, 80.1565, 36.0, 16, 6, 28, 2.0, 20.5, 1.28),
            ("CHN13", "Tambaram", "Outer Arterial", 12.9249, 80.1000, 28.0, 15, 5, 26, 2.2, 25.0, 1.10),
            ("CHN14", "Ambattur IT Park", "Outer Arterial", 13.1143, 80.1548, 30.0, 15, 5, 26, 2.1, 24.5, 1.12),
            ("CHN15", "Perambur", "Outer Arterial", 13.1187, 80.2332, 26.0, 14, 5, 24, 2.0, 23.5, 1.15),
        ],
    },
    "mumbai": {
        "name": "Mumbai (Island City & Western Suburbs)",
        "center_lat": 19.076,
        "center_lon": 72.877,
        "zones": [
            ("BOM00", "Lower Parel / Worli", "CBD / Tech Corridor", 18.9977, 72.8267, 64.0, 21, 9, 40, 1.3, 17.5, 1.46),
            ("BOM01", "BKC Bandra Kurla", "CBD / Tech Corridor", 19.0653, 72.8680, 60.0, 20, 8, 38, 1.4, 18.5, 1.40),
            ("BOM02", "Bandra West", "Dense Residential", 19.0596, 72.8295, 50.0, 18, 7, 34, 1.5, 20.0, 1.28),
            ("BOM03", "Dadar TT", "Dense Residential", 19.0178, 72.8478, 48.0, 18, 7, 32, 1.4, 18.5, 1.36),
            ("BOM04", "Andheri West", "Dense Residential", 19.1363, 72.8277, 54.0, 19, 8, 36, 1.6, 19.0, 1.34),
            ("BOM05", "Andheri East MIDC", "CBD / Tech Corridor", 19.1136, 72.8697, 56.0, 19, 8, 36, 1.5, 18.0, 1.42),
            ("BOM06", "Powai Hiranandani", "CBD / Tech Corridor", 19.1176, 72.9060, 46.0, 17, 7, 32, 1.7, 21.0, 1.24),
            ("BOM07", "Goregaon Hub", "Dense Residential", 19.1663, 72.8526, 40.0, 17, 6, 30, 1.7, 21.5, 1.22),
            ("BOM08", "Malad Mindspace", "CBD / Tech Corridor", 19.1874, 72.8484, 44.0, 17, 7, 30, 1.7, 20.5, 1.26),
            ("BOM09", "Borivali West", "Outer Arterial", 19.2307, 72.8567, 32.0, 15, 5, 26, 2.0, 24.0, 1.12),
            ("BOM10", "Kurla West", "Dense Residential", 19.0726, 72.8845, 38.0, 16, 6, 28, 1.6, 18.8, 1.35),
            ("BOM11", "Ghatkopar", "Dense Residential", 19.0860, 72.9082, 36.0, 16, 6, 28, 1.7, 21.0, 1.22),
            ("BOM12", "Chembur", "Dense Residential", 19.0522, 72.9005, 34.0, 16, 6, 28, 1.8, 22.5, 1.16),
            ("BOM13", "Colaba / Fort", "CBD / Tech Corridor", 18.9281, 72.8321, 42.0, 17, 6, 30, 1.5, 20.0, 1.28),
            ("BOM14", "Thane West", "Outer Arterial", 19.2183, 72.9781, 30.0, 15, 5, 26, 2.2, 24.5, 1.12),
            ("BOM15", "Vashi Navi Mumbai", "Outer Arterial", 19.0771, 72.9986, 28.0, 15, 5, 26, 2.2, 26.0, 1.06),
        ],
    },
}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r_earth = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r_earth * math.asin(math.sqrt(min(1.0, a)))


def normalize_city_key(city: str | None) -> str:
    """Normalize user-supplied city identifier to a supported topology key."""
    if not city:
        return "bengaluru"
    key = city.strip().lower()
    aliases = {
        "bangalore": "bengaluru",
        "blr": "bengaluru",
        "bengaluru": "bengaluru",
        "chennai": "chennai",
        "chn": "chennai",
        "madras": "chennai",
        "mumbai": "mumbai",
        "bom": "mumbai",
    }
    if key not in aliases:
        raise ValueError(f"Unsupported city '{city}'. Choose from: bengaluru, chennai, mumbai")
    return aliases[key]


def list_available_cities() -> list[dict[str, Any]]:
    """Return metadata for all supported real-world high-traffic cities."""
    out: list[dict[str, Any]] = []
    for key, cfg in CITY_DEFINITIONS.items():
        zones: list[ZoneBlueprint] = cfg["zones"]
        tiers = sorted({z[2] for z in zones})
        out.append(
            {
                "city_key": key,
                "name": cfg["name"],
                "center_lat": cfg["center_lat"],
                "center_lon": cfg["center_lon"],
                "num_zones": len(zones),
                "tiers": tiers,
            }
        )
    return out


@lru_cache(maxsize=8)
def _build_topology_cached(city_key: str) -> CityTopology:
    """Construct and cache an immutable CityTopology for a normalized city_key."""
    cfg = CITY_DEFINITIONS[city_key]
    c_lat = float(cfg["center_lat"])
    c_lon = float(cfg["center_lon"])
    cos_lat = math.cos(math.radians(c_lat))

    zones: list[ZoneSpec] = []
    blueprints: list[ZoneBlueprint] = cfg["zones"]
    for idx, row in enumerate(blueprints):
        (
            zone_id,
            name,
            tier,
            lat,
            lon,
            demand,
            riders,
            pickers,
            max_riders,
            radius_km,
            speed_kmh,
            congestion,
        ) = row
        x_km = round((lon - c_lon) * 111.32 * cos_lat, 3)
        y_km = round((lat - c_lat) * 110.57, 3)
        zones.append(
            ZoneSpec(
                index=idx,
                zone_id=zone_id,
                name=name,
                tier=tier,
                lat=lat,
                lon=lon,
                x_km=x_km,
                y_km=y_km,
                base_demand_per_hr=demand,
                base_riders=riders,
                base_pickers=pickers,
                max_riders=max_riders,
                radius_km=radius_km,
                base_speed_kmh=speed_kmh,
                congestion_factor=congestion,
            )
        )

    n = len(zones)
    travel_time = np.zeros((n, n), dtype=np.float64)
    adjacency = np.zeros((n, n), dtype=np.int32)

    for i in range(n):
        zi = zones[i]
        dists: list[tuple[float, int]] = []
        for j in range(n):
            if i == j:
                continue
            zj = zones[j]
            road_km = _haversine_km(zi.lat, zi.lon, zj.lat, zj.lon) * 1.28
            avg_speed = 0.5 * (
                zi.base_speed_kmh / zi.congestion_factor
                + zj.base_speed_kmh / zj.congestion_factor
            )
            travel_time[i, j] = (road_km / max(5.0, avg_speed)) * 60.0
            dists.append((road_km, j))

        dists.sort(key=lambda item: item[0])
        for _d, nb_idx in dists[:3]:
            adjacency[i, nb_idx] = 1
            adjacency[nb_idx, i] = 1

    travel_time.setflags(write=False)
    adjacency.setflags(write=False)

    return CityTopology(
        city_key=city_key,
        name=cfg["name"],
        center_lat=c_lat,
        center_lon=c_lon,
        zones=tuple(zones),
        travel_time_min=travel_time,
        adjacency=adjacency,
    )


def build_topology(city: str = "bengaluru") -> CityTopology:
    """Return cached dark-store city graph with WGS84 coordinates and arterial links."""
    return _build_topology_cached(normalize_city_key(city))


def build_default_topology() -> CityTopology:
    """Build the default Bengaluru real-world high-traffic dark-store topology."""
    return build_topology("bengaluru")


def get_zone_by_id(topology: CityTopology, zone_id: str) -> ZoneSpec:
    """Lookup a ZoneSpec by zone_id (case-insensitive)."""
    target = zone_id.upper()
    for zone in topology.zones:
        if zone.zone_id.upper() == target:
            return zone
    raise KeyError(f"Unknown zone_id: {zone_id}")


def diurnal_demand_multiplier(hour_of_day: int) -> float:
    """Return realistic quick-commerce hourly demand multiplier across a 24h cycle."""
    h = hour_of_day % 24
    morning_bump = 0.35 * math.exp(-0.5 * ((h - 9.5) / 2.0) ** 2)
    lunch_peak = 0.65 * math.exp(-0.5 * ((h - 13.0) / 1.8) ** 2)
    dinner_peak = 0.95 * math.exp(-0.5 * ((h - 20.0) / 2.1) ** 2)
    baseline = 0.42
    return round(baseline + morning_bump + lunch_peak + dinner_peak, 4)
