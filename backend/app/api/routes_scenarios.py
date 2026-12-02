from __future__ import annotations

import json
from typing import Any, cast

from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models import SimulationRun
from app.db.schemas import SimulationCreateRequest, SimulationRunResponse
from app.db.session import get_db
from app.sim_core.distributions import SimulationParams
from app.sim_core.engine_naive import run_simulation_naive
from app.sim_core.engine_numba import run_simulation_numba, warmup_numba
from app.sim_core.topology import (
    CityTopology,
    build_default_topology,
    build_topology,
    list_available_cities,
    normalize_city_key,
)
from app.workers.queue import queue_manager

router = APIRouter(prefix="/api/v1", tags=["simulations"])


def _get_topology(request: Request) -> CityTopology:
    topo = getattr(request.app.state, "topology", None)
    if topo is None:
        topo = build_default_topology()
        request.app.state.topology = topo
    return topo


@router.get("/cities")
async def get_cities() -> list[dict[str, Any]]:
    """Return metadata for supported real-world high-traffic cities."""
    return list_available_cities()


@router.get("/topology")
async def get_city_topology(
    request: Request,
    city: str = Query(default="bengaluru", description="City key: bengaluru, chennai, or mumbai"),
) -> dict[str, Any]:
    """Return the city dark-store graph nodes, GPS coordinates, tiers, and arterial edges."""
    try:
        topo = build_topology(city)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    _ = request  # kept for consistent router signature
    return topo.to_dict()


@router.post(
    "/simulations",
    response_model=SimulationRunResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def create_simulation(
    payload: SimulationCreateRequest,
    db: AsyncSession = Depends(get_db),
) -> SimulationRun:
    """Create and enqueue an asynchronous Monte Carlo simulation run."""
    try:
        city_key = normalize_city_key(payload.city)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    run = SimulationRun(
        city=city_key,
        shock_profile=payload.shock_profile,
        status="queued",
        num_paths=payload.num_paths,
        rain_severity=payload.rain_severity,
        surge_multiplier=payload.surge_multiplier,
        rider_dropout=payload.rider_dropout,
        hour_of_day=payload.hour_of_day,
        sla_threshold_min=payload.sla_threshold_min,
        seed=payload.seed,
        progress_pct=0.0,
        completed_paths=0,
        engine_used="numba_parallel",
    )
    db.add(run)
    await db.commit()
    await db.refresh(run)

    await queue_manager.enqueue(run.id)
    return run


@router.get("/simulations", response_model=list[SimulationRunResponse])
async def list_simulations(
    limit: int = Query(default=10, ge=1, le=50),
    db: AsyncSession = Depends(get_db),
) -> list[SimulationRun]:
    """List recent simulation runs ordered by creation time descending."""
    res = await db.execute(
        select(SimulationRun).order_by(desc(SimulationRun.created_at)).limit(limit)
    )
    return list(res.scalars().all())


@router.get("/simulations/{run_id}", response_model=SimulationRunResponse)
async def get_simulation(
    run_id: str,
    db: AsyncSession = Depends(get_db),
) -> SimulationRun:
    """Retrieve status and per-zone metrics for a simulation run."""
    run = await db.get(SimulationRun, run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Simulation run '{run_id}' not found",
        )
    return run


@router.get("/benchmarks/latest")
async def get_latest_benchmarks(request: Request) -> dict[str, Any]:
    """Return saved Naive vs Numba benchmark results, or run a fast live comparison."""
    settings = get_settings()
    bench_path = settings.benchmark_artifact_path
    if bench_path.exists():
        return cast(dict[str, Any], json.loads(bench_path.read_text(encoding="utf-8")))

    topo = _get_topology(request)
    warmup_numba(topo)
    # Lightweight live benchmark fallback so /benchmarks UI always renders real timings
    rows: list[dict[str, Any]] = []
    for n_paths in (500, 2_500, 10_000):
        params = SimulationParams(num_paths=n_paths, seed=42)
        naive_res = run_simulation_naive(topo, params)
        numba_res = run_simulation_numba(topo, params)
        speedup = round(naive_res.duration_ms / max(0.01, numba_res.duration_ms), 2)
        rows.append(
            {
                "num_paths": n_paths,
                "naive_ms": naive_res.duration_ms,
                "numba_ms": numba_res.duration_ms,
                "speedup_x": speedup,
                "naive_breach_prob": naive_res.city_breach_prob,
                "numba_breach_prob": numba_res.city_breach_prob,
            }
        )
    return {"source": "live_on_demand", "results": rows}
