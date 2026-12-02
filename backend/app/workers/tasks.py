from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import defaultdict
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, select

from app.config import get_settings
from app.db.models import SimulationRun, ZoneMetric
from app.db.schemas import SimulationProgressEvent
from app.db.session import get_session_factory
from app.sim_core.distributions import SimulationParams
from app.sim_core.engine_numba import run_simulation_numba
from app.sim_core.topology import build_topology

logger = logging.getLogger("quicksim.worker")

PROGRESS_CHANNEL_PREFIX = "quicksim:sim_progress:"


class LocalEventBus:
    """In-process Pub/Sub bus used when Redis is unavailable."""

    def __init__(self) -> None:
        self._subscribers: dict[str, set[asyncio.Queue[str]]] = defaultdict(set)

    def subscribe(self, run_id: str) -> asyncio.Queue[str]:
        q: asyncio.Queue[str] = asyncio.Queue(maxsize=256)
        self._subscribers[run_id].add(q)
        return q

    def unsubscribe(self, run_id: str, q: asyncio.Queue[str]) -> None:
        subs = self._subscribers.get(run_id)
        if subs is not None:
            subs.discard(q)
            if not subs:
                self._subscribers.pop(run_id, None)

    async def publish(self, run_id: str, payload: str) -> None:
        for q in list(self._subscribers.get(run_id, ())):
            if q.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    q.get_nowait()
            await q.put(payload)


local_event_bus = LocalEventBus()


async def publish_progress_event(event: SimulationProgressEvent, redis_client: Any | None = None) -> None:
    """Publish progress JSON to Redis Pub/Sub if available, and always to local event bus."""
    payload = event.model_dump_json()
    await local_event_bus.publish(event.run_id, payload)
    if redis_client is not None:
        try:
            await redis_client.publish(f"{PROGRESS_CHANNEL_PREFIX}{event.run_id}", payload)
        except Exception as exc:
            logger.debug("Redis publish skipped (%s)", exc)


async def execute_simulation_run(run_id: str, redis_client: Any | None = None) -> None:
    """Run a queued SimulationRun in chunks, persist ZoneMetrics, and emit progress events."""
    settings = get_settings()
    session_factory = get_session_factory()

    async with session_factory() as session:
        run = await session.get(SimulationRun, run_id)
        if run is None:
            logger.warning("SimulationRun %s not found; skipping", run_id)
            return

        topology = build_topology(run.city)
        run.status = "running"
        run.progress_pct = 0.0
        await session.commit()

        params = SimulationParams(
            num_paths=run.num_paths,
            rain_severity=run.rain_severity,
            surge_multiplier=run.surge_multiplier,
            rider_dropout=run.rider_dropout,
            hour_of_day=run.hour_of_day,
            sla_threshold_min=run.sla_threshold_min,
            seed=run.seed,
            shock_profile=run.shock_profile,
        )

    await publish_progress_event(
        SimulationProgressEvent(
            run_id=run_id,
            status="running",
            completed_paths=0,
            total_paths=params.num_paths,
            progress_pct=0.0,
        ),
        redis_client=redis_client,
    )

    loop = asyncio.get_running_loop()

    def _on_chunk_progress(completed: int, total: int, interim_breach: float) -> None:
        pct = round((completed / max(1, total)) * 100.0, 2)
        ev = SimulationProgressEvent(
            run_id=run_id,
            status="running",
            completed_paths=completed,
            total_paths=total,
            progress_pct=pct,
            interim_breach_prob=interim_breach,
        )
        asyncio.run_coroutine_threadsafe(
            publish_progress_event(ev, redis_client=redis_client),
            loop,
        )

    try:
        chunk_size = min(settings.sim_chunk_size, max(500, params.num_paths // 5))
        sim_result = await asyncio.to_thread(
            run_simulation_numba,
            topology,
            params,
            None,
            chunk_size,
            _on_chunk_progress,
        )

        async with session_factory() as session:
            run = await session.get(SimulationRun, run_id)
            if run is None:
                return

            await session.execute(delete(ZoneMetric).where(ZoneMetric.run_id == run_id))

            run.status = "completed"
            run.progress_pct = 100.0
            run.completed_paths = sim_result.num_paths
            run.engine_used = sim_result.engine_used
            run.duration_ms = sim_result.duration_ms
            run.city_breach_prob = sim_result.city_breach_prob
            run.city_eta_p10 = sim_result.city_eta_p10
            run.city_eta_p50 = sim_result.city_eta_p50
            run.city_eta_p90 = sim_result.city_eta_p90
            run.city_eta_p99 = sim_result.city_eta_p99
            run.city_eta_mean = sim_result.city_eta_mean
            run.city_var_95 = sim_result.city_var_95
            run.total_orders_simulated = sim_result.total_orders_simulated
            run.completed_at = datetime.now(UTC)

            for zm in sim_result.zones:
                session.add(
                    ZoneMetric(
                        run_id=run_id,
                        zone_id=zm.zone_id,
                        zone_name=zm.zone_name,
                        tier=zm.tier,
                        lat=zm.lat,
                        lon=zm.lon,
                        x_km=zm.x_km,
                        y_km=zm.y_km,
                        active_riders=zm.active_riders,
                        demand_rate=zm.demand_rate,
                        breach_prob=zm.breach_prob,
                        eta_p10=zm.eta_p10,
                        eta_p50=zm.eta_p50,
                        eta_p90=zm.eta_p90,
                        eta_p99=zm.eta_p99,
                        eta_mean=zm.eta_mean,
                        var_95=zm.var_95,
                        rider_utilization=zm.rider_utilization,
                    )
                )
            await session.commit()

        await publish_progress_event(
            SimulationProgressEvent(
                run_id=run_id,
                status="completed",
                completed_paths=sim_result.num_paths,
                total_paths=sim_result.num_paths,
                progress_pct=100.0,
                interim_breach_prob=sim_result.city_breach_prob,
                duration_ms=sim_result.duration_ms,
            ),
            redis_client=redis_client,
        )
    except Exception as exc:
        logger.exception("SimulationRun %s failed", run_id)
        async with session_factory() as session:
            res = await session.execute(select(SimulationRun).where(SimulationRun.id == run_id))
            run = res.scalar_one_or_none()
            if run is not None:
                run.status = "failed"
                run.error_message = str(exc)
                await session.commit()
        await publish_progress_event(
            SimulationProgressEvent(
                run_id=run_id,
                status="failed",
                completed_paths=0,
                total_paths=params.num_paths,
                progress_pct=0.0,
                error_message=str(exc),
            ),
            redis_client=redis_client,
        )
