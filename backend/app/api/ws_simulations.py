from __future__ import annotations

import contextlib
import json
from typing import Literal, cast

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.db.models import SimulationRun
from app.db.schemas import SimulationProgressEvent
from app.db.session import get_session_factory
from app.workers.queue import queue_manager

router = APIRouter(tags=["websocket"])


@router.websocket("/ws/simulations/{run_id}")
async def simulation_progress_ws(websocket: WebSocket, run_id: str) -> None:
    """Stream live chunked Monte Carlo progress events for a simulation run."""
    await websocket.accept()
    session_factory = get_session_factory()

    async with session_factory() as session:
        run = await session.get(SimulationRun, run_id)
        if run is None:
            await websocket.send_json(
                SimulationProgressEvent(
                    run_id=run_id,
                    status="failed",
                    completed_paths=0,
                    total_paths=0,
                    progress_pct=0.0,
                    error_message=f"Simulation run '{run_id}' not found",
                ).model_dump()
            )
            await websocket.close(code=4004)
            return

        raw_status = (
            run.status
            if run.status in ("queued", "running", "completed", "failed")
            else "queued"
        )
        initial = SimulationProgressEvent(
            run_id=run.id,
            status=cast(Literal["queued", "running", "completed", "failed"], raw_status),
            completed_paths=run.completed_paths,
            total_paths=run.num_paths,
            progress_pct=run.progress_pct,
            interim_breach_prob=run.city_breach_prob,
            duration_ms=run.duration_ms,
            error_message=run.error_message,
        )
        await websocket.send_text(initial.model_dump_json())
        if run.status in ("completed", "failed"):
            await websocket.close(code=1000)
            return

    stream = queue_manager.subscribe_progress(run_id)
    try:
        async for payload in stream:
            if payload is not None:
                await websocket.send_text(payload)
                data = json.loads(payload)
                if data.get("status") in ("completed", "failed"):
                    await websocket.close(code=1000)
                    break
            else:
                # Poll DB on heartbeat in case completion occurred before subscription attached
                async with session_factory() as session:
                    run = await session.get(SimulationRun, run_id)
                    if run is not None and run.status in ("completed", "failed"):
                        done_ev = SimulationProgressEvent(
                            run_id=run.id,
                            status=cast(
                                Literal["queued", "running", "completed", "failed"],
                                run.status,
                            ),
                            completed_paths=run.completed_paths,
                            total_paths=run.num_paths,
                            progress_pct=run.progress_pct,
                            interim_breach_prob=run.city_breach_prob,
                            duration_ms=run.duration_ms,
                            error_message=run.error_message,
                        )
                        await websocket.send_text(done_ev.model_dump_json())
                        await websocket.close(code=1000)
                        break
    except WebSocketDisconnect:
        pass
    finally:
        with contextlib.suppress(Exception):
            await stream.aclose()  # type: ignore[attr-defined]
