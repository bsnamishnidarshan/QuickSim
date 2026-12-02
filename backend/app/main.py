from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from app.api.routes_health import router as health_router
from app.api.routes_ml import router as ml_router
from app.api.routes_optimize import router as optimize_router
from app.api.routes_scenarios import router as scenarios_router
from app.api.ws_simulations import router as ws_router
from app.config import get_settings
from app.db.session import close_db, init_db
from app.ml_core.inference import SurrogatePredictor
from app.sim_core.engine_numba import warmup_numba
from app.sim_core.topology import build_default_topology
from app.workers.queue import queue_manager

HTTP_REQUESTS_TOTAL = Counter(
    "quicksim_http_requests_total",
    "Total HTTP requests served by QuickSim API",
    ["method", "path", "status_code"],
)
HTTP_REQUEST_LATENCY = Histogram(
    "quicksim_http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Initialize DB, Numba JIT kernels, ML surrogate models, and queue worker."""
    settings = get_settings()
    await init_db()

    topology = build_default_topology()
    app.state.topology = topology

    # Warm up Numba JIT outside event loop so first simulation request is instant
    await asyncio.to_thread(warmup_numba, topology)

    predictor = SurrogatePredictor(model_dir=settings.model_dir)
    if predictor.artifacts_exist():
        predictor.load()
    app.state.predictor = predictor

    await queue_manager.start(start_local_worker=True)
    try:
        yield
    finally:
        await queue_manager.stop()
        await close_db()


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Quantitative Monte Carlo Dark-Store SLA Simulator, ML Surrogate & MILP Rebalancer",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def prometheus_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - start
        path = request.url.path
        HTTP_REQUESTS_TOTAL.labels(
            method=request.method,
            path=path,
            status_code=str(response.status_code),
        ).inc()
        HTTP_REQUEST_LATENCY.labels(method=request.method, path=path).observe(elapsed)
        return response

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

    app.include_router(health_router)
    app.include_router(scenarios_router)
    app.include_router(ml_router)
    app.include_router(optimize_router)
    app.include_router(ws_router)
    return app


app = create_app()
