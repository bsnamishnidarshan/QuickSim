from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.routes_ml import get_predictor_from_request
from app.db.models import OptimizationPlan, SimulationRun
from app.db.schemas import (
    OptimizeRebalanceRequest,
    OptimizeRebalanceResponse,
    RiderMoveSchema,
    ZoneRebalanceComparisonSchema,
)
from app.db.session import get_db
from app.opt_core.rebalancer import optimize_rider_rebalance, plan_to_dict
from app.sim_core.distributions import SimulationParams
from app.sim_core.topology import build_topology

router = APIRouter(prefix="/api/v1", tags=["optimizer"])


@router.post("/optimize/rebalance", response_model=OptimizeRebalanceResponse)
async def rebalance_riders(
    payload: OptimizeRebalanceRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> OptimizeRebalanceResponse:
    """Solve MILP rider reallocation across city zones to minimize expected SLA breaches."""
    predictor = get_predictor_from_request(request)

    city_key = payload.city
    rain = payload.rain_severity
    surge = payload.surge_multiplier
    dropout = payload.rider_dropout
    hour = payload.hour_of_day
    sla_min = payload.sla_threshold_min
    seed = payload.seed

    if payload.run_id:
        run = await db.get(SimulationRun, payload.run_id)
        if run is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Simulation run '{payload.run_id}' not found",
            )
        city_key = run.city
        rain = run.rain_severity
        surge = run.surge_multiplier
        dropout = run.rider_dropout
        hour = run.hour_of_day
        sla_min = run.sla_threshold_min
        seed = run.seed

    try:
        topology = build_topology(city_key)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    params = SimulationParams(
        num_paths=1000,
        rain_severity=rain,
        surge_multiplier=surge,
        rider_dropout=dropout,
        hour_of_day=hour,
        sla_threshold_min=sla_min,
        seed=seed,
        shock_profile=payload.shock_profile,
    )

    result = await asyncio.to_thread(
        optimize_rider_rebalance,
        topology,
        params,
        predictor,
        payload.max_moves,
        payload.min_zone_riders,
        payload.max_relocation_min,
        None,
        payload.verify_with_mc,
    )
    serialized = plan_to_dict(result)

    plan_row = OptimizationPlan(
        run_id=payload.run_id,
        city=topology.city_key,
        max_moves=payload.max_moves,
        total_riders_moved=result.total_riders_moved,
        before_breach_prob=result.before_breach_prob,
        after_breach_prob=result.after_breach_prob,
        sla_reduction_pct=result.sla_reduction_pct,
        before_expected_breaches=result.before_expected_breaches,
        after_expected_breaches=result.after_expected_breaches,
        solver_status=result.solver_status,
        solve_time_ms=result.solve_time_ms,
        moves_json=serialized["moves"],
        zone_comparison_json=serialized["zone_comparisons"],
    )
    db.add(plan_row)
    await db.commit()
    await db.refresh(plan_row)

    return OptimizeRebalanceResponse(
        plan_id=plan_row.id,
        run_id=payload.run_id,
        city=topology.city_key,
        solver_status=result.solver_status,
        solve_time_ms=result.solve_time_ms,
        max_moves_budget=result.max_moves_budget,
        total_riders_moved=result.total_riders_moved,
        total_riders_conserved=result.total_riders_conserved,
        before_breach_prob=result.before_breach_prob,
        after_breach_prob=result.after_breach_prob,
        sla_reduction_pct=result.sla_reduction_pct,
        before_expected_breaches=result.before_expected_breaches,
        after_expected_breaches=result.after_expected_breaches,
        moves=[RiderMoveSchema(**m) for m in serialized["moves"]],
        zone_comparisons=[ZoneRebalanceComparisonSchema(**z) for z in serialized["zone_comparisons"]],
    )


@router.get("/optimize/{plan_id}", response_model=OptimizeRebalanceResponse)
async def get_optimization_plan(
    plan_id: str,
    db: AsyncSession = Depends(get_db),
) -> OptimizeRebalanceResponse:
    """Fetch a previously generated MILP rebalancing plan."""
    plan = await db.get(OptimizationPlan, plan_id)
    if plan is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Optimization plan '{plan_id}' not found",
        )
    total_conserved = sum(z["after_riders"] for z in plan.zone_comparison_json)
    return OptimizeRebalanceResponse(
        plan_id=plan.id,
        run_id=plan.run_id,
        city=plan.city,
        solver_status=plan.solver_status,
        solve_time_ms=plan.solve_time_ms,
        max_moves_budget=plan.max_moves,
        total_riders_moved=plan.total_riders_moved,
        total_riders_conserved=total_conserved,
        before_breach_prob=plan.before_breach_prob,
        after_breach_prob=plan.after_breach_prob,
        sla_reduction_pct=plan.sla_reduction_pct,
        before_expected_breaches=plan.before_expected_breaches,
        after_expected_breaches=plan.after_expected_breaches,
        moves=[RiderMoveSchema(**m) for m in plan.moves_json],
        zone_comparisons=[ZoneRebalanceComparisonSchema(**z) for z in plan.zone_comparison_json],
    )
