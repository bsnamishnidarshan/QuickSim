from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.sim_core.distributions import SimulationParams
from app.sim_core.engine_naive import run_simulation_naive
from app.sim_core.engine_numba import run_simulation_numba, warmup_numba
from app.sim_core.topology import build_default_topology


def run_benchmark_suite(
    path_counts: tuple[int, ...] = (10_000, 100_000, 500_000),
    naive_cap: int = 25_000,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Measure Pure Python Naive vs Numba @njit(parallel=True) Monte Carlo performance."""
    topology = build_default_topology()
    warmup_numba(topology)

    rows: list[dict[str, Any]] = []
    for n_paths in path_counts:
        numba_params = SimulationParams(
            num_paths=n_paths,
            rain_severity=0.35,
            surge_multiplier=1.4,
            rider_dropout=0.1,
            hour_of_day=20,
            seed=42,
        )
        numba_res = run_simulation_numba(topology, numba_params)

        if n_paths <= naive_cap:
            naive_res = run_simulation_naive(topology, numba_params)
            naive_ms = naive_res.duration_ms
            naive_breach = naive_res.city_breach_prob
            estimated = False
        else:
            # Measure naive rate on `naive_cap` paths and extrapolate linearly to avoid multi-minute waits
            sample_params = SimulationParams(
                num_paths=naive_cap,
                rain_severity=0.35,
                surge_multiplier=1.4,
                rider_dropout=0.1,
                hour_of_day=20,
                seed=42,
            )
            sample_res = run_simulation_naive(topology, sample_params)
            naive_ms = round(sample_res.duration_ms * (n_paths / naive_cap), 2)
            naive_breach = sample_res.city_breach_prob
            estimated = True

        speedup = round(naive_ms / max(0.01, numba_res.duration_ms), 2)
        rows.append(
            {
                "num_paths": n_paths,
                "naive_ms": naive_ms,
                "naive_extrapolated": estimated,
                "numba_ms": numba_res.duration_ms,
                "speedup_x": speedup,
                "naive_breach_prob": naive_breach,
                "numba_breach_prob": numba_res.city_breach_prob,
                "orders_simulated": numba_res.total_orders_simulated,
            }
        )

    payload = {
        "source": "run_benchmarks.py",
        "results": rows,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Print formatted benchmark table
    header = (
        f"{'Paths':>10} | {'Naive (ms)':>14} | {'Numba (ms)':>12} | "
        f"{'Speedup':>9} | {'Naive SLA%':>10} | {'Numba SLA%':>10}"
    )
    print(header)
    print("-" * len(header))
    for r in rows:
        tag = "*" if r["naive_extrapolated"] else " "
        print(
            f"{r['num_paths']:>10,} | {r['naive_ms']:>13,.1f}{tag} | {r['num_paths'] and r['numba_ms']:>12,.1f} | "
            f"{r['speedup_x']:>8.1f}x | {r['naive_breach_prob']*100:>9.2f}% | {r['numba_breach_prob']*100:>9.2f}%"
        )
    if any(r["naive_extrapolated"] for r in rows):
        print(f"* Naive runtime linearly scaled from {naive_cap:,}-path baseline.")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Naive Python vs Numba Monte Carlo")
    parser.add_argument(
        "--naive-cap",
        type=int,
        default=10_000,
        help="Max paths to execute directly on naive Python before linear scaling",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=get_settings().benchmark_artifact_path,
    )
    args = parser.parse_args()
    run_benchmark_suite(naive_cap=args.naive_cap, output_path=args.output)


if __name__ == "__main__":
    main()
