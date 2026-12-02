from __future__ import annotations

from locust import HttpUser, between, tag, task


class QuickSimApiUser(HttpUser):
    """Locust load test exercising interactive API routes and heavy MILP optimization."""

    wait_time = between(0.2, 0.8)

    @tag("interactive")
    @task(4)
    def predict_sla(self) -> None:
        self.client.post(
            "/api/v1/predict/sla",
            json={
                "city": "bengaluru",
                "rain_severity": 0.35,
                "surge_multiplier": 1.4,
                "rider_dropout": 0.1,
                "hour_of_day": 20,
                "sla_threshold_min": 15.0,
                "top_k_shap": 5,
            },
            name="/api/v1/predict/sla",
        )

    @tag("interactive")
    @task(2)
    def get_topology_and_cities(self) -> None:
        self.client.get("/api/v1/cities", name="/api/v1/cities")
        self.client.get("/api/v1/topology?city=chennai", name="/api/v1/topology")

    @tag("interactive")
    @task(2)
    def enqueue_and_poll_simulation(self) -> None:
        resp = self.client.post(
            "/api/v1/simulations",
            json={
                "city": "bengaluru",
                "num_paths": 5000,
                "rain_severity": 0.35,
                "surge_multiplier": 1.3,
                "rider_dropout": 0.05,
                "hour_of_day": 19,
                "sla_threshold_min": 15.0,
                "seed": 42,
            },
            name="/api/v1/simulations",
        )
        if resp.status_code == 202:
            run_id = resp.json().get("id")
            if run_id:
                self.client.get(
                    f"/api/v1/simulations/{run_id}",
                    name="/api/v1/simulations/{run_id}",
                )

    @tag("interactive")
    @task(3)
    def health_and_metrics(self) -> None:
        self.client.get("/health", name="/health")
        self.client.get("/api/v1/model/metrics", name="/api/v1/model/metrics")

    @tag("heavy_milp")
    @task(1)
    def optimize_rebalance(self) -> None:
        self.client.post(
            "/api/v1/optimize/rebalance",
            json={
                "city": "bengaluru",
                "rain_severity": 0.20,
                "surge_multiplier": 1.45,
                "rider_dropout": 0.12,
                "hour_of_day": 20,
                "max_moves": 20,
                "shock_profile": "cbd_hotspot",
                "verify_with_mc": False,
            },
            name="/api/v1/optimize/rebalance",
        )
