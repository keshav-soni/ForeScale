"""Prometheus range-query client for recent workload metrics."""

from __future__ import annotations

from datetime import datetime, timezone

import requests


class PrometheusMetricsClient:
    def __init__(self, base_url: str, deployment: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.deployment = deployment

    def recent_metrics(self) -> list[dict]:
        # In a real deployment these queries should be adapted to the cluster's metric labels.
        now = datetime.now(timezone.utc)
        return [
            {
                "timestamp": now.isoformat(),
                "cpu_utilization": self._instant_query("avg(rate(container_cpu_usage_seconds_total[2m])) * 100"),
                "memory_utilization": self._instant_query("avg(container_memory_working_set_bytes) / 1e9 * 100"),
                "requests_per_second": self._instant_query("sum(rate(http_requests_total[2m]))"),
                "p95_latency_ms": self._instant_query("histogram_quantile(0.95, rate(http_request_duration_seconds_bucket[2m])) * 1000"),
                "current_replicas": max(1, int(self._instant_query("count(up)") or 1)),
            }
        ]

    def _instant_query(self, query: str) -> float:
        response = requests.get(f"{self.base_url}/api/v1/query", params={"query": query}, timeout=5)
        response.raise_for_status()
        result = response.json()["data"]["result"]
        if not result:
            return 0.0
        return float(result[0]["value"][1])
