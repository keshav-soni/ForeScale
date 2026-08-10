"""Safety guardrails for autoscaling decisions."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone


@dataclass
class ScalingPolicy:
    min_replicas: int = 1
    max_replicas: int = 20
    cooldown_seconds: int = 60
    max_scale_up_step: int = 4
    max_scale_down_step: int = 2
    scale_down_stabilization_seconds: int = 180
    last_scale_time: datetime | None = None
    recent_recommendations: list[tuple[datetime, int]] = field(default_factory=list)

    def apply(self, current_replicas: int, predicted_replicas: int, now: datetime | None = None) -> tuple[int, str]:
        now = now or datetime.now(timezone.utc)
        bounded_prediction = max(self.min_replicas, min(self.max_replicas, predicted_replicas))
        self._record_recommendation(now, bounded_prediction)

        if self.last_scale_time and now - self.last_scale_time < timedelta(seconds=self.cooldown_seconds):
            return current_replicas, "cooldown"

        if bounded_prediction > current_replicas:
            desired = min(current_replicas + self.max_scale_up_step, bounded_prediction, self.max_replicas)
            self.last_scale_time = now if desired != current_replicas else self.last_scale_time
            return desired, "scale_up" if desired != current_replicas else "hold"

        if bounded_prediction < current_replicas:
            stabilized = self._stabilized_scale_down_target(now)
            desired = max(current_replicas - self.max_scale_down_step, stabilized, self.min_replicas)
            self.last_scale_time = now if desired != current_replicas else self.last_scale_time
            return desired, "scale_down" if desired != current_replicas else "hold"

        return current_replicas, "hold"

    def _record_recommendation(self, now: datetime, replicas: int) -> None:
        cutoff = now - timedelta(seconds=self.scale_down_stabilization_seconds)
        self.recent_recommendations = [
            (timestamp, value) for timestamp, value in self.recent_recommendations if timestamp >= cutoff
        ]
        self.recent_recommendations.append((now, replicas))

    def _stabilized_scale_down_target(self, now: datetime) -> int:
        cutoff = now - timedelta(seconds=self.scale_down_stabilization_seconds)
        values = [value for timestamp, value in self.recent_recommendations if timestamp >= cutoff]
        return max(values) if values else self.min_replicas
