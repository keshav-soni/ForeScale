from datetime import datetime, timezone

from autoscaler.scaling_policy import ScalingPolicy


def test_scale_up_is_bounded_by_step() -> None:
    policy = ScalingPolicy(min_replicas=1, max_replicas=20, cooldown_seconds=0, max_scale_up_step=3)
    desired, action = policy.apply(2, 10, datetime.now(timezone.utc))

    assert desired == 5
    assert action == "scale_up"


def test_cooldown_holds_after_scaling() -> None:
    now = datetime.now(timezone.utc)
    policy = ScalingPolicy(min_replicas=1, max_replicas=20, cooldown_seconds=120)

    desired, action = policy.apply(2, 6, now)
    assert desired == 6
    assert action == "scale_up"

    desired, action = policy.apply(6, 10, now)
    assert desired == 6
    assert action == "cooldown"
