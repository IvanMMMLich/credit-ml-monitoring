"""Тесты детерминированной A/B-маршрутизации по SHA256(user_id)."""

import hashlib

from src.ab.routing import GROUP_A, GROUP_B, assign_group, user_bucket


def test_user_bucket_deterministic_and_in_range():
    first = user_bucket("user-123")
    second = user_bucket("user-123")
    assert first == second
    assert 0.0 <= first < 1.0


def test_user_bucket_differs_for_different_ids():
    assert user_bucket("user-1") != user_bucket("user-2")


def test_routing_uses_sha256_not_python_hash():
    # Встроенный hash() не стабилен между процессами; сверяем с независимым SHA256.
    user_id = "user-42"
    expected = int.from_bytes(hashlib.sha256(user_id.encode("utf-8")).digest()[:8], "big") / 2**64
    assert user_bucket(user_id) == expected


def test_assign_group_stable_at_fixed_traffic():
    group_one = assign_group("user-123", 0.3)
    group_two = assign_group("user-123", 0.3)
    assert group_one == group_two
    assert group_one in (GROUP_A, GROUP_B)


def test_traffic_b_zero_sends_everyone_to_group_a():
    for user_id in ["a", "b", "user-1", "user-100", "zzz"]:
        assert assign_group(user_id, 0.0) == GROUP_A


def test_traffic_b_one_sends_everyone_to_group_b():
    for user_id in ["a", "b", "user-1", "user-100", "zzz"]:
        assert assign_group(user_id, 1.0) == GROUP_B
