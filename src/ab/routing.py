"""Детерминированная A/B-маршрутизация по SHA256(user_id).

Группа пользователя вычисляется из SHA256-хэша user_id (не встроенного Python
hash(), который не стабилен между процессами). При фиксированной traffic_b один
и тот же user_id всегда попадает в одну и ту же группу. Доли не подгоняются:
группа определяется только хэшем и текущей долей traffic_b.
"""

import hashlib

GROUP_A = "A"
GROUP_B = "B"


def user_bucket(user_id: str) -> float:
    """Детерминированная доля из SHA256(user_id) в диапазоне [0, 1).

    Испольняются первые 8 байт digest (64 бита), делённые на 2**64. Один и тот
    же user_id всегда даёт одно и то же значение.
    """
    digest = hashlib.sha256(user_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def assign_group(user_id: str, traffic_b: float) -> str:
    """Группа "A" или "B" для user_id при заданной доле трафика B.

    user_id с bucket < traffic_b уходит в группу B, иначе в группу A. При
    traffic_b=0 все пользователи в A, при traffic_b=1 — все в B.
    """
    return GROUP_B if user_bucket(user_id) < traffic_b else GROUP_A
