"""Венгерский алгоритм — порт Services/HungarianAlgorithm.cs (JV-вариант с фиктивными
столбцами, 1-based индексация как в оригинале)."""
from __future__ import annotations

import math
from typing import List, Sequence, Tuple


def find_matches(costs: Sequence[Sequence[float]], max_cost: float = math.inf) -> List[Tuple[int, int]]:
    """Пары (detection, track) с суммарной минимальной стоимостью.

    ``costs[i][j]`` — стоимость сопоставления i-й детекции с j-м треком.
    Пары со стоимостью больше ``max_cost`` отбрасываются (как в C#).
    """
    n = len(costs)
    real = len(costs[0]) if n else 0
    m = real + n
    result: List[Tuple[int, int]] = []
    if n == 0 or real == 0:
        return result

    limit = 1e12 if max_cost == math.inf else float(max_cost)
    dummy = limit + 1e-6

    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minimum = [math.inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            j1 = 0
            delta = math.inf
            for j in range(1, m + 1):
                if used[j]:
                    continue
                c = costs[i0 - 1][j - 1] if j <= real else dummy
                if c is None or math.isnan(c) or c > limit:
                    c = dummy + 1e6
                cur = c - u[i0] - v[j]
                if cur < minimum[j]:
                    minimum[j] = cur
                    way[j] = j0
                if minimum[j] < delta:
                    delta = minimum[j]
                    j1 = j
            for j in range(0, m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minimum[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    for j in range(1, real + 1):
        if p[j] != 0 and costs[p[j] - 1][j - 1] <= limit:
            result.append((p[j] - 1, j - 1))
    return result
