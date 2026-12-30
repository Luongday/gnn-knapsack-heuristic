"""0/1 Knapsack DP solver."""

from typing import List

import numpy as np


def solve_knapsack_dp_python(
    weights: List[int], values: List[int], capacity: int
) -> List[int]:
    """Classic 0/1 knapsack DP — pure Python reference implementation."""
    n = len(weights)
    dp   = [[0] * (capacity + 1) for _ in range(n + 1)]
    keep = [[0] * (capacity + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        w = weights[i - 1]
        v = values[i - 1]
        for c in range(capacity + 1):
            dp[i][c] = dp[i - 1][c]
            if w <= c:
                cand = dp[i - 1][c - w] + v
                if cand > dp[i][c]:
                    dp[i][c] = cand
                    keep[i][c] = 1

    res = [0] * n
    c = capacity
    for i in range(n, 0, -1):
        if keep[i][c] == 1:
            res[i - 1] = 1
            c -= weights[i - 1]
    return res


def solve_knapsack_dp_np(
    weights: List[int], values: List[int], capacity: int
) -> List[int]:
    """NumPy-accelerated 0/1 knapsack DP."""
    n = len(weights)
    if n == 0:
        return []

    dp   = np.zeros(capacity + 1, dtype=np.int64)
    keep = np.zeros((n, capacity + 1), dtype=np.bool_)

    for i in range(n):
        w = int(weights[i])
        if w > capacity:
            continue
        cand = dp[:capacity + 1 - w] + int(values[i])   # a copy, so dp can be updated in place
        np.greater(cand, dp[w:], out=keep[i, w:])
        np.maximum(cand, dp[w:], out=dp[w:])

    # Backtrack
    res = [0] * n
    c = capacity
    for i in range(n - 1, -1, -1):
        if keep[i, c]:
            res[i] = 1
            c -= int(weights[i])
    return res


# Public alias — fast version by default, no shadow naming
solve_knapsack_dp = solve_knapsack_dp_np
