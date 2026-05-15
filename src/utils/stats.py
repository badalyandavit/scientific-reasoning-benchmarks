from __future__ import annotations

from collections.abc import Iterable


def mean(xs: Iterable[float]) -> float:
    s = 0.0
    n = 0
    for x in xs:
        s += float(x)
        n += 1
    return s / n if n else 0.0


def percentile(xs: Iterable[float], q: float) -> float:
    values = [float(x) for x in xs]
    if not values:
        return 0.0
    if q <= 0:
        return min(values)
    if q >= 100:
        return max(values)
    ys = sorted(values)
    k = (len(ys) - 1) * (q / 100.0)
    f = int(k)
    c = min(f + 1, len(ys) - 1)
    if f == c:
        return ys[f]
    d0 = ys[f] * (c - k)
    d1 = ys[c] * (k - f)
    return d0 + d1


def distribution_summary(xs: Iterable[float], percentile_points: Iterable[float] = (50, 95)) -> dict[str, float]:
    values = [float(x) for x in xs]
    summary = {"mean": mean(values)}
    for point in percentile_points:
        key = f"p{point:g}".replace(".", "_")
        summary[key] = percentile(values, point)
    return summary
