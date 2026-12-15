# Copyright 2026 Stakataka-3030 and contributors
# SPDX-License-Identifier: MPL-2.0
# 从 Bandori-Pt-Predict-Benchmark v0.3.20 提取报点校验，许可见同目录 LICENSE。
import math
from typing import Any


def number(value: Any, name: str = "number", minimum: float = 0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: expected a number")
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name}: must be finite and >= {minimum}")
    return float(value)


def integer(value: Any, name: str, minimum: int = 0) -> int:
    n = number(value, name, minimum)
    if int(n) != n:
        raise ValueError(f"{name}: expected an integer")
    return int(n)


def normalize_points(rows: list[dict]) -> list[dict]:
    if not isinstance(rows, list):
        raise ValueError("cutoffs must be an array")
    by_time: dict[int, dict] = {}
    for row in rows:
        if row is None:
            continue
        if not isinstance(row, dict):
            raise ValueError("cutoff rows must be objects or null")
        t = integer(row["time"], "observation time")
        ep = number(row["ep"], "PT")
        final = row.get("isFinal", False)
        if not isinstance(final, bool):
            raise ValueError("isFinal must be boolean")
        point = {"time": t, "ep": ep, "isFinal": final}
        if row.get("available_at") is not None:
            point["available_at"] = integer(row["available_at"], "available_at", t)
        old = by_time.get(t)
        if old:
            if old["ep"] != ep or old.get("available_at") != point.get("available_at"):
                raise ValueError("conflicting duplicate observation")
            point["isFinal"] = final or old["isFinal"]
        by_time[t] = point
    points = sorted(by_time.values(), key=lambda p: p["time"])
    if any(a["ep"] > b["ep"] for a, b in zip(points, points[1:])):
        raise ValueError("decreasing PT; repair/review outside the main benchmark")
    return points
