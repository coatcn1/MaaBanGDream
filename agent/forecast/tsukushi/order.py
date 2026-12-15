# Copyright 2026 Stakataka-3030 and contributors
# SPDX-License-Identifier: MPL-2.0
# 从 Bandori-Pt-Predict-Benchmark v0.3.20 提取终线推理，许可见同目录 LICENSE。
import math


TIERS = (500, 1000, 1500, 2000)
PRIMARY = (500, 1000, 2000)


def _nonincreasing_isotonic(values):
    """Least-squares projection for the primary tiers (unit weights)."""
    blocks = []
    for value in values:
        blocks.append([value, 1])
        while len(blocks) > 1 and blocks[-2][0] / blocks[-2][1] < blocks[-1][0] / blocks[-1][1]:
            right = blocks.pop()
            blocks[-1][0] += right[0]
            blocks[-1][1] += right[1]
    return [total / count for total, count in blocks for _ in range(count)]


def project_ranked(values, current=None):
    """Keep primary tiers unless crossed; clamp auxiliary T1500 between them."""
    raw = {int(tier): float(value) for tier, value in values.items()}
    if not raw or any(tier not in TIERS or not math.isfinite(value) or value < 0
                      for tier, value in raw.items()):
        raise ValueError("invalid tier forecast for rank projection")
    floor_raw = {int(tier): float(value) for tier, value in (current or {}).items()
                 if int(tier) in raw}
    if any(not math.isfinite(value) or value < 0 for value in floor_raw.values()):
        raise ValueError("invalid current cutoff for rank projection")
    floors = {}
    running = 0.0
    for tier in reversed([tier for tier in TIERS if tier in raw]):
        running = max(running, floor_raw.get(tier, 0.0))
        floors[tier] = running
    primary = [tier for tier in PRIMARY if tier in raw]
    fitted = _nonincreasing_isotonic([raw[tier] for tier in primary])
    out = {tier: max(value, floors[tier]) for tier, value in zip(primary, fitted)}
    if 1500 in raw:
        value = max(raw[1500], floors[1500])
        above = next((out[tier] for tier in (1000, 500) if tier in out), None)
        below = out.get(2000)
        if above is not None:
            value = min(value, above)
        if below is not None:
            value = max(value, below)
        out[1500] = value
    return out
