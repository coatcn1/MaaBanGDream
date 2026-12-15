# Copyright 2026 Stakataka-3030 and contributors
# SPDX-License-Identifier: MPL-2.0
# 复用上游日历特征计算，按冻结参数重写推理，许可见 ../tsukushi/LICENSE。
"""晚期参考的独立公式；只读取显式传入的冻结状态。"""

import math
import statistics as st
from datetime import datetime, timedelta, timezone
from itertools import combinations

import numpy as np

HOUR = 3600000
TIERS = (500, 1000, 1500, 2000)
TZ = timezone(timedelta(hours=8))
CALENDAR_DAY_TYPES = ("weekday", "weekend", "holiday", "makeup_workday")
SERVER_UTC_OFFSETS = {"cn": 8}


def _local_datetime(timestamp_ms: int, server: str, calendar: dict | None = None) -> datetime:
    offset = (calendar or {}).get("utc_offset_hours", SERVER_UTC_OFFSETS[server])
    return datetime.fromtimestamp(timestamp_ms / 1000, timezone.utc) + timedelta(hours=float(offset))


def _calendar_day_type(timestamp_ms: int, server: str, calendar: dict | None, knowledge_at: int) -> str:
    local = _local_datetime(timestamp_ms, server, calendar)
    day = local.strftime("%Y-%m-%d")
    entry = (calendar or {}).get("days", {}).get(day)
    if isinstance(entry, dict):
        known_at = entry.get("known_at")
        if known_at is None or known_at <= knowledge_at:
            return entry["type"]
        if entry.get("previous_type") is not None:
            previous_known_at = entry.get("previous_known_at")
            if previous_known_at is None or previous_known_at <= knowledge_at:
                return entry["previous_type"]
    return "weekend" if local.weekday() >= 5 else "weekday"


def _calendar_window_fractions(
    task: dict, calendar: dict | None, start: int, end: int, prefix: str
) -> dict[str, float]:
    counts = {kind: 0.0 for kind in CALENDAR_DAY_TYPES}
    total = max(0.0, (end - start) / HOUR)
    if total <= 0:
        return {f"{prefix}_{kind}_frac": 0.0 for kind in CALENDAR_DAY_TYPES}
    cursor = start
    while cursor < end:
        nxt = min(end, cursor + HOUR)
        midpoint = cursor + (nxt - cursor) // 2
        kind = _calendar_day_type(midpoint, task["server"], calendar, task["issued_at"])
        counts[kind] += (nxt - cursor) / HOUR
        cursor = nxt
    return {f"{prefix}_{kind}_frac": counts[kind] / total for kind in CALENDAR_DAY_TYPES}


def day_type(stamp, issue, calendar):
    return _calendar_day_type(stamp, "cn", calendar, issue)


def calendar_features(start, end, issue, calendar):
    result = {}
    task = {"server": "cn", "issued_at": issue}
    windows = (
        ("observed", start, issue),
        ("recent48", max(start, issue - 48 * HOUR), issue),
        ("remaining", issue, end),
        ("last24", max(issue, end - 24 * HOUR), end),
    )
    for label, a, b in windows:
        result.update(_calendar_window_fractions(task, calendar, a, b, label))
    for label, stamp in (("start", start), ("now", issue), ("end", end)):
        for kind in CALENDAR_DAY_TYPES:
            result[f"{label}_{kind}"] = float(day_type(stamp, issue, calendar) == kind)
    for kind in CALENDAR_DAY_TYPES:
        result[f"remaining_minus_recent_{kind}"] = (
            result[f"remaining_{kind}_frac"] - result[f"recent48_{kind}_frac"]
        )
    return result


def features(panel, previous, tier, calendar):
    task = panel["tasks"][tier]
    points = task["history"]
    current = points[-1]["ep"]
    issue, start, end = panel["issued_at"], panel["start_at"], panel["end_at"]
    progress = (issue - start) / (end - start)
    month = datetime.fromtimestamp(start / 1000, TZ).timetuple().tm_yday / 365.2425
    core = {
        "progress": progress,
        "log_progress": math.log(progress),
        "log_duration": math.log((end - start) / HOUR),
        "log_horizon": math.log((end - issue) / HOUR),
        "log_tier": math.log(tier),
        "era": float(panel["era"] == "voice500_1500"),
        "cast_count": len(panel["characters"]),
        "season_sin": math.sin(2 * math.pi * month),
        "season_cos": math.cos(2 * math.pi * month),
        f"type:{panel['event_type']}": 1.0,
        f"tier:{tier}": 1.0,
        f"era_tier:{panel['era']}:{tier}": 1.0,
    }
    for window in (24, 48):
        older = [p for p in points if p["time"] <= issue - window * HOUR]
        core[f"growth{window}"] = (current - older[-1]["ep"]) / current if older else 0.0
        core[f"missing{window}"] = float(not older)
    pool = [e for e in previous if e["era"] == panel["era"] and str(tier) in e["tiers"]]
    if len(pool) < 3:
        pool = [e for e in previous if str(tier) in e["tiers"]]
    recent = pool[-20:]
    levels = [e["tiers"][str(tier)]["label"]["ep"] / (e["end_at"] - e["start_at"]) for e in recent]
    level = st.median(levels) * (end - start) if levels else current / progress
    core["visible_relative_heat"] = math.log(current / max(level * progress, 1.0))
    cast = sorted(set(panel["characters"]))
    return {
        "core": core,
        "calendar": calendar_features(start, end, issue, calendar),
        "character": {str(c): 1.0 for c in cast},
        "pair": {f"{a}:{b}": 1.0 for a, b in combinations(cast, 2)},
        "cast": {":".join(map(str, cast)): 1.0},
    }


def baseline(panel, previous, tier):
    own = panel["tasks"][tier]
    current = own["history"][-1]["ep"]
    progress = (panel["issued_at"] - panel["start_at"]) / (panel["end_at"] - panel["start_at"])
    candidates = []
    for donor in previous:
        blob = donor["tiers"].get(str(tier))
        if not blob:
            continue
        stamp = donor["start_at"] + progress * (donor["end_at"] - donor["start_at"])
        pts = blob["points"]
        if stamp < pts[0]["time"]:
            continue
        xs = [p["time"] for p in pts] + [donor["end_at"]]
        ys = [p["ep"] for p in pts] + [blob["label"]["ep"]]
        at = float(np.interp(stamp, xs, ys))
        if at > 0:
            candidates.append((donor["era"], current * blob["label"]["ep"] / at))
    same = [v for era, v in candidates if era == panel["era"]]
    values = same if len(same) >= 3 else [v for _, v in candidates]
    if len(values) < 3:
        raise ValueError("fewer than three historical curves")
    return max(current, st.median(values))


def ordered_values(values, floors):
    """等权保序投影，保留当前档线下界，不让档位交叉进入评分。"""
    tiers = sorted(values)
    blocks = []
    for i, tier in enumerate(tiers):
        value = float(values[tier])
        floor = float(floors[tier])
        if not math.isfinite(value) or not math.isfinite(floor):
            raise ValueError("nonfinite forecast")
        blocks.append(
            {"start": i, "end": i + 1, "total": value, "n": 1, "floor": floor, "value": max(value, floor)}
        )
        while len(blocks) > 1 and blocks[-2]["value"] < blocks[-1]["value"]:
            b, a = blocks.pop(), blocks.pop()
            count = a["n"] + b["n"]
            total = a["total"] + b["total"]
            bound = max(a["floor"], b["floor"])
            blocks.append(
                {
                    "start": a["start"],
                    "end": b["end"],
                    "total": total,
                    "n": count,
                    "floor": bound,
                    "value": max(total / count, bound),
                }
            )
    output = {}
    for block in blocks:
        for tier in tiers[block["start"] : block["end"]]:
            output[tier] = block["value"]
    return output


def sampled(case):
    panel = case["panel"]
    anchors = list(range(panel["start_at"] + 3 * HOUR, case["issue"], 6 * HOUR)) + [case["issue"]]
    output = {}
    for t in TIERS:
        selected = {}
        for stamp in anchors:
            visible = [
                p
                for p in panel["tasks"][t]["history"]
                if p["time"] <= stamp and p.get("available_at", p["time"]) <= stamp
            ]
            if visible:
                selected[visible[-1]["time"]] = visible[-1]
        output[t] = [selected[x] for x in sorted(selected)]
    return output


def fraction(path, time, panel):
    u = (time - panel["start_at"]) / (panel["end_at"] - panel["start_at"])
    if u < path[0][0] or u > path[-1][0]:
        return None
    return float(np.interp(u, [p[0] for p in path], [p[1] for p in path]))


def local_amplitude(pairs, last, now, window):
    usable = [
        (p, f)
        for p, f in pairs
        if last["time"] - window * HOUR <= p["time"] < last["time"] and now > f and p["ep"] <= last["ep"]
    ]
    if len(usable) < 3 or last["time"] - usable[0][0]["time"] < 12 * HOUR:
        return None
    return weighted_median(
        [(last["ep"] - p["ep"]) / (now - f) for p, f in usable], [now - f for _, f in usable]
    )


def weighted_median(values, weights):
    pairs = sorted(zip(values, weights), key=lambda x: x[0])
    total = sum(weights)
    acc = 0.0
    for v, w in pairs:
        acc += w
        if acc >= total / 2 - 1e-12:
            return v
    return pairs[-1][0]


def ridge_predict(model, f):
    x = np.array([f[g].get(k, 0.0) for g, k in model["keys"]])
    return model["intercept"] + float(
        ((x - np.array(model["center"])) / np.array(model["scale"])) @ np.array(model["coef"])
    )


def gain48(panel, default, state):
    case = {"panel": panel, "issue": panel["issued_at"]}
    observations = sampled(case)
    cur = {t: panel["tasks"][t]["history"][-1]["ep"] for t in TIERS}
    fitted = []
    for template in state["fit"]["early_progress_paths"]:
        values = {}
        for t in TIERS:
            path = template["paths"][str(t)]
            last = panel["tasks"][t]["history"][-1]
            now = fraction(path, last["time"], panel)
            if now is None or now <= 0:
                break
            pairs = [(p, fraction(path, p["time"], panel)) for p in observations[t]]
            pairs = [(p, f) for p, f in pairs if f is not None and f > 0]
            cumulative = cur[t] / now
            local = local_amplitude(pairs, last, now, 48)
            amp = cumulative if local is None else max(0.5 * cumulative, min(2 * cumulative, local))
            values[t] = cur[t] + max(0, 1 - now) * amp
        if len(values) == 4:
            fitted.append(values)
    if len(fitted) < 3:
        return dict(default)
    elapsed = min(panel["tasks"][t]["history"][-1]["time"] - panel["start_at"] for t in TIERS) / HOUR
    strength = min(0.5, len(fitted) / (len(fitted) + 4)) * max(0, min(1, elapsed / 48))
    proposal = {t: st.median(r[t] for r in fitted) for t in TIERS}
    return ordered_values({t: (1 - strength) * default[t] + strength * proposal[t] for t in TIERS}, cur)


def original_with_components(panel, default, previous, state, models, calendar):
    if models is None:
        return dict(default), {str(t): {} for t in default}
    core, cal, shared, special = models
    current = {t: panel["tasks"][t]["history"][-1]["ep"] for t in default}
    gain = gain48(panel, default, state) if set(default) == set(TIERS) else dict(default)
    calendar_values = {}
    f_by_t, components = {}, {}
    for t in default:
        f = features(panel, previous, t, calendar)
        f_by_t[t] = f
        delta = max(
            -math.log(1.25), min(math.log(1.25), 0.5 * (ridge_predict(cal, f) - ridge_predict(core, f)))
        )
        components[str(t)] = {"calendar_log_factor": delta, "gain": gain[t], "direct_weight": 0.0}
        calendar_values[t] = current[t] + (gain[t] - current[t]) * math.exp(delta)
    calendar_values = ordered_values(calendar_values, current)
    span = min(
        (panel["tasks"][t]["history"][-1]["time"] - panel["tasks"][t]["history"][0]["time"]) / HOUR
        for t in default
    )
    weight = 0.25 * max(0.0, min(1.0, span / 48))
    strength = models[0]["modern_n"] / (models[0]["modern_n"] + 8)
    values = {}
    for t in default:
        try:
            curve = baseline(panel, previous, t)
        except ValueError:
            values[t] = default[t]
            continue
        f = f_by_t[t]
        mu = (1 - strength) * ridge_predict(shared, f) + strength * ridge_predict(special, f)
        multiplier = math.exp(max(-math.log(2), min(math.log(2), mu)))
        proposal = current[t] + (curve - current[t]) * multiplier
        values[t] = (1 - weight) * calendar_values[t] + weight * proposal
        components[str(t)]["direct_weight"] = weight
    return ordered_values(values, current), components


def original(panel, default, previous, state, models, calendar):
    return original_with_components(panel, default, previous, state, models, calendar)[0]
