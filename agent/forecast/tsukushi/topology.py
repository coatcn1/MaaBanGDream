# Copyright 2026 Stakataka-3030 and contributors
# SPDX-License-Identifier: MPL-2.0
# 从 Bandori-Pt-Predict-Benchmark v0.3.20 提取终线推理，许可见同目录 LICENSE。
import math
import statistics as st

TIERS = (500, 1000, 1500, 2000)
HORIZONS = (72, 48, 24, 12, 6)
HOUR = 3600000
SCHEMA = "tsukushi-topology-fit-v1"
MODEL_ID = "tsukushi-topology-t"
MODEL_VERSION = "topology-pooling-preregistered-v1"

def visible_history(points, issue, cutoff):
    """Resolve corrections AS OF this issue, retaining no future information."""
    latest = {}
    revisions = {}
    for row in points:
        stamp = int(row['time'])
        available = int(row.get('available_at', stamp))
        if stamp > min(issue, cutoff) or available > issue:
            continue
        value = float(row['ep'])
        if not math.isfinite(value) or value < 0:
            raise ValueError('invalid visible PT')
        revision_key = (stamp, available)
        if revision_key in revisions and revisions[revision_key] != value:
            raise ValueError('conflicting tracker revision')
        revisions[revision_key] = value
        previous = latest.get(stamp)
        if previous is not None and available == previous[0] and value != previous[1]['ep']:
            raise ValueError('conflicting tracker revision')
        if previous is None or available >= previous[0]:
            latest[stamp] = (available, dict(row, time=stamp, ep=value))
    return [v[1] for _, v in sorted(latest.items())]

def growth_scale(prediction, current):
    return max(prediction - current, .01 * current, 1.0)

def bounded_isotonic(means, scales, floors):
    """Exact decreasing weighted least squares with individual lower bounds.

    A constant block minimizes its quadratic at its weighted raw mean,
    bounded below by the maximum individual floor in that block. Pool adjacent
    blocks until those constrained optima are decreasing. Scales are standard
    deviation-like objective geometry, not empirically calibrated uncertainty.
    """
    if not means or len(means) != len(scales) or len(means) != len(floors):
        raise ValueError('inconsistent nonempty vectors')
    if any(not math.isfinite(float(v)) for v in (*means, *scales, *floors)):
        raise ValueError('nonfinite projection input')
    if any(s <= 0 for s in scales):
        raise ValueError('projection scale must be positive')
    reference = min(scales)
    blocks = []
    for i, (mean, scale, floor) in enumerate(zip(means, scales, floors)):
        weight = (reference / scale) ** 2
        if weight <= 0:
            raise ValueError('unsupported projection scale range')
        block = {'start': i, 'stop': i + 1, 'weight': weight,
                 'mean': float(mean), 'floor': float(floor),
                 'value': max(float(mean), float(floor))}
        blocks.append(block)
        while len(blocks) >= 2 and blocks[-2]['value'] < blocks[-1]['value']:
            right, left = blocks.pop(), blocks.pop()
            weight = left['weight'] + right['weight']
            mean = left['mean'] * (left['weight'] / weight) + right['mean'] * (right['weight'] / weight)
            floor = max(left['floor'], right['floor'])
            blocks.append({'start': left['start'], 'stop': right['stop'],
                           'weight': weight, 'mean': mean, 'floor': floor,
                           'value': max(mean, floor)})
    out = [0.] * len(means)
    for block in blocks:
        out[block['start']:block['stop']] = [block['value']] * (block['stop'] - block['start'])
    if any(not math.isfinite(v) for v in out):
        raise ValueError('nonfinite projection output')
    return out

def grouped_bias(records,groups):
    n=len(records);weight=n/(n+4.0)
    biases={t:0.0 for t in TIERS}
    for group in groups:
        samples=[st.mean(row['errors'][TIERS.index(t)] for t in group) for row in records]
        value=weight*st.median(samples) if samples else 0.0
        for tier in group:biases[tier]=value
    return biases

def groups_for(tasks):
    if (sorted(t["tier"] for t in tasks) != list(TIERS) or
            any(t["server"] != "cn" or t["era"] != "voice500_1500" for t in tasks)):
        raise ValueError("Nanami 需要国服新制四档榜线")
    return ((500, 1500), (1000, 2000))


def independent_predictions(control, panel):
    """Preserve the evaluated three-primary plus singleton-T1500 experts."""
    tasks = panel["tasks"]
    rows = control.predict_panel(dict(panel, tasks=[t for t in tasks if int(t["tier"]) != 1500]))
    rows += control.predict_panel(dict(panel, tasks=[t for t in tasks if int(t["tier"]) == 1500]))
    by_case = {r["case_id"]: float(r["prediction"]) for r in rows}
    if len(rows) != 4 or len(by_case) != 4 or set(by_case) != {t["case_id"] for t in tasks}:
        raise ValueError("Nanami independent forecast coverage mismatch")
    raw = {int(t["tier"]): by_case[t["case_id"]] for t in tasks}
    if any(not math.isfinite(v) or v < 0 for v in raw.values()):
        raise ValueError("invalid Nanami independent forecast")
    return raw

def validate_fit(fit):
    if (fit.get("schema") != SCHEMA or fit.get("model_version") != MODEL_VERSION
            or fit.get("topology_schema") != "cn-reward-topology-v2"):
        raise ValueError("unsupported Nanami state schema")
    keys = set()
    for row in fit["records"]:
        key = (int(row["event_id"]), int(row["horizon_hours"]))
        if key in keys or key[1] not in HORIZONS or row["era"] != "voice500_1500":
            raise ValueError("invalid or duplicate Nanami residual record")
        keys.add(key)
        if (len(row["errors"]) != 4 or any(not math.isfinite(float(v)) for v in row["errors"])
                or int(row["available_at"]) < int(row["end_at"])
                or int(row["available_at"]) > int(fit["available_at"])):
            raise ValueError("invalid Nanami residual availability or values")
    return fit


def predict_point(panel, control, fit, completed_event_ids, training_cutoff_at):
    validate_fit(fit)
    tasks = sorted(panel["tasks"], key=lambda t: int(t["tier"]))
    groups = groups_for(tasks)
    for key in ("event_id", "issued_at", "start_at", "end_at", "era"):
        if len({t[key] for t in tasks}) != 1:
            raise ValueError("mixed Nanami panel metadata")
    issue, end = int(tasks[0]["issued_at"]), int(tasks[0]["end_at"])
    event_id = int(tasks[0]["event_id"])
    remaining = (end - issue) / HOUR
    if not 0 < remaining <= 72:
        raise ValueError("Nanami 点预测仅支持活动结束前 72 小时内")
    if event_id in set(map(int, completed_event_ids)) or max(int(training_cutoff_at), int(fit["available_at"])) > issue:
        raise ValueError("Nanami state contains target, future, or unavailable training observations")
    clean = []
    for task in tasks:
        history = visible_history(task["history"], issue, int(task.get("input_cutoff_at", issue)))
        if len(history) < 2 or issue - history[-1]["time"] > 3 * HOUR:
            raise ValueError("Nanami needs four fresh cutoff histories (within 3 hours)")
        clean.append(dict(task, history=history, input_cutoff_at=history[-1]["time"]))
    current = [float(t["history"][-1]["ep"]) for t in clean]
    if any(b > a for a, b in zip(current, current[1:])):
        raise ValueError("visible current cutoff ranks are inconsistent")
    horizon = min(HORIZONS, key=lambda h: abs(h - remaining))
    chosen = dict(panel, horizon_hours=horizon,
                  tasks=[dict(t, horizon_hours=horizon) for t in clean])
    raw = independent_predictions(control, chosen)
    eligible = [r for r in fit["records"] if r["horizon_hours"] == horizon
                and r["end_at"] <= issue and r["available_at"] <= issue and r["event_id"] != event_id]
    if not eligible:
        raise ValueError("Nanami 状态尚无该时距的历史校准样本，请使用 Mashiro 或重新导出 Nanami 状态")
    biases = grouped_bias(eligible, groups)
    scales = [growth_scale(raw[t], current[i]) for i, t in enumerate(TIERS)]
    means = [raw[t] + scales[i] * biases[t] for i, t in enumerate(TIERS)]
    values = bounded_isotonic(means, scales, current)
    return dict(zip(TIERS, values)), {
        "model_id": MODEL_ID, "model_version": MODEL_VERSION,
        "sample_count": len(eligible), "source_event_ids": [r["event_id"] for r in eligible],
        "groups": groups, "raw_predictions": raw, "corrected_means": dict(zip(TIERS, means)),
        "growth_scales": dict(zip(TIERS, scales)), "normalized_biases": biases,
        "nearest_evaluated_horizon_hours": horizon,
        "horizon_usage": ("outside_evaluated_range" if remaining < 6 else
                          "exact" if abs(remaining - horizon) < 1e-6 else "nearest_horizon_approximation"),
        "uncertainty": "point_forecast_only"}
