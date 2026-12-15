# Copyright 2026 Stakataka-3030 and contributors
# SPDX-License-Identifier: MPL-2.0
# 从 Bandori-Pt-Predict-Benchmark v0.3.20 提取终线推理，许可见同目录 LICENSE。
"""仅计算榜线点预测，省略与终值无关的绘图及区间输出。"""
import math
import statistics as st

from . import tail as TAIL
from . import topology
from .order import project_ranked
from .topology import HORIZONS, HOUR, TIERS, independent_predictions, predict_point, visible_history


def _linear(points, x):
    if x < points[0][0]:
        return None
    for (xa, ya), (xb, yb) in zip(points, points[1:]):
        if x <= xb:
            return ya + (yb - ya) * (x - xa) / (xb - xa) if xb > xa else yb
    return points[-1][1]


def _quantile(pairs, q):
    ordered = sorted(pairs)
    cutoff = q * sum(weight for _, weight in ordered)
    tally = 0.0
    for value, weight in ordered:
        tally += weight
        if tally >= cutoff - 1e-12:
            return value
    return ordered[-1][0]


class LocalKaori:
    model_id = "tsukushi-kaori"

    def __init__(self, state):
        self.fit = state["fit"]
        self.tail = TAIL.Champion()
        self.tail.pool = {int(h): list(values)
                          for h, values in self.fit["tail_pool"].items()}

    def predict_panel(self, panel):
        first = {r["case_id"]: float(r["prediction"])
                 for r in self.tail.predict_panel(panel)}
        horizon = int(panel["horizon_hours"])
        out = []
        for task in panel["tasks"]:
            tier = int(task["tier"])
            current = float(task["history"][-1]["ep"])
            era = task["era"]
            values = self.fit["multiplier_samples"].get(f"{era}:{tier}:{horizon}") or []
            if not values:
                values = self.fit["multiplier_samples"].get(f"voice1000:{tier}:{horizon}") or []
            multiplier = st.median(values) if values else 1.0
            boundary_factor = .92 if era == "voice500_1500" and tier == 1000 else 1.0
            second = max(0.0, current * multiplier * boundary_factor)
            raw = .5 * (first[task["case_id"]] + second)
            ratio = self.fit["kaori_ratios"].get(f"{tier}:{horizon}") or []
            if era == "voice500_1500" and tier in (500, 1500) and horizon == 12 and len(ratio) >= 6:
                weight = len(ratio) / (len(ratio) + 4.0)
                raw = current + (raw - current) * (1 + weight * (st.median(ratio) - 1))
            out.append({"case_id": task["case_id"], "prediction": max(current, raw)})
        return out


def _early_snapshot(panel, state):
    tasks = panel["tasks"]
    issue = int(tasks[0]["issued_at"])
    start, end = int(tasks[0]["start_at"]), int(tasks[0]["end_at"])
    progress = (issue - start) / (end - start)
    current = {int(task["tier"]): float(task["history"][-1]["ep"])
               for task in tasks}
    eligible = []
    for family in state["fit"]["early_progress_paths"]:
        at_origin = {}
        for tier in TIERS:
            value = _linear(family["paths"][str(tier)], progress)
            if value is None or value <= 0:
                break
            at_origin[tier] = value
        if len(at_origin) == len(TIERS):
            eligible.append((family, at_origin))
    if len(eligible) < 3:
        raise ValueError("早期历史样本不足，无法生成四档预测")
    trajectories = []
    for family, at_origin in eligible:
        paths = {}
        for tier in TIERS:
            now = current[tier]
            points = []
            for step in range(33):
                u = progress + (1 - progress) * step / 32
                fraction = _linear(family["paths"][str(tier)], u)
                value = now * fraction / at_origin[tier]
                points.append([issue + (end - issue) * step / 32, max(now, value)])
            paths[str(tier)] = points
        trajectories.append((family["event_id"], paths))
    control = {tier: st.median(paths[str(tier)][-1][1] for _, paths in trajectories)
               for tier in TIERS}
    members = []
    count = len(trajectories)
    for i in range(50):
        if i < count:
            a = b = i
            alpha = 1.0
        else:
            k = i - count
            a = k % count
            b = (k * 5 + 1) % count
            alpha = .72 + .27 * ((k * 17) % 37) / 36
        paths = {}
        terminals = {}
        for tier in TIERS:
            key = str(tier)
            paths[key] = [[trajectories[a][1][key][step][0],
                           alpha * trajectories[a][1][key][step][1]
                           + (1 - alpha) * trajectories[b][1][key][step][1]]
                          for step in range(33)]
            terminals[key] = paths[key][-1][1]
        members.append({"member_id": f"m{i:02d}",
                        "source_event_ids": sorted({trajectories[a][0], trajectories[b][0]}),
                        "weight": 1 / 50, "paths": paths, "terminals": terminals})
    return {"current": current, "control": control, "members": members}


def _rui_snapshot(panel, state):
    """Replay visible reports and update one fixed set of member identities."""
    tasks = panel["tasks"]
    issue = int(tasks[0]["issued_at"])
    start, end = int(tasks[0]["start_at"]), int(tasks[0]["end_at"])
    first = start + 3 * HOUR
    if issue < first:
        raise ValueError("活动开场未满 3 小时，暂不起报")
    checkpoints = list(range(first, issue, 3 * HOUR))
    checkpoints.extend(range(max(first, end - 24 * HOUR), issue, HOUR))
    checkpoints.append(issue)
    checkpoints = sorted(set(checkpoints))
    previous = None
    fixed_state = None
    for at in checkpoints:
        visible_tasks = []
        for task in tasks:
            points = visible_history(task["history"], at, at)
            if not points:
                break
            visible_tasks.append(dict(task, history=points, issued_at=at,
                                      input_cutoff_at=points[-1]["time"]))
        if len(visible_tasks) != len(tasks):
            continue
        visible_panel = dict(panel, tasks=visible_tasks)
        if fixed_state is None:
            progress = (at - start) / (end - start)
            families = [family for family in state["fit"]["early_progress_paths"]
                        if all((_linear(family["paths"][str(tier)], progress) or 0) > 0
                               for tier in TIERS)]
            if len(families) < 3:
                continue
            fixed_state = dict(state, fit=dict(state["fit"],
                                             early_progress_paths=families))
        snapshot = _early_snapshot(visible_panel, fixed_state)
        if previous is not None:
            log_weights = []
            for member in previous["members"]:
                penalties = []
                for tier in TIERS:
                    actual = snapshot["current"][tier]
                    expected = _linear(member["paths"][str(tier)], at)
                    sigma = max(1000.0, 0.025 * actual)
                    z = (actual - expected) / sigma
                    penalties.append(2.0 * math.log1p(z * z / 3.0))
                log_weights.append(math.log(max(member["weight"], 1e-12))
                                   - st.mean(penalties))
            peak = max(log_weights)
            weights = [math.exp(value - peak) for value in log_weights]
            total = sum(weights)
            for old, new, value in zip(previous["members"], snapshot["members"], weights):
                if old["member_id"] != new["member_id"] or old["source_event_ids"] != new["source_event_ids"]:
                    raise ValueError("Rui member identity changed during replay")
                new["weight"] = 0.98 * value / total + 0.02 / len(weights)
        previous = snapshot
    if previous is None:
        raise ValueError("早期历史样本不足，Rui 暂无法起报")
    return previous


def early_nanami(panel, state):
    """扩展估计。以同进度历史曲线逐期留一，重算 Nanami 所需的四档分组残差。"""
    tasks = sorted(panel["tasks"], key=lambda t: t["tier"])
    groups = topology.groups_for(tasks)
    first = tasks[0]
    issue = first["issued_at"]
    progress = (issue - first["start_at"]) / (first["end_at"] - first["start_at"])
    current = [t["history"][-1]["ep"] for t in tasks]
    fractions = []
    for family in state["fit"]["early_progress_paths"]:
        if family["event_id"] == panel["event_id"] or family["event_id"] not in state["completed_event_ids"]:
            raise ValueError("Nanami 早期样本不在已结束的历史名单中")
        row = [_linear(family["paths"][str(t)], progress) for t in TIERS]
        if all(value and value > 0 for value in row):
            fractions.append(row)
    if len(fractions) < 3:
        raise ValueError("同进度历史样本不足，无法计算 Nanami 早期扩展")
    errors = [[] for _ in fractions]
    baseline = []
    for index, floor in enumerate(current):
        multiples = [max(1.0, 1.0 / f[index]) for f in fractions]
        baseline.append(floor * st.median(multiples))
        for i, row in enumerate(fractions):
            # 历史曲线以终线为 1，按同一比例换算分组误差，不套用末 72 小时的残差表。
            at = row[index]
            predicted = at * st.median(multiples[:i] + multiples[i + 1:])
            errors[i].append((1 - predicted) / max(predicted - at, 0.01 * at))
    biases = topology.grouped_bias([{"errors": row} for row in errors], groups)
    scales = [topology.growth_scale(x, v) for x, v in zip(baseline, current)]
    means = [x + scale * biases[tier] for x, scale, tier in zip(baseline, scales, TIERS)]
    values = topology.bounded_isotonic(means, scales, current)
    return dict(zip(TIERS, means)), dict(zip(TIERS, values))


def predict(panel, state, mode):
    """返回投影前后四档终线，模型不可用时不切换算法。"""
    remaining = panel["horizon_hours"]
    current = {t["tier"]: t["history"][-1]["ep"] for t in panel["tasks"]}
    if mode == "nanami":
        values, diag = predict_point(panel, LocalKaori(state), state["fit"]["topology_t"],
                                     state["completed_event_ids"], state["training_cutoff_at"])
        return diag["corrected_means"], values
    if mode == "rui":
        members = _rui_snapshot(panel, state)["members"]
        # Rui 先逐成员修正榜序，再取加权中位数。投影中位数会得到不同结果。
        boards = [{int(t): v for t, v in m["terminals"].items()} for m in members]

        def median(rows):
            return {t: _quantile([(row[t], m["weight"]) for row, m in zip(rows, members)], .5)
                    for t in TIERS}

        return median(boards), median([project_ranked(row, current) for row in boards])
    if mode != "mashiro":
        raise ValueError("未识别的预测模型")
    if remaining > 72:
        raw = _early_snapshot(panel, state)["control"]
    else:
        # 上游的终点取 Kaori 控制值，成员模板只影响中间轨迹和区间。
        nearest = min(HORIZONS, key=lambda h: abs(h - remaining))
        chosen = dict(panel, horizon_hours=nearest,
                      tasks=[dict(t, horizon_hours=nearest) for t in panel["tasks"]])
        raw = independent_predictions(LocalKaori(state), chosen)
    return raw, project_ranked(raw, current)
