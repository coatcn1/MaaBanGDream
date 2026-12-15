"""把用户查询时点与研究模型的校准时点分开，始终使用所选站的真实曲线。"""

from statistics import median

import numpy as np

from ..live import HOUR, TIERS
from ..tsukushi.order import project_ranked
from . import SLOTS, TOLERANCE, window


def _prefix(panel, at):
    tasks = []
    first = panel["tasks"][0]
    remaining = (first["end_at"] - at) / HOUR
    for task in panel["tasks"]:
        points = [p for p in task["history"] if max(p["time"], p["available_at"]) <= at]
        if len(points) < 2 or at - points[-1]["time"] > HOUR // 2:
            return None
        if tasks and tasks[-1]["history"][-1]["ep"] < points[-1]["ep"]:
            return None
        tasks.append(dict(task, history=points, input_cutoff_at=points[-1]["time"],
                          issued_at=at, horizon_hours=remaining,
                          case_id=f"cn:{panel['event_id']}:{task['tier']}:{at}"))
    return dict(panel, tasks=tasks, horizon_hours=remaining)


def plan(panel, saved, training_cutoff):
    """优先原始存档。仅缺失时从此次收到的同站报点中截取前缀，不伪造历史响应时间。"""
    first = panel["tasks"][0]
    end, now = first["end_at"], first["issued_at"]
    current_slot = window(end, now)
    result = []
    for h in reversed(SLOTS):
        target = end - h * HOUR
        if target - TOLERANCE > now:
            continue
        lower = max(target - TOLERANCE, end - 72 * HOUR, first["start_at"] + 3 * HOUR,
                    training_cutoff + 1)
        upper = min(target + TOLERANCE, now)
        if result:
            # 只向前接续相邻时段，前后取点时差仍以真实毫秒数为准。
            desired = result[-1][2]["tasks"][0]["issued_at"] - 24 * HOUR
            lower, upper = max(lower, desired - TOLERANCE), min(upper, desired + TOLERANCE)
        if h == current_slot and all(now - t["input_cutoff_at"] <= HOUR // 2 for t in panel["tasks"]):
            result.append((h, "current", panel))
            continue
        if h in saved:
            previous = saved[h]["panel"]
            if lower <= previous["tasks"][0]["issued_at"] <= upper:
                result.append((h, "saved", previous))
                continue
        # 先试名义时点。缺报时只在允许范围内找可见的真实取样，不向前填入晚到点。
        candidates = {target, lower, upper}
        for task in panel["tasks"]:
            for point in task["history"]:
                if lower - HOUR // 2 <= point["time"] <= upper:
                    candidates.update((point["available_at"], point["time"] + HOUR // 2))
        for at in sorted((v for v in candidates if lower <= v <= upper), key=lambda x: (abs(x - target), x)):
            prefix = _prefix(panel, at)
            if prefix is not None:
                result.append((h, "replay", prefix))
                break
        else:
            if result:
                break
    return list(reversed(result))


def project(panel, anchor, values, frozen):
    """用已结束同制活动的剩余增量比例更新基准，末段冲榜的涨幅不按时间线性摊平。"""
    first = panel["tasks"][0]
    donors = [e for i in frozen["history_ids"] if (e := frozen["events"][str(i)])["era"] == first["era"]
              and e["event_id"] != panel["event_id"] and e["end_at"] < first["issued_at"]
              and e["available_at"] <= first["issued_at"]]
    raw, current, fractions = {}, {}, {}
    for tier, t, old in zip(TIERS, panel["tasks"], anchor["tasks"]):
        now, base = t["history"][-1], old["history"][-1]
        current[tier] = now["ep"]
        if now["time"] < base["time"] or now["ep"] < base["ep"]:
            raise ValueError("本站最新报点早于已保存的基准或分数倒退，请稍后重试")
        ratios = []
        for event in donors:
            data = event["tiers"].get(str(tier))
            if not data:
                continue
            end = event["end_at"]
            a, b = (end - (first["end_at"] - point["time"]) for point in (base, now))
            points = data["points"]
            if not points or a < points[0]["time"]:
                continue
            final = data["label"]["ep"]
            times = [p["time"] for p in points] + [end]
            scores = [p["ep"] for p in points] + [final]
            before, after = np.interp([a, b], times, scores)
            if before < final and before <= after <= final:
                ratios.append(float((final - after) / (final - before)))
        if len(ratios) < 3:
            raise ValueError(f"T{tier} 同进度历史样本不足，无法更新即时估计")
        left = median(ratios)
        fractions[str(tier)] = dict(fraction=left, count=len(ratios))
        raw[tier] = now["ep"] + (values[tier] - base["ep"]) * left
    return project_ranked(raw, current), fractions
