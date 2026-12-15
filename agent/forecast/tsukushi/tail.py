# Copyright 2026 Stakataka-3030 and contributors
# SPDX-License-Identifier: MPL-2.0
# 从 Bandori-Pt-Predict-Benchmark v0.3.20 提取终线推理，许可见同目录 LICENSE。
import math

WINDOWS = (2.0, 3.0, 6.0)
WEIGHTS = (0.45, 0.40, 0.15)
HORIZONS = (72, 48, 24, 12, 6)
POOL_WEIGHT = 0.5
K_SHRINK = 10.0
Q_CLIP = (0.90, 1.20)


def _series(history):
    pts = []
    for row in history or []:
        try:
            t = float(row["time"])
            v = float(row["ep"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(t) and math.isfinite(v) and v >= 0:
            pts.append((t, v))
    pts.sort()
    out = []
    for t, v in pts:
        if out and t == out[-1][0]:
            out[-1] = (t, v)
        else:
            out.append((t, v))
    return out


def _trailing_speed(pts):
    if len(pts) < 2:
        return None
    t1, v1 = pts[-1]
    ests, wts = [], []
    for w, wt in zip(WINDOWS, WEIGHTS):
        older = [p for p in pts if p[0] <= t1 - w * 3600000.0]
        t0, v0 = (older[-1] if older else pts[0])
        dt = (t1 - t0) / 3600000.0
        if dt <= 0:
            continue
        ests.append(max(0.0, (v1 - v0) / dt))
        wts.append(wt)
    if not ests:
        return None
    return sum(e * w for e, w in zip(ests, wts)) / sum(wts)


def _median(values):
    s = sorted(values)
    if not s:
        return None
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


class Champion:
    model_id = "cn-newera-tail-pool"
    model_version = "1"
    training_cutoff_ms = 0
    supports_online_update = True

    def __init__(self):
        self.pool = {}

    def _q(self, hz):
        vals = self.pool.get(hz) or []
        if not vals:
            return 1.0
        raw = _median(vals)
        n = len(vals)
        w = n / (n + K_SHRINK)
        q = w * raw + (1.0 - w) * 1.0
        return min(max(q, Q_CLIP[0]), Q_CLIP[1])

    def predict_panel(self, panel):
        hz = panel.get("horizon_hours")
        tasks = list(panel.get("tasks", []))

        state = {}
        for task in tasks:
            pts = _series(task.get("history"))
            if len(pts) < 2:
                continue
            v = _trailing_speed(pts)
            last = pts[-1][1]
            if v is None or last <= 0:
                continue
            state[task["case_id"]] = (pts, v, last)
        rates = [v / last for (_p, v, last) in state.values() if v > 0]
        median_rate = _median(rates)

        out = []
        for task in tasks:
            cid = task["case_id"]
            entry = state.get(cid)
            if entry is None:
                pts = _series(task.get("history"))
                last = pts[-1][1] if pts else 0.0
                out.append({"case_id": cid, "prediction": last})
                continue
            pts, v_own, last = entry
            t_last = pts[-1][0]
            end = float(task.get("end_at", t_last))
            rem_h = max(0.0, (end - t_last) / 3600000.0)

            v = v_own
            if median_rate is not None and v_own > 0:
                v_sib = median_rate * last
                v = (1.0 - POOL_WEIGHT) * v_own + POOL_WEIGHT * v_sib

            pred = (last + v * rem_h) * self._q(hz)
            if not math.isfinite(pred) or pred < last:
                pred = last
            out.append({"case_id": cid, "prediction": pred})
        return out
