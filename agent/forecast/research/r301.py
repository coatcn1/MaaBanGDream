"""R280→R289→R299→R301 的纯计算；只接受真实上游输入。"""

import gzip
import json
from functools import lru_cache
from hashlib import sha256
from math import copysign, isfinite
from pathlib import Path
from statistics import mean, median

from ..tsukushi.order import project_ranked
from .r301_adjacent import HOUR, TIERS, same_source, support

EPS = 1e-6
CALIBRATION_SHA256 = "6d0bcfc9673735ef2bd73a699ab8dc6902e7772e2084ce3ea5523f122ffe6550"


@lru_cache(maxsize=1)
def calibration():
    blob = Path(__file__).with_name("r301-calibration.json.gz").read_bytes()
    if sha256(blob).hexdigest() != CALIBRATION_SHA256:
        raise ValueError("R301 历史校准数据校验失败")
    data = json.loads(gzip.decompress(blob))
    if data["schema"] != "r301-historical-calibration-v1":
        raise ValueError("R301 历史校准版本不匹配")
    return data["rows"]


def _known(row, samples):
    q = row["q"]
    return [
        p
        for p in samples
        if p["id"] != q["event_id"]
        and p["id"] in q["history_ids"]
        and p["start"] < q["start"]
        and p["end"] < q["start"]
        and p["known"] < q["start"]
    ]


def middle(row, base, samples):
    q = row["q"]
    pool = []
    for p in _known(row, samples):
        if p["nominal"] != q["horizon"]:
            continue
        observed = p["current"]["1000"] - p["current"]["1500"]
        final = p["label"]["1000"] - p["label"]["1500"]
        if observed > 0 and final >= 0:
            pool.append({"id": p["id"], "ratio": final / observed, "known": p["known"]})
    if len({p["id"] for p in pool}) != len(pool):
        raise ValueError("R280 历史校准样本重复")
    lead = q["current"]["1000"] - q["current"]["1500"]
    tie = abs(base["1000"] - base["1500"]) <= EPS
    active = len(pool) >= 3 and lead > 0 and tie
    out = base.copy()
    ratio = min(1.0, median(p["ratio"] for p in pool)) if pool else None
    if active:
        out["1000"] = min(base["500"], max(base["1000"], base["1500"] + ratio * lead))
    return out, {"trigger": active, "pool": pool, "median": ratio, "current_gap": lead}


def rates(seq, method):
    last = seq[-1]
    values = []
    for h in (2, 3, 6):
        cut = last["time"] - h * HOUR
        i = next((k for k in range(len(seq) - 1, -1, -1) if seq[k]["time"] <= cut), None)
        a, b = (seq[i], seq[i + 1]) if i is not None and i + 1 < len(seq) else (seq[0], None)
        stamp, points = a["time"], a["ep"]
        if b and method == "exact":
            stamp = cut
            points = a["ep"] + (b["ep"] - a["ep"]) * (cut - a["time"]) / (b["time"] - a["time"])
        if b and method == "near" and b["time"] - cut <= 30_000 and b["time"] - cut < cut - a["time"]:
            stamp, points = b["time"], b["ep"]
        if last["time"] <= stamp:
            raise ValueError("报点不足，无法计算近期涨速")
        values.append(max(0.0, (last["ep"] - points) / ((last["time"] - stamp) / HOUR)))
    return {
        "v": sum(v * w for v, w in zip(values, (0.45, 0.40, 0.15))),
        "time": last["time"],
        "current": last["ep"],
        "rates": values,
    }


def tail_quote(speeds, factor, end, pools):
    shared = median(
        [speeds[t]["v"] / speeds[t]["current"] for t in ("500", "1000", "2000") if speeds[t]["v"] > 0]
    )
    raw, current = {}, {}
    for t, v in speeds.items():
        last = v["current"]
        current[t] = last
        velocity = v["v"] if t == "1500" or v["v"] <= 0 else (v["v"] + shared * last) * 0.5
        base = max(last, (last + velocity * (end - v["time"]) / HOUR) * factor)
        mult = max(0.0, last * pools[t]["median"] * pools[t]["boundary_factor"])
        raw[t] = max(last, 0.5 * (base + mult))
    return raw, {str(t): v for t, v in project_ranked(raw, current).items()}


def sampling(row):
    # 三种取点的当前报价必须独立走同一合议链，不能拿冻结响应表替代。
    from .core import cascade

    q = row["q"]
    try:
        native = row["native"]
        env = row["core"]["envelope"]
        j = row["core"]["before"]["J"]
        factor = row.get("native_factor", native.get("native_factor", native.get("factor")))
    except KeyError as exc:
        raise ValueError("R289 缺少历史倍率或 R203 中间结果") from exc
    if factor is None:
        raise ValueError("R289 缺少近期涨速校准系数")
    cases = {}
    for method in ("baseline", "exact", "near"):
        sp = {t: rates(row["histories"][t], method) for t in TIERS}
        cache = {}

        def offer(pool):
            _, board = tail_quote(sp, factor, q["end"], pool)
            pair = (board["1000"], board["1500"])
            if pair not in cache:
                e = env | {"refs": env["refs"] | {"default": board}}
                cache[pair] = cascade(e, j)
            return pair, cache[pair]

        pair, base = offer(native["pool"])
        if method == "baseline" and any(
            abs(pair[i] - q["references"]["default"][t]) > EPS for i, t in enumerate(("1000", "1500"))
        ):
            raise ValueError("R289 基准与本次参考预测不一致")
        shifts, changed = [], []
        for deletion in native["deletions"]:
            p, result = offer(deletion["pool"])
            if max(abs(a - b) for a, b in zip(pair, p)) <= EPS:
                continue
            delta = result["vc"] - base["vc"]
            shifts.append(delta)
            if abs(delta) > EPS:
                changed.append(delta)
        one = bool(changed) and min(changed) * max(changed) > 0
        cases[method] = {
            "vc": base["vc"],
            "support": bool(base["common_geometry"]),
            "x": mean(shifts) if shifts else 0.0,
            "signal": bool(one and base["common_geometry"]),
        }
    return cases


def joint(row, base, tied, cases, samples):
    original, exact, near = (cases[k] for k in ("baseline", "exact", "near"))
    use = abs(base["1500"] - original["vc"]) <= EPS
    d, n = exact["vc"] - original["vc"], near["vc"] - original["vc"]
    # 含零的中位数：两种扰动方向一致才保留较小幅度。
    common = 0.0 if min(d, n) <= 0 <= max(d, n) else min((d, n), key=abs)
    supported = all(cases[k]["support"] for k in cases)
    pool = []
    beta = 0.0
    if use and abs(common) > EPS and supported:
        for p in _known(row, samples):
            s = p["sampling"]
            if not s["eligible"]:
                continue
            pool.append(
                {
                    "id": p["id"],
                    "nominal": p["nominal"],
                    "known": p["known"],
                    "ratio": (p["label"]["1500"] - p["r261"]["1500"]) / s["x"],
                }
            )
        if len({p["id"] for p in pool}) >= 2:
            values = [p["ratio"] for p in pool]
            if not min(values) <= 0 <= max(values):
                beta = copysign(min(1.0, min(abs(v) for v in values)), values[0])
    out = base | {"1000": tied["1000"]}
    if use and abs(common) > EPS:
        out["1500"] = min(
            base["1000"], max(row["q"]["current"]["1500"], base["2000"], base["1500"] + beta * common)
        )
    return out, {
        "reason": "retained" if use else "overwritten",
        "original": original["vc"],
        "exact": d,
        "near": n,
        "x": common,
        "common_support": supported,
        "pool": pool,
        "coefficient": beta,
        "eligible": bool(use and abs(common) > EPS and supported),
        "cases": cases,
    }


def _validate_board(board, current):
    if set(board) != set(TIERS) or any(not isfinite(v) or v < current[t] for t, v in board.items()):
        raise ValueError("R301 四档分数未通过现分校验")
    if any(board[a] < board[b] for a, b in zip(TIERS, TIERS[1:])):
        raise ValueError("R301 预测的榜序异常")


def finalize(row, r299, prior, bank):
    """保持上一笔 R299 基准独立，使用两种真实旧线区间确认参考反转。"""
    q = row["q"]
    before = [p["row"] for p in prior if same_source(row, p["row"])]
    # 每个来源只接自己的上一时距，R301 输出不反馈给下一时距基准。
    previous = next((p for p in reversed(prior) if same_source(row, p["row"])), None)
    if previous and previous["row"]["q"]["horizon"] != q["horizon"] + 24:
        previous = None
    fixed = q["references"]["fixed"]
    gap = fixed["1500"] - r299["1500"]
    ranges = support(row, before, bank, fixed)
    cross = move = False
    if previous:
        proof = previous["proof"]
        old_fixed, old_base = proof["fixed"], proof["stages"]["R299"]["1500"]
        cross = (old_fixed - old_base) * gap < 0
        move = (fixed["1500"] - old_fixed) * gap > 0
    for v in ranges.values():
        b = v["real"]
        v["confirms"] = bool(
            b
            and len(v["ids"]) >= 3
            and ((gap > 1e-7 and b[0] > fixed["1500"] + 1e-7) or (gap < -1e-7 and b[1] < fixed["1500"] - 1e-7))
        )
    trigger = cross and move and all(v["confirms"] for v in ranges.values())
    board = r299.copy()
    if trigger:
        board["1500"] = min(r299["1000"], max(fixed["1500"], q["current"]["1500"], r299["2000"]))
    _validate_board(board, q["current"])
    proof = {
        "version": "R301",
        "fixed": fixed["1500"],
        "cross": cross,
        "revision_agrees": move,
        "trigger": trigger,
        "previous_origin": previous["row"]["q"]["input_sha256"] if previous else None,
        "ranges": ranges,
        "stages": {"R299": r299.copy(), "R301": board.copy()},
    }
    return board, proof


def compute(row, stages, prior):
    """返回四档和诊断；缺少必要上游时明确拒绝，不用替代模型冒名。"""
    q = row["q"]
    if q["role"] != "1500":
        raise ValueError("R301 仅支持普通语音奖励截至前 1500 名的活动")
    if q["horizon"] > 72:
        raise ValueError("R301 早报需使用双站早报入口")
    if q["horizon"] not in (72, 48, 24):
        raise ValueError("R301 仅支持余 72、48、24 小时附近的预测")
    base = stages["R261"].copy()
    _validate_board(base, q["current"])
    samples = calibration()
    tied, r280 = middle(row, base, samples)
    r299, r289 = joint(row, base, tied, sampling(row), samples)
    from .tail import data

    board, proof = finalize(row, r299, prior, data()["old"])
    proof.update(r280=r280, r289=r289)
    proof["stages"].update(R280=tied, R289=r299)
    return board, proof
