"""R301 在早期沿用 R292 → R295 → R299 的四档预测。"""

from .r301_adjacent import HOUR, TIERS

MIN_HOURS = 95.5
MAX_HOURS = 168.5


def in_early_window(end, issue):
    return MIN_HOURS * HOUR <= end - issue <= MAX_HOURS * HOUR


def delay_at(streams, issue):
    ages = {}
    for name in ("bestdori", "hhwx"):
        if name not in streams:
            raise ValueError("R301 早报需要 Bestdori 与 HHWX 双站四档榜线")
        ages[name] = []
        for t in TIERS:
            seq = [
                p
                for p in streams[name].get(t, [])
                if not p.get("isFinal") and max(p["time"], p.get("available_at", p["time"])) <= issue
            ]
            if len(seq) < 2:
                raise ValueError("R301 早报的双站对照报点不足")
            ages[name].append(issue - seq[-1]["time"])
    b, h = ages["bestdori"], ages["hhwx"]
    sync = all(max(v) - min(v) <= 15_000 for v in ages.values())
    return {"delay": sync and min(b) > HOUR // 2 and max(h) <= HOUR // 2, "age": ages}


def early_price(row, prior_missed_at=None, *, extension=False):
    q = row["q"]
    h = (q["end"] - q["issue"]) / HOUR
    if not in_early_window(q["end"], q["issue"]) and not (extension and h > 72):
        raise ValueError("R301 早报适用于余 96 至 168 小时附近")
    streams = row.get("source_histories")
    if streams is None:
        raise ValueError("R301 早报需要 Bestdori 与 HHWX 双站四档榜线")
    timing = delay_at(streams, q["issue"])
    delayed = timing["delay"] or (prior_missed_at is not None and prior_missed_at < q["issue"])
    raw = row["native"]["baseline"]["before_projection"]["1500"]
    refs = q["references"]
    b = refs["fixed"].copy()
    cur = q["current"]
    # 漏报来自实际早报时的双站对照。手选 HHWX 不计作漏报。
    if delayed:
        b["1500"] = min(b["1000"], max(cur["1500"], b["2000"], raw))
    span = min(seq[-1]["time"] - seq[0]["time"] for seq in row["histories"].values()) / HOUR
    same = refs["fixed"] == refs["default"]
    upper = same and span >= 24
    original = refs["original"]
    lift = delayed and raw > b["1000"] and all(original[t] > b[t] for t in ("1000", "2000"))
    if upper:
        b["500"] = max(b["1000"], original["500"], cur["500"])
    if lift:
        b["1000"] = min(b["500"], max(original["1000"], cur["1000"], b["1500"]))
        b["2000"] = min(b["1500"], max(original["2000"], cur["2000"]))
        b["1500"] = min(b["1000"], max(raw, cur["1500"], b["2000"]))
    r295 = b.copy()
    seq = row["histories"]["1500"]
    if len(seq) < 2 or seq[-1]["ep"] <= 0:
        raise ValueError("R299 需要前 1500 名的两条有效观测")
    tick = abs(seq[-1]["ep"] - seq[-2]["ep"]) * raw / seq[-1]["ep"]
    projected = max(cur["1500"], b["2000"], min(b["1000"], raw))
    delta = projected - b["1500"]
    week = abs(h - 168) <= 0.5 and span >= 48
    active = week and abs(delta) > tick
    if active:
        b["1500"] = projected
    return b, {
        "version": "R301",
        "early": True,
        "horizon": h,
        "span": span,
        "timing": timing,
        "missed": bool(delayed),
        "prior_missed_at": prior_missed_at,
        "raw": raw,
        "upper": upper,
        "lift": lift,
        "week": week,
        "tick": tick,
        "delta": delta,
        "trigger": active,
        "stages": {"R295": r295, "R299": b.copy(), "R301": b.copy()},
    }


def compute_early(row, prior_missed_at=None, *, extension=False):
    from .r301 import _validate_board

    board, proof = early_price(row, prior_missed_at, extension=extension)
    _validate_board(board, row["q"]["current"])
    return board, proof
