"""冻结研究方法的可移植纯计算；不读取目标价格。"""

from math import exp, log
from statistics import median

EPS = 1e-7
DAY = 86400000
SYNC = 15000


def close(a, b):
    return abs(a - b) <= EPS


def point(source, clock, age):
    return next(
        (
            p
            for p in reversed(source)
            if max(p["time"], p["available_at"]) <= clock and clock - p["time"] <= age
        ),
        None,
    )


def scale(p, c, end):
    if not 0 < p["time"] < c["time"] < end or c["ep"] <= p["ep"]:
        return None
    return (c["ep"] - p["ep"]) * (end - c["time"]) / (c["time"] - p["time"])


def donors(q):
    result = []
    for d in q["donors"]:
        if not (d["id"] not in (288, q["event_id"]) and d["end"] <= d["known"] <= q["issue"]):
            raise ValueError("研究模型的历史、时间或榜序校验未通过")
        k = {
            t: (d["source_files"][t]["final"] - d["C"][t]["ep"]) / scale(d["P"][t], d["C"][t], d["end"])
            for t in ("500", "1000", "2000")
        }
        if min(k.values()) <= 0:
            continue
        if not (close(k["1000"], d["k_real"])):
            raise ValueError("研究模型的历史、时间或榜序校验未通过")
        common = median((log(k[t]) for t in ("500", "2000")))
        result.append(
            {
                "id": d["id"],
                "known": d["known"],
                "provider": d["provider"],
                "common": common,
                "real": log(k["1000"]) - common,
                "synthetic": log(d["k_synthetic"]) - common,
                "source": d["object_file_sha256"],
            }
        )
    if not (len({d["id"] for d in result}) == len(result)):
        raise ValueError("研究模型的历史、时间或榜序校验未通过")
    return result


def change(frame, ds, base, refs, arm):
    b = base["1500"]
    stay = lambda why: {"value": b, "reason": why}
    if arm == "hold":
        return stay("original_board")
    if not frame:
        return stay("missing_four_current_previous_points")
    c = frame["C"]
    s = frame["scale"]
    peers = ("500", "2000") if arm == "outer_only" else ("500", "1000", "2000")
    if any((base[t] <= c[t]["ep"] for t in peers)):
        return stay("base_physical_gain_missing")
    cm = median((log((base[t] - c[t]["ep"]) / s[t]) for t in peers))
    if arm == "no_premium":
        discount = [0.0]
    else:
        if len(ds) < 3:
            return stay("fewer_than_three_old_curves")
        axis = "synthetic" if arm == "synthetic" else "real"
        discount = [median((d[axis] for d in ds))]
        if arm != "full_only":
            discount.extend((median((z[axis] for z in ds if z["id"] != d["id"])) for d in ds))
    prices = [c["1500"]["ep"] + s["1500"] * exp(cm + v) for v in discount]
    lo, hi = (min(prices), max(prices))
    bounds = {"physical_log": cm, "premium_log": [min(discount), max(discount)], "old_range": [lo, hi]}
    if lo > b + EPS:
        suggest = lo
    elif hi < b - EPS:
        suggest = hi
    else:
        return stay("old_range_crosses_reference") | bounds
    lower = max(c["1500"]["ep"], base["2000"])
    upper = base["1000"]
    if not (lower - EPS <= b <= upper + EPS):
        raise ValueError("研究模型的历史、时间或榜序校验未通过")
    val = max(lower, min(upper, suggest))
    out = val
    if arm != "no_offer_cap":
        caps = [
            a["1500"]
            for a in refs.values()
            if lower - EPS <= a["1500"] <= upper + EPS and (a["1500"] - b) * (val - b) > 0
        ]
        out = min([val, *caps], key=lambda p: abs(p - b)) if caps else b
    return {
        "value": out,
        "reason": "changed" if abs(out - b) > EPS else "public_or_ordinal_cap",
        "raw": suggest,
        "ordered": val,
        **bounds,
    }


def fourth(p, out, past, age):
    if not out["target"]:
        return (None, out["refusal"])
    tgt = out["target"]
    prov = p["physical"]["observations"]["1000"]["provider"]
    key = "1000"
    age_ms = age * 60000
    if prov != tgt["provider"]:
        return (None, {"code": "mixed_provider"})

    def sequence(packet):
        return [
            {"time": a, "ep": b, "available_at": c}
            for a, b, c in packet["prefix_rows"][key]
            if max(a, c) <= packet["issue"]
        ]

    seq = sequence(p)
    c = point(seq, p["issue"], age_ms)
    if not c or c["ep"] != p["current"][key] or c["time"] != seq[-1]["time"]:
        return (None, {"code": "1000_stale"})
    cut = c["time"] - DAY
    pp = point(seq, cut, age_ms)
    owner = p["input_sha256"]
    if pp is None:
        pool = {}
        for other in past:
            if other["physical"]["observations"]["1000"]["provider"] != prov:
                continue
            for v in sequence(other):
                pool[v["time"]] = (v, other["input_sha256"])
        for v in seq:
            pool[v["time"]] = (v, owner)
        pp = point([v[0] for _, v in sorted(pool.items())], cut, age_ms)
        if pp:
            owner = pool[pp["time"]][1]
    if pp is None:
        return (None, {"code": "1000_previous_missing"})
    C = tgt["C"] | {key: c}
    prev = tgt["P"] | {key: pp}
    if any(
        (max((z["time"] for z in v.values())) - min((z["time"] for z in v.values())) > SYNC for v in (C, prev))
    ):
        return (None, {"code": "four_not_synchronous"})
    scales = {t: scale(prev[t], v, p["end"]) for t, v in C.items()}
    if not all(scales.values()):
        return (None, {"code": "missing_positive_gain"})
    return ({"C": C, "P": prev, "scale": scales, "prior_1000_origin": owner}, None)


def decide(base, lo, hi, cur, ref, change, mode, virtual=None):
    stay = lambda why: {"value": base, "reason": why}
    d = change["value"] - ref
    rg = change.get("old_range")
    if not rg:
        return stay("missing_old_range")
    if abs(d) <= EPS:
        if mode not in ("hidden", "with_hidden") or change["reason"] != "public_or_ordinal_cap":
            return stay("no_public_change")
        if rg[0] > max(base, ref) + EPS and ref > base + EPS:
            raw = ref
        elif rg[1] < min(base, ref) - EPS and ref < base - EPS:
            raw = ref
        else:
            return stay("cap_not_past_native")
        return {
            "value": max(lo, min(hi, raw)),
            "reason": "unchanged_public_with_old_range_beyond_both",
            "old_range": rg,
            "public": ref,
        }
    if mode == "hidden":
        return stay("public_changed")
    if mode == "needs_real" and virtual and ((virtual["value"] - ref) * d > 0):
        return stay("synthetic_also_moves")
    dr = 1 if d > 0 else -1
    edge = rg[0 if dr > 0 else 1]
    room = dr * (edge - base)
    if mode == "public_floor":
        room = dr * (change["value"] - base)
    elif mode == "copy":
        room = abs(d)
    if room <= EPS:
        return stay("old_range_not_beyond_native")
    limit = abs(d)
    if mode == "scaled":
        if min(base, ref) <= cur:
            return stay("no_positive_remaining_gain")
        limit *= (base - cur) / (ref - cur)
    raw = base + dr * min(limit, room)
    val = max(lo, min(hi, raw))
    return {
        "value": val,
        "reason": "changed" if abs(val - base) > EPS else "native_ordinal_cap",
        "original": ref,
        "public_delta": d,
        "old_range": rg,
        "raw": raw,
        "remaining_old_evidence": room,
    }
