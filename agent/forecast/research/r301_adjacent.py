"""从可见四档前缀重建昨日涨分及真实旧普通线区间。"""

from math import exp, log
from statistics import median

HOUR = 3_600_000
DAY = 24 * HOUR
AGE = HOUR // 2
SYNC = 15_000
TIERS = ("500", "1000", "1500", "2000")
OLD = ("500", "1000", "2000")
OUTER = ("500", "2000")


def point(rows, cut, age=AGE):
    return next(
        (
            p
            for p in reversed(rows)
            if max(p["time"], p.get("available_at", p["time"])) <= cut and cut - p["time"] <= age
        ),
        None,
    )


def previous(rows, cut, visible, policy):
    first = point(rows, cut)
    if policy == "fill" and first is not None:
        return [first]
    seen = [p for p in rows if max(p["time"], p.get("available_at", p["time"])) <= visible]
    if policy == "fill":
        eligible = [p for p in seen if abs(p["time"] - cut) <= AGE]
        return [min(eligible, key=lambda p: (abs(p["time"] - cut), p["time"]))] if eligible else None
    a = next((p for p in reversed(seen) if p["time"] <= cut), None)
    b = next((p for p in seen if p["time"] >= cut), None)
    if a and b and b["time"] - a["time"] <= 2 * AGE and a["ep"] <= b["ep"]:
        return [a, b]
    return None


def synchronous(rows):
    return max(p["time"] for p in rows) - min(p["time"] for p in rows) <= SYNC


def scale_interval(prev, curr, end):
    if len(prev) == 1:
        p = prev[0]
        s = (curr["ep"] - p["ep"]) * (end - curr["time"]) / (curr["time"] - p["time"])
        return [s, s]
    return [(curr["ep"] - p["ep"]) * (end - curr["time"]) / DAY for p in reversed(prev)]


def same_source(row, other):
    q, p = row["q"], other["q"]
    return q["event_id"] == p["event_id"] and p["issue"] < q["issue"] and row["providers"] == other["providers"]


def frame(row, earlier, policy):
    q = row["q"]
    providers = row.get("providers", {})
    if set(providers) != set(TIERS):
        return None, "missing_four_same_source_ranks"
    if len(set(providers.values())) != 1:
        return None, "mixed_providers"
    current, pref, scales = {}, {}, {}
    for t in TIERS:
        rows = row["histories"].get(t, [])
        c = point(rows, q["issue"])
        if not c or [c["time"], c["ep"]] != [q["last_observed_at"][t], q["current"][t]]:
            return None, "stale_or_changed_current_" + t
        current[t] = c
        cut = c["time"] - DAY
        pool = {}
        for old in [*earlier, row]:
            if old is not row and not same_source(row, old):
                continue
            for p in old["histories"].get(t, []):
                if max(p["time"], p.get("available_at", p["time"])) <= q["issue"]:
                    pool[p["time"]] = p
        # 原签物理 T1000 的单侧前点优先，缺失时才合并同站前签。
        own = point(rows, cut) if t == "1000" and policy == "fill" else None
        v = [own] if own else previous([p for _, p in sorted(pool.items())], cut, q["issue"], policy)
        if not v:
            return None, "missing_previous_" + t
        pref[t] = v
        scales[t] = scale_interval(v, c, q["end"])
        if scales[t][0] <= 0:
            return None, "nonpositive_" + t
    if not synchronous(list(current.values())):
        return None, "current_async"
    if not all(synchronous([v[i] for v in pref.values()]) for i in range(len(pref["500"]))):
        return None, "previous_async"
    return {"C": current, "P": pref, "scale": scales}, "ok"


def donor(d, provider, q, target, policy):
    raw = d["providers"][provider]
    if any(t not in raw for t in OLD):
        return None
    cut = d["end"] - (q["end"] - q["issue"])
    known = max(raw[t]["known"] for t in OLD)
    if known > q["issue"] or d["end"] >= q["issue"]:
        return None
    c, pref, ratios = {}, {}, {}
    for t, tt in zip(OLD, ("500", "1500", "2000")):
        c[t] = point(raw[t]["points"], cut)
        if not c[t]:
            return None
        prev = previous(raw[t]["points"], c[t]["time"] - DAY, cut, policy)
        if not prev:
            return None
        pref[t] = prev

        def paired(a, b):
            return abs((d["end"] - a["time"]) - (q["end"] - b["time"])) <= 90 * 60_000

        if not paired(c[t], target["C"][tt]) or not all(paired(a, b) for a, b in zip(prev, target["P"][tt])):
            return None
        scales = scale_interval(prev, c[t], d["end"])
        if min(scales) <= 0 or raw[t]["final"] <= c[t]["ep"]:
            return None
        ratios[t] = [(raw[t]["final"] - c[t]["ep"]) / x for x in reversed(scales)]
    if not synchronous(list(c.values())) or not all(
        synchronous([v[i] for v in pref.values()]) for i in range(len(pref["500"]))
    ):
        return None
    common = [median(log(ratios[t][i]) for t in OUTER) for i in (0, 1)]
    return {
        "id": d["id"],
        "provider": provider,
        "known": known,
        "end": d["end"],
        "real": [log(ratios["1000"][i]) - common[1 - i] for i in (0, 1)],
    }


def support(row, prior, bank, fixed):
    q = row["q"]
    out = {}
    for tag, policy in (("ff", "fill"), ("bounds", "bounds")):
        fr, status = frame(row, prior, policy)
        ds = []
        if fr:
            for d in bank:
                if (
                    d["id"] in (q["event_id"], 288)
                    or d["id"] not in q["history_ids"]
                    or d["type"] != q["type"]
                    or d["end"] >= q["issue"]
                    or d["available_at"] > q["issue"]
                    or abs((d["end"] - d["start"]) - (q["end"] - q["start"])) > 1441 * 60_000
                ):
                    continue
                for provider in ("bestdori", "hhwx"):
                    if provider in d["providers"]:
                        v = donor(d, provider, q, fr, policy)
                        if v:
                            ds.append(v)
                            break
        ids = [d["id"] for d in ds]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate old event in R301 evidence")
        bounds = None
        if fr and len(ds) >= 3 and all(fixed[t] > fr["C"][t]["ep"] for t in OUTER):
            scales, c = fr["scale"], fr["C"]
            common = [median(log((fixed[t] - c[t]["ep"]) / scales[t][1 - i]) for t in OUTER) for i in (0, 1)]
            groups = [ds, *[[d for d in ds if d["id"] != x["id"]] for x in ds]]
            bounds = [
                c["1500"]["ep"]
                + scales["1500"][i]
                * exp(common[i] + fn(median(d["real"][i] for d in group) for group in groups))
                for i, fn in enumerate((min, max))
            ]
        out[tag] = {"status": status, "ids": ids, "real": bounds}
    return out
