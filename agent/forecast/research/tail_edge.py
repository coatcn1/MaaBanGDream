"""冻结研究方法的可移植纯计算；不读取目标价格。"""

from bisect import bisect_left
from collections import defaultdict
from math import exp, log
from statistics import fmean, median

from . import tail_quote as quote

EPS = 1e-7
MODES = ("in_range", "flat", "half", "carry")


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def interpolants(target, points):
    by_x = defaultdict(list)
    for pid, x, y in points:
        by_x[x].append((pid, y))
    knots = sorted(((x, median((z[1] for z in a)), [z[0] for z in a]) for x, a in by_x.items()))
    out = {"x": target, "knots": knots, "outside": None, "within_one_gap": False, "values": {}}
    if not knots:
        return out
    xs = [v[0] for v in knots]
    if xs[0] <= target <= xs[-1]:
        i = bisect_left(xs, target)
        val = knots[i][1]
        if xs[i] != target:
            left = knots[i - 1]
            val = left[1] + (target - left[0]) / (xs[i] - left[0]) * (val - left[1])
        return out | {"outside": False, "within_one_gap": True, "values": {k: val for k in MODES}}
    if len(xs) < 2:
        return out | {"outside": True}
    low = target < xs[0]
    edge = knots[0 if low else -1]
    other = knots[1 if low else -2]
    delta = target - edge[0]
    gap = abs(other[0] - edge[0])
    return out | {
        "outside": True,
        "edge_ids": edge[2],
        "distance_in_gaps": abs(delta) / gap,
        "within_one_gap": abs(delta) <= gap,
        "values": {"flat": edge[1], "half": edge[1] + delta / 2, "carry": edge[1] + delta},
    }


def features(cur, board, upper, ordinary, clock):
    hp = board[upper] - cur[upper]
    vp = board[ordinary] - cur[ordinary]
    return (hp, log(vp / hp) - clock) if min(hp, vp) > 0 else None


def predict_one(cur, board, upper, ordinary, clock, points, factor, donors):
    value = features(cur, board, upper, ordinary, clock)
    if value is None:
        return None
    hp, x = value
    z = interpolants(x, points)
    z["old_factor"] = factor
    z["factor_ids"] = donors
    z["prices"] = {k: cur[ordinary] + hp * exp(clock + y) * factor for k, y in z["values"].items()}
    z["no_factor"] = {k: cur[ordinary] + hp * exp(clock + y) for k, y in z["values"].items()}
    return z


def held_new(q, design, j):
    cells, own, other, peers = design
    z = []
    for p in peers:
        cur = p["physical_quote"]
        v = p["ordinary"]
        hp = cur[j] - cur[0]
        clock = quote.phase(p["frame"])
        if min(hp, v[j] - v[0], v[3] - v[0]) <= 0:
            raise ValueError("已封同源余分异常")
        z.append((p["id"], log((v[j] - v[0]) / hp) - clock, log((v[3] - v[0]) / hp) - clock))

    def error(mode, n):
        return median(
            (
                log((s["ordinary"][3] - s["ordinary"][0]) / (s["ordinary"][j] - s["ordinary"][0]))
                for s in cells["1000", mode, n]
            )
        )

    own_err = sum((w * error(q["mode"], n) for n, w in own))
    adjust = own_err + median((fmean((-error(m, n) for n in ns)) for m, ns in other.items()))
    source_ids = sorted(
        {
            s["id"]
            for m, ns in [(q["mode"], [n for n, w in own]), *other.items()]
            for n in ns
            for s in cells["1000", m, n]
        }
    )
    return (z, exp(adjust), source_ids)


def summarise(z, incumbent):
    pts = z["two"]
    z["eligible"] = len(pts) == 2 and all((s and s["values"] for s in pts)) and any((s["outside"] for s in pts))
    z["bounded"] = bool(z["eligible"] and all((s["within_one_gap"] for s in pts)))
    z["toward"] = None
    if z["bounded"] and incumbent:
        role = z["role"]
        v = incumbent[role]
        a, b = sorted((o["prices"]["half"] for o in pts))
        upper = "1000" if role == "1500" else "500"
        low = max(z["current"][role], incumbent["2000"])
        z["toward"] = clamp(clamp(v, a, b), low, incumbent[upper])
    return z


def decide(bounds, R203, current, refs):
    hold = R203["1500"]
    floor = max(current["1500"], R203["2000"])
    ceil = R203["1000"]
    if not bounds:
        return {"value": hold, "source": "R203"}
    possible = [max(current["1500"], x) for x in bounds]
    possible += [clamp(x, floor, ceil) for x in bounds]
    lo, hi = (min(possible), max(possible))
    witness = []
    for order, name in enumerate(("fixed", "original", "default")):
        p = refs[name]["1500"]
        if abs(p - hold) <= EPS or not floor <= p <= ceil:
            continue
        improvements = [abs(hold - v) - abs(p - v) for v in (lo, hi)]
        if min(improvements) >= -EPS and max(improvements) > EPS:
            witness.append((abs(p - hold), order, name, p, improvements))
    best = min(witness) if witness else None
    return {
        "value": best[3] if best else hold,
        "source": best[2] if best else "R203",
        "lower": lo,
        "upper": hi,
        "references_certified": [z[2] for z in witness],
        "endpoint_improvements": best[4] if best else [],
    }


def get_bounds(z, n):
    if not z["bounded"]:
        return []
    cols = ("prices", "no_factor") if n == "both" else ("no_factor",) if n == "neutral_only" else ("prices",)
    modes = ("half",) if n == "middle_only" else ("flat", "carry")
    anchors = z["two"][:1] if n == "one_anchor" else z["two"]
    return [pt[c][m] for pt in anchors for c in cols for m in modes]


def fix(interval, current, sources, stat):
    a, b = interval
    lo = stat((x["lower_miss"] for x in sources))
    hi = stat((x["upper_miss"] for x in sources))
    return [current + (a - current) / exp(lo), current + (b - current) * exp(hi)]
