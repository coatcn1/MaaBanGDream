"""冻结研究方法的可移植纯计算；不读取目标价格。"""

from functools import lru_cache
from statistics import fmean, median

EPS = 1e-7


def sign(x):
    return int(x > 1e-10) - int(x < -1e-10)


def offers(q):
    distinct = {}
    base = q["baseline"]
    for n in PUBLIC:
        x = q["refs"][n][q["role"]]
        if q["lo"] - EPS <= x <= q["hi"] + EPS and abs(x - base) > EPS:
            distinct.setdefault(x, []).append(n)
    return [
        {"price": v, "names": names, "gap": v - base, "relative": (v - base) / base}
        for v, names in sorted(distinct.items())
    ]


def limit_range(xs):
    return [min(xs), max(xs)] if xs else None


def nearest_common(bounds):
    if not bounds or any((b is None for b in bounds)):
        return None
    a = min((t[0] for t in bounds))
    b = max((t[1] for t in bounds))
    if a > EPS:
        return a
    if b < -EPS:
        return b
    return 0.0


def step(m, hist, signals, base, of, role, lo, hi):
    h = hist
    if m == "new_history":
        h = [q for q in h if q["role"] == role]
    elif m == "old_history":
        h = [q for q in h if q["role"] == "1000"]
    elif m == "both_eras" and any((sum((q["role"] == r for q in h)) < 2 for r in ("1000", "1500"))):
        return {"fraction": 0.0, "value": base, "reason": "two_independent_events_each_era_missing"}
    h_range = limit_range([q["limit"] for q in h]) if len(h) >= 2 else None
    if m == "median_history" and h_range:
        h_range = [median((q["limit"] for q in h))] * 2
    if m in ("nearest_quarter", "reverse_quarter"):
        bound = 0.5 if m == "nearest_quarter" else -0.5
    else:
        bounds = []
        if m != "no_history":
            if h_range is None:
                return {"fraction": 0.0, "value": base, "reason": "fewer_than_two_prior_receipts"}
            bounds.append(h_range)
        if m != "no_old_values":
            older = signals.get("synthetic" if m == "synthetic" else "real")
            if not older:
                return {"fraction": 0.0, "value": base, "reason": "old_line_missing_after_deletion"}
            bounds.append(older)
        bound = nearest_common(bounds)
        if bound == 0.0:
            return {"fraction": 0.0, "value": base, "reason": "limits_disagree_on_direction"}
    if m == "forward" and bound < 0 or (m == "reverse" and bound > 0):
        return {"fraction": 0.0, "value": base, "reason": "direction_ablation"}
    lam = max(-1.0, min(1.0, bound / 2))
    value = max(lo, min(hi, base + lam * of["gap"]))
    return {
        "fraction": (value - base) / of["gap"],
        "uncapped_fraction": lam,
        "estimated_limit": bound,
        "value": value,
        "reason": "changed" if abs(value - base) > EPS else "ordinal_stops_move",
    }


def choose(trials, base, m):
    given = [
        (offer["steps"][m]["value"], offer) for offer in trials if abs(offer["steps"][m]["value"] - base) > EPS
    ]
    if len({sign(p - base) for p, _ in given}) != 1:
        return {"value": base, "source": None, "reason": "conflict" if given else "no_move"}
    x, z = min(given, key=lambda k: (abs(k[0] - base), k[1]["price"]))
    return {"value": x, "source": z["price"], "reason": "passed"}


def real_prices(donors, omit=None):
    left = [p for p in donors if p["id"] != omit]
    if len(left) < 3:
        return []
    out = []
    for remove in [None, *[p["id"] for p in left]]:
        group = [p for p in left if p["id"] != remove]
        for axis in ("real", "synthetic"):
            low = min(group, key=lambda p: (p[axis], p["id"]))
            high = min(group, key=lambda p: (-p[axis], p["id"]))
            out.append(fmean((low["real"], high["real"])))
    return out


def delete_issue(q, trials, donors):
    base = q["baseline"]
    stop = {"value": base, "source": None, "reason": "no_move"}
    if q["role"] != "1500":
        raise ValueError("R261 仅支持普通语音奖励前 1500 名的活动")
    if not (len({d["id"] for d in donors}) == len(donors)):
        raise ValueError("研究模型的历史、时间或榜序校验未通过")
    if not (all((d["id"] != q["id"] and d["known"] <= q["issue"] for d in donors))):
        raise ValueError("研究模型的历史、时间或榜序校验未通过")
    hids = {p["id"] for t in trials for p in t["historic"]}
    aids = {d["id"] for d in donors}
    if not (
        all(
            (
                p["id"] in q["members"] and p["issue"] < p["end"] <= p["known"] < q["issue"]
                for t in trials
                for p in t["historic"]
            )
        )
    ):
        raise ValueError("研究模型的历史、时间或榜序校验未通过")

    @lru_cache(maxsize=None)
    def signals(omit):
        return real_prices(donors, omit)

    def price(h_removed, a_removed):
        cur = []
        for t in trials:
            hs = [p for p in t["historic"] if p["id"] != h_removed]
            points = [2 * (v - base) / t["gap"] for v in signals(a_removed)]
            ranges = {"real": [min(points), max(points)]} if points else {}
            decision = step("both", hs, ranges, base, t, q["role"], q["lo"], q["hi"])
            cur.append({"price": t["price"], "steps": {"both": decision}})
        return choose(cur, base, "both")

    initial = price(None, None)
    worlds = {}
    for i in sorted(hids | aids):
        h = price(i, None) if i in hids else initial
        a = price(None, i) if i in aids else initial
        both = price(i, i) if i in hids & aids else h if i in hids else a
        worlds[str(i)] = {"historical": i in hids, "donor": i in aids, "history": h, "analog": a, "joint": both}

    def stable(mode):
        candidates = [initial, *[w[mode] for w in worlds.values()]]
        signs = {sign(v["value"] - base) for v in candidates}
        if len(signs) != 1 or 0 in signs:
            return stop
        selected = min(candidates, key=lambda p: abs(p["value"] - base))
        return {**selected, "reason": "all_source_deletions_agree"}

    issued = {m: stable(m) for m in ("history", "analog", "joint")}
    return (issued | {"anchor": initial, "stop": stop}, worlds)


def average(base, values):
    moved = {sign(v - base) for v in values if abs(v - base) > EPS}
    if len(moved) != 1:
        return base
    return base + fmean((v - base for v in values))


def mean_calculate(q, trials, donors):
    base = q["baseline"]
    ids = sorted({d["id"] for d in donors} | {p["id"] for t in trials for p in t["historic"]})
    if not (all((d["id"] != q["id"] and d["known"] <= q["issue"] for d in donors))):
        raise ValueError("研究模型的历史、时间或榜序校验未通过")

    @lru_cache(maxsize=None)
    def projections(remove, axis):
        current = [d for d in donors if d["id"] not in remove]
        if axis == "synthetic":
            current = [d | {"real": d["synthetic"], "synthetic": d["real"]} for d in current]
        return real_prices(current)

    @lru_cache(maxsize=None)
    def world(m, remove_hist, remove_analogs):
        outcomes = []
        axis = "synthetic" if m == "synthetic" else "real"
        raw = projections(remove_analogs, axis) if m != "no_old_values" else []
        for o in trials:
            hs = [h for h in o["historic"] if h["id"] not in remove_hist]
            limits = [2 * (s - base) / o["gap"] for s in raw]
            bounds = {axis: [min(limits), max(limits)]} if limits else {}
            v = step(m, hs, bounds, base, o, q["role"], q["lo"], q["hi"])
            outcomes.append({"price": o["price"], "steps": {m: v}})
        return choose(outcomes, base, m)["value"]

    base_world = world("both", (), ())
    single = [world("both", (i,), (i,)) for i in ids]
    all_values = [base_world, *single]
    main = average(base, all_values)
    return {"both": main, "anchor": base_world}, {"ids": ids, "initial": base_world, "one": single}


def implied(board, upper, current):
    return sign(board["1500"] - current["1500"] - (upper - current["1000"]))


def surface(menu, current, inc, rule, allowed, override=None):
    result = {}
    for direction in (-1, 1):
        eligible = [
            n
            for n in ORDER
            if n in allowed
            and menu[n]["legal"]
            and (
                implied(
                    menu[n]["board"],
                    override
                    if override is not None
                    else menu[n]["board"]["1000"]
                    if rule == "native"
                    else inc["1000"],
                    current,
                )
                == direction
            )
        ]
        name = (
            min(eligible, key=lambda n: abs(menu[n]["board"]["1500"] - inc["1500"]))
            if eligible
            else "incumbent"
        )
        result[str(direction)] = {"name": name, "value": menu[name]["board"]["1500"], "eligible": eligible}
    return result


ORDER = ("incumbent", "pre", "fixed", "original", "default")
PUBLIC = ("default", "original", "fixed")


def unanimous(signs):
    return signs[0] if len(signs) >= 2 and len(set(signs)) == 1 else None


def merge(inc, a, b):
    if a == inc:
        return b
    if b == inc or a == b:
        return a
    return inc


def research_prices(z, edge, old_signs, new_signs):
    inc = z["incumbent"]["1500"]

    def price(direction, menu="common"):
        return z["surfaces"][menu][str(direction)]["value"] if direction else inc

    signal = unanimous(old_signs)
    old = price(signal)
    new = edge["new_only"]
    count = edge["count_only"]
    count_sig = 1 if len(old_signs) >= 2 else None
    values = {
        "both": merge(inc, old, new),
        "public_menu": merge(inc, price(signal, "refs"), new),
        "old_only": old,
        "edge_only": new,
        "count_edge": merge(inc, old, count),
        "always_shrink": merge(inc, price(1), new),
        "count_old": merge(inc, price(count_sig), new),
        "availability": merge(inc, price(1 if signal else None), new),
        "opposite": merge(inc, price(-signal if signal else None), new),
        "new_only": merge(inc, price(unanimous(new_signs)), new),
        "no_old_vals": merge(inc, price(count_sig), count),
        "public_no_old_vals": merge(inc, price(count_sig, "refs"), count),
    }
    return {
        "issued": {k: {"value": v} for k, v in values.items()},
        "conflict": old != inc and new != inc and (old != new),
        "old_signal": signal,
    }


def checked(ok, message):
    if not ok:
        raise ValueError(message)


def early_issue(envelope, inc, edge, history):
    q = envelope
    checked(
        q["h"] in (24, 48, 72) and abs(q["end"] - q["issue"] - q["h"] * 3600000) <= 5400000, "不在名义起报窗口"
    )
    bands = {"500", "1000", "1500", "2000"}
    boards = {"incumbent": inc, "pre": q["base"], **q["refs"]}
    checked(
        set(boards) == set(ORDER)
        and all((set(w) == bands for w in boards.values()))
        and (set(q["current"]) == bands),
        "榜面或三参考不完整",
    )
    low = max(q["current"]["1500"], inc["2000"])
    menu = {n: {"board": b, "legal": low <= b["1500"] <= inc["1000"]} for n, b in boards.items()}
    checked(menu["incumbent"]["legal"], "当前R203榜序不合法")
    items = [
        p
        for p in history
        if p["h"] == q["h"]
        and p["mode"] == q["mode"]
        and (p["id"] not in (288, q["id"]))
        and (p["issue"] < p["end"] <= p["known"] < q["issue"])
        and (abs(p["duration"] - (q["end"] - q["start"])) <= 1441 * 60000)
        and (abs(p["end"] - p["issue"] - (q["end"] - q["issue"])) <= 5400000)
    ]
    checked(len({p["id"] for p in items}) == len(items), "同一期同一时距重复入库")
    sets = {b: [p for p in items if p["role"] == b] for b in ("1000", "1500")}
    opts = {
        k: surface(menu, q["current"], inc, "common", a)
        for k, a in (("common", ORDER), ("refs", ("incumbent", "fixed", "original", "default")))
    }
    result = research_prices(
        {"surfaces": opts, "incumbent": inc},
        edge,
        [p["direction"] for p in sets["1000"]],
        [p["direction"] for p in sets["1500"]],
    )
    return {
        "values": {n: v["value"] for n, v in result["issued"].items()},
        "signal": result["old_signal"],
        "conflict": result["conflict"],
        "donors": {b: [p["id"] for p in v] for b, v in sets.items()},
    }
