"""冻结研究方法的可移植纯计算；不读取目标价格。"""

from collections import defaultdict
from math import log

EPS = 1e-7
DAY = 86400000
TOL = 5400000


def phase(frame):
    rates = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(frame["early"], frame["now"], strict=True)]
    return log(rates[1] / rates[0])


def select(q):
    x = (q["end"] - q["start"] + 30000) // 60000
    cells = defaultdict(list)
    groups = defaultdict(lambda: defaultdict(set))
    peers = []
    for z in q["prior"]:
        role, mode, n = (z["role"], z["mode"], z["minutes"])
        cells[role, mode, n].append(z)
        groups[mode][role].add(n)
        if role != "1500" or abs(n - x) > 1440 or (not z["frame"]):
            continue
        fr = z["frame"]
        cur = q["frame"]
        if all(
            (
                abs(fr["end"] - u[0] - cur["end"] + v[0]) <= TOL
                for key in ("now", "early")
                for u, v in zip(fr[key], cur[key], strict=True)
            )
        ):
            peers.append(z)
    lengths = groups[q["mode"]]["1000"]
    if x in lengths:
        own = [(x, 1.0)]
    else:
        lo = max((n for n in lengths if n < x), default=None)
        hi = min((n for n in lengths if n > x), default=None)
        if lo is None or hi is None:
            return None
        own = [(lo, (hi - x) / (hi - lo)), (hi, (x - lo) / (hi - lo))]
    other = {}
    for mode, kind in sorted(groups.items()):
        if mode == q["mode"]:
            continue
        hits = [n for n in kind["1000"] & kind["1500"] if abs(n - x) <= 1440]
        if hits:
            nearest = min((abs(n - x) for n in hits))
            other[mode] = sorted((n for n in hits if abs(n - x) == nearest))
    return (cells, own, other, peers) if other and len(peers) >= 2 else None
