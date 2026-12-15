"""从 R203 与同源连续前缀复算至 R261；不读取评分目标价格。"""

import gzip
import json
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from . import tail_edge as edge
from . import tail_math as math
from . import tail_outer as outer
from . import tail_quote as quote
from .tail_ranges import issue as external_issue

RANKS = ("500", "1000", "1500", "2000")
EPS = 1e-7


@lru_cache(maxsize=1)
def data():
    """所有历史均来自导出时校验过的 JSON；调用者不能改写缓存。"""
    payload = (Path(__file__).with_name("tail-data.json.gz")).read_bytes()
    if sha256(payload).hexdigest() != DATA_GZIP_SHA256:
        raise ValueError("尾段冻结历史压缩摘要不符")
    raw = gzip.decompress(payload)
    if sha256(raw).hexdigest() != DATA_SHA256:
        raise ValueError("尾段冻结历史内容摘要不符")
    return json.loads(raw)


def from_inputs(row):
    q = row["q"]
    provider = row["provider"]
    ranks = {}
    for t in RANKS:
        values = [
            {"time": x["time"], "ep": x["ep"], "available_at": x.get("available_at") or x["time"]}
            for x in row["histories"][t]
        ]
        if (
            not values
            or values[-1]["ep"] != q["current"][t]
            or max(max(v["time"], v["available_at"]) for v in values) > q["issue"]
        ):
            raise ValueError("当前前缀与末点不符或含未来点")
        ranks[t] = {
            provider: {
                "points": values,
                "received": None,
                "path": "request-prefix",
                "sha256": q["input_sha256"],
            }
        }
    ar = {
        k: q[k]
        for k in ("event_id", "issue", "start", "end", "type", "history_ids", "actual_hours", "input_sha256")
    }
    ar.update(
        package=row["key"],
        representative=True,
        providers={t: provider for t in RANKS},
        last={t: q["last_observed_at"][t] for t in RANKS},
        ranks=ranks,
        current=q["current"],
        references_1500={n: v["1500"] for n, v in q["references"].items()},
    )
    physical = {
        "input_sha256": q["input_sha256"],
        "issue": q["issue"],
        "current": q["current"],
        "end": q["end"],
        "physical": {"observations": {"1000": {"provider": provider}}},
        "prefix_rows": {
            "1000": [[x["time"], x["ep"], x["available_at"]] for x in ranks["1000"][provider]["points"]]
        },
    }
    return ar, physical


def shadow(q, board, stock):
    z = {"role": "1500", "current": q["current"], "two": []}
    design = quote.select(q) if q["frame"] else None
    if design:
        for j, b in enumerate((q["base"], q["refs"]["default"]), 1):
            pts, fac, donors = edge.held_new(q, design, j)
            z["two"].append(
                edge.predict_one(q["current"], b, "1000", "1500", quote.phase(q["frame"]), pts, fac, donors)
            )
    edge.summarise(z, board)
    vals = [max(q["current"]["1500"], x) for x in edge.get_bounds(z, "both")]
    if vals:
        vals += [max(max(q["current"]["1500"], board["2000"]), min(board["1000"], x)) for x in vals]
    raw = (min(vals), max(vals)) if vals else None
    prior = (
        [
            r
            for r in stock
            if r["h"] == q["h"]
            and r["id"] not in (288, q["id"])
            and r["issue"] < r["end"] < q["issue"]
            and r["end"] <= r["available"] <= q["issue"]
        ]
        if raw
        else []
    )
    new = [s for s in prior if s["role"] == "1500"]
    interval = edge.fix(raw, q["current"]["1500"], new, max) if len(new) >= 2 else []
    value = edge.decide(interval, board, q["current"], q["refs"])["value"]
    count = edge.decide(raw, board, q["current"], q["refs"])["value"] if len(new) >= 2 else board["1500"]
    return {"new_only": value, "count_only": count}, {
        "bounded": z["bounded"],
        "raw_interval": raw,
        "new_interval": interval,
        "new_ids": [s["id"] for s in new],
    }


def historical(target, offer, bank):
    out = []
    for p in bank["offers"]:
        info = bank["records"].get(str(p["id"]))
        if (
            p["id"] not in target["members"]
            or p["id"] in (288, target["id"])
            or p["mode"] != target["mode"]
            or p["nominal"] != target["nominal"]
            or abs(p["duration"] - target["duration"]) > 1441 * 60000
            or not info
            or not p["issue"] < p["end"] <= info["available_at"] < target["issue"]
        ):
            continue
        possible = [
            z for z in p["offers"] if z["gap"] * offer["gap"] > 0 and set(z["names"]) & set(offer["names"])
        ]
        if not possible:
            continue
        z = min(possible, key=lambda s: (abs(s["relative"] - offer["relative"]), s["price"]))
        label = bank["labels"][str(p["id"])].get(p["role"])
        if (
            not label
            or label["quality"] not in ("post_end_final", "post_aggregate_observation", "isFinal_verified")
            or not p["end"] <= label["time"] <= info["available_at"]
        ):
            continue
        out.append(
            {
                "id": p["id"],
                "issue": p["issue"],
                "end": p["end"],
                "known": info["available_at"],
                "limit": 2 * (label["ep"] - p["baseline"]) / z["gap"],
            }
        )
    if len({v["id"] for v in out}) != len(out):
        raise ValueError("历史报价重复活动")
    return out


def compute(row, core, prior):
    q = row["q"]
    inc = core["R203"]
    env = core["envelope"]
    refs = q["references"]
    if (env["id"], env["issue"], env["h"], env["origin"], env["refs"]) != (
        q["event_id"],
        q["issue"],
        q["horizon"],
        q["input_sha256"],
        refs,
    ):
        raise ValueError("上游 R203 与当前输入不一致")
    if any(
        p["row"]["provider"] != row["provider"]
        or p["row"]["q"]["event_id"] != q["event_id"]
        or p["row"]["q"]["issue"] >= q["issue"]
        for p in prior
    ):
        raise ValueError("前签混入跨站、跨场或未来输入")
    if [p["row"]["q"]["issue"] for p in prior] != sorted({p["row"]["q"]["issue"] for p in prior}):
        raise ValueError("前签顺序或唯一性无效")
    if core.get("previous_issues") != [p["row"]["q"]["issue"] for p in prior]:
        raise ValueError("前签链与上游 R203 不一致")
    bank = data()
    edge_values, edge_proof = shadow(env, inc, bank["interval"])
    early = math.early_issue(env, inc, edge_values, bank["direction"])
    base = early["values"]["public_menu"]
    ar, p = from_inputs(row)
    pairs = [from_inputs(x["row"]) for x in prior]
    past = [v[0] for v in pairs]
    target = {
        "id": q["event_id"],
        "nominal": q["horizon"],
        "mode": q["type"],
        "issue": q["issue"],
        "origin": q["input_sha256"],
        "role": "1500",
        "members": q["history_ids"],
        "duration": q["end"] - q["start"],
        "baseline": base,
        "refs": refs,
        "lo": max(q["current"]["1500"], inc["2000"]),
        "hi": inc["1000"],
    }
    interval = external_issue(ar, [*past, ar], bank["old"], 90)
    donors = [
        {"id": d["id"], "known": d["known"], "real": d["F_real"], "synthetic": d["F_synthetic"]}
        for d in (interval["donors"] if interval.get("forecasts") else [])
    ]
    trials = [o | {"historic": historical(target, o, bank)} for o in math.offers(target)]
    issued, worlds = math.delete_issue(target, trials, donors)
    average, avg_proof = math.mean_calculate(target, trials, donors)
    stages = {
        "R203": dict(inc),
        "R228": inc | {"1500": base},
        "R248": inc | {"1500": issued["anchor"]["value"]},
        "R249": inc | {"1500": issued["joint"]["value"]},
        "R252": inc | {"1500": average["both"]},
    }
    # 目标分支为 30 分钟新鲜度；90 分钟仅保留研究对照用途。
    old = external_issue(ar, [*past, ar], bank["old"], 30)
    frame, why = outer.fourth(p, old, [v[1] for v in pairs], 30)
    ds = outer.donors(old)
    change = outer.change(frame, ds, refs["fixed"], refs, "outer_only")
    move = outer.decide(
        average["both"],
        target["lo"],
        target["hi"],
        ar["current"]["1500"],
        refs["fixed"]["1500"],
        change,
        "both",
    )
    stages["R261"] = inc | {"1500": move["value"]}
    proof = {
        "shadow": edge_proof,
        "early": early,
        "old_status": interval["status"],
        "old_donors": donors,
        "matched_offers": trials,
        "deletions": worlds,
        "average": avg_proof,
        "outer": {"frame": frame, "refusal": why, "donors": ds, "change": change, "move": move},
        "previous_issues": [x["row"]["q"]["issue"] for x in prior],
    }
    for b in stages.values():
        if set(b) != set(RANKS) or not inc["1000"] >= b["1500"] >= target["lo"]:
            raise ValueError("阶段榜序无效")
    return stages, proof


DATA_GZIP_SHA256 = "f59520b09a00a12c89322c2d14e441a5a5cb34d7aa6270347e49508b069fe76e"
DATA_SHA256 = "542d6e84e30aa2c3f385cf92e934858dcf5d30664d751eb3eb939e5bc42c5c4f"
