"""冻结研究方法的可移植纯计算；不读取目标价格。"""

from math import sqrt
from statistics import median

DAY = 86400000
SYNC = 15000
CLOCK_TOL = 5400000
TARGET = ("500", "1500", "2000")
OLD = ("500", "1000", "2000")


def need(ok, message):
    if not ok:
        raise ValueError(message)


def at(rows, clock, age):
    return next(
        (p for p in reversed(rows) if max(p["time"], p["available_at"]) <= clock and clock - p["time"] <= age),
        None,
    )


def sync(points):
    return max((p["time"] for p in points)) - min((p["time"] for p in points)) <= SYNC


def scale(P, C, end):
    if not P or not C or (not 0 < P["time"] < C["time"] < end) or (C["ep"] <= P["ep"]):
        return None
    return (C["ep"] - P["ep"]) * (end - C["time"]) / (C["time"] - P["time"])


def target_window(q, age, all_origins, borrow=True):
    owners = set(q["providers"].values())
    if len(owners) != 1:
        return (None, {"code": "target_mixed_sources", "providers": q["providers"]})
    provider = next(iter(owners))
    now = {}
    past = {}
    trace = {}
    changes = []
    for t in TARGET:
        own = q["ranks"][t][provider]
        C = at(own["points"], q["issue"], age)
        if C is None:
            return (
                None,
                {
                    "code": "target_current_stale",
                    "tier": t,
                    "last": q["last"][t],
                    "age_minutes": (q["issue"] - q["last"][t]) / 60000,
                },
            )
        if [C["time"], C["ep"]] != [q["last"][t], q["current"][t]]:
            return (None, {"code": "target_current_not_original_last", "tier": t})
        union = {}
        from_source = {}
        feeds = [
            z
            for z in all_origins
            if borrow
            and z["event_id"] == q["event_id"]
            and (z["issue"] < q["issue"])
            and (provider in z["ranks"][t])
        ] + [q]
        for origin in feeds:
            data = origin["ranks"][t][provider]
            if data["received"] is not None and data["received"] > q["issue"]:
                continue
            for p in data["points"]:
                if p["time"] > q["issue"]:
                    continue
                if p["time"] in union and union[p["time"]]["ep"] != p["ep"]:
                    changes.append(
                        {
                            "tier": t,
                            "time": p["time"],
                            "earlier_value": union[p["time"]]["ep"],
                            "current_value": p["ep"],
                            "policy": "当前原包优先；保留修订审计",
                        }
                    )
                union[p["time"]] = p
                from_source[p["time"]] = {
                    "package": origin["package"],
                    "raw_file": data["path"],
                    "sha256": data["sha256"],
                    "received": data["received"],
                }
        cut = C["time"] - DAY
        P = at(sorted(union.values(), key=lambda p: p["time"]), cut, age)
        if P is None:
            return (
                None,
                {
                    "code": "target_previous_day_missing",
                    "tier": t,
                    "clock": cut,
                    "provider": provider,
                    "only_original_package": not borrow,
                },
            )
        now[t] = C
        past[t] = P
        trace[t] = {
            "C": C,
            "P": P,
            "C_source": {
                "package": q["package"],
                "raw_file": own["path"],
                "sha256": own["sha256"],
                "received": own["received"],
            },
            "P_source": from_source[P["time"]],
            "P_cutoff": cut,
        }
    if not sync(now.values()):
        return (
            None,
            {"code": "target_current_not_15s_synchronous", "times": {t: p["time"] for t, p in now.items()}},
        )
    if not sync(past.values()):
        return (
            None,
            {"code": "target_previous_not_15s_synchronous", "times": {t: p["time"] for t, p in past.items()}},
        )
    sc = scale(past["1500"], now["1500"], q["end"])
    if sc is None:
        return (None, {"code": "target_no_positive_daily_gain"})
    return (
        {
            "provider": provider,
            "C": now,
            "P": past,
            "target_scale": sc,
            "endpoint_sources": trace,
            "curve_revisions": changes,
        },
        None,
    )


def donor_window(d, provider, q, target, age):
    raw = d["providers"][provider]
    cut = d["end"] - (q["end"] - q["issue"])
    C = {}
    P = {}
    for t in OLD:
        C[t] = at(raw[t]["points"], cut, age)
        if C[t] is None:
            return (None, {"code": "old_current_stale_or_missing", "tier": t, "clock": cut})
        P[t] = at(raw[t]["points"], C[t]["time"] - DAY, age)
        if P[t] is None:
            return (None, {"code": "old_previous_stale_or_missing", "tier": t, "clock": C[t]["time"] - DAY})
    if not sync(C.values()) or not sync(P.values()):
        return (
            None,
            {
                "code": "old_three_ranks_not_15s_synchronous",
                "C_times": {t: p["time"] for t, p in C.items()},
                "P_times": {t: p["time"] for t, p in P.items()},
            },
        )
    for old_t, target_t in zip(OLD, TARGET):
        for name, points in [("C", C), ("P", P)]:
            if abs(d["end"] - points[old_t]["time"] - q["end"] + target[name][target_t]["time"]) > CLOCK_TOL:
                return (
                    None,
                    {"code": "old_actual_endpoint_remaining_time_mismatch", "tier": old_t, "endpoint": name},
                )
    real_scale = scale(P["1000"], C["1000"], d["end"])
    synP = {"time": (P["500"]["time"] + P["2000"]["time"]) / 2, "ep": sqrt(P["500"]["ep"] * P["2000"]["ep"])}
    synC = {"time": (C["500"]["time"] + C["2000"]["time"]) / 2, "ep": sqrt(C["500"]["ep"] * C["2000"]["ep"])}
    syn_scale = scale(synP, synC, d["end"])
    known = max((raw[t]["known"] for t in OLD))
    if not real_scale or not syn_scale:
        return (None, {"code": "old_no_positive_real_or_virtual_daily_gain"})
    if known > q["issue"] or d["end"] >= q["issue"]:
        return (None, {"code": "old_labels_not_known_before_target", "known": known})
    real = (raw["1000"]["final"] - C["1000"]["ep"]) / real_scale
    synthetic = (sqrt(raw["500"]["final"] * raw["2000"]["final"]) - synC["ep"]) / syn_scale
    if min(real, synthetic) <= 0:
        return (None, {"code": "old_nonpositive_paired_tail_speed"})
    current = target["C"]["1500"]["ep"]
    sc = target["target_scale"]
    return (
        {
            "id": d["id"],
            "provider": provider,
            "cut": cut,
            "start": d["start"],
            "end": d["end"],
            "known": known,
            "type": d["type"],
            "duration_difference_minutes": abs(d["end"] - d["start"] - q["end"] + q["start"]) / 60000,
            "C": C,
            "P": P,
            "synthetic_C": synC,
            "synthetic_P": synP,
            "old_real_scale": real_scale,
            "old_synthetic_scale": syn_scale,
            "k_real": real,
            "k_synthetic": synthetic,
            "F_real": current + sc * real,
            "F_synthetic": current + sc * synthetic,
            "source_files": {
                t: {
                    k: raw[t][k]
                    for k in ("raw_file", "sha256", "final", "known", "label_time", "canonical_label")
                }
                for t in OLD
            },
            "object_sha256": d["object_sha256"],
            "object_file_sha256": d["object_file_sha256"],
            "single_activity_vote": True,
        },
        None,
    )


def issue(q, all_origins, bank, minutes):
    age = minutes * 60000
    target, why = target_window(q, age, all_origins)
    out = {
        k: q[k]
        for k in (
            "package",
            "event_id",
            "issue",
            "start",
            "end",
            "actual_hours",
            "representative",
            "input_sha256",
            "references_1500",
        )
    }
    out.update(
        freshness_minutes=minutes,
        target=target,
        refusal=why,
        donors=[],
        old_rejections=[],
        alternative_provider_audit=[],
        target_same_package_only=None,
    )
    solo, reason = target_window(q, age, all_origins, False)
    out["target_same_package_only"] = {"ready": solo is not None, "reason": reason}
    if target is None:
        out["status"] = "refused_target_frame"
        return out
    for d in bank:
        reason = None
        if d["id"] in (288, q["event_id"]) or d["id"] not in q["history_ids"]:
            reason = "not_eligible_original_history"
        elif d["type"] != q["type"]:
            reason = "different_game_mode"
        elif abs(d["end"] - d["start"] - q["end"] + q["start"]) > 1441 * 60000:
            reason = "duration_difference_exceeds_1441_minutes"
        elif not d["end"] < q["issue"] or d["available_at"] > q["issue"]:
            reason = "old_event_not_available_before_issue"
        if reason:
            out["old_rejections"].append({"id": d["id"], "code": reason})
            continue
        choices = []
        failures = []
        for provider in ("bestdori", "hhwx"):
            if provider not in d["providers"]:
                failures.append({"provider": provider, "code": "no_three_rank_same_source"})
                continue
            value, why = donor_window(d, provider, q, target, age)
            if value:
                choices.append(value)
            else:
                failures.append({"provider": provider, **why})
        if choices:
            out["donors"].append(choices[0])
            out["alternative_provider_audit"].append(
                {
                    "id": d["id"],
                    "chosen": choices[0]["provider"],
                    "alternatives": choices,
                    "failures": failures,
                    "votes": 1,
                }
            )
        else:
            out["old_rejections"].append(
                {"id": d["id"], "code": "no_valid_paired_provider", "providers": failures}
            )
    need(len(out["donors"]) == len({z["id"] for z in out["donors"]}), "旧场重复计票")
    C = target["C"]["1500"]["ep"]
    out["equal_speed"] = C + target["target_scale"]
    out["donor_ids"] = [z["id"] for z in out["donors"]]
    if len(out["donors"]) < 2:
        out.update(
            status="refused_old_interval",
            refusal={"code": "fewer_than_two_distinct_old_events", "n": len(out["donors"])},
        )
        return out
    forecasts = {}
    for axis in ("real", "synthetic"):
        prices = [z["F_" + axis] for z in out["donors"]]
        low, high = (min(prices), max(prices))
        forecasts[axis] = {
            "interval": [low, high],
            "midpoint": (low + high) / 2,
            "median": median(prices),
            "width": high - low,
            "width_over_current_percent": (high - low) / C * 100,
            "n": len(prices),
            "ids": out["donor_ids"],
        }
    out.update(status="issued_interval", forecasts=forecasts, refusal=None)
    return out
