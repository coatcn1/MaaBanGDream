# Copyright 2026 Stakataka-3030 and contributors
# SPDX-License-Identifier: MPL-2.0
# 早报研究特征沿用上游榜序投影和日历公式，许可见 ../tsukushi/LICENSE。
"""R301 早报固定参考的特征提取。只使用已验证前缀及起报前可见的历史。"""

import math
import statistics as st
from collections import Counter
from datetime import date, datetime, timedelta

import numpy as np

from ..tsukushi import _linear
from ..tsukushi.order import project_ranked
from .refs_model import TZ, calendar_features, day_type

HOUR = 3_600_000
TIERS = (500, 1000, 1500, 2000)
DEEP_TIERS = (5000, 10000, 20000)
VOICE_RANK = 1500


def current(panel):
    return {tier: panel["tasks"][tier]["history"][-1]["ep"] for tier in TIERS}


def visible_at(task, stamp):
    if task is None:
        return None
    pts = [p for p in task["history"] if p["time"] <= stamp and p.get("available_at", p["time"]) <= stamp]
    return pts[-1] if pts and stamp - pts[-1]["time"] <= 3 * HOUR and pts[-1]["ep"] > 0 else None


def deep_features(panel):
    tasks = dict(panel["tasks"])
    tasks.update(panel.get("deep", {}))
    issue = panel["issued_at"]
    out = {}
    for upper, lower in ((2000, 5000), (5000, 10000), (10000, 20000)):
        name = f"ratio:{lower}:{upper}"
        a, b = visible_at(tasks.get(upper), issue), visible_at(tasks.get(lower), issue)
        anchor = min(a["time"], b["time"]) if a and b else issue
        a, b = visible_at(tasks.get(upper), anchor), visible_at(tasks.get(lower), anchor)
        out[name] = math.log(b["ep"] / a["ep"]) if a and b else 0.0
        out[name + ":missing"] = float(not (a and b))
        x, y = (
            visible_at(tasks.get(upper), anchor - 24 * HOUR),
            visible_at(tasks.get(lower), anchor - 24 * HOUR),
        )
        ok = a and b and x and y and a["ep"] >= x["ep"] and b["ep"] >= y["ep"]
        out[name + ":change24"] = math.log((b["ep"] / a["ep"]) / (y["ep"] / x["ep"])) if ok else 0.0
        out[name + ":change24_missing"] = float(not ok)
    for t in DEEP_TIERS:
        own, upper = visible_at(tasks.get(t), issue), visible_at(tasks.get(2000), issue)
        anchor = min(own["time"], upper["time"]) if own and upper else issue
        own, upper = visible_at(tasks.get(t), anchor), visible_at(tasks.get(2000), anchor)
        before, up_before = (
            visible_at(tasks.get(t), anchor - 24 * HOUR),
            visible_at(tasks.get(2000), anchor - 24 * HOUR),
        )
        ok = own and before and own["ep"] >= before["ep"]
        growth = (own["ep"] - before["ep"]) / own["ep"] if ok else 0.0
        relative_ok = ok and upper and up_before and upper["ep"] >= up_before["ep"]
        out[f"growth24:{t}"] = growth
        out[f"growth24:{t}:missing"] = float(not ok)
        out[f"growth24:{t}:minus2000"] = (
            growth - (upper["ep"] - up_before["ep"]) / upper["ep"] if relative_ok else 0.0
        )
        out[f"growth24:{t}:minus2000_missing"] = float(not relative_ok)
    return out


def pace_basis(panel, tier):
    task = panel["tasks"][tier]
    last = task["history"][-1]
    elapsed = (last["time"] - panel["start_at"]) / HOUR
    remaining = (panel["end_at"] - last["time"]) / HOUR
    if min(elapsed, remaining, last["ep"]) <= 0:
        raise ValueError("nonpositive pace anchor")
    return last["ep"], last["ep"] * remaining / elapsed


def pace_features(panel, tier):
    task = panel["tasks"][tier]
    pts = task["history"]
    last = pts[-1]
    issue = panel["issued_at"]
    elapsed = (last["time"] - panel["start_at"]) / HOUR
    duration = (panel["end_at"] - panel["start_at"]) / HOUR
    progress = elapsed / duration
    season = datetime.fromtimestamp(panel["start_at"] / 1000, TZ).timetuple().tm_yday / 365.2425
    core = {
        "progress": progress,
        "log_progress": math.log(progress),
        "log_duration": math.log(duration),
        "log_horizon": math.log((panel["end_at"] - last["time"]) / HOUR),
        "log_rank": math.log(tier),
        f"rank:{tier}": 1.0,
        "season_sin": math.sin(2 * math.pi * season),
        "season_cos": math.cos(2 * math.pi * season),
        f"type:{panel['event_type']}": 1.0,
        "input_age": (issue - last["time"]) / HOUR,
        "span_fraction": (last["time"] - pts[0]["time"]) / (HOUR * duration),
    }
    for w in (6, 24, 48):
        stamp = last["time"] - w * HOUR
        older = [p for p in pts if p["time"] <= stamp and p.get("available_at", p["time"]) <= issue]
        valid = bool(older) and stamp - older[-1]["time"] <= 3 * HOUR and last["ep"] >= older[-1]["ep"]
        growth = (last["ep"] - older[-1]["ep"]) / last["ep"] if valid else 0.0
        actual = (last["time"] - older[-1]["time"]) / HOUR if valid else 1.0
        relative = growth * elapsed / actual if valid else 1.0
        core[f"growth{w}"] = growth
        core[f"log_relative_rate{w}"] = math.log(max(0.1, min(10.0, relative)))
        core[f"not_yet{w}"] = float(elapsed < w)
        core[f"data_gap{w}"] = float(not valid and elapsed >= w)
    for a, b in ((500, 1000), (1000, 2000)):
        pa, pb = visible_at(panel["tasks"].get(a), issue), visible_at(panel["tasks"].get(b), issue)
        stamp = min(pa["time"], pb["time"]) if pa and pb else issue
        pa, pb = visible_at(panel["tasks"].get(a), stamp), visible_at(panel["tasks"].get(b), stamp)
        core[f"density:{a}:{b}"] = math.log(pa["ep"] / pb["ep"]) if pa and pb else 0.0
        core[f"density_missing:{a}:{b}"] = float(not (pa and pb))
    modern = panel["era"] == "voice500_1500"
    auxiliary = {"modern": float(modern), f"modern_rank:{tier}": float(modern)}
    return {
        "core": core,
        "calendar": calendar_features(panel["start_at"], panel["end_at"], issue, panel["calendar"]),
        "deep": deep_features(panel),
        "auxiliary": auxiliary,
    }


def reference_basis(panel, tier, reference):
    current = panel["tasks"][tier]["history"][-1]["ep"]
    return current, max(reference[tier] - current, 1000.0, 0.01 * current)


def residual_features(panel, tier, reference):
    f = pace_features(panel, tier)
    c, b = reference_basis(panel, tier, reference)
    linear = pace_basis(panel, tier)[1]
    f["core"] = dict(
        f["core"],
        log_reference_remaining=math.log(b / c),
        log_reference_vs_linear=math.log(b / linear),
        reference_floored=float(reference[tier] - c < max(1000.0, 0.01 * c)),
    )
    return f


def rank_features(f, tier):
    out = dict(f)
    core = dict(f["core"])
    out["core"] = core
    for k in list(core):
        if k.startswith("rank:") or k in ("log_rank", "log_reference_vs_linear"):
            del core[k]
    limit = VOICE_RANK
    core.update(
        log_voice_relative_rank=math.log(tier / limit),
        voice_boundary=float(tier == limit),
        voice_eligible=float(tier <= limit),
    )
    return out


def mechanism_features(panel, tier, original, default, components, n_train):
    f = rank_features(residual_features(panel, tier, original), tier)
    current = panel["tasks"][tier]["history"][-1]["ep"]
    b = max(original[tier] - current, 1000.0, 0.01 * current)
    d = max(default[tier] - current, 1000.0, 0.01 * current)
    gain = max(components.get("gain", default[tier]) - current, 1000.0, 0.01 * current)
    f["core"].update(
        log_original_vs_default=math.log(b / d),
        calendar_factor=components.get("calendar_log_factor", 0.0),
        log_gain_vs_default=math.log(gain / d),
        base_direct_weight=components.get("direct_weight", 0.0),
        log_base_training_count=math.log1p(n_train),
    )
    cast = set(panel["characters"])
    actor = panel["voice_actor"]
    bands = panel["bands"]
    context = {}
    for band, count in Counter(bands[str(c)] for c in cast if str(c) in bands).items():
        context[f"band:{band}"] = count / max(1, len(cast))
    voice_band = bands.get(str(actor))
    context["voice_unknown"] = float(voice_band is None)
    if voice_band is not None:
        context[f"voice_band:{voice_band}"] = 1.0
        context[f"voice_actor:{actor}"] = 1.0
        context["voice_vocal"] = float(actor in panel["vocals"])
    for name, pair in panel["pairs"].items():
        context[f"pair:{name}"] = float(cast.issuperset(pair))
    f["context"] = context
    return f


def school_day(stamp, issue, schools):
    day = datetime.fromtimestamp(stamp / 1000, TZ).date().isoformat()
    values = []
    for region, group in (("beijing", "compulsory"), ("beijing", "high"), ("shanghai", "")):
        notices = [
            n
            for n in schools["notices"]
            if n["region"] == region
            and n["coverage"][0] <= day <= n["coverage"][1]
            and known_at(n["published"]) <= issue
        ]
        if not notices:
            values.append((0.0, 0.0, 0.0))
            continue
        n = max(notices, key=lambda x: x["published"])
        winter = n["winter" + ("_" + group if group else "")]
        summer = n["summer" + ("_" + group if group else "")]
        values.append((float(winter[0] <= day <= winter[1]), float(summer[0] <= day <= summer[1]), 1.0))
    return tuple(st.mean(v[i] for v in values) for i in range(3))


def known_at(day):
    return int(
        datetime.combine(date.fromisoformat(day) + timedelta(days=1), datetime.min.time(), TZ).timestamp()
        * 1000
    )


def school_features(panel):
    schools = panel["schools"]
    issue = panel["issued_at"]
    out = {}
    for label, start, end in (
        ("observed", panel["start_at"], issue),
        ("remaining", issue, panel["end_at"]),
        ("last24", max(issue, panel["end_at"] - 24 * HOUR), panel["end_at"]),
    ):
        stamps = list(range(int(start), int(end) + 1, 6 * HOUR)) or [start]
        values = [school_day(t, issue, schools) for t in stamps]
        for i, name in enumerate(("winter", "summer", "known")):
            out[f"school:{label}:{name}"] = float(np.mean([v[i] for v in values]))
    for name in ("winter", "summer"):
        out[f"school:remaining_minus_observed:{name}"] = (
            out[f"school:remaining:{name}"] - out[f"school:observed:{name}"]
        )
        out[f"school:last24_minus_observed:{name}"] = (
            out[f"school:last24:{name}"] - out[f"school:observed:{name}"]
        )
    return out


def shared_heat_features(panel, original, default, components, n_train):
    voice = VOICE_RANK
    tiers = sorted(original)
    nonvoice = [t for t in tiers if t != voice]
    representative = voice if voice in original else min(nonvoice, key=lambda t: abs(math.log(t / voice)))
    f = mechanism_features(
        panel, representative, original, default, components.get(str(representative), {}), n_train
    )
    core = dict(f["core"])
    for key in list(core):
        if key in (
            "log_voice_relative_rank",
            "voice_boundary",
            "voice_eligible",
            "log_reference_remaining",
            "reference_floored",
        ) or key.startswith(("growth", "log_relative_rate", "not_yet", "data_gap")):
            del core[key]
    core["broad_model_disagreement"] = float(np.median([math.log(original[t] / default[t]) for t in nonvoice]))
    core["broad_log_remaining"] = float(
        np.median([math.log(original[t] / panel["tasks"][t]["history"][-1]["ep"]) for t in nonvoice])
    )
    for w in (6, 24, 48):
        features = {t: pace_features(panel, t)["core"] for t in panel["tasks"]}
        rates = [
            features[t][f"log_relative_rate{w}"]
            for t in nonvoice
            if t in features and not (features[t][f"not_yet{w}"] or features[t][f"data_gap{w}"])
        ]
        core[f"broad_rate{w}"] = float(np.mean(rates)) if rates else 0.0
        core[f"broad_rate_missing{w}"] = float(not rates)
        vf = features.get(voice)
        valid = vf is not None and not (vf[f"not_yet{w}"] or vf[f"data_gap{w}"])
        core[f"voice_rate_difference{w}"] = (
            vf[f"log_relative_rate{w}"] - core[f"broad_rate{w}"] if valid and rates else 0.0
        )
        core[f"voice_rate_missing{w}"] = float(not (valid and rates))
    upper = max((t for t in tiers if t < voice), default=None)
    lower = min((t for t in tiers if t > voice), default=None)
    valid = voice in original and upper is not None and lower is not None
    if valid:
        alpha = math.log(voice / upper) / math.log(lower / upper)
        expected = (1 - alpha) * math.log(original[upper]) + alpha * math.log(original[lower])
        current = {t: panel["tasks"][t]["history"][-1]["ep"] for t in (upper, voice, lower)}
        observed = (1 - alpha) * math.log(current[upper]) + alpha * math.log(current[lower])
        core.update(
            voice_forecast_premium=math.log(original[voice]) - expected,
            voice_current_premium=math.log(current[voice]) - observed,
            voice_rank_fraction=alpha,
        )
    else:
        core.update(voice_forecast_premium=0.0, voice_current_premium=0.0, voice_rank_fraction=0.5)
    core["voice_geometry_missing"] = float(not valid)
    f["core"] = core
    f["auxiliary"] = {"modern": float(panel["era"] == "voice500_1500")}
    f["school"] = school_features(panel)
    return f


def voice_geometry(values, boundary):
    upper = max((t for t in values if t < boundary), default=None)
    lower = min((t for t in values if t > boundary), default=None)
    if boundary not in values or upper is None or lower is None:
        return None
    alpha = math.log(boundary / upper) / math.log(lower / upper)
    anchor = (1 - alpha) * math.log(values[upper]) + alpha * math.log(values[lower])
    return upper, lower, alpha, math.log(values[boundary]) - anchor


def voice_features(panel, original, default, components, n_train):
    f = shared_heat_features(panel, original, default, components, n_train)
    boundary = VOICE_RANK
    tasks = dict(panel["tasks"])
    tasks.update(panel.get("deep", {}))
    issue = panel["issued_at"]
    f["core"]["voice_premium_forecast_minus_current"] = (
        f["core"]["voice_forecast_premium"] - f["core"]["voice_current_premium"]
    )
    shape = voice_geometry(original, boundary)
    if shape:
        u, d, alpha, premium = shape
        f["core"].update(log_upper_rank_gap=math.log(boundary / u), log_lower_rank_gap=math.log(d / boundary))
    else:
        f["core"].update(log_upper_rank_gap=0.0, log_lower_rank_gap=0.0)
    deep = {}
    for t in (5000, 10000, 20000):
        a, b = visible_at(tasks.get(boundary), issue), visible_at(tasks.get(t), issue)
        stamp = min(a["time"], b["time"]) if a and b else issue
        a, b = visible_at(tasks.get(boundary), stamp), visible_at(tasks.get(t), stamp)
        valid = bool(a and b)
        slope = math.log(a["ep"] / b["ep"]) / math.log(t / boundary) if valid else 0.0
        deep[f"voice_deep_elasticity:{t}"] = slope
        deep[f"voice_deep_missing:{t}"] = float(not valid)
        for h in (6, 24, 48):
            x, y = visible_at(tasks.get(boundary), stamp - h * HOUR), visible_at(tasks.get(t), stamp - h * HOUR)
            ok = bool(valid and x and y and a["ep"] >= x["ep"] and b["ep"] >= y["ep"])
            deep[f"voice_deep_change:{t}:{h}"] = (
                slope - math.log(x["ep"] / y["ep"]) / math.log(t / boundary) if ok else 0.0
            )
            deep[f"voice_deep_change_missing:{t}:{h}"] = float(not ok)
    f["deep"] = deep
    return f


def normalized_voice(f):
    core = dict(f["core"])
    a = core.pop("log_upper_rank_gap")
    b = core.pop("log_lower_rank_gap")
    g = a * b / (a + b)
    for k in ("voice_forecast_premium", "voice_current_premium", "voice_premium_forecast_minus_current"):
        core[k] /= g
    return dict(f, core=core), g


def kink(values, boundary):
    return math.log(values[boundary] / values[2000]) / math.log(2000 / boundary) - math.log(
        values[500] / values[boundary]
    ) / math.log(boundary / 500)


def shape_features(panel, tier):
    p = pace_features(panel, tier)
    out = mechanism_features(
        panel,
        tier,
        {t: x["history"][-1]["ep"] * 2 for t, x in panel["tasks"].items()},
        {t: x["history"][-1]["ep"] * 2 for t, x in panel["tasks"].items()},
        {},
        20,
    )
    core = dict(p["core"])
    for key in list(core):
        if key.startswith(("rank:", "density:", "density_missing:")) or key == "log_rank":
            del core[key]
    core["endpoint_lower"] = float(tier == 2000)
    tasks = panel["tasks"]
    issue = panel["issued_at"]
    a, b = visible_at(tasks[500], issue), visible_at(tasks[2000], issue)
    stamp = min(a["time"], b["time"]) if a and b else issue
    a, b = visible_at(tasks[500], stamp), visible_at(tasks[2000], stamp)
    core["endpoint_slope"] = math.log(a["ep"] / b["ep"]) / math.log(4) if a and b else 0.0
    core["endpoint_slope_missing"] = float(not (a and b))
    boundary = VOICE_RANK
    current = {t: visible_at(tasks.get(t), stamp) for t in (500, boundary, 2000)}
    valid = all(current.values())
    core["current_kink"] = kink({t: x["ep"] for t, x in current.items()}, boundary) if valid else 0.0
    core["current_kink_missing"] = float(not valid)
    for h in (6, 24, 48):
        old = {t: visible_at(tasks.get(t), stamp - h * HOUR) for t in (500, boundary, 2000)}
        ok = valid and all(old.values())
        core[f"kink_change{h}"] = (
            core["current_kink"] - kink({t: x["ep"] for t, x in old.items()}, boundary) if ok else 0.0
        )
        core[f"kink_change_missing{h}"] = float(not ok)
    return {
        "core": core,
        "calendar": p["calendar"],
        "context": out["context"],
        "school": school_features(panel),
        "deep": p["deep"],
        "auxiliary": {"modern": float(panel["era"] == "voice500_1500")},
    }


def tree_features(f):
    return dict(f, calendar=dict(f["calendar"], **f["school"], **f["deep"]))


def intensity_tree_features(f):
    result = tree_features(f)
    return dict(result, calendar=dict(result["calendar"], **f["level"]))


def level_features(panel, previous):
    previous = previous[-100:]
    out = {}
    details = {}
    duration = (panel["end_at"] - panel["start_at"]) / HOUR
    for t in (500, 2000):
        own = visible_at(panel["tasks"][t], panel["issued_at"])
        elapsed = (own["time"] - panel["start_at"]) / HOUR
        progress = elapsed / duration
        pool = []
        ids = []
        for e in previous:
            if e["event_type"] != panel["event_type"] or str(t) not in e["tiers"]:
                continue
            blob = e["tiers"][str(t)]
            ed = (e["end_at"] - e["start_at"]) / HOUR
            points = {
                (p["time"] - e["start_at"]) / (ed * HOUR): p["ep"]
                for p in blob["points"]
                if e["start_at"] < p["time"] <= e["end_at"]
            }
            points[1.0] = blob["label"]["ep"]
            xs = sorted(points)
            if not xs or progress < xs[0] or progress > 1.0:
                continue
            score = float(np.interp(progress, xs, [points[x] for x in xs]))
            pool.append(score / ed)
            ids.append(e["event_id"])
        ratio = math.log((own["ep"] / duration) / float(np.median(pool))) if len(pool) >= 3 else 0.0
        out[f"log_ep_per_hour:{t}"] = math.log(own["ep"] / elapsed)
        out[f"type_relative_intensity:{t}"] = ratio
        out[f"type_intensity:{panel['event_type']}:{t}"] = ratio
        details[str(t)] = {
            "previous_ids": ids,
            "reference_count": len(pool),
            "source_time": own["time"],
            "log_relative_intensity": ratio,
        }
    return out, details


def add_level(features, level):
    return dict(features, level=dict(level))


def jp_endpoint_features(panel, tier, original, default, components, n_train, level):
    f = mechanism_features(panel, tier, original, default, components[str(tier)], n_train)
    core = dict(f["core"])
    for k in list(core):
        if k.startswith(("density:", "density_missing:")) or k in (
            "log_voice_relative_rank",
            "voice_boundary",
            "voice_eligible",
        ):
            del core[k]
    core["endpoint_lower"] = float(tier == 2000)
    shape = shape_features(panel, tier)["core"]
    for k in ("endpoint_slope", "endpoint_slope_missing", "current_kink", "current_kink_missing"):
        core[k] = shape[k]
    level = level.copy()
    last = panel["tasks"][tier]["history"][-1]
    level = dict(level, rank_log_ep_per_hour=math.log(last["ep"] / ((last["time"] - panel["start_at"]) / HOUR)))
    modern = float(panel["era"] == "voice500_1500")
    return dict(
        f,
        core=core,
        school=school_features(panel),
        level=level,
        auxiliary={"modern": modern, "modern_endpoint_lower": modern * float(tier == 2000)},
    )


def shared_with_endpoints(panel, shared, endpoints):
    floors = current(panel)
    endpoints = project_ranked(endpoints, {t: floors[t] for t in endpoints})
    values = dict(shared)
    values.update(endpoints)
    upper = endpoints[500]
    clips = {}
    for t in sorted(x for x in values if 500 < x < 2000):
        lower = max(floors[t], endpoints[2000])
        value = max(lower, min(upper, shared[t]))
        clips[str(t)] = {"before": shared[t], "after": value}
        values[t] = value
        upper = value
    for t in (500, 2000):
        assert values[t] == endpoints[t]
    return values, clips


def local_hour(stamp):
    return int((stamp // HOUR + 8) % 24)


class Clock:
    def __init__(self, profiles, issue, calendar):
        self.profiles = profiles
        self.issue = issue
        self.calendar = calendar
        self.hour_cache = {}

    def amount(self, start, end):
        if end < start:
            raise ValueError("加权时间区间反向")
        total = 0.0
        stamp = start
        while stamp < end:
            edge = min(end, (stamp // HOUR + 1) * HOUR)
            hour_start = stamp // HOUR * HOUR
            if hour_start not in self.hour_cache:
                rest = day_type(hour_start + HOUR / 2, self.issue, self.calendar) in ("weekend", "holiday")
                self.hour_cache[hour_start] = self.profiles["rest" if rest else "work"][local_hour(hour_start)]
            total += self.hour_cache[hour_start] * (edge - stamp) / HOUR
            stamp = edge
        return total


class Timeline:
    def __init__(self, event, clock):
        self.start = event["start_at"]
        self.end = event["end_at"]
        self.flat = all(v == 1.0 for p in clock.profiles.values() for v in p)
        self.edges = [self.start] + list(range((self.start // HOUR + 1) * HOUR, self.end, HOUR)) + [self.end]
        self.cumulative = np.array(
            [0.0] + list(np.cumsum([clock.amount(a, b) for a, b in zip(self.edges, self.edges[1:])]))
        )
        self.total = float(self.cumulative[-1])

    def fraction(self, stamps):
        if self.flat:
            return (np.asarray(stamps) - self.start) / (self.end - self.start)
        return np.interp(stamps, self.edges, self.cumulative) / self.total


def warp_default(case, clock, events):
    panel = case["panel"]
    u = (case["issue"] - panel["start_at"]) / (panel["end_at"] - panel["start_at"])
    query = Timeline(panel, clock)
    query_r = u if query.flat else float(query.fraction([case["issue"]])[0])
    floors = current(panel)
    predictions = {t: [] for t in TIERS}
    ids = []
    for family in case["state"]["fit"]["early_progress_paths"]:
        origin = {t: _linear(family["paths"][str(t)], u) for t in TIERS}
        if not all(v is not None and v > 0 for v in origin.values()):
            continue
        ids.append(family["event_id"])
        event = events[family["event_id"]]
        timeline = Timeline(event, clock)
        for t in TIERS:
            path = family["paths"][str(t)]
            xs = [p[0] for p in path]
            if query.flat:
                at = origin[t]
            else:
                warped = timeline.fraction(
                    [event["start_at"] + x * (event["end_at"] - event["start_at"]) for x in xs]
                )
                if query_r < warped[0] or query_r > warped[-1]:
                    return dict(case["default"]), {
                        "fallback": "an_original_template_not_supported",
                        "template": family["event_id"],
                        "query_r": query_r,
                    }
                at = float(np.interp(query_r, warped, [p[1] for p in path]))
            if at <= 0:
                return dict(case["default"]), {"fallback": "nonpositive_template"}
            terminal = _linear(path, 1.0)
            predictions[t].append(max(floors[t], floors[t] * terminal / at))
    if len(ids) < 3:
        raise ValueError("原默认模板数不足")
    raw = {t: st.median(predictions[t]) for t in TIERS}
    values = project_ranked(raw, floors)
    return values, {
        "template_ids": ids,
        "wall_progress": u,
        "weighted_progress": query_r,
        "same_original_template_ids": True,
    }


def visible_context(records, issue):
    return [r for r in records if r["end_at"] < issue and r["available_at"] <= issue]


def jp_features(eid, issue, records):
    visible = visible_context(records, issue)
    target = next((r for r in visible if r["event_id"] == eid), None)
    if target is None:
        return None, {"known": False, "reason": "missing_or_not_available", "event_id": eid, "issue": issue}
    prior = sorted(
        (
            r
            for r in visible
            if r["event_id"] != eid
            and r["end_at"] < target["start_at"]
            and r["available_at"] <= target["start_at"]
        ),
        key=lambda r: r["start_at"],
    )
    all_prior = prior[-10:]
    same = [r for r in prior if r["event_type"] == target["event_type"]][-20:]
    if len(all_prior) < 3:
        return None, {
            "known": False,
            "reason": "fewer_than_three_previous_jp_events",
            "event_id": eid,
            "issue": issue,
        }
    global_heat = math.log(target["level"] / float(np.median([r["level"] for r in all_prior])))
    type_heat = (
        math.log(target["level"] / float(np.median([r["level"] for r in same]))) if len(same) >= 3 else None
    )
    return {"relative_global": global_heat, "relative_type": type_heat}, {
        "known": True,
        "event_id": eid,
        "issue": issue,
        "target_available_at": target["available_at"],
        "target_start": target["start_at"],
        "global_reference_ids": [r["event_id"] for r in all_prior],
        "type_reference_ids": [r["event_id"] for r in same],
        "relative_global": global_heat,
        "relative_type": type_heat,
    }


def enriched_features(base, jp, tier):
    p = base["core"]["progress"]
    lower = float(tier == 2000)
    group = dict(jp)
    for name, v in jp.items():
        group[name + ":lower"] = None if v is None else v * lower
        group[name + ":remaining"] = None if v is None else v * (1 - p)
    return dict(base, jp=group)
