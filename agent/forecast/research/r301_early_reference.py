"""独立推理早报所需的 default、modern_coverage 与 dense_clock_jp。"""

import gzip
import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import median

import numpy as np

from ..tsukushi import predict as native_predict
from ..tsukushi.order import project_ranked
from . import early_features as features
from .refs import _sha, production
from .refs_model import original_with_components

HOUR = features.HOUR
TIERS = features.TIERS
OUTER = (500, 2000)
CAP = math.log(1.25)
STATE_FILE = Path(__file__).with_name("r301-early-state.json.gz")
STATE_SHA256 = "2fb3a61a7d08c4c5f2835eb40379b3fd458944b21f0bb3112717b94774ca6825"
JSON_SHA256 = "4b4012354a95760618a7f23647844fc48d60645bf2442c8a9c3e153d5b8bcf27"


def load():
    packed = STATE_FILE.read_bytes()
    if sha256(packed).hexdigest() != STATE_SHA256:
        raise ValueError("R301 早报状态的压缩摘要不符")
    raw = gzip.decompress(packed)
    if sha256(raw).hexdigest() != JSON_SHA256:
        raise ValueError("R301 早报历史状态的内容摘要不符")
    return json.loads(raw)


def _ridge(data, features, *, jp=False):
    center = np.asarray(data["center"])
    x = np.array(
        [
            center[i] if jp and g == "jp" and features[g].get(k) is None else features.get(g, {}).get(k, 0.0)
            for i, (g, k) in enumerate(data["keys"])
        ]
    )
    return data["intercept"] + float(((x - center) / np.asarray(data["scale"])) @ np.asarray(data["coef"]))


def _tree(data, features):
    values = [features[g].get(k, 0.0) for g, k in data["keys"]]
    result = data["intercept"]
    for tree in data["trees"]:
        node = tree
        while "value" not in node:
            node = node["left"] if values[node["feature"]] <= node["threshold"] else node["right"]
        result += 0.08 * node["value"]
    return result


def _predict(data, features, *, jp=False):
    if "trees" in data:
        base = _tree(data, features)
    else:
        base = _ridge(data, features, jp=jp)
    aux = data["auxiliary"]
    x = np.asarray([features["auxiliary"].get(k, 0.0) for k in aux["keys"]])
    delta = float(x @ np.asarray(aux["coef"]))
    return base + max(-CAP, min(CAP, delta))


def _panel(request, frozen, asset):
    task = request["tasks"][0]
    return {
        "event_id": request["event_id"],
        "start_at": task["start_at"],
        "end_at": task["end_at"],
        "issued_at": task["issued_at"],
        "event_type": task["event_type"],
        "era": task["era"],
        "horizon": request["horizon_hours"],
        "characters": request["characters"],
        "voice_actor": request["voice_actor"],
        "tasks": {t["tier"]: t for t in request["tasks"]},
        "deep": {t["tier"]: t for t in request["deep_tasks"]},
        "calendar": frozen["calendar"],
        "schools": asset["schools"],
        "bands": asset["bands"],
        "vocals": asset["vocals"],
        "pairs": asset["pairs"],
    }


def _early_case(request, frozen, asset):
    panel = _panel(request, frozen, asset)
    uid, issue = panel["event_id"], panel["issued_at"]
    state = frozen["native_state"]
    ids = frozen["history_ids"]
    previous = [frozen["events"][str(i)] for i in ids]
    if (
        asset["schema"] != "r301-early-reference-v1"
        or ids != asset["history_ids"]
        or ids != state["completed_event_ids"]
        or state["training_cutoff_at"] >= issue
        or asset["trained_at"] > issue
        or uid in ids
        or _sha(state["fit"]["early_progress_paths"]) != asset["template_sha256"]
        or any(e["end_at"] >= issue or e["available_at"] > issue for e in previous)
    ):
        raise ValueError("R301 早报历史与当前起报不匹配")
    if any(
        t["history"][-1]["ep"] <= 0 or t["history"][-1]["time"] <= panel["start_at"]
        for t in panel["tasks"].values()
    ):
        raise ValueError("R301 早报需要四档正分及有效的已观察时段")
    raw, default = native_predict(request, state, "mashiro")
    case = dict(event_id=uid, issue=issue, horizon=panel["horizon"], state=state, panel=panel, default=default)
    return case, previous, raw


def _direct(panel, models, level, floors):
    endpoints = {}
    for t in OUTER:
        f = features.intensity_tree_features(features.add_level(features.shape_features(panel, t), level))
        current, base = features.pace_basis(panel, t)
        mu = _predict(models["endpoint"], f)
        endpoints[t] = current + base * math.exp(max(math.log(0.1), min(math.log(10), mu)))
    endpoints = project_ranked(endpoints, {t: floors[t] for t in OUTER})
    f = features.add_level(features.shape_features(panel, 500), level)
    kink = max(-2.0, min(6.0, _predict(models["shape"], f)))
    a, b = math.log(1500 / 500), math.log(2000 / 1500)
    alpha, g = a / (a + b), a * b / (a + b)
    voice = math.exp((1 - alpha) * math.log(endpoints[500]) + alpha * math.log(endpoints[2000]) + g * kink)
    values = {
        t: math.exp(
            float(
                np.interp(
                    math.log(t),
                    [math.log(500), math.log(1500), math.log(2000)],
                    [math.log(endpoints[500]), math.log(voice), math.log(endpoints[2000])],
                )
            )
        )
        for t in TIERS
    }
    return project_ranked(values, floors)


def _shared(panel, asset, default, original, components, level, coverage, floors):
    count = asset["original_training_events"]
    f = features.add_level(features.shared_heat_features(panel, original, default, components, count), level)
    heat = max(-CAP, min(CAP, _predict(asset["heat"], f))) * coverage
    f, g = features.normalized_voice(features.voice_features(panel, original, default, components, count))
    up, down, alpha, old_premium = features.voice_geometry(original, 1500)
    premium = _predict(asset["kink"], features.add_level(f, level)) * g
    delta = max(-CAP, min(CAP, premium - old_premium))
    values = {t: original[t] * math.exp(heat) for t in TIERS}
    values[1500] = math.exp(
        (1 - alpha) * math.log(values[up]) + alpha * math.log(values[down]) + old_premium + delta
    )
    return project_ranked(values, floors)


def _japan_adjustment(case, asset, jp, original, components, level, coverage):
    # 用同一组历史起报拟合有无日服特征的两组参数。
    records = [r for r in asset["jp_history"] if jp is None or r["event_id"] != jp["event_id"]]
    if jp is not None:
        records.append(jp)
    info, audit = features.jp_features(case["event_id"], case["issue"], records)
    shifts = {}
    for t in OUTER:
        if info is None:
            shifts[t] = 0.0
            continue
        f = features.jp_endpoint_features(
            case["panel"], t, original, case["default"], components, asset["original_training_events"], level
        )
        f = features.enriched_features(f, info, t)
        a, b = (_predict(asset["jp_models"][k], f, jp=True) for k in ("plain", "level"))
        shifts[t] = max(-CAP, min(CAP, b - a)) * coverage
    return shifts, audit


def compute(request, frozen=None, asset=None, *, state=None):
    """从当前榜线与冻结参数推理三参考，返回实际生效的固定参考及其诊断。"""
    if frozen is None:
        frozen = production(state)
    if asset is None:
        asset = load()
    case, previous, raw = _early_case(request, frozen, asset)
    panel, default = case["panel"], case["default"]
    original, components = original_with_components(
        panel, default, previous, case["state"], frozen["original_models"], frozen["calendar"]
    )
    span = min((t["history"][-1]["time"] - t["history"][0]["time"]) / HOUR for t in panel["tasks"].values())
    duration = panel["end_at"] - panel["start_at"]
    donors = [
        e["event_id"]
        for e in previous
        if e["event_type"] == panel["event_type"] and 0.8 <= (e["end_at"] - e["start_at"]) / duration <= 1.2
    ]
    if len(donors) < 3 and span < 48:
        fixed = default
        diag = {"support_fallback": True, "support": donors}
    else:
        floors = features.current(panel)
        coverage = max(0.0, min(1.0, span / 48))
        level, _ = features.level_features(panel, previous)
        shared = _shared(panel, asset, default, original, components, level, coverage, floors)
        clock = features.Clock(asset["profiles"], case["issue"], panel["calendar"])
        warped, warp_diagnostic = features.warp_default(case, clock, {e["event_id"]: e for e in previous})

        def vote(models):
            direct = _direct(panel, models, level, floors)
            return project_ranked(
                {t: median((warped[t], original[t], shared[t], direct[t])) for t in TIERS}, floors
            )

        control, dense = vote(asset["sparse"]), vote(asset["dense"])
        dense_board, _ = features.shared_with_endpoints(panel, control, {t: dense[t] for t in OUTER})
        guard_board = dense_board
        spread = max(abs(math.log(original[t] / default[t])) for t in OUTER)
        warm = span >= 48 and asset["warm_events"] >= 8 and spread <= asset["warm_limit"]
        if warm:
            guarded = {}
            for t in OUTER:
                lo, hi = sorted((original[t], warped[t]))
                guarded[t] = max(lo, min(hi, dense_board[t]))
            guard_board, _ = features.shared_with_endpoints(panel, dense_board, guarded)
        # 先组合四档投票，按端点重投影后再加日服增量。两次夹档次序与研究一致。
        jp_deltas, jp_audit = _japan_adjustment(
            case, asset, request["japan_context"], original, components, level, coverage
        )
        fixed, _ = features.shared_with_endpoints(
            panel, guard_board, {t: guard_board[t] * math.exp(jp_deltas[t]) for t in OUTER}
        )
        diag = dict(
            support_fallback=False,
            support=donors,
            warm=warm,
            warped=warped,
            warp=warp_diagnostic,
            coarse=control,
            dense=dense_board,
            guarded=guard_board,
            jp=jp_audit,
            jp_deltas=jp_deltas,
        )

    references = {
        k: {str(t): v for t, v in values.items()}
        for k, values in (("default", default), ("original", original), ("fixed", fixed))
    }
    return references, {str(t): v for t, v in raw.items()}, diag
