"""由四档真实前缀计算晚期三参考及原生倍率逐一删除。"""

import gzip
import hashlib
import json
from pathlib import Path
from statistics import median

from .. import tsukushi as engine
from .refs_model import original

HOUR = 3600000
TIERS = (500, 1000, 1500, 2000)


def _sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _validate(request, frozen):
    tasks = request["tasks"]
    uid = request["event_id"]
    if not tasks or len({int(t["tier"]) for t in tasks}) != len(tasks):
        raise ValueError("缺档或重复档位")
    at = tasks[0]["issued_at"]
    end = tasks[0]["end_at"]
    actual = (end - at) / HOUR
    if not 0 < actual <= 72:
        raise ValueError("三参考独立实现目前仅支持实际余时0至72小时")
    if uid in frozen["history_ids"] or frozen["native_state"]["training_cutoff_at"] >= at:
        raise ValueError("训练状态含本期或未来")
    if frozen["native_state"]["completed_event_ids"] != frozen["history_ids"]:
        raise ValueError("训练名单不一致")
    if _sha(frozen["native_state"]["fit"]) != frozen["native_state"]["fit_sha256"]:
        raise ValueError("拟合状态摘要不符")
    for t in tasks:
        if t["event_id"] != uid or t["issued_at"] != at or t["end_at"] != end:
            raise ValueError("四档不是同活动同时起报")
        if not t["history"] or any(
            max(p["time"], p.get("available_at", p["time"])) > at or p.get("isFinal") for p in t["history"]
        ):
            raise ValueError("前缀含未来或终线")
    return actual, min(engine.HORIZONS, key=lambda v: abs(v - actual))


def native_for(request, frozen):
    actual, h = _validate(request, frozen)
    request = dict(request, horizon_hours=actual)
    state = frozen["native_state"]
    ids = frozen["history_ids"]
    tasks = request["tasks"]
    era = tasks[0]["era"]
    tiers = [int(t["tier"]) for t in tasks]

    def snapshot(source):
        raw, terminal = engine.predict(request, source, "mashiro")
        return {
            "terminal": {str(t): float(v) for t, v in terminal.items()},
            "before_projection": {str(t): float(v) for t, v in raw.items()},
            "mode": "evaluated_horizon_family",
            "actual_horizon": actual,
        }

    baseline = snapshot(state)
    pools = {
        t: {
            regime: [(i, v) for i, v in frozen["donor_pools"].get(f"{regime}:{t}:{h}", [])]
            for regime in ("voice1000", "voice500_1500")
        }
        for t in tiers
    }
    for t, banks in pools.items():
        for regime, pairs in banks.items():
            if [v for _, v in pairs] != state["fit"]["multiplier_samples"].get(f"{regime}:{t}:{h}", []):
                raise ValueError("带身份倍率池与基础状态不符")

    def intervention(removed):
        values = dict(state["fit"]["multiplier_samples"])
        info = {}
        vector = []
        for t, banks in pools.items():
            for regime, pairs in banks.items():
                values[f"{regime}:{t}:{h}"] = [v for i, v in pairs if i not in removed]
            same = values.get(f"{era}:{t}:{h}", [])
            old = values.get(f"voice1000:{t}:{h}", [])
            chosen = same or old
            m = median(chosen) if chosen else 1.0
            vector.append(m)
            info[str(t)] = {
                "route": "same_era" if same else "legacy" if old else "unit",
                "pool_n": len(chosen),
                "median": m,
                "boundary_factor": 0.92 if era == "voice500_1500" and t == 1000 else 1.0,
            }
        return dict(state, fit=dict(state["fit"], multiplier_samples=values)), info, tuple(vector)

    _, info, vector = intervention(set())
    memo = {vector: baseline}
    deletions = []
    calls = 1
    for removed in ids:
        altered, pool, key = intervention({removed})
        if key not in memo:
            memo[key] = snapshot(altered)
            calls += 1
        answer = memo[key]
        deletions.append(
            {
                "removed_id": removed,
                "terminal": answer["terminal"],
                "before_projection": answer["before_projection"],
                "pool": pool,
                "delta": {t: baseline["terminal"][t] - answer["terminal"][t] for t in baseline["terminal"]},
                "delta_pre": {
                    t: baseline["before_projection"][t] - answer["before_projection"][t]
                    for t in baseline["terminal"]
                },
            }
        )
    removed = {int(k) for k, e in frozen["events"].items() if int(k) in ids and e["era"] == era}
    altered, abl_info, _ = intervention(removed)
    ablation = snapshot(altered)
    calls += 1
    factor = engine.LocalKaori(state).tail._q(h)
    return {
        "event_id": request["event_id"],
        "issue": tasks[0]["issued_at"],
        "actual_horizon": actual,
        "horizon": h,
        "era": era,
        "status": "native_multiplier_branch_recomputed",
        "baseline": baseline,
        "pool": info,
        "history_ids": ids,
        "deletions": deletions,
        "ablation_remove_all_same_era": {"removed_ids": sorted(removed), "result": ablation, "pool": abl_info},
        "ablation_no_projection": baseline["before_projection"],
        "public_engine_calls": calls,
        "distinct_median_vectors": len(memo),
        "native_factor": factor,
        "definition": "只删倍率分支的活动贡献；tail、模板及校准保持原生状态；不是重训全模型的历史删一",
    }


def references(request, frozen):
    actual, _ = _validate(request, frozen)
    request = dict(request, horizon_hours=actual)
    raw, default = engine.predict(request, frozen["native_state"], "mashiro")
    tasks = request["tasks"]
    first = tasks[0]
    if "characters" not in request:
        raise ValueError("原始参考需要活动 characters，不能猜测 cast_count")
    panel = {
        "event_id": request["event_id"],
        "issued_at": first["issued_at"],
        "start_at": first["start_at"],
        "end_at": first["end_at"],
        "event_type": first["event_type"],
        "era": first["era"],
        "horizon": request["horizon_hours"],
        "characters": request["characters"],
        "tasks": {int(t["tier"]): t for t in tasks},
    }
    previous = [frozen["events"][str(i)] for i in frozen["history_ids"]]
    for e in previous:
        if max(e["end_at"], e["available_at"]) >= first["issued_at"]:
            raise ValueError("历史不可见")
    old = original(
        panel, default, previous, frozen["native_state"], frozen["original_models"], frozen["calendar"]
    )
    return {
        "default": {str(t): float(v) for t, v in default.items()},
        "original": {str(t): float(v) for t, v in old.items()},
        "fixed": {str(t): float(v) for t, v in old.items()},
    }


def attach_state(frozen, native_state):
    """复用随主包分发的基础状态，明确核对推理所需子集摘要。"""
    if native_state["completed_event_ids"] != frozen["history_ids"]:
        raise ValueError("基础状态不是冻结名单")
    compact = {
        k: native_state["fit"][k]
        for k in ("tail_pool", "multiplier_samples", "kaori_ratios", "early_progress_paths")
    }
    if _sha(compact) != frozen["required_native_fit_sha256"]:
        raise ValueError("基础状态推理子集与参考冻结状态不符")
    return dict(frozen, native_state=native_state)


def production(state):
    packed = Path(__file__).with_name("references.json.gz").read_bytes()
    if hashlib.sha256(packed).hexdigest() != "525f5a8d84bfad1c307eb4e59c4f1909568829e71c119a016f2ed2e905f09bcd":
        raise ValueError("研究模型参考状态压缩摘要不符")
    raw = gzip.decompress(packed)
    if hashlib.sha256(raw).hexdigest() != "4f613d22f855d05bfeb976357bd51812594d621a0081e8bf83da0fb9ddb7db91":
        raise ValueError("研究模型参考状态内容摘要不符")
    return attach_state(json.loads(raw), state)
