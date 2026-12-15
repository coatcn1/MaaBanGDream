"""MFA 分数预测的独立进程入口，只通过 UTF-8 JSON 返回结果。"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import sys
from hashlib import sha256
from pathlib import Path

if __package__:
    from .forecast import live, research, tsukushi
else:
    from forecast import live, research, tsukushi

STATE = Path(__file__).with_name("forecast") / "state.json.gz"
DIRECTORY = Path("debug/score-forecast")
HISTORY = Path("config/score-forecast")
HISTORY_LIMIT = 50
STATE_SHA256 = "3bce8e0db83bba81f122a96b7b3dfc38f1fa70284ad8e020880ff8320528d8c1"
JSON_SHA256 = "cace7b341066b2262c7ac995186e062d8c5a34bd1e723ec2fad80863a368ad24"


def load_state(path=STATE):
    try:
        packed = path.read_bytes()
        if sha256(packed).hexdigest() != STATE_SHA256:
            raise ValueError
        raw = gzip.decompress(packed)
        if sha256(raw).hexdigest() != JSON_SHA256:
            raise ValueError
        return json.loads(raw)
    except (OSError, ValueError) as exc:
        raise ValueError("预测模型状态缺失或校验失败，请重新部署分数预测组件") from exc


def forecast(panel, name, state, model, source, evidence=None, directory=DIRECTORY):
    task = panel["tasks"][0]
    issue = task["issued_at"]
    if (panel["event_id"] in state["completed_event_ids"] or state["training_cutoff_at"] > issue):
        raise ValueError("模型历史包含本期活动或晚于本次预测，已停止计算")
    extra = {}
    if model in live.RESEARCH_MODELS:
        if not evidence:
            raise ValueError("研究模型缺少本次采集的来源记录")
        values, details, pending = research.predict(panel, state, model, source, evidence, directory)
        extra["research"] = details
        raw = values
    elif model == "nanami" and panel["horizon_hours"] > 72:
        raw, values = tsukushi.early_nanami(panel, state)
        extra.update(estimate_mode="early_extension", reason="Nanami 早期扩展 · 按相同活动进度估算分组误差")
    else:
        raw, values = tsukushi.predict(panel, state, model)
    rows = []
    previous = math.inf
    for item in panel["tasks"]:
        tier = item["tier"]
        latest = item["history"][-1]
        value = values[tier]
        if not math.isfinite(value) or not latest["ep"] <= value <= previous:
            raise ValueError("模型结果未通过现分或榜序校验")
        previous = value
        rows.append(dict(tier=tier, current=latest["ep"], predicted=round(value),
                         last_report_ms=latest["time"], raw_ep=raw[tier], projected_ep=value,
                         history=[[p["time"], p["ep"]] for p in item["history"]]))
    warnings = []
    if model in live.RESEARCH_MODELS:
        mode = extra["estimate_mode"] = details["mode"]
        remaining = panel["horizon_hours"]
        title = model.upper()
        if mode == "early":
            extra["reason"] = f"R301 早报 · 起报时余 {details['horizon']:.1f} 小时 · Bestdori 与 HHWX 报点已核对"
        elif mode == "early_extension":
            method = "固定参考，未应用末段修正" if model == "r261" else "双站报点核对"
            extra["reason"] = f"{title} 早期扩展 · 起报时余 {remaining:.1f} 小时 · {method}"
        elif mode == "reference_only":
            extra["reason"] = f"{title} 缺少可用的基准报点 · 仅显示固定参考，未应用研究修正"
        elif mode == "rolling":
            how = "同站曲线回算" if details["anchors"][-1]["kind"] == "replay" else "本地记录"
            extra["reason"] = (f"{title} 即时估计 · 起报时余 {remaining:.1f} 小时 · "
                               f"按余 {details['horizon']} 小时的{how}与最新报点更新")
        else:
            extra["reason"] = f"{title} · 余 {details['horizon']} 小时窗口"
            if details["replayed_hours"]:
                extra["reason"] += " · 缺少的前次基准已按同站曲线回算"
        if details.get("previous_record_unavailable"):
            warnings.append("上次记录无法使用，已按本次报点计算，原文件保持不变。")
        if pending is not None:
            try:
                research.atomic_save(*pending)
            except OSError:
                warnings.append("本站预测记录写入失败，下次预测可能无法使用此前的记录。")
    if any(issue - row["last_report_ms"] > live.HOUR for row in rows):
        warnings.append("有榜线超过 1 小时未更新，请留意各档报点时间。")
    if model in ("mashiro", "nanami") and panel["horizon_hours"] < 6:
        warnings.append("剩余不足 6 小时，按最近的 6 小时模型估计。")
    return dict(ok=True, event_id=panel["event_id"], event_name=name, event_type=task["event_type"],
                source=live.SOURCES[source], model=model, start_at=task["start_at"], issued_at=issue, end_at=task["end_at"],
                rows=rows, warnings=warnings, **extra)


def save_snapshot(directory, panel, evidence, state, result):
    # 单次诊断记录与研究模型用于跨窗口复算的原始输入分开保存。
    target = directory / f'{result["source"]}-{result["model"]}.json'
    snapshot = dict(version="tsukushi-0.3.20-ep-v1", request=panel, responses=evidence,
                    completed_event_ids=state["completed_event_ids"], training_cutoff_at=state["training_cutoff_at"],
                    fit_sha256=state["fit_sha256"], state_sha256=STATE_SHA256, result=result)
    research.atomic_save(target, snapshot)


def save_history(root, directory, result):
    """在独立目录保留可离线回看的真实查询，调试快照仍只保存最新一份。"""
    source, model = result["source"], result["model"]
    if source not in live.SOURCES.values() or model not in live.MODELS or result["ok"] is not True:
        raise ValueError("预测记录的模型或来源不合法")
    folder = root / f"{source.lower()}-{model}"

    def store(item):
        stamp, uid = item["issued_at"], item["event_id"]
        if type(stamp) is not int or type(uid) is not int or min(stamp, uid) <= 0:
            raise ValueError("预测记录的时间或活动不合法")
        target = folder / f"{stamp}-{uid}.json"
        if not target.exists():
            research.atomic_save(target, item)

    # 旧版只有最后一份诊断快照。在它被覆盖前先保留当时的数字与曲线。
    legacy = directory / f"{source}-{model}.json"
    try:
        old = json.loads(legacy.read_bytes())["result"]
        if (old["ok"] is True and old["model"] == model and old["source"] == source
                and old["issued_at"] < result["issued_at"]):
            store(old)
    except (FileNotFoundError, KeyError, ValueError, TypeError):
        pass
    store(result)
    entries = sorted((p for p in folder.iterdir() if re.fullmatch(r"[0-9]{13}-[1-9][0-9]*\.json", p.name)),
                     reverse=True)
    for expired in entries[HISTORY_LIMIT:]:
        expired.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mashiro", choices=live.MODELS)
    parser.add_argument("--source", default="bestdori", choices=live.SOURCES)
    args = parser.parse_args()
    try:
        panel, name, evidence = live.collect(args.model, args.source)
        state = load_state()
        result = forecast(panel, name, state, args.model, args.source, evidence)
        try:
            save_history(HISTORY, DIRECTORY, result)
        except (OSError, ValueError):
            result["warnings"].append("本次本地历史记录未能完整保存，仍可查看结果。")
        else:
            try:
                save_snapshot(DIRECTORY, panel, evidence, state, result)
            except OSError:
                result["warnings"].append("诊断快照写入失败，预测记录仍可回看。")
    except live.StaleTracker as exc:
        result = {"ok": False, "error": str(exc), "retry_source": True}
    except ValueError as exc:
        result = {"ok": False, "error": str(exc)}
    except (OSError, ImportError, EOFError):
        result = {"ok": False, "error": "预测组件缺失或无法读取，请重新部署后重试"}
    except (KeyError, IndexError, TypeError, AttributeError, ArithmeticError):
        result = {"ok": False, "error": "活动数据结构异常或模型输入不完整，请稍后重试或切换来源"}
    sys.stdout.buffer.write((json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
