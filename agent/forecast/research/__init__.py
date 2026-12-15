"""国服同场预测。实际请求和本次查询内的历史回算分开处理。"""

import json
import os
import tempfile
from hashlib import sha256
from pathlib import Path

from ..live import HOUR, SOURCES, TIERS, tracker_url
from .r301_early import in_early_window

VERSION = "cn-short-r261-r301-v1"
EARLY_VERSION = "cn-early-r301-v1"
SLOTS = (72, 48, 24)
TOLERANCE = 90 * 60_000


def window(end, issue):
    # 首档须同时落在短窗参考模型的有效区间内，不能将早报四舍五入为短窗。
    remaining = end - issue
    for hours in SLOTS:
        if remaining <= 72 * HOUR and abs(remaining - hours * HOUR) <= TOLERANCE:
            return hours
    return None


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode()).hexdigest()


def _validate(panel, source, evidence, *, max_age=HOUR // 2):
    first = panel["tasks"][0]
    start, end, issue = (first[k] for k in ("start_at", "end_at", "issued_at"))
    uid = panel["event_id"]
    if (
        [t["tier"] for t in panel["tasks"]] != list(TIERS)
        or any(a["history"] and b["history"] and a["history"][-1]["ep"] < b["history"][-1]["ep"]
               for a, b in zip(panel["tasks"], panel["tasks"][1:]))
        or not panel["characters"]
        or panel["horizon_hours"] != (end - issue) / HOUR
        or not start <= issue < end
    ):
        raise ValueError("研究模型的活动或四档输入不完整")
    for task in panel["tasks"]:
        tier = task["tier"]
        record = evidence[f"T{tier}"]
        expected = tracker_url(uid, tier, source)
        if (
            record["url"] != expected
            or not record["requested_at"] <= record["received_at"] <= issue
            or len(record["sha256"]) != 64
            or task["server"] != "cn"
            or task["event_id"] != uid
            or task["era"] != "voice500_1500"
            or any(task[k] != first[k] for k in ("start_at", "end_at", "issued_at", "event_type"))
        ):
            raise ValueError("研究模型的活动、榜线来源或时间不一致")
        points = task["history"]
        if (
            len(points) < 2
            or points[-1]["time"] != task["input_cutoff_at"]
            or any(p.get("isFinal") or p["ep"] < 0 or not start <= p["time"] <= p["available_at"] <= issue for p in points)
            or any(a["time"] >= b["time"] or a["ep"] > b["ep"] for a, b in zip(points, points[1:]))
        ):
            raise ValueError(f"T{tier} 前缀含结算、迟到或冲突报点")
        if issue - points[-1]["time"] > max_age:
            raise ValueError(f"T{tier} 超过 {max_age // 60_000} 分钟未更新，请等待本站补报后重试")


def _early_previous(path, identity, issue):
    try:
        saved = json.loads(path.read_bytes())
        record = saved["record"]
        if saved["sha256"] != digest(record) or record["identity"] != identity or record["issue"] > issue:
            raise ValueError
        missed = record["first_missed_at"]
        if missed is not None:
            if not (
                identity["start"] <= missed <= record["issue"] and in_early_window(identity["end"], missed)
            ):
                raise ValueError
            return missed if missed < issue else None
    except FileNotFoundError:
        pass
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError("本站 R301 早报记录的时间或内容异常，无法安全接续") from exc
    return None


def evaluate_early(panel, state, source, evidence, directory, model):
    from . import r301_early, r301_early_reference

    _validate(panel, source, evidence, max_age=3 * HOUR)
    task = panel["tasks"][0]
    uid, issue, start, end = panel["event_id"], task["issued_at"], task["start_at"], task["end_at"]
    histories = {str(t["tier"]): t["history"] for t in panel["tasks"]}
    origin = digest([panel, source, evidence])
    if model == "r261":
        # R291 的早期对照以固定参考表示 R261 的基线，未执行仅在末段校准的修正。
        references, _, proof = r301_early_reference.compute(panel, state=state)
        return {int(t): value for t, value in references["fixed"].items()}, dict(
            early=True, mode="early_extension", horizon=panel["horizon_hours"],
            input_sha256=origin, references=references, reference_proof=proof,
        ), None
    streams = panel["early_sources"]
    other = "bestdori" if source == "hhwx" else "hhwx"
    if streams.get(source) != histories or set(streams.get(other, {})) != set(histories):
        raise ValueError("R301 早报缺少同一活动的双站四档证据")
    for t, points in streams[other].items():
        response = evidence[f"{SOURCES[other]} T{t}"]
        if (
            response["url"] != tracker_url(uid, int(t), other)
            or not response["requested_at"] <= response["received_at"] <= issue
            or len(response["sha256"]) != 64
            or any(p.get("isFinal") or not start <= p["time"] <= p["available_at"] <= issue for p in points)
        ):
            raise ValueError(f"{SOURCES[other]} 对照数据的活动、时点或来源异常")
    references, raw, reference_proof = r301_early_reference.compute(panel, state=state)
    row = dict(
        q=dict(
            event_id=uid,
            issue=issue,
            start=start,
            end=end,
            horizon=panel["horizon_hours"],
            current={t: seq[-1]["ep"] for t, seq in histories.items()},
            references=references,
        ),
        histories=histories,
        source_histories=streams,
        native={"baseline": {"before_projection": raw}},
    )
    identity = dict(
        version=EARLY_VERSION,
        event=uid,
        source=source,
        start=start,
        end=end,
        fit=state["fit_sha256"],
        reference_state=r301_early_reference.STATE_SHA256,
    )
    path = directory / f"{EARLY_VERSION}-{r301_early_reference.STATE_SHA256[:12]}-{source}-{uid}.json"
    record_problem = False
    try:
        missed_at = _early_previous(path, identity, issue)
    except ValueError:
        # 旧漏报证据可增强本次判断。读到异常存档时仍检查本次双站报点，并保留存档供核对。
        missed_at, record_problem = None, True
    extension = not in_early_window(end, issue)
    board, proof = r301_early.compute_early(row, missed_at, extension=extension)
    if missed_at is None and proof["timing"]["delay"]:
        missed_at = issue
    # 仅记录曾经实际刷新时看见的漏报，不根据公开旧曲线倒推过去已知状态。
    record = dict(identity=identity, issue=issue, first_missed_at=missed_at, input_sha256=origin)
    result = dict(
        version=EARLY_VERSION,
        early=True,
        mode="early_extension" if extension else "early",
        horizon=panel["horizon_hours"],
        previous_record_unavailable=record_problem,
        input_sha256=origin,
        references=references,
        reference_proof=reference_proof,
        r301=proof,
    )
    pending = None if record_problem or extension else (path, dict(record=record, sha256=digest(record)))
    return {int(t): value for t, value in board.items()}, result, pending


def evaluate(panel, source, origin, frozen, prior, model):
    from . import core, refs, tail

    task = panel["tasks"][0]
    uid, issue, end = panel["event_id"], task["issued_at"], task["end_at"]
    h = window(end, issue)
    if h is None:
        raise ValueError("研究基准只能使用实际落在校准时段内的输入")
    histories = {str(t["tier"]): t["history"] for t in panel["tasks"]}
    native = refs.native_for(panel, frozen)
    q = dict(
        event_id=uid,
        issue=issue,
        start=task["start_at"],
        end=end,
        type=task["event_type"],
        role="1500",
        era=task["era"],
        history_ids=frozen["history_ids"],
        horizon=h,
        nearest_horizon=h,
        actual_hours=(end - issue) / HOUR,
        input_sha256=origin,
        references=refs.references(panel, frozen),
        current={t: float(seq[-1]["ep"]) for t, seq in histories.items()},
        last_observed_at={t: seq[-1]["time"] for t, seq in histories.items()},
    )
    # 本机摘要只做输入一致性检查，不具备外部签发效力。
    row = dict(
        key=f"cn/{uid}/{source}/{issue}",
        provider=source,
        providers={t: source for t in histories},
        q=q,
        histories=histories,
        source_receipt={"prediction_lock_sha256": origin},
    )
    row["core"] = core.compute(row, native, prior)
    row.update(native=native, native_factor=native["native_factor"])
    stages, tail_proof = tail.compute(row, row["core"], prior)
    proof = {}
    board = stages["R261"]
    if model == "r301":
        from . import r301

        board, proof = r301.compute(row, stages, prior)
    prior.append(dict(row=row, stages=stages, proof=proof))
    return {int(t): value for t, value in board.items()}, dict(
        version=VERSION,
        input_sha256=origin,
        references=q["references"],
        horizon=h,
        stages=row["core"]["before"] | stages,
        r261=tail_proof["outer"]["move"],
        r301=proof,
        clock=row["core"]["clock"],
        previous_issues=row["core"]["previous_issues"],
    )


def _prior(path, identity, current):
    # 兼容早期连续三次的记录。现在允许只保存真正查过的 48 或 24 小时时点。
    try:
        saved = json.loads(path.read_bytes())
        records = saved["records"]
        if (
            saved["identity"] != identity
            or len(records) > len(SLOTS)
            or saved["sha256"] != digest([identity, records])
        ):
            raise ValueError
        slots = {}
        for old in records:
            panel = old["panel"]
            t = panel["tasks"][0]
            h = window(t["end_at"], t["issued_at"])
            if (
                panel["event_id"] != identity["event"]
                or t["end_at"] != identity["end"]
                or t["start_at"] != identity["start"]
                or t["event_type"] != identity["type"]
                or h is None or (slots and h >= min(slots))
                or t["issued_at"] > current
            ):
                raise ValueError
            _validate(panel, identity["source"], old["responses"])
            slots[h] = old
        return slots
    except FileNotFoundError:
        return {}
    except (ValueError, TypeError, KeyError, IndexError, OSError) as exc:
        raise ValueError("本站前次记录损坏、版本不符或时间异常") from exc


def predict(panel, state, model, source, evidence, directory):
    from . import refs, rolling

    first = panel["tasks"][0]
    issue, end = first["issued_at"], first["end_at"]
    if end - issue > 72 * HOUR:
        return evaluate_early(panel, state, source, evidence, directory, model)
    _validate(panel, source, evidence, max_age=3 * HOUR)
    identity = dict(
        version=VERSION,
        event=panel["event_id"],
        source=source,
        start=first["start_at"],
        end=end,
        type=first["event_type"],
        fit=state["fit_sha256"],
    )
    path = directory / f"{VERSION}-{source}-{panel['event_id']}.json"
    try:
        saved = _prior(path, identity, issue)
        record_problem = False
    except ValueError:
        saved, record_problem = {}, True
    frozen = refs.production(state)
    plan = rolling.plan(panel, saved, state["training_cutoff_at"])
    if not plan:
        # 例如刚到 72 小时而本站仍未更新。保留清楚标明的本次固定参考，不把它当作校准输出。
        references = refs.references(panel, frozen)
        return {int(k): v for k, v in references["fixed"].items()}, dict(
            mode="reference_only", horizon=panel["horizon_hours"], references=references,
            previous_record_unavailable=record_problem,
        ), None

    anchors, prior = [], []
    current = dict(panel=panel, responses=evidence)
    for h, kind, request in plan:
        if kind == "replay":
            origin = digest([identity, "replay", request])
        else:
            origin = digest([identity, current if kind == "current" else saved[h]])
        values, info = evaluate(request, source, origin, frozen, prior, model)
        anchors.append(dict(horizon=h, kind=kind, as_of=request["tasks"][0]["issued_at"],
                            last_reports={str(t["tier"]): t["input_cutoff_at"] for t in request["tasks"]}))

    pending = None
    replayed = [a["horizon"] for a in anchors if a["kind"] == "replay"]
    info.update(anchors=anchors, replayed_hours=replayed, previous_record_unavailable=record_problem,
                current_input_sha256=digest([identity, current]))
    if kind == "current":
        info["mode"] = "window_replay" if replayed else "window"
        if not record_problem:
            # 共用的只是同站实际取得的输入。回算出的历史基准永远不进入跨次记录。
            saved[h] = current
            records = [saved[slot] for slot in SLOTS if slot in saved]
            pending = path, dict(identity=identity, records=records, sha256=digest([identity, records]))
    else:
        info.update(mode="rolling", anchor_values={str(t): value for t, value in values.items()})
        values, info["remaining_growth"] = rolling.project(panel, request, values, frozen)
    return values, info, pending


def atomic_save(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(document, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, delete_on_close=False) as file:
        temp = Path(file.name)
    try:
        temp.write_text(data, encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
