"""按本次刷新冻结国服公开数据，禁止跨站拼档或读入未来报点。"""

from __future__ import annotations

import json
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from http.client import HTTPException
from urllib.request import Request, urlopen

from .tsukushi import HOUR, TIERS

BESTDORI = "https://bestdori.com/api"
HHWX = "https://hhwx.org/api/bandori"
SOURCES = {"bestdori": "Bestdori", "hhwx": "HHWX"}
BASE_MODELS = ("mashiro", "rui", "nanami")
RESEARCH_MODELS = ("r261", "r301")
MODELS = BASE_MODELS + RESEARCH_MODELS
DEEP_TIERS = (5000, 10000, 20000)


class StaleTracker(ValueError):
    """只有所选站点的真实榜线过期才建议换站，不能借重试跳过数据校验。"""


def now_ms():
    return time.time_ns() // 1_000_000


def download(url):
    request = Request(url, headers={"User-Agent": "MaaBanGDream/ScoreForecast", "Accept": "application/json"})
    for attempt in range(2):
        started = now_ms()
        try:
            with urlopen(request, timeout=8) as response:
                data = response.read(4_194_305)
            received = now_ms()
            if len(data) > 4_194_304:
                raise ValueError("公开接口响应超过大小限制")
            payload = json.loads(data)
            if not isinstance(payload, dict):
                raise ValueError("公开接口返回格式异常")
            return payload, {"url": url, "requested_at": started, "received_at": received,
                             "sha256": sha256(data).hexdigest()}
        except (OSError, HTTPException, ValueError) as exc:
            if attempt:
                raise ValueError("无法获取公开数据，请检查网络或稍后重试") from exc


def number(value):
    if type(value) is int or (isinstance(value, str) and value.isascii() and value.isdecimal()):
        return int(value)
    raise ValueError("数据中存在无效的整数")


def cn(obj, field):
    values = obj.get(field)
    return values[3] if isinstance(values, list) and len(values) > 3 else None


def active_event(calendar, now):
    active = []
    for key, meta in calendar.items():
        if not isinstance(meta, dict) or not cn(meta, "startAt") or not cn(meta, "endAt"):
            continue
        start, end = number(cn(meta, "startAt")), number(cn(meta, "endAt"))
        if start <= now < end:
            active.append((number(key), start, end, meta["eventType"]))
    if not active:
        raise ValueError("当前没有进行中的国服活动，请在活动期间刷新")
    if len(active) != 1:
        raise ValueError("国服赛历存在多场重叠活动，暂时无法确定榜线")
    return active[0]


def verify_rewards(detail, stamps, event_id):
    ranges = defaultdict(list)
    for item in cn(detail, "rankingRewards") or []:
        if number(item.get("eventId", event_id)) != event_id:
            raise ValueError("奖励表与当前活动不一致")
        if item["rewardType"] == "voice_stamp":
            ranges[str(number(item["rewardId"]))].append((number(item["fromRank"]), number(item["toRank"])))
    ordinary = []
    for key, segments in ranges.items():
        name = cn(stamps.get(key, {}), "imageName") or ""
        limit = 0
        for first, last in sorted(segments):
            if not 1 <= first <= limit + 1 or last < first:
                raise ValueError("语音奖励的排名区间不连续，无法确认奖励制度")
            limit = max(limit, last)
        if re.fullmatch(r"stamp_[0-9]+", name):
            ordinary.append((name, limit))
        elif not name.startswith("stamp_bilibili"):
            raise ValueError("语音表情身份未知，无法确认奖励制度")
    if len(ordinary) != 1 or ordinary[0][1] != 1500:
        raise ValueError("仅支持可确认普通语音奖励截至前 1500 名的国服活动")
    return ordinary[0][0]


def history(payload, tier, start, end, issue, *, allow_stale=False):
    label = f"T{tier}"
    if payload.get("result") is not True or not isinstance(payload.get("cutoffs"), list):
        raise ValueError(f"{label} 榜线不可用，请稍后刷新或切换来源")
    points = {}
    for row in payload["cutoffs"]:
        if not row:
            continue
        stamp = number(row["time"])
        available = max(stamp, number(row.get("available_at", stamp)))
        if not start <= stamp < end or available > issue:
            continue
        if row.get("isFinal"):
            raise ValueError(f"{label} 已返回结算数据，请重新核对活动时间")
        ep = number(row["ep"])
        if ep < 0:
            raise ValueError(f"{label} 出现负分")
        old = points.get(stamp)
        if old and old["ep"] != ep:
            raise ValueError(f"{label} 同一时刻报点冲突，请切换来源")
        # 重复报点保留最早可见时间，避免 Rui 回放时提前看到晚到的数据。
        if not old or available < old["available_at"]:
            points[stamp] = {"time": stamp, "ep": ep, "available_at": available}
    rows = [points[key] for key in sorted(points)]
    if len(rows) < 2:
        raise ValueError(f"{label} 有效报点不足，请稍后刷新或切换来源")
    if any(a["ep"] > b["ep"] for a, b in zip(rows, rows[1:])):
        raise ValueError(f"{label} 赛中积分倒退，请切换来源")
    if not allow_stale and issue - rows[-1]["time"] > 3 * HOUR:
        raise StaleTracker(f"{label} 已超过 3 小时未更新，请切换来源")
    return rows


def tracker_url(event_id, tier, source, server=3):
    base = BESTDORI if source == "bestdori" else HHWX
    return f"{base}/tracker/data?server={server}&event={event_id}&tier={tier}&type=event"


def _japan_context(event_id, detail, payload, archives, issue):
    from .tsukushi.points import normalize_points

    try:
        start, end, aggregate = (number(detail[k][0]) for k in ("startAt", "endAt", "aggregateEndAt"))
        if not start < end <= aggregate or end >= issue or payload.get("result") is not True:
            return None
        points = [
            p for p in normalize_points(payload["cutoffs"])
            if max(p["time"], p.get("available_at", p["time"])) <= issue
        ]
        archive = archives.get(str(event_id), {}).get("cutoff", [])
        archived = archive[0].get("1000") if archive and isinstance(archive[0], dict) and aggregate <= issue else None
        before = [p for p in points if start <= p["time"] <= end]
        after = [p for p in points if end <= p["time"] <= aggregate]
        later = [p for p in points if p["time"] >= aggregate]
        if len({p["ep"] for p in after}) > 1:
            return None
        if archived is not None:
            final, known, quality = number(archived), aggregate, "archive_final"
            if after and after[0]["ep"] != final:
                return None
        elif after or (later and len({p["ep"] for p in later}) == 1):
            p = (after or later)[0]
            final, known = p["ep"], max(p["time"], p.get("available_at", p["time"]))
            quality = "post_end_final" if after else "post_aggregate_observation"
        else:
            return None
        if len(before) < 2 or not 0 < final >= before[-1]["ep"]:
            return None
        return dict(event_id=event_id, start_at=start, end_at=end, available_at=known, final=final,
                    level=final/((end-start)/HOUR), event_type=detail["eventType"], label_quality=quality)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None


def collect(model, source, fetch=download, clock=now_ms):
    if source not in SOURCES or model not in MODELS:
        raise ValueError("未知模型或榜线来源")
    try:
        calendar, receipt = fetch(f"{BESTDORI}/events/all.5.json")
    except ValueError as exc:
        raise ValueError(f"Bestdori 赛历读取失败。{exc}") from exc
    now = clock()
    event_id, start, end, kind = active_event(calendar, now)
    early = model in RESEARCH_MODELS and end - now > 72 * HOUR
    urls = {
        "活动详情": (f"{BESTDORI}/events/{event_id}.json" if source == "bestdori"
                 else f"{HHWX}/master/events/{event_id}"),
        "奖励表情": f"{BESTDORI}/stamps/all.2.json",
        **{f"T{t}": tracker_url(event_id, t, source) for t in TIERS},
    }
    other = "hhwx" if source == "bestdori" else "bestdori"
    optional = {}
    if early:
        if model == "r301":
            urls.update({f"{SOURCES[other]} T{t}": tracker_url(event_id, t, other) for t in TIERS})
        optional.update({f"T{t}": tracker_url(event_id, t, source) for t in DEEP_TIERS})
        optional.update({"日服 T1000": tracker_url(event_id, 1000, "bestdori", server=0),
                         "日服归档": f"{BESTDORI}/archives/all.5.json"})
    data, evidence = {}, {"赛历": receipt}
    with ThreadPoolExecutor(max_workers=12 if early else 6) as pool:
        jobs = {key: pool.submit(fetch, url) for key, url in (urls | optional).items()}
        for key, job in jobs.items():
            try:
                data[key], evidence[key] = job.result()
            except ValueError as exc:
                if key in optional:
                    continue
                raise ValueError(f"{key}读取失败。{exc}") from exc
    # 所有响应接收完成后才冻结同一时刻，结算边界不能沿用发起请求的时间。
    issue = clock()
    if not start <= issue < end:
        raise ValueError("活动已结束或本机时间发生变化，请重新刷新")
    if issue < start + 3 * HOUR:
        raise ValueError("活动开场未满 3 小时，请稍后刷新")
    remaining = (end - issue) / HOUR
    detail = data["活动详情"]
    if source == "hhwx":
        if detail.get("success") is not True:
            raise ValueError("HHWX 未返回有效活动详情")
        detail = detail["data"]
    if (number(detail.get("eventId", event_id)) != event_id or detail.get("eventType") != kind
            or number(cn(detail, "startAt")) != start or number(cn(detail, "endAt")) != end):
        raise ValueError("活动详情与国服赛历不一致，请稍后重试")
    stamp = verify_rewards(detail, data["奖励表情"], event_id)

    def task(tier, points):
        return dict(server="cn", event_id=event_id, event_type=kind, era="voice500_1500",
                    start_at=start, end_at=end, issued_at=issue, horizon_hours=remaining,
                    tier=tier, input_cutoff_at=points[-1]["time"], history=points,
                    case_id=f"cn:{event_id}:{tier}:{issue}")

    tasks = [task(t, history(data[f"T{t}"], t, start, end, issue)) for t in TIERS]
    if any(a["history"][-1]["ep"] < b["history"][-1]["ep"] for a, b in zip(tasks, tasks[1:])):
        raise ValueError("四档最新分数的排名顺序异常，请稍后刷新或切换来源")
    panel = dict(event_id=event_id, tasks=tasks, horizon_hours=remaining, japan=[])
    if model in RESEARCH_MODELS:
        cast = detail.get("characters")
        if not isinstance(cast, list) or not cast:
            raise ValueError("活动详情缺少加成角色，无法计算研究模型的参考分数线")
        panel["characters"] = sorted({number(item["characterId"]) for item in cast})
    if early and remaining > 72 and model == "r301":
        # 比较站只提供时间证据。预测和曲线始终使用用户选择的同一套四档。
        comparison = {}
        for t in TIERS:
            try:
                comparison[str(t)] = history(data[f"{SOURCES[other]} T{t}"], t, start, end, issue, allow_stale=True)
            except ValueError as exc:
                raise ValueError(f"{SOURCES[other]} 的早报对照数据异常。{exc}") from exc
        panel["early_sources"] = {source: {str(t["tier"]): t["history"] for t in tasks}, other: comparison}
    if early and remaining > 72:
        panel["deep_tasks"] = []
        for t in DEEP_TIERS:
            try:
                panel["deep_tasks"].append(task(t, history(data.get(f"T{t}", {}), t, start, end, issue)))
            except ValueError:
                pass
        actor = re.fullmatch(r"stamp_(\d{3})\d{3}", stamp)
        candidate = int(actor[1]) if actor else None
        panel["voice_actor"] = candidate if candidate in panel["characters"] else None
        panel["japan_context"] = _japan_context(
            event_id, detail, data.get("日服 T1000", {}), data.get("日服归档", {}), issue
        )
    return panel, cn(detail, "eventName") or f"活动 {event_id}", evidence
