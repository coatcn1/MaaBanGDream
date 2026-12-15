from __future__ import annotations

import json
from urllib.parse import parse_qs, urlsplit

import pytest

from agent import score_forecast as api
from agent.forecast import live
from agent.forecast.live import HOUR, TIERS

START, END = 1796360400000, 1797087599000
ISSUE = 1796558298882
CURRENT = dict(zip(TIERS, (1254843, 935520, 807662, 706374)))


def cn(value):
    return [None, None, None, value]


def fixture_data(issue=ISSUE):
    meta = dict(eventType="live_try", startAt=cn(str(START)), endAt=cn(str(END)),
                eventName=cn("Hello Smile♡万能便利屋★"))
    rewards = [dict(rewardType="voice_stamp", rewardId=1, fromRank=1, toRank=500),
               dict(rewardType="voice_stamp", rewardId=1, fromRank=501, toRank=1500),
               dict(rewardType="voice_stamp", rewardId=2, fromRank=1, toRank=500)]
    return {
        "calendar": {"331": meta},
        "detail": dict(meta, rankingRewards=cn(rewards)),
        "stamps": {"1": {"imageName": cn("stamp_001")}, "2": {"imageName": cn("stamp_bilibili1")}},
        **{tier: {"result": True, "cutoffs": [{"time": issue - 2 * HOUR, "ep": ep // 2},
                                              {"time": issue - HOUR // 4, "ep": ep}]}
           for tier, ep in CURRENT.items()},
    }


def collect(data, model="mashiro", source="bestdori", issue=ISSUE):
    def fetch(url):
        parts = urlsplit(url)
        if parts.path.endswith("all.5.json"):
            key = "calendar"
        elif "stamps" in parts.path:
            key = "stamps"
        elif "tracker" in parts.path:
            assert parts.hostname == ("bestdori.com" if source == "bestdori" else "hhwx.org")
            key = int(parse_qs(parts.query)["tier"][0])
        else:
            key = "detail"
        result = data[key]
        if key == "detail" and source == "hhwx":
            result = {"success": True, "data": result}
        return result, {"url": url}

    return live.collect(model, source, fetch, lambda: issue)


def test_cn331_mashiro_frozen_terminal_and_atomic_receipt(tmp_path):
    state = api.load_state()
    for source in live.SOURCES:
        panel, name, evidence = collect(fixture_data(), source=source)
        result = api.forecast(panel, name, state, "mashiro", source)
        assert [row["predicted"] for row in result["rows"]] == [5303427, 3450897, 3450897, 2622401]
        assert result["rows"][2]["raw_ep"] > result["rows"][2]["projected_ep"]
        assert result["event_name"] == "Hello Smile♡万能便利屋★"
        api.save_snapshot(tmp_path, panel, evidence, state, result)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["Bestdori-mashiro.json", "HHWX-mashiro.json"]
    saved = json.loads((tmp_path / "HHWX-mashiro.json").read_text(encoding="utf-8"))
    assert all("hhwx.org" in saved["responses"][f"T{t}"]["url"] for t in TIERS)


@pytest.mark.parametrize("model", live.BASE_MODELS)
def test_short_window_with_packaged_state(model):
    issue = END - 24 * HOUR
    panel, name, _ = collect(fixture_data(issue), model, issue=issue)
    result = api.forecast(panel, name, api.load_state(), model, "bestdori")
    rows = result["rows"]
    assert result["model"] == model
    assert all(row["predicted"] >= row["current"] for row in rows)
    assert all(a["predicted"] >= b["predicted"] for a, b in zip(rows, rows[1:]))


def test_nanami_early_explicit_topology_extension():
    panel, name, evidence = collect(fixture_data(), "nanami")
    state = api.load_state()
    result = api.forecast(panel, name, state, "nanami", "bestdori", evidence)
    assert result["model"] == "nanami" and result["estimate_mode"] == "early_extension"
    assert "扩展" in result["reason"] and "分组" in result["reason"]
    base = api.forecast(panel, name, state, "mashiro", "bestdori", evidence)
    assert result["rows"] != base["rows"]
    assert all(r["predicted"] >= r["current"] for r in result["rows"])


def test_history_retains_multiple_results_per_model_source_and_imports_legacy(tmp_path):
    state = api.load_state()
    directory = tmp_path / "debug"
    history = tmp_path / "history"
    panel, name, evidence = collect(fixture_data())
    old = api.forecast(panel, name, state, "mashiro", "bestdori")
    api.save_snapshot(directory, panel, evidence, state, old)
    latest = dict(old, issued_at=ISSUE + 1000)
    api.save_history(history, directory, latest)
    api.save_history(history, directory, latest)
    folder = history / "bestdori-mashiro"
    assert len(list(folder.iterdir())) == 2
    assert json.loads((folder / f"{ISSUE}-331.json").read_bytes()) == old
    assert json.loads((folder / f"{ISSUE+1000}-331.json").read_bytes()) == latest
    api.save_history(history, directory, dict(latest, model="rui", source="HHWX"))
    assert len(list((history / "hhwx-rui").iterdir())) == 1
    (folder / "notes.json").write_text("not ours", encoding="utf-8")
    for n in range(2, 54):
        api.save_history(history, directory, dict(latest, issued_at=ISSUE + n * 1000))
    assert len(list(folder.glob("*-331.json"))) == 50
    assert not (folder / f"{ISSUE}-331.json").exists()
    assert (folder / "notes.json").read_text(encoding="utf-8") == "not ours"
    assert not list(folder.glob("*.tmp"))


def test_only_stale_selected_station_offers_a_retry():
    data = fixture_data()
    data[500]["cutoffs"] = [{"time": ISSUE - n * HOUR, "ep": 1} for n in (5, 4)]
    with pytest.raises(live.StaleTracker, match="T500"):
        collect(data)
    with pytest.raises(ValueError) as error:
        collect(fixture_data(), issue=START + HOUR)
    assert not isinstance(error.value, live.StaleTracker)


def test_calendar_and_crossing_cutoff():
    data = fixture_data()
    assert live.active_event(data["calendar"], START)[0] == 331
    for now in (START - 1, END):
        with pytest.raises(ValueError, match="没有进行"):
            live.active_event(data["calendar"], now)
    data["calendar"]["332"] = data["calendar"]["331"]
    with pytest.raises(ValueError, match="重叠"):
        collect(data)


@pytest.mark.parametrize("mutation,reason", [
    (lambda d: d[500].update(result=False), "T500"),
    (lambda d: d[1500].update(cutoffs=[]), "T1500"),
    (lambda d: d["detail"].update(eventType="different"), "不一致"),
    (lambda d: d["detail"].update(rankingRewards=cn([])), "1500"),
    (lambda d: d["stamps"].pop("1"), "未知"),
    (lambda d: d["detail"]["rankingRewards"][3][1].update(fromRank=502), "不连续"),
    (lambda d: d["detail"]["rankingRewards"][3][1].update(toRank=1000), "1500"),
    (lambda d: d["stamps"]["2"].update(imageName=cn("stamp_222")), "1500"),
    (lambda d: d[2000]["cutoffs"][-1].update(ep=9999999), "排名顺序"),
    (lambda d: d[1000]["cutoffs"][-1].update(isFinal=True), "结算"),
])
def test_invalid_input_cannot_create_forecast(mutation, reason):
    data = fixture_data()
    mutation(data)
    with pytest.raises(ValueError, match=reason):
        collect(data)


def test_visibility_revisions_and_order():
    rows = [None, {"time": ISSUE - 2, "ep": 2}, {"time": ISSUE - 3, "ep": 1},
            {"time": ISSUE - 2, "ep": 2, "available_at": ISSUE},
            {"time": ISSUE - 1, "ep": 0, "available_at": ISSUE + 1},
            {"time": END + 1, "ep": 20, "isFinal": True}, {"time": START - 1, "ep": 0}]
    data = dict(result=True, cutoffs=rows)
    def read():
        return live.history(data, 500, START, END, ISSUE)
    assert [p["ep"] for p in read()] == [1, 2]
    assert read()[-1]["available_at"] == ISSUE - 2
    rows.append({"time": ISSUE - 2, "ep": 3})
    with pytest.raises(ValueError, match="冲突"):
        read()
    rows[-1] = {"time": ISSUE, "ep": 0}
    with pytest.raises(ValueError, match="倒退"):
        read()
    for bad in (-1, float("inf"), float("nan"), True, 1.5):
        rows[-1]["ep"] = bad
        with pytest.raises(ValueError):
            read()


def test_frozen_state_integrity_and_no_leakage(tmp_path):
    broken = tmp_path / "state.json.gz"
    broken.write_bytes(b"broken")
    with pytest.raises(ValueError, match="校验"):
        api.load_state(broken)
    panel, name, _ = collect(fixture_data())
    state = api.load_state()
    for override in ({"completed_event_ids": [331]}, {"training_cutoff_at": ISSUE + 1}):
        with pytest.raises(ValueError, match="历史"):
            api.forecast(panel, name, state | override, "mashiro", "bestdori")


def test_refresh_crossing_the_end_rejects_newly_available_results():
    data = fixture_data()
    times = iter([END - 1, END])

    def fetch(url):
        if "all.5" in url:
            return data["calendar"], {}
        return {}, {}

    with pytest.raises(ValueError, match="结束"):
        live.collect("mashiro", "bestdori", fetch, lambda: next(times))


def test_stale_source_and_early_event_fail_explicitly():
    data = fixture_data()
    data[1000]["cutoffs"] = [{"time": ISSUE - n * HOUR, "ep": 1} for n in (5, 4)]
    with pytest.raises(ValueError, match="T1000.*3 小时"):
        collect(data)
    with pytest.raises(ValueError, match="开场未满"):
        collect(fixture_data(), issue=START + HOUR)


def test_single_station_failure_does_not_fetch_another_tracker():
    requests = []

    def fetch(url):
        requests.append(url)
        if "all.5" in url:
            return fixture_data()["calendar"], {}
        if "tier=1500" in url:
            raise ValueError("来源暂时不可用")
        return {}, {}

    with pytest.raises(ValueError, match="T1500.*来源暂时不可用"):
        live.collect("mashiro", "hhwx", fetch, lambda: ISSUE)
    trackers = [url for url in requests if "tracker" in url]
    assert len(trackers) == 4 and all("hhwx.org" in url for url in trackers)
