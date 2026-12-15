"""使用合成曲线检查随包模型及跨进程存档，不读取研究工程或线上榜线。"""

import json
from urllib.parse import parse_qs, urlsplit

import pytest

from agent import score_forecast as api
from agent.forecast import live, research
from agent.forecast.live import HOUR, TIERS

START, END = 1796360400000, 1797087599000


def sample(h, source="bestdori", model="r261"):
    issue = END - round(h * HOUR)
    meta = dict(eventType="live_try", startAt=[None] * 3 + [START], endAt=[None] * 3 + [END])

    def fetch(url):
        if "/events/all.5.json" in url:
            data = {"331": meta}
        elif "/archives/" in url:
            data = {}
        elif "stamps" in url:
            data = {"1": {"imageName": [None] * 3 + ["stamp_001"]}}
        elif "tracker" in url:
            parts = urlsplit(url)
            query = parse_qs(parts.query)
            tier = int(query["tier"][0])
            if query["server"][0] == "0":
                return {"result": False}, dict(url=url, requested_at=issue, received_at=issue, sha256="0" * 64)
            slope = dict(zip(TIERS + live.DEEP_TIERS, (30000, 23000, 22500, 17000, 7000, 3000, 1000)))[tier]
            if parts.hostname == "hhwx.org" and model == "r301" and research.in_early_window(END, issue):
                slope += 500
            data = dict(
                result=True,
                cutoffs=[
                    dict(time=t, ep=int(slope * (t - START) / HOUR))
                    for t in range(START + HOUR // 4, issue, HOUR // 4)
                ],
            )
        else:
            reward = dict(rewardType="voice_stamp", rewardId=1, fromRank=1, toRank=1500)
            data = dict(
                meta,
                rankingRewards=[None] * 3 + [[reward]],
                characters=[{"characterId": i} for i in range(11, 16)],
            )
            if source == "hhwx":
                data = dict(success=True, data=data)
        return data, dict(url=url, requested_at=issue - 50, received_at=issue, sha256=research.digest(data))

    return live.collect(model, source, fetch, lambda: issue)


def run(path, h, model="r261", source="bestdori"):
    panel, name, evidence = sample(h, source, model)
    return api.forecast(panel, name, api.load_state(), model, source, evidence, path)


def test_packaged_chain_can_switch_models_without_mixing_sources(tmp_path):
    first = run(tmp_path, 71.75)
    assert first["model"] == "r261"
    assert [v["predicted"] for v in first["rows"]] == [6923442, 5221559, 5220812, 3592015]
    second = run(tmp_path, 48.25, "r301")
    assert second["research"]["previous_issues"] == [first["issued_at"]]
    last = run(tmp_path, 24.25)
    final = run(tmp_path, 24.25, "r301")
    assert last["rows"][1]["predicted"] == 5083044
    assert [v["predicted"] for v in final["rows"]] == [6933301, 5138349, 5083044, 3670571]
    assert final["research"]["previous_issues"] == [first["issued_at"], second["issued_at"]]
    assert final["research"]["r301"]["r280"]["trigger"]
    assert final["model"] == "r301"
    json.dumps(final, allow_nan=False)
    (path,) = tmp_path.glob("*.json")
    doc = json.loads(path.read_bytes())
    assert len(doc["records"]) == 3 and "result" not in doc["records"][0]
    doc["records"][0]["panel"]["tasks"][0]["history"][-1]["ep"] += 1
    path.write_text(json.dumps(doc), encoding="utf-8")
    recovered = run(tmp_path, 24.25)
    assert recovered["research"]["replayed_hours"] == [72, 48]
    assert any("记录" in warning for warning in recovered["warnings"])
    assert json.loads(path.read_bytes()) == doc


@pytest.mark.parametrize("model", live.RESEARCH_MODELS)
def test_windows_only_determine_calibration_not_availability(model):
    for h in [168.51, 95.49, 73, 72.01, 70.49, 50, 36, 22.49]:
        assert sample(h, model=model)[0]["horizon_hours"] == pytest.approx(h)
    for h, expected in [(72, 72), (70.5, 72), (49.5, 48), (46.5, 48), (25.5, 24), (22.5, 24)]:
        assert research.window(END, END - h * HOUR) == expected


@pytest.mark.parametrize("model,source,h,slots", [
    ("r301", "hhwx", 33.3, [72, 48]),
    ("r261", "bestdori", 33.3, [72, 48]),
    ("r301", "bestdori", 66, [72]),
    ("r301", "bestdori", 0.15, [72, 48, 24]),
])
def test_rolling_replays_only_past_slots_uses_current_reports(tmp_path, model, source, h, slots):
    panel, name, ev = sample(h, source, model)
    if h == 33.3:
        # 让 1500 档在基准后放缓，给末点变动留出空间，避免被 1000 档的榜序上限截断。
        for point in panel["tasks"][2]["history"]:
            point["ep"] -= max(0, round((point["time"] - (END - 48 * HOUR)) / HOUR * 8000))
    state = api.load_state()
    result = api.forecast(panel, name, state, model, source, ev, tmp_path)
    assert result["estimate_mode"] == "rolling" and "即时估计" in result["reason"]
    assert result["model"] == model and result["source"] == live.SOURCES[source]
    info = result["research"]
    assert info["replayed_hours"] == slots and all(x["as_of"] <= result["issued_at"] for x in info["anchors"])
    assert info["anchors"][-1]["as_of"] == END - slots[-1] * HOUR
    assert not list(tmp_path.iterdir())
    row = result["rows"][2]
    assert row["last_report_ms"] == panel["tasks"][2]["input_cutoff_at"]
    assert row["history"][-1] == [row["last_report_ms"], row["current"]]
    assert row["predicted"] >= row["current"]
    assert all(a["predicted"] >= b["predicted"] for a, b in zip(result["rows"], result["rows"][1:]))
    stages = info["r301"]["stages"] if model == "r301" else info["stages"]
    assert stages[model.upper()]["1500"] == pytest.approx(info["anchor_values"]["1500"])
    if h == 33.3 and model == "r301":
        panel["tasks"][2]["history"][-1]["ep"] += 12000
        updated = api.forecast(panel, name, state, model, source, ev, tmp_path)
        assert updated["rows"][2]["predicted"] == row["predicted"] + 12000
        assert updated["research"]["anchor_values"] == info["anchor_values"]
    json.dumps(result, allow_nan=False)


def test_missed_slots_are_replayed_not_saved_as_historical_requests(tmp_path):
    run(tmp_path, 71.75)
    result = run(tmp_path, 48, "r301", "hhwx")
    assert result["research"]["replayed_hours"] == [72]
    assert "回算" in result["reason"]
    path = next(tmp_path.glob("*-hhwx-331.json"))
    saved = json.loads(path.read_bytes())
    assert [i["panel"]["horizon_hours"] for i in saved["records"]] == [48]
    newer = run(tmp_path, 33.3, "r301", "hhwx")
    assert newer["research"]["replayed_hours"] == [72]
    assert newer["research"]["anchors"][-1]["kind"] == "saved"
    assert json.loads(path.read_bytes()) == saved
    later = run(tmp_path, 24, "r261", "hhwx")
    assert later["research"]["replayed_hours"] == [72]
    assert later["research"]["previous_issues"] == [END - 72 * HOUR, END - 48 * HOUR]


def test_replay_filters_by_availability_and_does_not_backdate_late_reports(tmp_path):
    panel, name, evidence = sample(33.3, "bestdori", "r301")
    for task in panel["tasks"]:
        before = [p for p in task["history"] if p["time"] < END - 48 * HOUR]
        before[-1]["available_at"] = task["issued_at"]
        if task["tier"] == 1500:
            expected = before[-2]["time"]
    result = api.forecast(panel, name, api.load_state(), "r301", "bestdori", evidence, tmp_path)
    last = result["research"]["anchors"][-1]
    assert last["as_of"] == END - 48 * HOUR
    assert last["last_reports"]["1500"] == expected


@pytest.mark.parametrize("h,model", [(84, "r301"), (180, "r301"), (144, "r261")])
def test_early_extensions_clearly_labeled(tmp_path, h, model):
    result = run(tmp_path, h, model)
    assert result["estimate_mode"] == "early_extension" and "扩展" in result["reason"]
    assert result["model"] == model
    assert all(r["predicted"] >= r["current"] for r in result["rows"])
    assert not list(tmp_path.glob("cn-short*"))
    if model == "r301":
        assert not result["research"]["r301"]["week"]


@pytest.mark.parametrize("h,source", [(144, "bestdori"), (132.25, "hhwx")])
def test_r301_early_uses_both_stations_but_returns_one_real_time_series(tmp_path, h, source):
    result = run(tmp_path, h, "r301", source)
    assert result["model"] == "r301" and result["research"]["early"]
    assert result["research"]["horizon"] == h
    assert result["source"] == live.SOURCES[source]
    assert result["reason"].startswith(f"R301 早报 · 起报时余 {h:.1f} 小时")
    assert result["start_at"] == START and result["end_at"] == END
    assert not result["research"]["r301"]["week"]
    for row in result["rows"]:
        assert row["history"][-1] == [row["last_report_ms"], row["current"]]
        assert row["history"][0][0] == START + HOUR // 4
        assert row["predicted"] >= row["current"]
        assert row["last_report_ms"] <= result["issued_at"]
    assert all(a["predicted"] >= b["predicted"] for a, b in zip(result["rows"], result["rows"][1:]))
    panel, name, evidence = sample(h, source, "r301")
    other = "hhwx" if source == "bestdori" else "bestdori"
    assert panel["early_sources"][other]["1500"][-1]["ep"] != result["rows"][2]["current"]
    last = panel["early_sources"][other]["1500"][-1]
    last["available_at"] = END
    with pytest.raises(ValueError, match="对照数据.*异常"):
        api.forecast(panel, name, api.load_state(), "r301", source, evidence, tmp_path)
    (saved,) = tmp_path.glob("cn-early-*.json")
    saved.write_text("invalid", encoding="utf8")
    recovered = run(tmp_path, h - 1, "r301", source)
    assert recovered["research"]["previous_record_unavailable"]
    assert any("按本次报点计算" in message for message in recovered["warnings"])
    assert saved.read_text(encoding="utf8") == "invalid"


def test_current_source_and_visibility_are_checked_before_evaluation(tmp_path):
    panel, name, evidence = sample(72, "hhwx")
    state = api.load_state()
    with pytest.raises(ValueError, match="来源"):
        api.forecast(panel, name, state, "r301", "bestdori", evidence, tmp_path)
    last = panel["tasks"][0]["history"][-1]
    last["available_at"] = END
    with pytest.raises(ValueError, match="迟到"):
        api.forecast(panel, name, state, "r301", "hhwx", evidence, tmp_path)
    last["available_at"] = last["time"]
    del panel["tasks"][0]["history"][-2:]
    panel["tasks"][0]["input_cutoff_at"] = panel["tasks"][0]["history"][-1]["time"]
    stale = api.forecast(panel, name, state, "r301", "hhwx", evidence, tmp_path)
    assert stale["estimate_mode"] == "reference_only"
    assert "固定参考" in stale["reason"]
    assert not list(tmp_path.iterdir())


def test_research_asset_and_fit_checks(monkeypatch):
    from agent.forecast.research import refs

    state = api.load_state()
    state["fit"]["kaori_ratios"] = {}
    with pytest.raises(ValueError, match="摘要|不符"):
        refs.production(state)
    monkeypatch.setattr(refs.Path, "read_bytes", lambda _: b"corrupt")
    with pytest.raises(ValueError, match="摘要"):
        refs.production(state)
