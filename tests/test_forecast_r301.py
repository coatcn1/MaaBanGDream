import copy
import json

import pytest

from agent.forecast.research import r301
from agent.forecast.research.r301_adjacent import HOUR, frame, previous
from agent.forecast.research.r301_early import early_price


def row(h=72):
    end = 1000 * HOUR
    issue = end - h * HOUR
    histories = {
        t: [
            {"time": issue - 48 * HOUR, "ep": v * 0.5},
            {"time": issue - 24 * HOUR, "ep": v * 0.7},
            {"time": issue - HOUR // 4, "ep": v},
        ]
        for t, v in zip(("500", "1000", "1500", "2000"), (100.0, 80.0, 60.0, 40.0))
    }
    return {
        "q": {
            "event_id": 999,
            "issue": issue,
            "start": issue - 49 * HOUR,
            "end": end,
            "current": {t: seq[-1]["ep"] for t, seq in histories.items()},
            "role": "1500",
            "history_ids": [1, 2, 3],
            "horizon": h,
            "type": "normal",
            "input_sha256": "test",
            "last_observed_at": {t: seq[-1]["time"] for t, seq in histories.items()},
        },
        "histories": histories,
        "providers": {t: "bestdori" for t in histories},
    }


def test_r280_uses_only_members_known_before_start_and_ties():
    r = row()
    samples = [
        {
            "id": i,
            "start": 1,
            "end": 2,
            "known": 3,
            "nominal": 72,
            "current": {"1000": 20, "1500": 10},
            "label": {"1000": 30, "1500": 25},
        }
        for i in (1, 2, 3, 999)
    ]
    base = {"500": 200.0, "1000": 150.0, "1500": 150.0, "2000": 90.0}
    out, proof = r301.middle(r, base, samples)
    assert out["1000"] == 160 and proof["trigger"]
    assert [p["id"] for p in proof["pool"]] == [1, 2, 3]
    samples[2]["known"] = r["q"]["start"]
    assert r301.middle(r, base, samples)[0] == base
    base["1000"] = 151
    assert r301.middle(r, base, samples)[0] == base


def test_previous_visible_and_fill_prioritizes_before():
    seq = [{"time": 100, "ep": 1, "available_at": 100}, {"time": 110, "ep": 2, "available_at": 1000}]
    assert previous(seq, 105, 500, "fill") == [seq[0]]
    assert previous(seq, 105, 500, "bounds") is None


def test_frame_rejects_cross_source_and_async():
    r = row()
    r["providers"]["1000"] = "hhwx"
    assert frame(r, [], "fill")[1] == "mixed_providers"
    r["providers"]["1000"] = "bestdori"
    r["histories"]["1000"][-1]["time"] -= 20_000
    r["q"]["last_observed_at"]["1000"] -= 20_000
    assert frame(r, [], "fill")[1] == "current_async"


def test_exact_tail_interpolates_causally():
    seq = [
        {"time": 0, "ep": 0},
        {"time": 2 * HOUR, "ep": 10},
        {"time": 4 * HOUR, "ep": 30},
        {"time": 7 * HOUR, "ep": 100},
    ]
    exact = r301.rates(seq, "exact")
    assert exact["rates"] == pytest.approx([70 / 3, 70 / 3, 95 / 6])
    assert r301.rates(seq, "baseline")["rates"][0] == pytest.approx(70 / 3)


def test_early_fails_without_two_source_evidence():
    with pytest.raises(ValueError, match="双站四档"):
        early_price(row(168))
    with pytest.raises(ValueError, match="96 至 168"):
        early_price(row(92))


def test_weekly_step_uses_real_last_score_increment():
    r = row(168)
    for seq in r["histories"].values():
        seq[0]["time"] -= HOUR
    r["source_histories"] = {name: copy.deepcopy(r["histories"]) for name in ("bestdori", "hhwx")}
    r["q"]["references"] = {
        name: {"500": 300.0, "1000": 200.0, "1500": 150.0, "2000": 100.0}
        for name in ("fixed", "default", "original")
    }
    r["native"] = {"baseline": {"before_projection": {"1500": 160.0}}}
    b, proof = early_price(r)
    assert proof["week"] and not proof["trigger"] and b["1500"] == 150.0
    r["histories"]["1500"][-2]["ep"] = 59.9
    b, proof = early_price(r)
    assert proof["trigger"] and b["1500"] == 160.0
    json.dumps(proof, allow_nan=False)


def test_calibration_is_not_a_target_price_lookup():
    samples = r301.calibration()
    assert len(samples) == 45
    first = min(samples, key=lambda p: p["start"])
    r = row()
    r["q"].update(event_id=first["id"], start=first["start"], history_ids=[p["id"] for p in samples])
    assert r301._known(r, samples) == []
    assert not any("boards" in s or "R301" in s for s in samples)


def test_r301_cross_uses_previous_baseline_and_requires_both_ranges(monkeypatch):
    r = row(24)
    r["q"]["references"] = {"fixed": {"500": 300.0, "1000": 200.0, "1500": 155.0, "2000": 100.0}}
    base = {"500": 300.0, "1000": 200.0, "1500": 150.0, "2000": 100.0}
    old = copy.deepcopy(r)
    old["q"].update(issue=r["q"]["issue"] - 24 * HOUR, horizon=48, input_sha256="prior")
    # 上一笔已改价的 R301 不参与反转判断；上一笔 R299 才是基准。
    prior = [{"row": old, "proof": {"fixed": 140.0, "stages": {"R299": base, "R301": base | {"1500": 130.0}}}}]
    ranges = {tag: {"ids": [1, 2, 3], "status": "ok", "real": [156.0, 170.0]} for tag in ("ff", "bounds")}
    monkeypatch.setattr(r301, "support", lambda *args: copy.deepcopy(ranges))
    out, proof = r301.finalize(r, base, prior, [])
    assert proof["trigger"] and out["1500"] == 155.0
    ranges["bounds"]["real"] = [154.0, 170.0]
    assert r301.finalize(r, base, prior, [])[0] == base
    ranges["bounds"]["real"] = [156.0, 170.0]
    old["providers"]["1000"] = "hhwx"
    assert r301.finalize(r, base, prior, [])[0] == base


def test_main_entry_does_not_advertise_unvalidated_early_model():
    with pytest.raises(ValueError, match="双站早报入口"):
        r301.compute(row(168), {}, [])


def test_early_r301_applies_missed_report_rule_at_144_hours():
    r = row(144)
    r["providers"] = {t: "hhwx" for t in r["histories"]}
    r["source_histories"] = {name: copy.deepcopy(r["histories"]) for name in ("bestdori", "hhwx")}
    r["q"]["references"] = {
        "fixed": {"500": 300.0, "1000": 200.0, "1500": 150.0, "2000": 100.0},
        "default": {"500": 310.0, "1000": 200.0, "1500": 150.0, "2000": 100.0},
        "original": {"500": 320.0, "1000": 230.0, "1500": 160.0, "2000": 120.0},
    }
    r["native"] = {"baseline": {"before_projection": {"1500": 220.0}}}
    assert early_price(r)[0] == r["q"]["references"]["fixed"]
    for seq in r["source_histories"]["bestdori"].values():
        seq[-1]["time"] -= HOUR // 2
    value, evidence = early_price(r)
    assert evidence["timing"]["delay"] and evidence["lift"] and not evidence["week"]
    assert value == {"500": 300.0, "1000": 230.0, "1500": 220.0, "2000": 120.0}
    r["source_histories"]["bestdori"] = copy.deepcopy(r["source_histories"]["hhwx"])
    prior = r["q"]["issue"] - HOUR
    assert early_price(r, prior)[0] == value
    assert early_price(r, r["q"]["issue"] + HOUR)[0] == r["q"]["references"]["fixed"]
