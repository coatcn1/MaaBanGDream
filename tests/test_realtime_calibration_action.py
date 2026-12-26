import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import agent.realtime.calibration_action as calibration_action_module
from agent.realtime.calibration_action import (
    CalibrationRunner,
    RealtimeCalibration,
    _activate_accepted_profile,
    _warm_start_offset,
    calibration_round_plan,
    latest_result_report_since,
    result_report_snapshot,
)
from agent.realtime.profile_store import RealtimeProfileStore


def record(song, *, hit=100, miss=0, fast=0, slow=0, survived=True):
    return {"song_id": song, "perfect": hit, "great": 0, "good": 0, "bad": 0,
            "miss": miss, "fast": fast, "slow": slow, "survived": survived,
            "completed": True, "confidence": 1.0}


def feedback_round(phase=-75, initial=0):
    effect = dict(run_id="round", owner="feedback", state="applied", feedback_source="ordinary-single-tap",
                  owner_cumulative_phase_ms=phase, cumulative_phase_ms=phase, delta_ms=-30,
                  first_affected_action_token=9, first_affected_chunk_sequence=2)
    feedback = dict(enabled=True, ordinary_single_tap_enabled=True, last_applied_effect=effect,
                    phase_status=dict(run_id="round", state="rejected", cumulative_phase_ms=phase, delta_ms=15))
    timing = dict(sample_columns=["action_token", "chunk_sequence", "actual_engine_s"], samples=[[9, 2, 5.1]])
    return dict(record("song-A", slow=80), engine_mode="native", mode="calibration-rehearsal",
                initial_timing_offset_ms=initial, timing_offset_ms=initial, run_id="round",
                native=dict(life_feedback=feedback, frozen_timing_offset_ms=initial, execution_timing=timing))


@pytest.mark.parametrize("initial,phase,expected", [(0, -75, 75), (10, -30, 40), (50, 45, 5),
                                                     (20, 0, 20), (220, -45, 250), (-230, 45, -250)])
def test_executed_rehearsal_phase_replaces_whole_song_estimate(initial, phase, expected):
    data = feedback_round(phase, initial)
    for _ in range(2):
        assert calibration_action_module.rehearsal_suggestion(
            data, calibration_action_module.result_from_mapping(data), initial) == expected
        assert data["calibration_offset_source"] == "executed-phase"
        assert data["suggested_timing_offset_ms"] == expected


@pytest.mark.parametrize("sign", [-1, 1])
def test_failed_rehearsal_rejects_strongly_contradicted_phase_without_adding_it(sign):
    data = feedback_round(45 * sign, initial=7)
    data.update(survived=False, perfect=182, great=126, good=125, bad=81, miss=258,
                fast=57 if sign > 0 else 275, slow=275 if sign > 0 else 57)
    result = calibration_action_module.result_from_mapping(data)
    for _ in range(2):
        assert calibration_action_module.rehearsal_suggestion(data, result, 7) == 7 + 16 * sign
        assert data["calibration_offset_source"] == "result-phase-conflict"
        assert data["calibration_phase_ms"] == 45 * sign


@pytest.mark.parametrize("survived,miss,fast,slow", [
    (True, 258, 57, 275), (False, 9, 57, 275), (False, 258, 10, 42),
    (False, 258, 115, 217), (False, 258, 275, 57),
])
def test_mixed_result_is_not_a_second_correction(survived, miss, fast, slow):
    data = feedback_round(45)
    data.update(survived=survived, perfect=440-miss, great=332, miss=miss, fast=fast, slow=slow)
    assert calibration_action_module.rehearsal_suggestion(
        data, calibration_action_module.result_from_mapping(data), 0) == -45
    assert data["calibration_offset_source"] == "executed-phase"


def test_no_applied_request_uses_whole_song_estimate():
    data = feedback_round(0)
    data["native"]["life_feedback"]["last_applied_effect"] = None
    assert calibration_action_module.rehearsal_suggestion(
        data, calibration_action_module.result_from_mapping(data), 0) == 48
    assert data["calibration_offset_source"] == "result"


@pytest.mark.parametrize("fault", ["wrong-run", "foreign", "unexecuted", "mixed", "stale", "missing"])
def test_bad_feedback_evidence_cannot_reuse_whole_song_estimate(fault):
    data = feedback_round()
    feedback = data["native"]["life_feedback"]
    if fault == "wrong-run":
        data["run_id"] = "other"
    elif fault == "foreign":
        feedback["last_applied_effect"]["owner"] = "game-clock"
    elif fault == "unexecuted":
        data["native"]["execution_timing"]["samples"][0][1] = 3
    elif fault == "mixed":
        feedback["phase_status"]["cumulative_phase_ms"] = 0
    elif fault == "stale":
        data["native"]["frozen_timing_offset_ms"] = 10
    else:
        feedback["last_applied_effect"] = None
    with pytest.raises(ValueError, match="微调证据"):
        calibration_action_module.rehearsal_suggestion(
            data, calibration_action_module.result_from_mapping(data), 0)


@pytest.mark.parametrize("fault", ["none", "unexecuted", "formal-enabled"])
def test_native_calibration_validates_frozen_net_offset_once(tmp_path, monkeypatch, fault):
    from agent.realtime.live_session import reset_live_run

    reset_live_run(mode="calibration", difficulty="Expert")
    calls = []
    def run_task(entry, override):
        params = next(node["custom_action_param"] for node in override.values()
                      if "calibration_report" in node.get("custom_action_param", {}))
        calls.append((params["run_mode"], params["timing_offset_ms"]))
        if len(calls) == 1:
            data = feedback_round()
            if fault == "unexecuted":
                data["native"]["execution_timing"]["samples"] = []
        else:
            data = dict(record("song-A", fast=80), engine_mode="native", mode="calibration-formal",
                        native=dict(life_feedback=dict(enabled=fault == "formal-enabled")))
        path = Path(params["calibration_report"])
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        return SimpleNamespace(status=SimpleNamespace(succeeded=True))
    job = SimpleNamespace(wait=lambda: SimpleNamespace(get=lambda: object()))
    controller = SimpleNamespace(post_screencap=lambda: job)
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=False, controller=controller), run_task=run_task)
    monkeypatch.setattr(calibration_action_module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(calibration_action_module, "calibration_difficulty", lambda: "Expert")
    monkeypatch.setattr(calibration_action_module, "calibration_song_mode", lambda: "current")
    monkeypatch.setattr(calibration_action_module, "calibration_resume_mode", lambda: "auto")
    monkeypatch.setattr(calibration_action_module, "frame_resolution", lambda image: (1280, 720))
    monkeypatch.setattr(RealtimeProfileStore, "runtime_options", lambda self: {
        "calibration_note_speeds": {"Expert": 5.0}, "native_realtime_enabled": True,
        "native_life_feedback_enabled": True, "play_failure_retry_count": 0})
    assert RealtimeCalibration().run(context, SimpleNamespace(custom_action_param="{}")) is True
    assert calls == [("calibration-rehearsal", 0)] + (
        [] if fault == "unexecuted" else [("calibration-formal", 75)])
    session = json.loads(next((tmp_path / "profiles/calibration-sessions").glob("*.json")).read_text(encoding="utf-8"))
    assert session["status"] == ("accepted" if fault == "none" else "paused")
    assert session["current_offset_ms"] == (0 if fault == "unexecuted" else 75)


def test_warm_start_prefers_pinned_accepted_profile(tmp_path):
    store = RealtimeProfileStore(tmp_path / "profiles")
    created = store.write({
        "created_at": "2026-09-04T01:00:00",
        "difficulty": "Expert",
        "accepted": True,
        "accepted_at": "2026-09-04T01:05:00",
        "environment": {
            "resolution": [1280, 720],
            "dpi": 240,
            "game_fps": 60,
            "render_quality": "standard",
            "note_speed": 5.0,
            "note_skin_type": 1,
            "tap_effect": 4,
            "judgement_assist_effect": False,
        },
        "settings": {"timing_offset_ms": 66},
        "rehearsals": [],
        "formal_attempts": [],
    })
    store.pin("Expert", created.name)
    assert _warm_start_offset(store, "Expert", 0) == 66


def test_warm_start_falls_back_when_no_accepted_profile(tmp_path):
    store = RealtimeProfileStore(tmp_path / "profiles")
    assert _warm_start_offset(store, "Expert", 3) == 3


def test_accepted_calibration_profile_replaces_the_old_pin(tmp_path):
    store = RealtimeProfileStore(tmp_path / "profiles")
    base = {
        "created_at": "2026-09-11T14:00:00",
        "difficulty": "Expert",
        "accepted": True,
        "accepted_at": "2026-09-11T14:05:00",
        "environment": {
            "resolution": [1280, 720],
            "dpi": 240,
            "game_fps": 60,
            "render_quality": "standard",
            "note_speed": 5.0,
            "note_skin_type": 1,
            "tap_effect": 4,
            "judgement_assist_effect": False,
            "engine": "native",
        },
        "settings": {"timing_offset_ms": 48},
        "rehearsals": [],
        "formal_attempts": [],
    }
    old = store.write(base)
    current = store.write({
        **base,
        "created_at": "2026-09-11T14:10:00",
        "settings": {"timing_offset_ms": 60},
    })
    store.pin("Expert", old.name)

    activated = _activate_accepted_profile(
        store,
        {"status": "accepted", "candidate_profile": current.name},
        "Expert",
    )

    assert activated == current.name
    assert store.pinned_profile("Expert") == current.name


def test_calibration_round_plan_never_falls_back_to_prepare():
    report = Path("screencap/calibration-round-test.json")
    play_params, override = calibration_round_plan(
        difficulty="Normal",
        note_speed=3.5,
        calibration_debug=True,
        diagnostic_trace=True,
        formal=False,
        play_node="RealtimeLivePlayNormal",
        offset=-13,
        report_path=report,
    )
    assert override["RealtimeLiveFreeLive"]["next"] == [
        "RealtimeLiveSongSelectMarker"
    ]
    assert override["RealtimeLiveSongSelectMarker"]["next"] == [
        "RealtimeLiveDifficulty"
    ]
    assert "RandomSongSelect" not in json.dumps(override, ensure_ascii=False)
    assert "RealtimeLivePrepare" not in str(override)
    assert play_params["run_mode"] == "calibration-rehearsal"
    assert play_params["rehearsal_mode"] is True
    assert play_params["calibration_report"] == str(report)
    assert play_params["diagnostic_trace"] is True


def test_calibration_round_plan_forces_formal_mode_gate():
    report = Path("screencap/calibration-round-test.json")
    _, override = calibration_round_plan(
        difficulty="Normal",
        note_speed=3.5,
        calibration_debug=True,
        formal=True,
        play_node="RealtimeLivePlayNormal",
        offset=-13,
        report_path=report,
    )
    assert override["RealtimeLiveFormalModeGate"]["next"] == [
        "RealtimeLiveRehearsalToFormal",
        "RealtimeLiveFormalReady",
    ]


def test_special_calibration_does_not_fallback_to_expert():
    _, override = calibration_round_plan(
        difficulty="Special",
        note_speed=5.0,
        calibration_debug=False,
        formal=False,
        play_node="RealtimeLivePlaySpecial",
        offset=0,
        report_path=Path("screencap/calibration-round-test.json"),
    )

    difficulty_params = override["RealtimeLiveDifficulty"][
        "custom_action_param"
    ]
    assert difficulty_params["difficulty"] == "Special"
    assert "fallback_difficulties" not in difficulty_params


def test_calibration_round_plan_random_preserves_filter_and_excludes_used_songs():
    _, override = calibration_round_plan(
        difficulty="Hard",
        note_speed=5.0,
        calibration_debug=False,
        formal=False,
        play_node="RealtimeLivePlayHard",
        offset=0,
        report_path=Path("screencap/calibration-round-test.json"),
        song_mode="random",
        excluded_song_ids=["song-a", "song-b"],
    )
    assert override["RealtimeLiveSongSelectMarker"]["next"] == [
        "RealtimeLiveRandomSong",
    ]
    params = override["RealtimeLiveRandomSong"]["custom_action_param"]
    assert params["preserve_filter"] is True
    assert params["excluded_song_ids"] == ["song-a", "song-b"]


def test_calibration_accepts_repeated_song_rehearsals_then_formal():
    records = iter([record("A", slow=20), record("A"), record("A"), record("A")])
    calls = []

    def run_round(formal, offset):
        calls.append((formal, offset))
        return next(records)

    offset, rehearsals, formal = CalibrationRunner(run_round).run()
    assert len(rehearsals) == 3
    assert all(item["song_id"] == "A" for item in rehearsals)
    assert formal["song_id"] == "A"
    assert formal["passed"] is True
    assert offset == 12
    assert [formal for formal, _ in calls] == [False, False, False, True]


def test_low_score_rehearsal_still_counts_and_adjusts_offset():
    records = iter([
        record("bad", hit=60, miss=40, slow=20),
        record("A"), record("B"), record("D"),
    ])
    offset, rehearsals, formal = CalibrationRunner(lambda *_: next(records)).run()
    assert [item["song_id"] for item in rehearsals] == ["bad", "A", "B"]
    assert rehearsals[0]["passed"] is True
    assert offset == 12
    assert formal["passed"]


def test_next_round_starts_from_the_live_adjusted_offset():
    records = iter([
        {**record("A"), "timing_offset_ms": 30},
        record("B"),
        record("C"),
        record("D"),
    ])
    calls = []

    def run_round(formal, offset):
        calls.append((formal, offset))
        return next(records)

    offset, _, _ = CalibrationRunner(run_round).run()

    assert calls[0] == (False, 0)
    assert calls[1] == (False, 15)
    assert offset == 15


def test_three_low_score_rehearsals_still_reach_single_formal():
    calls = []
    records = iter([
        record("A", hit=60, miss=40),
        record("B", hit=60, miss=40),
        record("C", hit=60, miss=40),
        record("D"),
    ])

    def run_round(formal, offset):
        calls.append(formal)
        return next(records)

    _, rehearsals, formal = CalibrationRunner(run_round).run()
    assert len(rehearsals) == 3
    assert formal["passed"] is True
    assert calls == [False, False, False, True]


def test_formal_failure_returns_unaccepted_candidate():
    records = iter([record("A"), record("B"), record("C"), record("D", hit=70, miss=30)])
    _, _, formal = CalibrationRunner(lambda *_: next(records)).run()
    assert formal["passed"] is False


def test_invalid_rehearsal_retries_within_configured_budget():
    calls = []
    records = iter([
        {"valid": False, "completed": False},
        record("A"),
        record("B"),
        record("C"),
        record("D"),
    ])

    def run_round(formal, offset):
        calls.append((formal, offset))
        return next(records)

    offset, rehearsals, formal = CalibrationRunner(
        run_round,
        max_attempts=2,
    ).run()

    assert len(rehearsals) == 3
    assert formal["passed"] is True
    assert calls[:2] == [(False, 0), (False, 0)]


def test_invalid_formal_retries_within_configured_budget():
    records = iter([
        record("A"),
        record("B"), record("C"),
        {"valid": False, "completed": False, "song_id": "invalid-formal"},
        record("E"),
    ])
    calls = []

    def run_round(formal, offset):
        calls.append(formal)
        return next(records)

    _, _, formal = CalibrationRunner(run_round, max_attempts=2).run()
    assert formal["passed"] is True
    assert calls == [False, False, False, True, True]


def test_unknown_song_identity_still_counts_when_result_is_valid():
    missing_identity = record("discarded")
    missing_identity.pop("song_id")
    records = iter([
        record("unknown"), missing_identity, record(None), record("A"),
    ])

    _, rehearsals, formal = CalibrationRunner(lambda *_: next(records)).run()

    assert len(rehearsals) == 3
    assert formal["song_id"] == "A"


def test_calibration_reuses_the_result_json_already_saved_by_the_play_action(tmp_path):
    before = result_report_snapshot(tmp_path)
    result = record("ignored")
    result.pop("song_id")
    result.pop("survived")
    path = tmp_path / "realtime-result-1.json"
    path.write_text(json.dumps(result), encoding="utf-8")

    loaded = latest_result_report_since(tmp_path, before, "song-A")

    assert loaded["song_id"] == "song-A"
    assert loaded["survived"] is True
    assert loaded["perfect"] == 100


def test_calibration_report_selection_is_not_broken_by_filesystem_clock_skew(tmp_path):
    before = result_report_snapshot(tmp_path)
    path = tmp_path / "realtime-result-clock-skew.json"
    path.write_text(json.dumps({
        "perfect": 90, "great": 5, "good": 0, "bad": 0, "miss": 0,
        "fast": 2, "slow": 3, "confidence": 1.0,
    }), encoding="utf-8")
    os.utime(path, (1, 1))

    loaded = latest_result_report_since(tmp_path, before, "song-clock-skew")

    assert loaded["song_id"] == "song-clock-skew"
    assert loaded["perfect"] == 90


def test_user_stop_is_neutral_success_for_calibration(monkeypatch):
    action = RealtimeCalibration()

    def stopped(*_args, **_kwargs):
        raise InterruptedError("校准已停止")

    monkeypatch.setattr(action, "_run", stopped)
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=True))
    argv = SimpleNamespace(custom_action_param="{}")

    assert action.run(context, argv) is True


def test_user_stop_after_nested_round_is_neutral_before_result_lookup(
    monkeypatch, capsys, tmp_path,
):
    class Job:
        def wait(self):
            return self

        def get(self):
            return object()

    controller = SimpleNamespace(post_screencap=lambda: Job())
    context = SimpleNamespace(
        tasker=SimpleNamespace(stopping=False, controller=controller),
    )

    def run_task(*_args, **_kwargs):
        context.tasker.stopping = True
        return SimpleNamespace(status=SimpleNamespace(succeeded=True))

    context.run_task = run_task
    monkeypatch.setattr(
        calibration_action_module, "calibration_difficulty", lambda: "Expert",
    )
    monkeypatch.setattr(calibration_action_module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(calibration_action_module, "debug_enabled", lambda: False)
    monkeypatch.setattr(calibration_action_module, "calibration_song_mode", lambda: "current")
    monkeypatch.setattr(calibration_action_module, "calibration_resume_mode", lambda: "auto")
    monkeypatch.setattr(calibration_action_module, "frame_resolution", lambda _image: (1280, 720))
    monkeypatch.setattr(
        calibration_action_module, "result_report_snapshot", lambda _root: set(),
    )
    argv = SimpleNamespace(custom_action_param="{}")

    assert RealtimeCalibration().run(context, argv) is True
    output = capsys.readouterr().out
    assert "RealtimeCalibration stopped=true" in output
    assert "RealtimeCalibration failed=" not in output


@pytest.mark.parametrize("survived", [True, False])
def test_completed_calibration_result_error_pauses_neutrally_after_budget_without_accepting_profile(monkeypatch, tmp_path, capsys, survived):
    class Job:
        def wait(self):
            return self
        def get(self):
            return object()
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=False, controller=SimpleNamespace(post_screencap=lambda: Job())))
    calls = []
    def run_task(*args):
        calls.append(args)
        if len(calls) > 1:
            context.tasker.stopping = True
        else:
            session = json.loads(next((tmp_path / "profiles/calibration-sessions").glob("*.json")).read_text(encoding="utf-8"))
            Path(session["attempts"][-1]["report_path"]).parent.mkdir(parents=True, exist_ok=True)
            Path(session["attempts"][-1]["report_path"]).write_text(json.dumps({
                "valid": False, "completed": True, "survived": survived,
                "song_id": "song-A", "technical_reason": "PGGBM digits unstable",
            }), encoding="utf-8")
        return SimpleNamespace(status=SimpleNamespace(succeeded=True))
    context.run_task = run_task
    monkeypatch.setattr(calibration_action_module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(calibration_action_module, "calibration_difficulty", lambda: "Expert")
    monkeypatch.setattr(calibration_action_module, "calibration_song_mode", lambda: "current")
    monkeypatch.setattr(calibration_action_module, "calibration_resume_mode", lambda: "auto")
    monkeypatch.setattr(calibration_action_module, "frame_resolution", lambda image: (1280, 720))
    monkeypatch.setattr(RealtimeProfileStore, "runtime_options", lambda self: {
        "calibration_note_speeds": {"Expert": 5.0}, "play_failure_retry_count": 0,
    })
    assert RealtimeCalibration().run(context, SimpleNamespace(custom_action_param="{}")) is True
    assert len(calls) == 1
    output = capsys.readouterr().out
    assert "pending_stage=" in output and "校准已暂停" in output
    profiles = list((tmp_path / "profiles").glob("*.json"))
    assert all(json.loads(path.read_text(encoding="utf-8")).get("accepted") is not True for path in profiles)


@pytest.mark.parametrize("fault", ["finish-save", "begin-save", "candidate", "candidate-read", "pin", "post-play-report", "identity-save"])
def test_completed_calibration_persistence_error_is_neutral_without_replay(monkeypatch, tmp_path, fault):
    from agent.realtime.calibration_session import CalibrationSessionStore
    from agent.realtime.live_session import reset_live_run, update_live_run
    class Job:
        def wait(self): return self
        def get(self): return object()
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=False, controller=SimpleNamespace(post_screencap=lambda: Job())))
    plays = []
    reset_live_run(mode="calibration", difficulty="Expert")
    if fault == "identity-save":
        update_live_run(song_id="song-A")
    def run_task(*args):
        plays.append(args)
        play_params = next(node["custom_action_param"] for node in args[1].values()
                           if "calibration_report" in node.get("custom_action_param", {}))
        report_path = Path(play_params["calibration_report"])
        report_path.parent.mkdir(parents=True, exist_ok=True)
        reset_live_run(mode="calibration", difficulty="Expert")
        update_live_run(play_completed=True)
        if fault == "post-play-report":
            raise OSError("callback-report")
        report_path.write_text(json.dumps(record("song-B" if fault == "identity-save" else "song-A")), encoding="utf-8")
        return SimpleNamespace(status=SimpleNamespace(succeeded=True))
    context.run_task = run_task
    monkeypatch.setattr(calibration_action_module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(calibration_action_module, "calibration_difficulty", lambda: "Expert")
    monkeypatch.setattr(calibration_action_module, "calibration_song_mode", lambda: "current")
    monkeypatch.setattr(calibration_action_module, "calibration_resume_mode", lambda: "auto")
    monkeypatch.setattr(calibration_action_module, "frame_resolution", lambda image: (1280, 720))
    monkeypatch.setattr(RealtimeProfileStore, "runtime_options", lambda self: {
        "calibration_note_speeds": {"Expert": 5.0}, "play_failure_retry_count": 3})
    original_save = CalibrationSessionStore._save
    def failing_save(self, session):
        status = session.get("attempts", [{}])[-1].get("status") if session.get("attempts") else None
        if (fault == "finish-save" and status == "completed") or (fault == "begin-save" and status == "running") or (fault == "identity-save" and status == "technical-failure"):
            raise PermissionError("finish-save")
        return original_save(self, session)
    if fault in {"finish-save", "begin-save", "identity-save"}:
        monkeypatch.setattr(CalibrationSessionStore, "_save", failing_save)
    elif fault == "candidate":
        monkeypatch.setattr(CalibrationSessionStore, "_update_candidate", lambda *args: (_ for _ in ()).throw(OSError("candidate")))
    elif fault == "candidate-read":
        original_read = Path.read_text
        def fail_candidate(path, *args, **kwargs):
            if path.name.startswith("expert-"):
                raise PermissionError("candidate-read")
            return original_read(path, *args, **kwargs)
        monkeypatch.setattr(Path, "read_text", fail_candidate)
    elif fault == "pin":
        monkeypatch.setattr(RealtimeProfileStore, "pin", lambda *args: (_ for _ in ()).throw(OSError("pin")))
    assert RealtimeCalibration().run(context, SimpleNamespace(custom_action_param="{}")) is (fault != "identity-save")
    assert len(plays) == (1 if fault in {"post-play-report", "identity-save"} else 2)
    if fault in {"candidate", "candidate-read", "identity-save"}:
        assert not (tmp_path / "profiles" / "profile-selection.json").exists()
