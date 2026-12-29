from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from agent.realtime import runtime_flags
from agent.realtime.profile_store import EnvironmentSignature, RuntimeSettings
from agent.realtime.task_opening_offset import (
    TaskOpeningOffsetState, extract_opening_evidence, opening_trial_enabled, task_opening_binding,
)


def native_report(run_id="one", *, offset=108, delta=45, retry=False, late=False, subsequent=None):
    anchor = 100.0
    requests = [dict(event="requested", sequence=1, owner="feedback", observed_s=102.0,
                     delta_ms=delta, rapid_action_tokens=[1, 2, 3],
                     rapid_frames=[11, 22, 33], rapid_grades=["GREAT"] * 3)]
    samples = [[i, i, (i - 1) * .8, anchor + (i - 1) * .8,
                anchor + (i - 1) * .8 + .001, .001, anchor + (i - 1) * .8 + .002]
               for i in (1, 2, 3)]
    sequence, observed, actual = 1, 102.0, 103.0
    if retry:
        requests.append(dict(event="expired", sequence=1, observed_s=102.0))
        observed, actual, sequence = (118.0, 120.0, 2) if late else (108.0, 108.5, 2)
        requests.append(dict(event="requested", sequence=2, owner="feedback", observed_s=observed,
                             delta_ms=delta, rapid_action_tokens=[4, 5, 6],
                             rapid_frames=[44, 55, 66], rapid_grades=["GREAT"] * 3))
        samples.extend([[i, i, t - anchor, t, t + .001, .001, t + .002]
                        for i, t in zip((4, 5, 6), (observed - 2, observed - 1, observed - .3))])
    requests.append(dict(event="effect-published", sequence=sequence, owner="feedback",
                         observed_s=observed, delta_ms=delta,
                         first_affected_action_token=9, first_affected_chunk_sequence=9,
                         first_adjusted_due_s=actual - .001))
    samples.extend([[9, 9, actual - anchor, actual - .001, actual, 1., actual + .001],
                    [100, 100, 80., 180., 180.001, 1., 180.002]])
    if subsequent is not None:
        requests.append(dict(event="requested", sequence=3, owner="feedback", observed_s=subsequent,
                             delta_ms=30, rapid_action_tokens=[80, 81, 82],
                             rapid_frames=[80, 81, 82], rapid_grades=["BAD"] * 3))
    return dict(run_id=run_id, frozen_timing_offset_ms=offset, first_action_anchor_s=anchor,
                absolute_drift_valid=True, clock_uncertainty_ms=.7, clock_mapping_failure=None,
                life_feedback=dict(enabled=True, phase_events=requests),
                execution_timing=dict(sample_columns=["action_token", "chunk_sequence", "elapsed_s",
                    "planned_engine_s", "actual_engine_s", "signed_drift_ms", "received_engine_s"],
                    samples=samples))


def vote(state, run_id, *, binding="same-task-device-settings", original=108, **report_kwargs):
    start = state.begin(run_id=run_id, binding=binding, original_offset_ms=original)
    report = native_report(run_id, offset=start.effective_offset_ms, **report_kwargs)
    return start, state.observe(start, report, completed=True)


def trained_state():
    state = TaskOpeningOffsetState()
    vote(state, "one")
    vote(state, "two", retry=True, subsequent=172.)
    return state


def test_two_openings_use_original_minus_executed_first_step():
    state = TaskOpeningOffsetState()
    _, first = vote(state, "one")
    _, second = vote(state, "two", retry=True, subsequent=172.)
    assert first["next_offset_ms"] == 108
    assert second["next_offset_ms"] == 63
    assert second["basis_run_ids"] == ["one", "two"]
    assert second["evidence"]["delta_ms"] == 45
    assert second["profile_written"] is False
    assert state.begin(run_id="three", binding="same-task-device-settings", original_offset_ms=108).effective_offset_ms == 63


@pytest.mark.parametrize("change,reason", [
    (lambda n: n.update(run_id="other"), "run-identity-mismatch"),
    (lambda n: n.update(clock_uncertainty_ms=2.), "execution-clock-untrusted"),
    (lambda n: n["life_feedback"].update(disabled_reason="observer-failed"), "feedback-disabled"),
    (lambda n: n["execution_timing"]["samples"].pop(3), "first-effect-execution-unproven"),
    (lambda n: n["life_feedback"]["phase_events"][0].update(rapid_action_tokens=[1, 1, 3]), "rapid-evidence-reused-or-invalid"),
    (lambda n: n["life_feedback"]["phase_events"][0].update(rapid_frames=[11, 11, 33]), "rapid-evidence-reused-or-invalid"),
    (lambda n: n["life_feedback"]["phase_events"][0].update(rapid_grades=["direction-only"] * 3), "rapid-evidence-reused-or-invalid"),
    (lambda n: n["execution_timing"]["samples"][1].__setitem__(3, 100.), "rapid-inputs-not-independent"),
    (lambda n: n["execution_timing"]["samples"][1].__setitem__(6, 103.), "rapid-input-execution-unproven"),
    (lambda n: n["life_feedback"]["phase_events"][1].update(owner="visual"), "effect-request-mismatch"),
])
def test_report_requires_record_ownership_and_independent_execution(change, reason):
    report = native_report()
    change(report)
    assert extract_opening_evidence(report, run_id="one")["reason"] == reason


def test_short_opening_retry_is_allowed_but_twenty_second_effect_is_rejected():
    assert extract_opening_evidence(native_report(retry=True), run_id="one")["eligible"]
    assert not extract_opening_evidence(native_report(retry=True, late=True), run_id="one")["eligible"]


def test_later_phase_jump_does_not_become_opening_candidate():
    assert extract_opening_evidence(native_report(retry=True, subsequent=172.), run_id="one")["delta_ms"] == 45
    assert extract_opening_evidence(native_report(retry=True, subsequent=122.5), run_id="one")["reason"] == "opening-not-stable"


def test_retry_requires_expiration_and_disjoint_votes():
    report = native_report(retry=True)
    report["life_feedback"]["phase_events"].pop(1)
    assert extract_opening_evidence(report, run_id="one")["reason"] == "opening-request-not-expired"
    report = native_report(retry=True)
    report["life_feedback"]["phase_events"][2]["rapid_action_tokens"][0] = 1
    assert extract_opening_evidence(report, run_id="one")["reason"] == "rapid-evidence-reused-or-invalid"


def test_stable_start_is_held_without_reapplying_old_correction():
    state = trained_state()
    for run_id in ("three", "four", "five"):
        start = state.begin(run_id=run_id, binding="same-task-device-settings", original_offset_ms=108)
        report = native_report(run_id, offset=63)
        report["life_feedback"]["phase_events"] = []
        result = state.observe(start, report, completed=True)
        assert start.effective_offset_ms == result["next_offset_ms"] == 63
        assert result["next_shift_ms"] == 45


def test_inherited_start_never_learns_another_same_direction_step():
    state = trained_state()
    for run_id in ("three", "four"):
        start, result = vote(state, run_id)
        assert start.effective_offset_ms == result["next_offset_ms"] == 63


def test_early_reverse_clears_candidate_even_before_effect_execution():
    state = trained_state()
    start = state.begin(run_id="three", binding="same-task-device-settings", original_offset_ms=108)
    report = native_report("three", offset=63, delta=-45)
    report["life_feedback"]["phase_events"] = report["life_feedback"]["phase_events"][:1]
    assert state.observe(start, report, completed=True)["reason"] == "early-reversal"
    assert state.begin(run_id="four", binding="same-task-device-settings", original_offset_ms=108).effective_offset_ms == 108


@pytest.mark.parametrize("completed,stopped", [(False, False), (True, True)])
def test_failure_and_stop_clear_state(completed, stopped):
    state = trained_state()
    start = state.begin(run_id="three", binding="same-task-device-settings", original_offset_ms=108)
    state.observe(start, native_report("three", offset=63), completed=completed, stopped=stopped)
    assert state.begin(run_id="four", binding="same-task-device-settings", original_offset_ms=108).effective_offset_ms == 108


def test_duplicate_report_cannot_supply_second_vote():
    state = TaskOpeningOffsetState()
    start = state.begin(run_id="one", binding="same", original_offset_ms=108)
    report = native_report()
    state.observe(start, report, completed=True)
    assert state.observe(start, report, completed=True)["reason"] == "duplicate-or-stale-report"
    assert state.begin(run_id="two", binding="same", original_offset_ms=108).effective_offset_ms == 108


@pytest.mark.parametrize("binding,enabled", [(None, True), ("new-device", True), ("same-task-device-settings", False)])
def test_binding_change_or_disabled_trial_clear_candidate(binding, enabled):
    start = trained_state().begin(run_id="three", binding=binding, original_offset_ms=108, enabled=enabled)
    assert start.effective_offset_ms == 108


def test_missing_previous_outcome_clears_candidate():
    state = trained_state()
    assert state.begin(run_id="three", binding="same-task-device-settings", original_offset_ms=108).effective_offset_ms == 63
    assert state.begin(run_id="four", binding="same-task-device-settings", original_offset_ms=108).effective_offset_ms == 108


@pytest.mark.parametrize("report", [None, [], {"run_id": "different"}, {"run_id": "three", "frozen_timing_offset_ms": 108}])
def test_bad_or_old_report_cannot_masquerade_as_applied_candidate(report):
    state = trained_state()
    start = state.begin(run_id="three", binding="same-task-device-settings", original_offset_ms=108)
    state.observe(start, report, completed=True)
    assert state.begin(run_id="four", binding="same-task-device-settings", original_offset_ms=108).effective_offset_ms == 108


@pytest.mark.parametrize("original,delta", [(-240, 45), (240, -45)])
def test_effective_offset_stays_inside_profile_supported_range(original, delta):
    state = TaskOpeningOffsetState()
    vote(state, "one", original=original, delta=delta)
    _, result = vote(state, "two", original=original, delta=delta)
    assert result["next_offset_ms"] == original
    assert result["reason"] == "candidate-out-of-bounds"


@pytest.fixture
def settings(tmp_path):
    path = tmp_path / "expert.json"
    path.write_text('{"accepted":true}', encoding="utf-8")
    return RuntimeSettings(60, 108, 1000, 1000, path, 5.,
        EnvironmentSignature((1280, 720), 240, 60, "standard", 5., engine="native"))


def binding_for(base_settings, **changes):
    args = dict(argv=SimpleNamespace(task_detail=SimpleNamespace(task_id=7)), settings=base_settings,
                runtime_options={"native_life_feedback_enabled": True}, mode="cooperative", difficulty="Expert",
                device_identity={"boot_id": "00000000-0000-0000-0000-000000000007", "fingerprint": "verified-device"})
    args.update(changes)
    return task_opening_binding(**args)


def test_native_memory_tuple_receipts_and_rapid_fields_are_supported():
    from agent.realtime.native_play import _ExecutionTimingTrace
    report = native_report(retry=True)
    trace = _ExecutionTimingTrace()
    for row in report["execution_timing"]["samples"]:
        trace.observe(row[0], row[1], 100., row[3], row[4], row[6])
    report["execution_timing"] = trace.report()
    assert isinstance(report["execution_timing"]["samples"][0], tuple)
    for event in report["life_feedback"]["phase_events"]:
        for key in ("rapid_action_tokens", "rapid_frames", "rapid_grades"):
            if key in event:
                event[key] = tuple(event[key])
    assert extract_opening_evidence(report, run_id="one")["eligible"] is True


def test_binding_uses_current_task_device_exact_profile_and_settings_without_reading_profile(settings, monkeypatch):
    monkeypatch.setattr(type(settings.profile_path), "read_bytes", lambda *_: (_ for _ in ()).throw(AssertionError("large Profile read")))
    original = binding_for(settings)
    assert original and original == binding_for(settings)
    assert binding_for(settings, argv=SimpleNamespace(task_detail=SimpleNamespace(task_id=8))) != original
    assert binding_for(settings, mode="versus") != original
    assert binding_for(settings, difficulty="Special") != original
    assert binding_for(settings, settings=replace(settings, note_speed=6.)) != original
    assert binding_for(settings, device_identity={"boot_id": "00000000-0000-0000-0000-000000000008", "fingerprint": "verified-device"}) != original
    settings.profile_path.write_text('{"accepted":true,"changed":true}', encoding="utf-8")
    assert binding_for(settings) != original


@pytest.mark.parametrize("task_id", [None, 0, -1, True, "", "remote-handle", "-1"])
def test_binding_requires_real_positive_task_id(settings, task_id):
    assert binding_for(settings, argv=SimpleNamespace(task_detail=SimpleNamespace(task_id=task_id))) is None


@pytest.mark.parametrize("identity", [None, {}, {"boot_id": "endpoint", "fingerprint": "device"},
                                        {"boot_id": "00000000-0000-0000-0000-000000000007", "fingerprint": ""}])
def test_binding_never_substitutes_adb_endpoint_for_device_identity(settings, identity):
    assert binding_for(settings, device_identity=identity) is None


def test_trial_requires_all_existing_development_flags_and_user_feedback_option(monkeypatch):
    names = ("_continuous_fast", "_early_feedback", "_feedback_priority", "_recovery_guard")
    for name in names:
        monkeypatch.setattr(runtime_flags, name, True)
    args = dict(native=True, rehearsal=False, params={}, runtime_options={"native_life_feedback_enabled": True})
    assert opening_trial_enabled(**args)
    for name in names:
        monkeypatch.setattr(runtime_flags, name, False)
        assert not opening_trial_enabled(**args)
        monkeypatch.setattr(runtime_flags, name, True)
    assert not opening_trial_enabled(**{**args, "native": False})
    assert not opening_trial_enabled(**{**args, "rehearsal": True})
    assert not opening_trial_enabled(**{**args, "params": {"calibration_report": "report.json"}})
    assert not opening_trial_enabled(**{**args, "runtime_options": {"native_life_feedback_enabled": False}})


def test_pipeline_owner_exists_only_for_current_real_formal_task(monkeypatch):
    from agent import task_reporting
    monkeypatch.setattr(task_reporting, "_states", {})
    context = SimpleNamespace(tasker=object())
    argv = SimpleNamespace(task_detail=SimpleNamespace(task_id=7, entry="RealtimeMultiLive"))
    assert task_reporting.current_task_opening_state(argv) is None
    task_reporting._state(context, argv, {"task_name": "RealtimeLive"})
    state = task_reporting.current_task_opening_state(argv)
    assert state is task_reporting.current_task_opening_state(argv)
    vote(state, "one")
    vote(state, "two")
    other = SimpleNamespace(task_detail=SimpleNamespace(task_id=8, entry="ChallengeLive"))
    task_reporting._state(context, other, {"task_name": "ChallengeLive"})
    assert task_reporting.current_task_opening_state(other) is not state
    assert state.reason == "new-task"
    assert task_reporting.current_task_opening_state(argv) is None
    task_reporting.clear_task_opening_state(other, "stopped")
    assert task_reporting._states[8].task_opening_state is None
    assert task_reporting.current_task_opening_state(SimpleNamespace()) is None


@pytest.mark.parametrize("mode", ["calibration", "CooperativeLive", "AutomaticLive"])
def test_pipeline_accessor_cannot_enable_other_task_instances(monkeypatch, mode):
    from agent import task_reporting
    monkeypatch.setattr(task_reporting, "_states", {7: task_reporting._TaskState(mode, mode, 1)})
    assert task_reporting.current_task_opening_state(SimpleNamespace(task_detail=SimpleNamespace(task_id=7))) is None


@pytest.mark.parametrize("shift_failure", [False, True])
def test_formal_native_production_entry_consumes_ready_backend_and_temporary_offset(
    monkeypatch, tmp_path, settings, shift_failure,
):
    from agent.realtime import profile_play_action as play_module
    from agent.realtime.engine import EngineStats
    from agent.realtime.live_session import current_live_run, reset_live_run

    for name in ("_continuous_fast", "_early_feedback", "_feedback_priority", "_recovery_guard"):
        monkeypatch.setattr(runtime_flags, name, True)
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=False, controller=object()))
    options = dict(native_realtime_enabled=True, native_life_feedback_enabled=True,
                   chart_prediction_enabled=False, chart_predict_presses=False)
    monkeypatch.setattr(play_module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(play_module, "resolve_profile", lambda *_a, **_k: settings)
    monkeypatch.setattr(play_module.RealtimeProfileStore, "runtime_options", lambda *_: dict(options))
    monkeypatch.setattr(play_module, "debug_recording_enabled", lambda *_: False)
    monkeypatch.setattr(play_module, "diagnostic_trace_enabled", lambda: False)
    monkeypatch.setattr(play_module, "opening_recording_enabled", lambda *_: False)
    monkeypatch.setattr(play_module, "_fresh_foreground_controller", lambda *_: context.tasker.controller)
    monkeypatch.setattr(play_module, "ControllerTouchDispatcher", lambda *_: object())
    monkeypatch.setattr(play_module, "save_native_feedback_audit", lambda *_a, **_k: None)
    selection = SimpleNamespace(path=tmp_path / "chart.json", timeline=None,
                                bestdori_song_id=1, difficulty="expert")
    monkeypatch.setattr(play_module, "resolve_local_chart_for_run", lambda *_a, **_k:
                        SimpleNamespace(selection=selection, reason="matched"))
    backends, results = [], []

    class Backend:
        def __init__(self):
            self.calls = []
            self.offset = 108
            self.shift = 0

        def task_opening_device_identity(self):
            return {"boot_id": "00000000-0000-0000-0000-000000000007", "fingerprint": "verified-device"}

        def configure_timing_offset(self, value):
            self.calls.append(("offset", value))
            self.offset, self.shift = value, 0

        def configure_task_opening_shift(self, value):
            self.calls.append(("shift", value))
            self.shift = value
            if shift_failure:
                raise OSError("optional shift setup failed")

    def consume(run_id, chart_path):
        assert run_id == current_live_run().run_id
        assert chart_path == selection.path
        backend = Backend()
        backends.append(backend)
        return backend

    monkeypatch.setattr(play_module, "consume_prearmed_backend", consume)

    class Engine:
        def __init__(self, *_a, native_backend, **_k):
            self.backend = native_backend

        def run(self, *_a, **_k):
            native = native_report(current_live_run().run_id, offset=self.backend.offset)
            native.update(planned=100, sent=100, executed=100, underflows=0,
                          executed_observation_complete=True, state="finished", session_state="finished",
                          release_confirmed=True, stop_latency_ms=100.)
            if len(backends) == 3:
                native["life_feedback"]["phase_events"] = []
            stats = EngineStats(100, 100, False, completed=True, engine_mode="native",
                                initial_timing_offset_ms=self.backend.offset,
                                final_timing_offset_ms=self.backend.offset, native_report=native)
            results.append(stats)
            return stats

    monkeypatch.setattr(play_module, "RealtimeEngine", Engine)
    state = TaskOpeningOffsetState()
    before = settings.profile_path.read_bytes()
    for _ in range(3):
        reset_live_run(mode="cooperative", difficulty="Expert", prepared_for_play=True)
        action = play_module.RealtimeProfilePlay()
        action.task_opening_state = state
        argv = SimpleNamespace(task_detail=SimpleNamespace(task_id=7), custom_action_param=json.dumps(
            dict(difficulty="Expert", run_mode="cooperative", save_result_frame=True,
                 defer_result_collection=True, require_completion=True)))
        assert action.run_for_flow(context, argv) is True
        assert action.task_opening_state is None
    assert backends[0].calls == backends[1].calls == [("offset", 108)]
    expected = [("offset", 63), ("shift", 45)]
    assert backends[2].calls == expected + ([("offset", 108)] if shift_failure else [])
    assert results[2].initial_timing_offset_ms == (108 if shift_failure else 63)
    if not shift_failure:
        assert results[2].native_report["task_opening_offset"]["reason"] == "inherited-start-held"
    assert settings.profile_path.read_bytes() == before


def test_pipeline_task_names_match_actual_pipeline_progress_nodes(monkeypatch):
    from pathlib import Path
    from agent import task_reporting
    monkeypatch.setattr(task_reporting, "_states", {})
    root = Path(__file__).resolve().parents[1]
    context = SimpleNamespace(tasker=object())
    for index, filename in enumerate(("realtime_multi_live.json", "challenge_live.json"), 1):
        pipeline = json.loads((root / "resource" / "pipeline" / filename).read_text(encoding="utf-8"))
        params = next(n["custom_action_param"] for n in pipeline.values()
                      if n.get("custom_action") == "TaskProgress"
                      and n.get("custom_action_param", {}).get("phase") == "start")
        argv = SimpleNamespace(task_detail=SimpleNamespace(task_id=index, entry="Task"))
        task_reporting._state(context, argv, params)
        assert task_reporting.current_task_opening_state(argv) is not None


def test_pipeline_owner_is_revoked_on_task_outcome_or_stopping(monkeypatch):
    from agent import task_reporting
    monkeypatch.setattr(task_reporting, "_states", {})
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=False), get_hit_count=lambda *_: 1)
    argv = SimpleNamespace(task_detail=SimpleNamespace(task_id=7, entry="RealtimeMultiLive"),
                           node_name="Round", custom_action_param=json.dumps({"task_name": "RealtimeLive"}))
    assert task_reporting.TaskProgress().run(context, argv)
    owner = task_reporting.current_task_opening_state(argv)
    vote(owner, "one")
    vote(owner, "two")
    context.tasker.stopping = True
    assert task_reporting.TaskProgress().run(context, argv)
    assert owner.reason == "stopped"
    assert task_reporting.current_task_opening_state(argv) is None
    assert task_reporting.TaskOutcome().run(context, argv)
    assert 7 not in task_reporting._states


def test_task_owner_lookup_failure_only_disables_optional_learning(monkeypatch):
    from agent.realtime import profile_play_action as play_module
    action = play_module.RealtimeProfilePlay()
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    monkeypatch.setattr(play_module, "current_task_opening_state", lambda *_:
                        (_ for _ in ()).throw(OSError("optional owner unavailable")))
    calls = []
    monkeypatch.setattr(action, "_run", lambda *args: calls.append(args) or True)
    argv = SimpleNamespace(task_detail=SimpleNamespace(task_id=7))
    assert action.run(context, argv) is True
    assert calls == [(context, argv)]
    assert action.task_opening_state is None
