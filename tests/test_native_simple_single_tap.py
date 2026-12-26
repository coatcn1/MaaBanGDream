from collections import deque
from dataclasses import replace
from types import SimpleNamespace
import threading

import numpy as np
import pytest

from agent.realtime.native_feedback_ticket import FeedbackTicketStream
from agent.realtime.native_life_feedback import NativeLifeFeedback
from agent.realtime.native_play import NativeMinitouchBackend, NativePhaseStatus
from agent.realtime.timing_feedback import TimingFeedback
from agent.realtime import native_engine
from test_native_life_feedback import _feedback_image
from test_native_random_great import ENABLED, write_chart


def fixture(initial_step=45, *, calibration=False):
    stream = FeedbackTicketStream("simple")
    requests = []
    state = [NativePhaseStatus("simple", 0)]
    backend = SimpleNamespace(_simple_single_tap_feedback=True, _run_id="simple",
        _life_feedback_initial_step_ms=initial_step, _calibration_feedback=calibration,
        _native_input_stop_requested=threading.Event(), _random_great_feedback_enabled=True,
        _random_great_feedback_disabled_reason=None,
        feedback_observation_snapshot=stream.snapshot, phase_status_snapshot=lambda: state[0],
        phase_effect_snapshot=lambda: state[0] if state[0].state == "applied" else None,
        revoke_future_phase=lambda *a, **k: None,
        request_future_phase=lambda delta, at, **kw: requests.append((delta, at, kw)) or True)
    sampler = NativeLifeFeedback(backend, detector=SimpleNamespace(scores=lambda _: dict(category="GREAT")))
    sampler.observe_scene(0., visible=True)
    return backend, stream, state, sampler, requests


def observe(stream, sampler, token, at, direction=TimingFeedback.SLOW, *, intentional=False, reused=False,
            refreshed=False):
    # 只有模拟独立刷新时才插入新鲜空帧，换键本身不证明方向已消失。
    if refreshed and not reused:
        sample_frame(sampler, sampler.last_sequence + 1, at - .02, at - .01)
    receipt = dict(action_token=token, planned_engine_s=at, action_kind="tap", command="d",
        feedback_single_tap=not intentional, feedback_identity_trusted=True,
        intentional_random_great=intentional)
    stream.publish_receipts([receipt], final_chunk=True)
    stream.observe_commit([receipt], at, 1, 0., device_actual_s=at,
        execution_engine_s=at, execution_engine_uncertainty_ms=0.)
    due = sampler.capture_due(at + .001)
    now = at + .055
    if due is not None:
        sampler.capture_requested(due)
    fresh = sampler.fresh(dict(sequence=sampler.last_sequence + 1, request_s=at + .03,
        first_done_observed_s=at + .05, reused=reused), now)
    if fresh:
        sampler.observe_frame(_feedback_image(direction), now)
    return due


@pytest.mark.parametrize("direction,delta", [(TimingFeedback.SLOW, -45.), (TimingFeedback.FAST, 45.)])
@pytest.mark.parametrize("initial_step", [30, 37, 45])
def test_three_executed_ordinary_keys_request_without_perfect_and_then_new_keys_30(direction, delta, initial_step):
    delta = initial_step if delta > 0 else -initial_step
    backend, stream, state, sampler, requests = fixture(initial_step)
    for token in range(1, 4):
        observe(stream, sampler, token, token * .1, direction, refreshed=True)
    assert [r[0] for r in requests] == [delta]
    assert requests[0][2]["ordinary_action_tokens"] == (1, 2, 3)
    state[0] = NativePhaseStatus("simple", 1, state="applied", owner="feedback",
        delta_ms=delta, cumulative_phase_ms=delta, original_observed_s=requests[0][1],
        first_adjusted_due_s=.4, first_affected_chunk_sequence=1, first_affected_action_token=4,
        event_cursor=1)
    sampler.refresh_phase_status(.4)
    for token in range(4, 7):
        observe(stream, sampler, token, token * .1, direction, refreshed=True)
    assert [r[0] for r in requests] == [delta, 30. if delta > 0 else -30.]
    assert requests[1][2]["ordinary_action_tokens"] == (4, 5, 6)


@pytest.mark.parametrize("initial", [30, 37, 45])
@pytest.mark.parametrize("sign", [-1, 1])
def test_rehearsal_limits_reversals_and_recovers_on_repeated_direction(initial, sign):
    _, stream, state, sampler, requests = fixture(initial, calibration=True)
    phase = 0
    for index, step in enumerate([initial, 30, 30, -15, 8, -8, 8, 15, 30, -15, -30]):
        expected = sign * step
        direction = TimingFeedback.FAST if expected > 0 else TimingFeedback.SLOW
        for token in range(3 * index + 1, 3 * index + 4):
            observe(stream, sampler, token, token * .2, direction, refreshed=True)
        assert len(requests) == index + 1
        assert requests[-1][0] == expected
        phase += expected
        state[0] = NativePhaseStatus("simple", index + 1, state="applied", owner="feedback",
            delta_ms=expected, cumulative_phase_ms=phase, original_observed_s=requests[-1][1],
            first_adjusted_due_s=token * .2 + .1, first_affected_chunk_sequence=1,
            first_affected_action_token=token + 1, event_cursor=index + 1)
        sampler.refresh_phase_status(token * .2 + .1)
        sampler.refresh_phase_status(token * .2 + .11)


def test_rehearsal_does_not_shrink_on_expired_or_rejected_requests():
    backend, stream, state, sampler, requests = fixture(calibration=True)
    for token in range(1, 4):
        observe(stream, sampler, token, token * .2, refreshed=True)
    state[0] = NativePhaseStatus("simple", 1, state="expired", owner="feedback",
        delta_ms=-45, original_observed_s=requests[-1][1], event_cursor=1)
    sampler.refresh_phase_status(.7)
    backend.request_future_phase = lambda delta, *args, **kw: requests.append((delta,)) or False
    for token in range(4, 10):
        direction = TimingFeedback.FAST if token < 7 else TimingFeedback.SLOW
        observe(stream, sampler, token, token * .2, direction, refreshed=True)
    assert [row[0] for row in requests] == [-45, 45, -45]


def test_first_anomaly_keeps_uniform_sampling_without_repolling_same_token():
    _, stream, _, sampler, requests = fixture()
    observe(stream, sampler, 1, .1)
    assert not sampler._single_tap_burst
    assert sampler.capture_due(.16) is None
    assert sampler.summary["direction_votes"] == 1
    assert observe(stream, sampler, 2, .2, refreshed=True) is not None
    assert sampler.summary["direction_votes"] == 2
    assert not requests


def test_intentional_random_key_old_frame_stop_and_unexecuted_never_vote():
    backend, stream, _, sampler, requests = fixture()
    observe(stream, sampler, 1, .1, intentional=True)
    assert sampler.summary["direction_votes"] == 0
    observe(stream, sampler, 2, .2, reused=True)
    assert sampler.summary["direction_votes"] == 0
    backend._native_input_stop_requested.set()
    observe(stream, sampler, 3, .3)
    assert sampler.summary["direction_votes"] == 0
    assert not requests
    backend._native_input_stop_requested.clear()
    stream.publish_receipts([dict(action_token=4, planned_engine_s=.4, action_kind="tap")])
    assert sampler.capture_due(.4) is None


def test_mixed_direction_restarts_three_key_trend():
    _, stream, _, sampler, requests = fixture()
    for token, direction in enumerate([TimingFeedback.SLOW, TimingFeedback.SLOW,
        TimingFeedback.FAST, TimingFeedback.SLOW, TimingFeedback.SLOW], 1):
        observe(stream, sampler, token, token * .1, direction, refreshed=True)
    assert not requests
    observe(stream, sampler, 6, .6, refreshed=True)
    assert [r[0] for r in requests] == [-45.]
    assert requests[0][2]["ordinary_action_tokens"] == (4, 5, 6)


@pytest.mark.parametrize("direction, expected", [(TimingFeedback.SLOW, -45), (TimingFeedback.FAST, 45)])
def test_rehearsal_counts_independent_grade_changes_without_recounting_same_display(monkeypatch, direction, expected):
    from agent.realtime import native_judgement_grade

    _, stream, _, sampler, requests = fixture(calibration=True)
    grades = iter(["unknown", "unknown", "GREAT", "GREAT", "unknown"])
    sampler._grade_extractor = SimpleNamespace(scores=lambda _: dict(category=next(grades)))
    monkeypatch.setattr(native_judgement_grade, "calibration_good_visible", lambda image: True)
    for token in range(1, 6):
        observe(stream, sampler, token, token * .15, direction)
    assert [row[0] for row in requests] == [expected]
    assert requests[0][2]["ordinary_action_tokens"] == (1, 3, 5)
    assert sampler.summary["calibration_grade_refreshes"] == 2
    assert sampler.summary["calibration_good_votes"] == 2
    assert sampler.summary["calibration_great_votes"] == 1


@pytest.mark.parametrize("calibration, recognized, votes", [(False, True, 0), (True, False, 0), (True, True, 1)])
def test_unconfirmed_or_persistent_good_never_triggers_adjustment(monkeypatch, calibration, recognized, votes):
    from agent.realtime import native_judgement_grade

    _, stream, _, sampler, requests = fixture(calibration=calibration)
    sampler._grade_extractor = SimpleNamespace(scores=lambda _: dict(category="unknown"))
    monkeypatch.setattr(native_judgement_grade, "calibration_good_visible", lambda image: recognized)
    for token in range(1, 6):
        observe(stream, sampler, token, token * .15)
    assert sampler.summary["direction_votes"] == votes
    assert not requests


def test_not_great_does_not_vote_or_enable_burst():
    _, stream, _, sampler, requests = fixture()
    sampler._grade_extractor = SimpleNamespace(scores=lambda _: dict(category="PERFECT"))
    observe(stream, sampler, 1, .1)
    assert not sampler._single_tap_burst
    assert sampler.summary["direction_votes"] == 0
    assert not requests


@pytest.mark.skipif(not native_engine.available(), reason="Native 未构建")
def test_normal_native_random_configuration_selects_simple_path_without_trial_flags(tmp_path, monkeypatch):
    for name in ("MAABANGDREAM_NATIVE_RANDOM_GREAT_FEEDBACK_TRIAL",
                 "MAABANGDREAM_NATIVE_RANDOM_GREAT_GAME_CLOCK_TRIAL",
                 "MAABANGDREAM_NATIVE_POST_RANDOM_DISPLAY_TRIAL"):
        monkeypatch.delenv(name, raising=False)
    backend = NativeMinitouchBackend(write_chart(tmp_path), adb_path="unused", serial="unused",
        device=SimpleNamespace(request_reset=lambda: True), life_feedback_enabled=True,
        random_great_options=ENABLED, start_gate_mode="cooperative", expected_notes=100,
        observation_clock_trial_enabled=True, visual_refresh_enabled=True)
    sampler = NativeLifeFeedback(backend)
    assert backend._random_great_feedback_enabled
    assert sampler._simple and sampler._clocked is None
    assert not hasattr(sampler, "_display")
    assert sampler._visual_refresh is None
    assert not hasattr(backend, "request_input_probe")
    assert not hasattr(backend, "configure_ordinary_proof")
    assert backend._session.supports_post_random_display_large_step()
    assert backend._session.supports_ordinary_single_tap_45ms()


def test_observer_real_backend_mailbox_requires_three_executed_tokens_and_large_step_capability():
    from test_native_life_feedback import _phase_backend
    backend, calls = _phase_backend()
    backend._simple_single_tap_feedback = True
    backend._feedback_tickets = FeedbackTicketStream("test")
    backend._session.supports_post_random_display_large_step = lambda: True
    backend._session.supports_ordinary_single_tap_45ms = lambda: True
    backend._session.apply_future_phase = lambda *args, **kwargs: calls.append((args, kwargs)) or "applied"
    sampler = NativeLifeFeedback(backend, detector=SimpleNamespace(scores=lambda _: dict(category="GREAT")))
    sampler.observe_scene(0, visible=True)
    assert not backend.request_future_phase(-45, .1, ordinary_action_tokens=(1, 2, 3))
    assert backend._phase_request_rejection_reason == "ordinary-single-tap-not-executed"
    for token in range(1, 4):
        observe(backend._feedback_tickets, sampler, token, token * .1, refreshed=True)
    assert backend._phase_slot[3] == -45
    assert backend.phase_status_snapshot().feedback_source == "ordinary-single-tap"
    assert not calls
    backend._consume_phase_candidate()
    assert calls == [((-45., .5), dict(post_random_display_large_step=True))]


def test_old_native_capability_rejects_45ms_before_applying():
    from test_native_life_feedback import _phase_backend
    backend, calls = _phase_backend()
    backend._simple_single_tap_feedback = True
    backend._feedback_tickets = FeedbackTicketStream("test")
    backend._session.supports_post_random_display_large_step = lambda: True
    backend._session.supports_ordinary_single_tap_45ms = None
    for token in range(1, 4):
        backend._feedback_tickets.observe_commit(
            [dict(action_token=token, planned_engine_s=token * .1, action_kind="tap",
                command="d", feedback_single_tap=True)], token * .1, 1, 0.)
    assert not backend.request_future_phase(-45., .4, ordinary_action_tokens=(1, 2, 3))
    assert backend._phase_request_rejection_reason == "ordinary-single-tap-45ms-unavailable"
    assert backend._phase_slot is None and not calls


def test_render_host_upper_bound_cannot_prove_engine_effect_execution():
    from agent.realtime.native_feedback_ticket import FeedbackObservationTicket
    _, _, _, sampler, _ = fixture()
    sampler._effect_status = NativePhaseStatus("simple", 1, state="applied", owner="feedback",
        first_adjusted_due_s=10., first_affected_chunk_sequence=2, first_affected_action_token=3)
    source = FeedbackObservationTicket("simple", 3, 2, 10.1, 200., 0., 3,
        execution_engine_s=9.9, execution_engine_uncertainty_ms=.5)
    assert not sampler._source_follows_effect(source)
    assert not sampler._source_follows_effect(replace(source, execution_engine_s=None))
    assert sampler._source_follows_effect(replace(source, execution_engine_s=10.1))


def test_random_great_guard_preserves_previous_votes_and_next_valid_vote_completes_trend():
    _, _, _, sampler, requests = fixture()
    stream = FeedbackTicketStream("simple", random_great_feedback_guard_enabled=True)
    sampler.backend.feedback_observation_snapshot = stream.snapshot
    observe(stream, sampler, 1, .1)
    observe(stream, sampler, 2, .2, refreshed=True)
    assert sampler.summary["direction_votes"] == 2
    observe(stream, sampler, 3, .3, intentional=True)
    observe(stream, sampler, 4, .4)
    # 在保护期最后一微秒只送回执，避免虚构与下一键重叠的判定画面。
    sample_frame(sampler, sampler.last_sequence + 1, .54, .55)
    execute_ticket(stream, 5, .599999)
    assert stream.snapshot().ticket is None
    assert sampler.summary["direction_votes"] == 2
    assert not requests
    observe(stream, sampler, 6, .6)
    assert [row[0] for row in requests] == [-45.]
    assert requests[0][2]["ordinary_action_tokens"] == (1, 2, 6)


def test_phase_limit_at_180_keeps_fast_blocked_until_full_next_step_room():
    _, _, state, sampler, _ = fixture()
    sampler._single_tap_first_effect = True
    sampler._blocked_direction = TimingFeedback.FAST
    state[0] = NativePhaseStatus("simple", 5, state="applied", owner="feedback",
        cumulative_phase_ms=180., first_adjusted_due_s=1., first_affected_chunk_sequence=1,
        first_affected_action_token=1, event_cursor=1)
    sampler.refresh_phase_status(2.)
    assert sampler._blocked_direction is TimingFeedback.FAST
    state[0] = replace(state[0], request_sequence=6, cumulative_phase_ms=150., event_cursor=2)
    sampler.refresh_phase_status(2.1)
    assert sampler._blocked_direction is None


def cpp_three_vote_request(direction, initial_step=45, uncertainty_ms=.5, *, calibration=False):
    from agent.realtime.native_feedback_ticket import FeedbackReceiptIdentityChain
    from agent.realtime.native_random_great import build_random_great_feedback_plan
    from test_native_life_feedback import _phase_backend
    backend, _ = _phase_backend()
    backend._clock_uncertainty_ms = uncertainty_ms
    backend._phase_receipts = type(backend._phase_receipts)(
        (*row[:5], uncertainty_ms) for row in backend._phase_receipts)
    backend._simple_single_tap_feedback = True
    backend._life_feedback_initial_step_ms = initial_step
    backend._calibration_feedback = calibration
    backend._feedback_tickets = FeedbackTicketStream("test")
    actions = [dict(kind="tap", due_s=at, lane=index, contact=-1, note_index=index,
        target_x=190 + 150 * index, flick_direction=None) for index, at in enumerate((.1, .2, .3))]
    compiler = native_engine.touch_script_compiler()
    compiler.compile(actions, dict(judgement_y=590, press_bias_ms=0, song_offset_s=0), 0., True, .5)
    receipts = list(compiler.execution_receipts())
    chain = FeedbackReceiptIdentityChain(build_random_great_feedback_plan(actions, actions), actions)
    chain.register_chunk(1, [dict(action=action, engine_due_s=action["due_s"]) for action in actions])
    session = native_engine.playback_session(publish=lambda chunk: True, clock=lambda: 1.)
    future = [dict(actions[0], due_s=at, note_index=index) for index, at in enumerate((0., 2., 4.))]
    assert session.arm(future, {}) and session.start(0.) and session.publish()
    backend._session = session
    sampler = NativeLifeFeedback(backend, detector=SimpleNamespace(scores=lambda _: dict(category="GREAT")))
    sampler.observe_scene(0., visible=True)
    # 回执来自真实C++编译器；执行时刻和图像明确为离线合成，不冒充设备回执。
    for receipt in receipts:
        receipt = dict(receipt, **chain.bind_receipt(receipt), feedback_single_tap=True)
        at = receipt["planned_engine_s"]
        sample_frame(sampler, sampler.last_sequence + 1, at - .02, at - .01)
        backend._feedback_tickets.publish_receipts([receipt], final_chunk=True)
        backend._feedback_tickets.observe_commit([receipt], at, 1, 0.,
            execution_engine_s=at, execution_engine_uncertainty_ms=0.)
        sampler.capture_due(at + .001)
        now = at + .055
        assert sampler.fresh(dict(sequence=sampler.last_sequence + 1, request_s=at + .03,
            first_done_observed_s=at + .05, reused=False), now)
        sampler.observe_frame(_feedback_image(direction), now)
    assert sampler.summary["accepted_requests"] == 1
    return backend, session


@pytest.mark.parametrize("direction, expected", [(TimingFeedback.SLOW, -45.), (TimingFeedback.FAST, 45.)])
@pytest.mark.parametrize("initial_step", [30, 37, 45])
def test_real_cpp_receipts_feed_three_votes_and_apply_once(direction, expected, initial_step):
    backend, session = cpp_three_vote_request(direction, initial_step)
    expected = initial_step if expected > 0 else -initial_step
    backend._consume_phase_candidate()
    assert backend.phase_status_snapshot().state == "applied"
    assert session.future_phase_offset_ms == expected
    backend._consume_phase_candidate()
    assert session.future_phase_offset_ms == expected


def test_native_rehearsal_checks_floor_and_recovery_steps_in_cpp():
    backend, session = cpp_three_vote_request(TimingFeedback.SLOW, calibration=True)
    tokens = tuple(token for event in backend._feedback_tickets.events
                   if event["event"] == "ticket-created" for token in event["action_tokens"])
    backend._consume_phase_candidate()
    assert session.future_phase_offset_ms == -45
    for step, wrong in ((15, 30), (-8, -4), (8, 4), (15, 8), (30, 15), (-15, -30)):
        before = session.future_phase_offset_ms
        assert not backend.request_future_phase(wrong, .9, ordinary_action_tokens=tokens)
        assert backend.request_future_phase(step, .9, ordinary_action_tokens=tokens)
        backend._consume_phase_candidate()
        assert backend.phase_status_snapshot().state == "applied"
        assert session.future_phase_offset_ms == pytest.approx(before + step)


@pytest.mark.parametrize("uncertainty_ms", [1.3457, 20.0])
def test_feedback_owner_applies_real_cpp_three_vote_request_within_clock_limit(uncertainty_ms):
    backend, session = cpp_three_vote_request(TimingFeedback.FAST, uncertainty_ms=uncertainty_ms)
    backend._consume_phase_candidate()
    assert backend.phase_status_snapshot().state == "applied"
    assert session.future_phase_offset_ms == 45
    diagnostic = backend._phase_receipt_diagnostics[-1]
    assert diagnostic["owner"] == "feedback"
    assert diagnostic["thresholds"]["maximum_clock_uncertainty_ms"] == 20.0
    assert diagnostic["unique_commits"] == 3
    assert diagnostic["failed_checks"] == []
    backend._consume_phase_candidate()
    assert session.future_phase_offset_ms == 45


@pytest.mark.parametrize("source", ["run", "receipt"])
def test_feedback_owner_rejects_over_20_ms_in_run_or_any_receipt(source):
    backend, session = cpp_three_vote_request(TimingFeedback.FAST, uncertainty_ms=1.3457)
    if source == "run":
        backend._clock_uncertainty_ms = 20.001
    else:
        row = backend._phase_receipts.pop()
        backend._phase_receipts.append((*row[:5], 20.001))
    backend._consume_phase_candidate()
    status = backend.phase_status_snapshot()
    assert status.state == "rejected"
    assert status.terminal_reason == "untrusted-execution-receipts"
    assert session.future_phase_offset_ms == 0
    diagnostic = backend._phase_receipt_diagnostics[-1]
    assert ("clock-untrusted" if source == "run" else "invalid-receipt-data") in diagnostic["failed_checks"]
    assert diagnostic["thresholds"]["maximum_clock_uncertainty_ms"] == 20.0


@pytest.mark.parametrize("guard", ["stale", "few", "hold", "residual"])
def test_feedback_clock_tolerance_keeps_receipt_and_touch_guards(guard):
    backend, session = cpp_three_vote_request(TimingFeedback.FAST, uncertainty_ms=1.3457)
    expiry = backend._phase_slot[-1]
    if guard == "stale":
        backend._phase_receipts = type(backend._phase_receipts)(
            (row[0], .1 + index * .05, *row[2:]) for index, row in enumerate(backend._phase_receipts))
    elif guard == "few":
        backend._phase_receipts.pop()
    elif guard == "hold":
        backend._compiler.phase_boundary_safe = lambda: False
    else:
        backend._phase_receipts = type(backend._phase_receipts)(
            (row[0], row[1], 40.001, 40.001, row[4], row[5]) for row in backend._phase_receipts)
    backend._consume_phase_candidate()
    assert session.future_phase_offset_ms == 0
    if guard == "residual":
        assert backend.phase_status_snapshot().state == "rejected"
        assert backend._phase_receipt_diagnostics[-1]["failed_checks"] == ["high-execution-residual"]
    else:
        assert backend.phase_status_snapshot().state == (
            "waiting-touch-boundary" if guard == "hold" else "waiting-execution-receipts")
        assert backend._phase_slot[-1] == expiry


def execute_ticket(stream, token, at):
    receipt = dict(action_token=token, planned_engine_s=at, action_kind='tap', command='d',
        feedback_single_tap=True, feedback_identity_trusted=True)
    stream.publish_receipts([receipt], final_chunk=True)
    stream.observe_commit([receipt], at, 1, 0., device_actual_s=at, execution_engine_s=at,
        execution_engine_uncertainty_ms=0., input_start_lower_s=at,
        input_clock_context=('simple', 0., 'probe-midpoint'))


def sample_frame(sampler, sequence, request, now, direction=None, *, reused=False):
    if sampler.fresh(dict(sequence=sequence, request_s=request,
            first_done_observed_s=now, reused=reused), now):
        sampler.observe_frame(_feedback_image(direction), now)


def test_all_independent_keys_are_selected_before_first_anomaly():
    _, stream, _, sampler, _ = fixture()
    sampler._grade_extractor = SimpleNamespace(scores=lambda _: dict(category='PERFECT'))
    for token, at in enumerate((1., 1.08, 1.16), 1):
        assert observe(stream, sampler, token, at) is not None
    assert not sampler._single_tap_burst
    assert sampler.summary['direction_votes'] == 0


def test_expired_selection_does_not_block_next_independent_key():
    _, stream, _, sampler, _ = fixture()
    execute_ticket(stream, 1, 1.)
    assert sampler.capture_due(1.201) is None
    execute_ticket(stream, 2, 1.22)
    assert sampler.capture_due(1.221) == pytest.approx(1.245)


def test_early_and_reused_frames_preserve_due_and_inflight_post():
    _, stream, _, sampler, _ = fixture()
    execute_ticket(stream, 1, 1.)
    due = sampler.capture_due(1.001)
    sample_frame(sampler, 1, 1.01, 1.02)
    assert sampler.capture_due(1.02) == due
    sampler.capture_requested(due)
    sample_frame(sampler, 1, 1.01, 1.04, reused=True)
    assert sampler.capture_due(1.04) == pytest.approx(due + .03)
    assert not sampler.capture_request_due(1.06)


@pytest.mark.parametrize('next_lower, expected', [(1.082, 1.065), (1.2, 1.077)])
def test_blank_retry_uses_remaining_window_without_losing_late_wide_window(next_lower, expected):
    _, stream, _, sampler, _ = fixture()
    execute_ticket(stream, 1, 1.)
    snapshot = stream.snapshot()
    sampler.backend.feedback_observation_snapshot = lambda: replace(snapshot,
        next_judgement_lower_s=next_lower)
    assert sampler.capture_due(1.001) == pytest.approx(1.025)
    sampler.capture_requested(1.035)
    sample_frame(sampler, 1, 1.035, 1.047)
    assert sampler.capture_due(1.047) == pytest.approx(expected)
    assert not sampler.capture_request_due(expected - .0001)
    assert sampler.capture_request_due(expected)
    sampler.capture_requested(expected)
    sample_frame(sampler, 2, expected, expected + .012, TimingFeedback.SLOW)
    assert sampler.summary['direction_votes'] == 1
    assert sampler.capture_due(expected + .013) is None


def test_successful_posts_are_bounded_across_tokens_and_failed_post_costs_nothing():
    _, stream, _, sampler, _ = fixture()
    execute_ticket(stream, 1, 1.)
    sampler.capture_due(1.001)
    assert sampler.capture_request_due(1.025)
    assert sampler.capture_request_due(1.026)
    sampler.capture_requested(1.026)
    sample_frame(sampler, 1, 1.026, 1.038, TimingFeedback.SLOW)
    execute_ticket(stream, 2, 1.03)
    assert sampler.capture_due(1.039) >= 1.056
    assert not sampler.capture_request_due(1.055)
    sampler.capture_requested(1.056)
    sample_frame(sampler, 2, 1.056, 1.068)
    due = sampler.capture_due(1.068)
    sampler.capture_requested(due)
    # 无效图不增加有效空白次数，但两次成功 post 后仍不能透支第三次。
    sample_frame(sampler, 3, due, due + .081)
    assert not sampler.capture_request_due(due + .09)
    assert sampler.capture_due(due + .09) is None


def test_old_base_blank_does_not_cancel_newer_prefetch_or_consume_retry():
    _, stream, _, sampler, _ = fixture()
    execute_ticket(stream, 1, 1.)
    sampler.capture_due(1.001)
    sampler.capture_requested(1.04)
    sample_frame(sampler, 1, 1.026, 1.045)
    assert sampler._target_prefetched
    assert not sampler._target_blank
    assert sampler.capture_due(1.045) == pytest.approx(1.07)
    sample_frame(sampler, 2, 1.04, 1.052)
    assert sampler._target_blank
    assert not sampler._target_prefetched
    assert sampler.summary['ordinary_targets_valid_frame_1'] == 1
    assert sampler.summary['ordinary_targets_valid_frame_2'] == 0


def test_failed_inflight_expires_at_existing_frame_age_and_does_not_block_new_key():
    _, stream, _, sampler, _ = fixture()
    execute_ticket(stream, 1, 1.)
    sampler.capture_due(1.001)
    sampler.capture_requested(1.026)
    execute_ticket(stream, 2, 1.08)
    sample_frame(sampler, 1, 1., 1.10, reused=True)
    sampler.capture_due(1.105)
    assert sampler._target.action_token == 1
    assert not sampler.capture_request_due(1.105)
    assert sampler.capture_due(1.107) == pytest.approx(1.107)
    assert sampler._target.action_token == 2
    assert sampler.capture_request_due(1.107)
    assert sampler.summary['ordinary_capture_timeouts'] == 1


@pytest.mark.parametrize('problem', ['early', 'ttl', 'successor', 'earlier-successor', 'age'])
def test_sampling_coverage_does_not_relax_frame_attribution_boundaries(problem):
    _, stream, _, sampler, requests = fixture()
    execute_ticket(stream, 1, 1.)
    sampler.capture_due(1.001)
    sampler.capture_requested(1.026)
    request, upper, now = 1.03, 1.045, 1.046
    if problem == 'early':
        request = 1.024999
    elif problem == 'ttl':
        request, upper, now = 1.19, 1.201, 1.202
    elif problem == 'age':
        now = request + .080001
    else:
        execute_ticket(stream, 2, 1.04)
        if problem == 'earlier-successor':
            execute_ticket(stream, 3, 1.08)
    if sampler.fresh(dict(sequence=1, request_s=request, first_done_observed_s=upper,
            reused=False), now):
        sampler.observe_frame(_feedback_image(TimingFeedback.SLOW), now)
    assert sampler.summary['direction_votes'] == 0
    assert sampler.summary['ordinary_targets_valid_frame_1'] == 0
    assert not requests


def test_completed_old_target_frame_is_consumed_before_newer_ticket_selection():
    _, stream, _, sampler, _ = fixture()
    execute_ticket(stream, 1, 1.)
    sampler.capture_due(1.001)
    sampler.capture_requested(1.026)
    execute_ticket(stream, 2, 1.08)
    # 与engine相同：ready图优先消费，不先调用capture_due用当前时刻丢票。
    assert sampler.fresh(dict(sequence=1, request_s=1.03,
        first_done_observed_s=1.06, reused=False), 1.10)
    sampler.observe_frame(_feedback_image(TimingFeedback.SLOW), 1.10)
    assert sampler.summary['direction_votes'] == 1
    assert sampler.capture_due(1.101) == pytest.approx(1.105)
    assert sampler._target.action_token == 2


def test_first_and_second_valid_frame_counters_survive_ring_truncation():
    _, stream, _, sampler, _ = fixture()
    sampler.SNIFF_CAPACITY = 1
    sampler.sniff_records = deque(maxlen=1)
    execute_ticket(stream, 1, 1.)
    sampler.capture_due(1.001)
    sampler.capture_requested(1.026)
    sample_frame(sampler, 1, 1.026, 1.038)
    sampler.capture_requested(sampler.capture_due(1.038))
    sample_frame(sampler, 2, 1.068, 1.08, TimingFeedback.SLOW)
    assert sampler.summary['ordinary_targets_valid_frame_1'] == 1
    assert sampler.summary['ordinary_targets_valid_frame_2'] == 1
    assert sampler.summary['ordinary_capture_posts'] == 2
    assert len(sampler.sniff_records) == 1
    assert sampler.sniff_dropped == 1
    assert sampler.sniff_report()['dropped'] == 1
    assert sampler.sniff_report()['ordinary_single_tap']['sampling_policy'] == 'independent-token'
    assert not sampler.sniff_report()['ordinary_single_tap']['burst']


def test_no_consumed_frame_does_not_prove_prefetch_failed_after_80ms():
    _, stream, _, sampler, _ = fixture()
    execute_ticket(stream, 1, 1.)
    sampler.capture_due(1.001)
    sampler.capture_requested(1.026)
    execute_ticket(stream, 2, 1.10)
    sampler.capture_due(1.13)
    assert sampler._target.action_token == 1
    assert sampler._target_prefetched
    assert not sampler.capture_request_due(1.13)
    assert sampler.fresh(dict(sequence=1, request_s=1.06,
        first_done_observed_s=1.08, reused=False), 1.13)
    sampler.observe_frame(_feedback_image(TimingFeedback.SLOW), 1.13)
    assert sampler.summary['direction_votes'] == 1
    assert sampler.summary['ordinary_capture_timeouts'] == 0


def test_two_blank_frames_do_not_block_next_three_independent_slow_keys():
    _, stream, _, sampler, requests = fixture()
    execute_ticket(stream, 1, 1.)
    assert sampler.capture_due(1.001) == pytest.approx(1.025)
    sampler.capture_requested(1.026)
    sample_frame(sampler, 1, 1.026, 1.038)
    retry = sampler.capture_due(1.038)
    assert retry == pytest.approx(1.068)
    assert sampler.capture_request_due(retry)
    sampler.capture_requested(retry)
    sample_frame(sampler, 2, retry, retry + .012)
    assert sampler._target is None
    assert sampler.summary['direction_votes'] == 0
    assert not requests
    for token, at in enumerate((1.120, 1.370, 1.620), 2):
        if token > 2:
            sample_frame(sampler, sampler.last_sequence + 1, at - .02, at - .01)
        execute_ticket(stream, token, at)
        assert sampler.capture_due(at + .001) == pytest.approx(at + .025)
        assert sampler.capture_request_due(at + .026)
        sampler.capture_requested(at + .026)
        sample_frame(sampler, sampler.last_sequence + 1, at + .026, at + .038, TimingFeedback.SLOW)
    assert len(requests) == 1
    assert requests[0][0] == -45.
    assert requests[0][2]['ordinary_action_tokens'] == (2, 3, 4)


def sample_pixels(sampler, request, upper, *, slow=0, fast=0, reused=False, sequence=None, now=None):
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    roi = np.zeros((42 * 140, 3), dtype=np.uint8)
    roi[:slow] = (0, 140, 255)
    roi[slow:slow + fast] = (255, 180, 0)
    image[514:556, 570:710] = roi.reshape(42, 140, 3)
    now = upper if now is None else now
    if sampler.fresh(dict(sequence=sampler.last_sequence + 1 if sequence is None else sequence,
            request_s=request, first_done_observed_s=upper, reused=reused), now):
        sampler.observe_frame(image, now)


@pytest.mark.parametrize('direction', list(TimingFeedback))
def test_persistent_direction_across_three_tokens_is_only_one_vote(direction):
    _, stream, _, sampler, requests = fixture()
    for token, at in enumerate((1., 1.15, 1.30), 1):
        observe(stream, sampler, token, at, direction)
    assert sampler.summary['direction_votes'] == 1
    assert sampler.ignored_reasons['ordinary-direction-display-not-refreshed'] == 2
    assert sampler.summary['ordinary_direction_displays'] == 1
    assert not requests


@pytest.mark.parametrize('direction', list(TimingFeedback))
def test_ordered_background_frame_immediately_rearms_same_direction(direction):
    _, stream, _, sampler, _ = fixture()
    observe(stream, sampler, 1, 1., direction)
    # 真实背景并非全黑；归档空帧常有约268个FAST像素。
    sample_pixels(sampler, 1.06, 1.07, fast=268)
    observe(stream, sampler, 2, 1.08, direction)
    assert sampler.summary['direction_votes'] == 2
    assert sampler.summary['ordinary_direction_display_cleared'] == 1


def test_direction_reversal_is_a_new_display_and_restarts_trend():
    _, stream, _, sampler, requests = fixture()
    for token, direction in enumerate((TimingFeedback.SLOW, TimingFeedback.FAST, TimingFeedback.SLOW), 1):
        observe(stream, sampler, token, token * .15, direction)
    assert sampler.summary['direction_votes'] == 3
    assert [vote[1] for vote in sampler.votes] == [3]
    assert not requests


@pytest.mark.parametrize('problem', ['reused', 'sequence', 'age', 'overlap'])
def test_invalid_or_overlapping_blank_cannot_rearm_direction(problem):
    _, stream, _, sampler, _ = fixture()
    observe(stream, sampler, 1, 1.)
    sample_pixels(sampler, 1.049 if problem == 'overlap' else 1.06, 1.07,
        reused=problem == 'reused', sequence=sampler.last_sequence if problem == 'sequence' else None,
        now=1.141 if problem == 'age' else None)
    observe(stream, sampler, 2, 1.15)
    assert sampler.summary['direction_votes'] == 1


@pytest.mark.parametrize('slow,fast', [(401, 0), (599, 0), (600, 600), (401, 1200)])
def test_weak_mixed_or_overlapping_colour_does_not_rearm_previous_direction(slow, fast):
    _, stream, _, sampler, _ = fixture()
    observe(stream, sampler, 1, 1.)
    sample_pixels(sampler, 1.06, 1.07, slow=slow, fast=fast)
    observe(stream, sampler, 2, 1.15)
    assert sampler.summary['direction_votes'] == 1


@pytest.mark.parametrize('background', [268, 400, 493, 599])
def test_subthreshold_background_alone_does_not_block_first_real_fast(background):
    _, stream, _, sampler, _ = fixture()
    sample_pixels(sampler, .95, .96, fast=background)
    observe(stream, sampler, 1, 1., TimingFeedback.FAST)
    assert sampler.summary['direction_votes'] == 1


@pytest.mark.parametrize('source', ['no-ticket', 'not-great', 'early', 'intentional'])
def test_excluded_highlight_cannot_be_reassigned_to_later_token(source):
    _, stream, _, sampler, requests = fixture()
    if source == 'no-ticket':
        sample_pixels(sampler, 1.03, 1.05, slow=1800)
    elif source == 'early':
        execute_ticket(stream, 1, 1.)
        sampler.capture_due(1.001)
        sample_pixels(sampler, 1.01, 1.02, slow=1800)
    else:
        if source == 'not-great':
            sampler._grade_extractor = SimpleNamespace(scores=lambda _: dict(category='PERFECT'))
        observe(stream, sampler, 1, 1., intentional=source == 'intentional')
    sampler._grade_extractor = SimpleNamespace(scores=lambda _: dict(category='GREAT'))
    observe(stream, sampler, 2, 1.15)
    assert sampler.summary['direction_votes'] == 0
    assert not requests


def test_display_lifetime_is_from_last_fresh_capture_upper_not_first_vote():
    _, stream, _, sampler, _ = fixture()
    observe(stream, sampler, 1, 1.)
    for request in (1.4, 1.8, 2.1):
        sample_pixels(sampler, request, request + .02, slow=1800)
    observe(stream, sampler, 2, 2.2)
    assert sampler.summary['direction_votes'] == 1
    # 无图间隔本身不解锁；下一张图下界必须越过最后可见上界的一秒寿命。
    observe(stream, sampler, 3, 3.221)
    assert sampler.summary['direction_votes'] == 2
    assert any(row.get('reason') == 'display-lifetime-elapsed' for row in sampler.events)


@pytest.mark.parametrize('boundary', ['sampling-gap', 'phase-slot', 'request-rejected'])
def test_trend_reset_does_not_turn_existing_direction_into_new_display(boundary):
    _, stream, state, sampler, _ = fixture()
    observe(stream, sampler, 1, 1.)
    at = 1.7 if boundary == 'sampling-gap' else 1.15
    if boundary == 'phase-slot':
        state[0] = replace(state[0], request_sequence=1, state='revoked', event_cursor=1)
        sampler.refresh_phase_status(1.1)
    elif boundary == 'request-rejected':
        sampler._reset_observation_epoch(1.1, 'request-not-accepted')
    observe(stream, sampler, 2, at)
    assert sampler.summary['direction_votes'] == 1


def test_weak_frames_keep_existing_display_alive_without_manufacturing_refresh():
    _, stream, _, sampler, _ = fixture()
    observe(stream, sampler, 1, 1., TimingFeedback.FAST)
    for request in (1.4, 1.8, 2.1):
        sample_pixels(sampler, request, request + .02, fast=493)
    observe(stream, sampler, 2, 2.2, TimingFeedback.FAST)
    assert sampler.summary['direction_votes'] == 1


@pytest.mark.parametrize('direction', list(TimingFeedback))
def test_repeated_first_image_keeps_target_for_ordered_clear_and_new_display(direction):
    _, stream, _, sampler, _ = fixture()
    observe(stream, sampler, 1, 1., direction)
    observe(stream, sampler, 2, 1.15, direction)
    assert sampler._target.action_token == 2
    due = sampler.capture_due(1.205)
    assert due is not None
    sampler.capture_requested(due)
    sample_frame(sampler, sampler.last_sequence + 1, due, due + .01)
    # 两次主动请求用尽仍可用自然流证明消失重现，不能发第三次请求。
    assert sampler.capture_due(due + .011) is None
    assert not sampler.capture_request_due(due + .02)
    sample_frame(sampler, sampler.last_sequence + 1, due + .02, due + .03, direction)
    assert sampler.summary['direction_votes'] == 2
    assert sampler._target is None
    sample_frame(sampler, sampler.last_sequence + 1, due + .04, due + .05, direction)
    assert sampler.summary['direction_votes'] == 2


@pytest.mark.parametrize('direction', list(TimingFeedback))
def test_same_colour_second_image_never_becomes_another_vote(direction):
    _, stream, _, sampler, requests = fixture()
    observe(stream, sampler, 1, 1., direction)
    observe(stream, sampler, 2, 1.15, direction)
    due = sampler.capture_due(1.205)
    sampler.capture_requested(due)
    sample_frame(sampler, sampler.last_sequence + 1, due, due + .01, direction)
    assert sampler.capture_due(due + .011) is None
    assert not sampler.capture_request_due(due + .04)
    assert sampler.summary['direction_votes'] == 1
    assert not requests
    assert sampler.capture_due(1.351) is None
    assert sampler._target is None


@pytest.mark.parametrize('direction', list(TimingFeedback))
def test_unknown_new_onset_can_be_confirmed_once_by_same_target(direction):
    _, stream, _, sampler, _ = fixture()
    sampler._grade_extractor = SimpleNamespace(scores=lambda _: dict(category='unknown'))
    observe(stream, sampler, 1, 1., direction)
    assert sampler._target.action_token == 1
    due = sampler.capture_due(1.055)
    sampler.capture_requested(due)
    sampler._grade_extractor = SimpleNamespace(scores=lambda _: dict(category='GREAT'))
    sample_frame(sampler, sampler.last_sequence + 1, due, due + .01, direction)
    assert sampler.summary['direction_votes'] == 1
    sample_frame(sampler, sampler.last_sequence + 1, due + .02, due + .03, direction)
    assert sampler.summary['direction_votes'] == 1


@pytest.mark.parametrize('boundary', ['next-key', 'overlap', 'reused', 'perfect', 'expired', 'stop'])
def test_unknown_onset_cannot_cross_target_or_frame_boundaries(boundary):
    backend, stream, _, sampler, _ = fixture()
    sampler._grade_extractor = SimpleNamespace(scores=lambda _: dict(category='unknown'))
    observe(stream, sampler, 1, 1.)
    sampler._grade_extractor = SimpleNamespace(scores=lambda _: dict(category='GREAT'))
    if boundary == 'next-key':
        observe(stream, sampler, 2, 1.15)
    elif boundary == 'overlap':
        sample_frame(sampler, sampler.last_sequence + 1, 1.04, 1.065, TimingFeedback.SLOW)
    elif boundary == 'reused':
        sample_frame(sampler, sampler.last_sequence + 1, 1.07, 1.08, TimingFeedback.SLOW, reused=True)
    elif boundary == 'perfect':
        sampler._grade_extractor = SimpleNamespace(scores=lambda _: dict(category='PERFECT'))
        sample_frame(sampler, sampler.last_sequence + 1, 1.07, 1.08, TimingFeedback.SLOW)
        sampler._grade_extractor = SimpleNamespace(scores=lambda _: dict(category='GREAT'))
        sample_frame(sampler, sampler.last_sequence + 1, 1.09, 1.10, TimingFeedback.SLOW)
    elif boundary == 'expired':
        sample_frame(sampler, sampler.last_sequence + 1, 1.21, 1.22, TimingFeedback.SLOW)
    else:
        backend._native_input_stop_requested = threading.Event()
        backend._native_input_stop_requested.set()
        assert sampler.capture_due(1.07) is None
        sample_frame(sampler, sampler.last_sequence + 1, 1.07, 1.08, TimingFeedback.SLOW)
    assert sampler.summary['direction_votes'] == 0


@pytest.mark.parametrize('request_s, expected', [(1.219, 1), (1.221, 2)])
def test_retry_clear_requires_nonoverlapping_new_colour(request_s, expected):
    _, stream, _, sampler, _ = fixture()
    observe(stream, sampler, 1, 1.)
    observe(stream, sampler, 2, 1.15)
    sample_pixels(sampler, 1.205, 1.220)
    sample_pixels(sampler, request_s, 1.24, slow=1900)
    assert sampler.summary['direction_votes'] == expected
    if expected == 1:
        sample_pixels(sampler, 1.25, 1.26, slow=1900)
        assert sampler.summary['direction_votes'] == 1


def test_repeated_colour_can_be_replaced_by_opposite_new_great():
    _, stream, _, sampler, _ = fixture()
    observe(stream, sampler, 1, 1.)
    observe(stream, sampler, 2, 1.15)
    sample_frame(sampler, sampler.last_sequence + 1, 1.215, 1.23, TimingFeedback.FAST)
    assert sampler.summary['direction_votes'] == 2
    assert sampler.summary['ordinary_retry_direction_votes'] == 1
    assert [vote[0] for vote in sampler.votes] == [TimingFeedback.FAST]


def test_repeated_old_base_frame_does_not_cancel_newer_prefetch():
    _, stream, _, sampler, _ = fixture()
    observe(stream, sampler, 1, 1.)
    execute_ticket(stream, 2, 1.15)
    sampler.capture_due(1.151)
    sampler.capture_requested(1.19)
    sample_frame(sampler, sampler.last_sequence + 1, 1.18, 1.20, TimingFeedback.SLOW)
    assert sampler._target_prefetched
    assert sampler._target_capture_attempts == 1
    assert sampler.capture_due(1.20) == pytest.approx(1.22)
    assert not sampler.capture_request_due(1.22)


@pytest.mark.parametrize('boundary', ['published-successor', 'executed-successor', 'phase-epoch'])
def test_retry_never_bypasses_successor_or_phase_boundary(boundary):
    _, stream, state, sampler, _ = fixture()
    sampler._grade_extractor = SimpleNamespace(scores=lambda _: dict(category='unknown'))
    observe(stream, sampler, 1, 1.)
    sampler._grade_extractor = SimpleNamespace(scores=lambda _: dict(category='GREAT'))
    if boundary == 'published-successor':
        snapshot = stream.snapshot()
        sampler.backend.feedback_observation_snapshot = lambda: replace(snapshot, next_judgement_lower_s=1.075)
    elif boundary == 'executed-successor':
        execute_ticket(stream, 2, 1.07)
    else:
        state[0] = replace(state[0], request_sequence=1, state='revoked', event_cursor=1)
    sample_frame(sampler, sampler.last_sequence + 1, 1.07, 1.08, TimingFeedback.SLOW)
    assert sampler.summary['direction_votes'] == 0


def deferred_candidate(*, calibration=False, grade='GREAT', context=('simple', 0., 'probe-midpoint')):
    backend, stream, phase, sampler, requests = fixture(calibration=calibration)
    sampler._grade_extractor = SimpleNamespace(scores=lambda _: dict(category=grade))
    row = dict(action_token=1, planned_engine_s=1., action_kind='tap', command='d', feedback_single_tap=True)
    stream.publish_receipts([row], final_chunk=True)
    stream.observe_commit([row], 1., 1, 0., execution_engine_s=1., execution_engine_uncertainty_ms=0.,
        input_start_lower_s=.999, input_clock_context=context)
    next_row = dict(row, action_token=2, planned_engine_s=1.087)
    stream.publish_receipts([next_row], final_chunk=True)
    sampler.capture_due(1.001)
    sampler.capture_requested(1.026)
    sample_frame(sampler, 1, 1.026, 1.038)
    # 后继发布的40ms保护已经到达，但输入尚未执行。
    assert sampler.capture_due(1.050) is not None or calibration
    sample_frame(sampler, 2, 1.051, 1.063, TimingFeedback.FAST)
    return backend, stream, phase, sampler, requests, next_row


def test_short_window_reuses_new_great_and_proves_successor_input_before_vote():
    _, stream, _, sampler, _, row = deferred_candidate()
    assert sampler.summary['direction_votes'] == 0
    assert sampler.summary['ordinary_deferred_candidates'] == 1
    stream.observe_commit([row], 1.100, 1, 0., execution_engine_s=1.090,
        execution_engine_uncertainty_ms=0., input_start_lower_s=1.086,
        input_clock_context=('simple', 0., 'probe-midpoint'))
    sampler.capture_due(1.101)
    assert sampler.summary['ordinary_deferred_votes'] == 1
    assert sampler.votes[0][1] == 1
    assert sampler._target.action_token == 2
    sampler.capture_due(1.102)
    assert sampler.summary['direction_votes'] == 1


@pytest.mark.parametrize('problem', ['overlap', 'equal', 'missing', 'context', 'gap', 'expired',
    'epoch', 'stop', 'scene', 'mixed', 'reverse', 'identity'])
def test_deferred_great_fails_closed(problem):
    backend, stream, _, sampler, requests, row = deferred_candidate()
    if problem == 'epoch':
        sampler._reset_observation_epoch(1.07, 'test-epoch')
    elif problem == 'stop':
        backend._native_input_stop_requested.set()
    elif problem == 'scene':
        sampler.observe_scene(1.07, visible=False)
    elif problem == 'reused':
        sample_frame(sampler, 3, 1.07, 1.08, reused=True)
    elif problem == 'mixed':
        sample_pixels(sampler, 1.07, 1.08, slow=1800, fast=1800)
    elif problem == 'reverse':
        sample_frame(sampler, 3, 1.07, 1.08, TimingFeedback.SLOW)
    elif problem == 'identity':
        backend._random_great_feedback_disabled_reason = 'test-untrusted'
    lower = dict(overlap=1.062, equal=1.063, missing=None).get(problem, 1.086)
    context = ('simple', 1., 'probe-midpoint') if problem == 'context' else ('simple', 0., 'probe-midpoint')
    stream.observe_commit([row], 1.100, 1, 0., execution_engine_s=1.090,
        execution_engine_uncertainty_ms=0., input_start_lower_s=lower, input_clock_context=context)
    if problem == 'gap':
        stream.observe_commit([dict(row, action_token=3)], 1.11, 1, 0.,
            input_start_lower_s=1.10, input_clock_context=context)
        snapshot = stream.snapshot()
        backend.feedback_observation_snapshot = lambda: replace(snapshot,
            input_start_history=snapshot.input_start_history[2:])
    sampler.capture_due(1.201 if problem == 'expired' else 1.101)
    assert sampler.summary['ordinary_deferred_votes'] == 0
    assert not requests


@pytest.mark.parametrize('calibration,grade', [(True, 'GREAT'), (False, 'unknown'), (False, 'PERFECT')])
def test_deferred_sampling_requires_formal_complete_great(calibration, grade):
    _, _, _, sampler, _, _ = deferred_candidate(calibration=calibration, grade=grade)
    assert sampler.summary['ordinary_deferred_candidates'] == 0


def test_short_window_second_post_is_timed_from_first_post():
    _, stream, _, sampler, _ = fixture()
    execute_ticket(stream, 1, 1.)
    snapshot = stream.snapshot()
    sampler.backend.feedback_observation_snapshot = lambda: replace(snapshot, next_judgement_lower_s=1.047)
    sampler.capture_due(1.001)
    sampler.capture_requested(1.026)
    sample_frame(sampler, 1, 1.030, 1.042)
    assert sampler.summary['ordinary_capture_posts'] == 1
    # 首图request已比post晚4ms，仍按首次post+30ms安排，且不能透支post预算。
    assert sampler.capture_due(1.050) == pytest.approx(1.056)
    sampler.capture_requested(1.056)
    sample_frame(sampler, 2, 1.056, 1.068)
    assert sampler.summary['ordinary_capture_posts'] == 2
    assert not sampler.capture_request_due(1.080)


def test_reused_poll_does_not_invalidate_frozen_great():
    _, stream, _, sampler, _, row = deferred_candidate()
    sample_frame(sampler, 2, 1.051, 1.070, reused=True)
    stream.observe_commit([row], 1.100, 1, 0., input_start_lower_s=1.086,
        input_clock_context=('simple', 0., 'probe-midpoint'))
    sampler.capture_due(1.101)
    assert sampler.summary['ordinary_deferred_votes'] == 1


@pytest.mark.parametrize('lower', [None, 1.04, 1.06])
def test_receipt_before_frame_processing_cannot_use_late_rx_as_input_lower(lower):
    _, stream, _, sampler, _ = fixture()
    execute_ticket(stream, 1, 1.)
    sampler.capture_due(1.001)
    sampler.capture_requested(1.026)
    row = dict(action_token=2, planned_engine_s=1.08, action_kind='tap', command='d', feedback_single_tap=True)
    stream.observe_commit([row], 1.12, 1, 0., execution_engine_s=1.10,
        execution_engine_uncertainty_ms=0., input_start_lower_s=lower,
        input_clock_context=('simple', 0., 'probe-midpoint'))
    assert sampler.fresh(dict(sequence=1, request_s=1.03, first_done_observed_s=1.06, reused=False), 1.10)
    sampler.observe_frame(_feedback_image(TimingFeedback.SLOW), 1.10)
    assert sampler.summary['direction_votes'] == 0


@pytest.mark.skipif(not native_engine.available(), reason='Native 未构建')
@pytest.mark.parametrize('random_enabled', [False, True])
def test_native_continuous_input_start_reaches_ticket_without_optional_observer(tmp_path, monkeypatch, random_enabled):
    from test_native_realtime_engine import _clock_causality_backend
    from agent.realtime.native_observation_clock import JLOG_DEVICE_UNCERTAINTY_S
    backend, feed, _ = _clock_causality_backend(tmp_path, monkeypatch)
    backend._simple_single_tap_feedback = True
    backend._random_great_feedback_enabled = random_enabled
    feed(1, 1000.)
    snapshot = backend.feedback_observation_snapshot()
    assert snapshot.input_start_history[0][2] == pytest.approx(10.1005 - .0005 - JLOG_DEVICE_UNCERTAINTY_S)
    assert snapshot.input_clock_context == (backend._run_id, 9., 'probe-midpoint')


def grace_sampler(*, calibration=False, applied=False, simple=True, second=8.):
    backend, _, _, sampler, requests = fixture(calibration=calibration)
    sampler.refresh_phase_status(0.)
    sampler._single_tap_first_effect = applied
    sampler._simple = simple
    sampler.votes.extend([(TimingFeedback.FAST, 1, 0.), (TimingFeedback.FAST, 2, second)])
    sampler._simple_direction_new = True
    return backend, sampler, requests


@pytest.mark.parametrize('times', [(36.992, 45.774, 48.975), (99.972, 107.842, 110.359)])
def test_initial_grace_preserves_two_real_independent_fast_votes(times):
    _, stream, _, sampler, requests = fixture()
    previous = times[0] - .1
    for token, at in enumerate(times, 1):
        cursor = previous + .25
        while cursor < at - .03:
            sample_frame(sampler, sampler.last_sequence + 1, cursor, cursor + .01)
            sampler.capture_due(cursor + .01)
            cursor += .25
        observe(stream, sampler, token, at, TimingFeedback.FAST, refreshed=True)
        previous = at + .055
    assert len(requests) == 1
    assert requests[0][2]['ordinary_action_tokens'] == (1, 2, 3)
    assert sampler.summary['ordinary_initial_grace_requests'] == 1
    assert sampler.summary['ordinary_initial_grace_accepted_requests'] == 1
    event = next(row for row in sampler.events if row['event'] == 'phase-request')
    assert event['initial_vote_grace_used']
    assert event['vote_span_seconds'] == pytest.approx(times[2] - times[0])


@pytest.mark.parametrize('now,second,expected', [(10., 8., 1), (10.000001, 8., 1),
    (12., 8., 1), (12.000001, 8., 0), (10.1, 6.1, 1), (10.100001, 6.1, 0)])
def test_initial_grace_exact_window_and_second_vote_age(now, second, expected):
    _, sampler, requests = grace_sampler(second=second)
    sampler._vote_direction(TimingFeedback.FAST, SimpleNamespace(action_token=3), now)
    assert len(requests) == expected
    assert sampler.summary['ordinary_initial_grace_requests'] == (expected if now > 10. else 0)


@pytest.mark.parametrize('problem', ['single', 'calibration', 'applied', 'other-model', 'duplicate', 'opposite'])
def test_initial_grace_does_not_expand_other_vote_qualification(problem):
    _, sampler, requests = grace_sampler(calibration=problem == 'calibration',
        applied=problem == 'applied', simple=problem != 'other-model')
    if problem == 'single':
        sampler.votes.pop()
    elif problem == 'duplicate':
        sampler.votes[1] = (TimingFeedback.FAST, 1, 8.)
    elif problem == 'opposite':
        sampler.votes[1] = (TimingFeedback.SLOW, 2, 8.)
    sampler._expire_votes(10.1)
    assert all(vote[2] != 0. for vote in sampler.votes)
    assert sampler.summary['ordinary_initial_grace_windows'] == 0
    assert not requests


def test_initial_grace_repeated_poll_and_delayed_confirmation_cannot_extend_deadline():
    _, sampler, requests = grace_sampler()
    for at in (10.01, 10.5, 11., 11.9, 12.):
        sampler._expire_votes(at)
    assert sampler.summary['ordinary_initial_grace_windows'] == 1
    assert sampler._initial_vote_grace_deadline == 12.
    sampler._vote_direction(TimingFeedback.FAST, SimpleNamespace(action_token=3), 12.0001, observed_s=11.99)
    assert not requests
    assert [vote[1] for vote in sampler.votes] == [2, 3]


@pytest.mark.parametrize('boundary', ['opposite', 'mixed', 'stop', 'phase'])
def test_initial_grace_trend_cannot_survive_conflicting_or_terminal_boundary(boundary):
    backend, sampler, requests = grace_sampler()
    sampler._expire_votes(10.1)
    if boundary == 'opposite':
        sampler._vote_direction(TimingFeedback.SLOW, SimpleNamespace(action_token=3), 10.2)
    elif boundary == 'mixed':
        sample_pixels(sampler, 10.2, 10.21, slow=1800, fast=1800)
    elif boundary == 'stop':
        backend._native_input_stop_requested.set()
        sampler.capture_due(10.2)
    else:
        sampler._reset_observation_epoch(10.2, 'test-phase-change')
    assert sampler._initial_vote_grace_pair is None
    assert all(vote[1] not in {1, 2} for vote in sampler.votes)
    assert not requests


def test_initial_grace_submission_is_counted_once_and_not_reissued_by_poll():
    _, sampler, requests = grace_sampler()
    sampler._vote_direction(TimingFeedback.FAST, SimpleNamespace(action_token=3), 11.9)
    for at in (11.91, 11.95, 12., 12.1):
        sampler.capture_due(at)
    assert len(requests) == 1
    assert sampler.summary['ordinary_initial_grace_requests'] == 1


def dense_sample(stream, sampler, token, at, pixels, *, lower=None, direction=TimingFeedback.FAST):
    execute_ticket(stream, token, at)
    if lower is not None:
        snapshot = stream.snapshot()
        history = (*snapshot.input_start_history[:-1], (*snapshot.input_start_history[-1][:2], lower,
            snapshot.input_start_history[-1][3]))
        sampler.backend.feedback_observation_snapshot = lambda: replace(snapshot, input_start_history=history)
    due = sampler.capture_due(at + .001)
    if due is not None and sampler.capture_request_due(due):
        sampler.capture_requested(due)
    sample_pixels(sampler, at + .03, at + .05,
        fast=pixels if direction is TimingFeedback.FAST else 0,
        slow=pixels if direction is TimingFeedback.SLOW else 0)


def dense_fixture():
    backend, stream, phase, sampler, requests = fixture()
    backend._random_great_feedback_enabled = False
    observe(stream, sampler, 1, 1., TimingFeedback.FAST)
    return backend, stream, phase, sampler, requests


def test_dense_groups_each_supply_only_one_vote_to_original_three_vote_request():
    _, stream, _, sampler, requests = dense_fixture()
    for token, at, pixels in ((2, 1.35, 1000), (3, 1.7, 1300), (4, 2.1, 1600),
            (5, 2.45, 1700), (6, 2.8, 1400), (7, 3.2, 1100)):
        dense_sample(stream, sampler, token, at, pixels)
    assert sampler.summary['ordinary_dense_direction_votes'] == 2
    assert sampler.summary['direction_votes'] == 3
    assert len(requests) == 1
    assert requests[0][0] == 45.
    assert requests[0][2]['ordinary_action_tokens'] == (1, 4, 7)
    records = sampler.sniff_report()['counted_direction_votes']
    assert [row['source'] for row in records] == ['ordinary', 'dense', 'dense']
    assert records[-1]['action_tokens'] == (5, 6, 7)
    import json
    json.dumps(sampler.sniff_report(), allow_nan=False)


@pytest.mark.parametrize('problem', ['static', 'random', 'calibration', 'applied', 'pending',
    'missing', 'overlap', 'sequence-gap', 'token-order', 'clock-context', 'time-gap', 'grade', 'deferred'])
def test_dense_fallback_requires_full_ordered_ordinary_evidence(problem):
    backend, stream, _, sampler, requests = dense_fixture()
    if problem == 'random':
        backend._random_great_feedback_enabled = True
    elif problem == 'calibration':
        sampler._calibration_feedback = True
    elif problem == 'applied':
        sampler._single_tap_first_effect = True
    elif problem == 'pending':
        sampler._pending_observed_s = 1.1
    elif problem == 'grade':
        sampler._grade_extractor = SimpleNamespace(scores=lambda _: dict(category='PERFECT'))
    elif problem == 'deferred':
        sampler._deferred_simple = (None, TimingFeedback.FAST, 99., 99., None, {})
    for token, at, pixels in ((2, 1.35, 1000), (3, 1.7, 1300), (4, 2.1, 1600)):
        if problem == 'missing':
            snapshot_method = backend.feedback_observation_snapshot
            backend.feedback_observation_snapshot = lambda read=snapshot_method: replace(read(), input_start_history=())
        if problem == 'sequence-gap' and token == 3:
            execute_ticket(stream, 100, 1.6)
        if problem == 'clock-context' and token == 3:
            sampler._dense_group[-1]['context'] = ('other',)
        if problem == 'time-gap' and token > 2:
            at += .25
        if problem == 'token-order' and token == 3:
            token = 1
        # pending/deferred只测试原采样资格；不能让假的待核票进入真实drain。
        if problem in {'pending', 'deferred'}:
            execute_ticket(stream, token, at)
            sampler._target = stream.snapshot().ticket
            sampler.frame_evidence = dict(request_s=at + .03, frame_sequence=token)
            sampler._frame_upper_s = at + .05
            sampler._dense_frame_pixels = (0, pixels)
            assert not sampler._dense_direction_candidate(TimingFeedback.FAST, sampler._target,
                stream.snapshot(), at + .05, False)
            continue
        dense_sample(stream, sampler, token, at, 1000 if problem == 'static' else pixels,
            lower=1.39 if problem == 'overlap' and token == 3 else None)
    assert sampler.summary['ordinary_dense_direction_votes'] == 0
    assert not requests


def test_dense_no_prior_vote_has_independent_warmup_and_reused_poll_is_ignored():
    backend, stream, _, sampler, _ = fixture()
    backend._random_great_feedback_enabled = False
    sample_pixels(sampler, .9, .92, fast=1800)
    for token, at, pixels in ((1, 1., 1000), (2, 1.35, 1300), (3, 1.7, 1600)):
        dense_sample(stream, sampler, token, at, pixels)
    assert sampler.summary['direction_votes'] == 0
    sample_pixels(sampler, 1.73, 1.76, fast=1600, reused=True)
    dense_sample(stream, sampler, 4, 2.1, 1700)
    assert sampler.summary['direction_votes'] == 1
    assert sampler.sniff_report()['counted_direction_votes'][0]['action_tokens'] == (2, 3, 4)


def test_dense_same_key_recheck_can_strengthen_but_never_add_another_token():
    _, stream, _, sampler, _ = dense_fixture()
    for token, at, pixels in ((2, 1.35, 1000), (3, 1.7, 1100), (4, 2.1, 1200)):
        dense_sample(stream, sampler, token, at, pixels)
    assert sampler.summary['ordinary_dense_direction_votes'] == 0
    sample_pixels(sampler, 2.17, 2.18, fast=1500)
    assert sampler.summary['ordinary_dense_direction_votes'] == 1
    sample_pixels(sampler, 2.19, 2.20, fast=1900)
    assert sampler.summary['ordinary_dense_direction_votes'] == 1


@pytest.mark.parametrize('boundary', ['blank', 'mixed', 'reverse', 'phase', 'stop'])
def test_dense_partial_group_is_cleared_by_invalid_context(boundary):
    backend, stream, _, sampler, _ = dense_fixture()
    dense_sample(stream, sampler, 2, 1.35, 1000)
    dense_sample(stream, sampler, 3, 1.7, 1300)
    if boundary == 'phase':
        sampler._reset_observation_epoch(1.8, 'test-epoch')
    elif boundary == 'stop':
        backend._native_input_stop_requested.set()
        sampler.capture_due(1.8)
    else:
        sample_pixels(sampler, 1.8, 1.82, fast=1400 if boundary == 'mixed' else 0,
            slow=1400 if boundary in {'mixed', 'reverse'} else 0)
    assert not sampler._dense_group


@pytest.mark.parametrize('last_at,expected', [(2.05, 0), (2.050001, 1)])
def test_dense_vote_strictly_follows_last_normal_exposure_by_one_second(last_at, expected):
    _, stream, _, sampler, _ = dense_fixture()
    for token, at, pixels in ((2, 1.35, 1000), (3, 1.7, 1300), (4, last_at, 1600)):
        dense_sample(stream, sampler, token, at, pixels)
    assert sampler.summary['ordinary_dense_direction_votes'] == expected


def test_normal_new_display_clears_partial_dense_group_and_cannot_be_reused():
    _, stream, _, sampler, _ = dense_fixture()
    dense_sample(stream, sampler, 2, 1.35, 1000)
    dense_sample(stream, sampler, 3, 1.7, 1300)
    observe(stream, sampler, 4, 2.1, TimingFeedback.FAST, refreshed=True)
    assert not sampler._dense_group
    assert sampler.summary['direction_votes'] == 2
    assert sampler.summary['ordinary_dense_direction_votes'] == 0
    sample_pixels(sampler, 2.17, 2.18, fast=1800)
    assert sampler.summary['direction_votes'] == 2


def test_deferred_vote_updates_dense_watermark_and_keeps_original_audit_times():
    backend, stream, _, sampler, _, row = deferred_candidate()
    backend._random_great_feedback_enabled = False
    stream.observe_commit([row], 1.100, 1, 0., input_start_lower_s=1.086,
        input_clock_context=('simple', 0., 'probe-midpoint'))
    sampler.capture_due(1.101)
    assert sampler._dense_counted_upper == 1.063
    record = sampler.sniff_report()['counted_direction_votes'][0]
    assert record['source'] == 'deferred'
    assert record['observed_s'] == 1.063
    assert record['confirmed_s'] == 1.101
    assert record['action_token'] == 1


def test_counted_vote_audit_is_bounded_and_survives_unmatched_frame_ring():
    _, sampler, _ = grace_sampler()
    sampler.votes.clear()
    for token in range(1, 70):
        sampler._simple_direction_new = True
        sampler._frame_upper_s = token * 20. + .05
        sampler._vote_direction(TimingFeedback.FAST, SimpleNamespace(action_token=token), token * 20.)
    assert len(sampler.sniff_report()['counted_direction_votes']) == 64
    assert sampler.sniff_report()['counted_direction_votes'][0]['action_token'] == 6
    sampler.sniff_records.clear()
    assert sampler.sniff_report()['counted_direction_votes'][-1]['action_token'] == 69
