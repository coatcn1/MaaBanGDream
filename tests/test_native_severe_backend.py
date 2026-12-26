from collections import deque
from dataclasses import replace
from types import SimpleNamespace

import pytest

from agent.realtime import native_play as play, native_engine
from agent.realtime.native_feedback_ticket import FeedbackTicketStream
from agent.realtime.native_visual_evidence import VisualEvidence
from test_native_life_feedback import _phase_backend


def visual(sign=1, *, second=False, frames=None, epoch=0):
    return VisualEvidence(run_id='test', epoch=epoch,
        frame_sequences=frames or ((11, 12, 13) if second else (1, 2, 3)),
        times_s=(21.1, 22.1, 23.4) if second else (15., 16.1, 17.2),
        lags_ms=(sign * 100.,) * 3 if second else (sign * 90.,) * 3,
        intervals_ms=(((80., 120.),) * 3 if sign > 0 else ((-120., -80.),) * 3) if second
            else (((70., 110.),) * 3 if sign > 0 else ((-110., -70.),) * 3))


def issue(backend, token=121, at=8.855):
    row = dict(action_token=token, planned_engine_s=at, action_kind='tap', command='d', feedback_single_tap=True)
    backend._feedback_tickets.observe_commit([row], at, 1, .5)
    backend._observed_action_tokens.add(token)


def backend_fixture(monkeypatch):
    monkeypatch.setattr(play, 'visual_joint_enabled', lambda: True)
    monkeypatch.setattr(play, 'visual_severe_enabled', lambda: True)
    backend, calls = _phase_backend()
    now = [17.31]
    backend._clock = lambda: now[0]
    backend._simple_single_tap_feedback = True
    backend._calibration_feedback = False
    backend._life_feedback_initial_step_ms = 30
    backend._feedback_tickets = FeedbackTicketStream('test')
    backend._observed_action_tokens = set()
    backend._session.supports_post_random_display_large_step = lambda: True
    backend._session.supports_ordinary_single_tap_45ms = lambda: True
    backend._session.apply_future_phase = lambda *args, **kwargs: calls.append((args, kwargs)) or 'applied'
    backend._session.future_phase_offset_ms = 45.
    backend._phase_receipts = deque((index, at, 2., 2., at, .5)
        for index, at in enumerate((16.9, 17., 17.1), 1))
    issue(backend)
    return backend, calls, now


def request(backend, *, second=False, sign=1, evidence=None, tokens=None, times=None, delta=None):
    return backend.request_future_phase(delta if delta is not None else sign * (30. if second else 45.),
        backend._clock(), ordinary_action_tokens=tokens or ((122,) if second else (121,)),
        joint_vote_times=times or ((20.15,) if second else (8.91,)),
        joint_visual_evidence=evidence if evidence is not None else visual(sign, second=second), severe_recovery=True)


def first_applied(backend, now, sign=1):
    assert request(backend, sign=sign)
    if isinstance(backend._session, SimpleNamespace):
        backend._session.future_phase_offset_ms = sign * 45.
    backend._consume_phase_candidate()
    assert backend.phase_status_snapshot().state == 'applied'
    backend._publish_phase_status(replace(backend.phase_status_snapshot(), first_adjusted_due_s=20. + sign * .045,
        first_affected_action_token=122, first_affected_chunk_sequence=2), 'effect-published')
    now[0] = 23.5
    issue(backend, 122, 20.1)
    backend._feedback_input_history = (play.NativeFeedbackInput('test', 20.1, 20.101, 122, 2, .5),)
    backend._phase_receipts = deque((index, at, 2., 2., at, .5)
        for index, at in enumerate((23.1, 23.2, 23.3), 10))


@pytest.mark.parametrize('sign', [-1, 1])
def test_old_signed_ticket_can_authorize_later_current_loop_detection(monkeypatch, sign):
    backend, calls, _ = backend_fixture(monkeypatch)
    assert request(backend, sign=sign)
    assert backend.phase_status_snapshot().feedback_source == 'severe-one-vote-visual'
    assert backend.phase_status_snapshot().original_observed_s == 17.31
    assert backend._phase_events[-1]['joint_vote_times_s'] == (8.91,)
    backend._consume_phase_candidate()
    assert calls == [((sign * 45., .5), dict(post_random_display_large_step=True))]
    assert backend._joint_phase_applied


@pytest.mark.parametrize('problem', ['mode-off', 'joint-off', 'calibration', 'ordinary-joint-tried',
    'prior-request', 'prior-effect', 'random-untrusted', 'not-executed', 'missing-ticket', 'expired',
    'two-tickets', 'fake', 'weak', 'wrong-step', 'pending', 'clock', 'direction'])
def test_severe_first_preserves_original_eligibility_and_never_falls_back_to_two_votes(monkeypatch, problem):
    backend, calls, now = backend_fixture(monkeypatch)
    evidence, tokens, times, delta = visual(), (121,), (8.91,), 45.
    if problem == 'mode-off': monkeypatch.setattr(play, 'visual_severe_enabled', lambda: False)
    if problem == 'joint-off': monkeypatch.setattr(play, 'visual_joint_enabled', lambda: False)
    if problem == 'calibration': backend._calibration_feedback = True
    if problem == 'ordinary-joint-tried': backend._joint_phase_attempted = True
    if problem == 'prior-request': backend._phase_sequence = 1
    if problem == 'prior-effect': backend._phase_owner_totals = {'feedback': 15.}
    if problem == 'random-untrusted': backend._random_great_feedback_disabled_reason = 'untrusted'
    if problem == 'not-executed': backend._observed_action_tokens.clear()
    if problem == 'missing-ticket': backend._feedback_tickets.events.clear()
    if problem == 'expired': now[0] = 18.910001
    if problem == 'two-tickets': tokens, times = (121, 122), (8.91, 9.)
    if problem == 'fake': evidence = SimpleNamespace(supports_severe=lambda **kwargs: True)
    if problem == 'weak': evidence = replace(evidence, lags_ms=(50.,) * 3)
    if problem == 'wrong-step': delta = 30.
    if problem == 'pending': backend._phase_slot = ('test', 1, 17., 15., 19.)
    if problem == 'clock': backend._clock_mapping_failure = 'invalid'
    if problem == 'direction': evidence = visual(-1)
    assert not request(backend, evidence=evidence, tokens=tokens, times=times, delta=delta)
    assert not calls


@pytest.mark.parametrize('problem', ['old-token', 'old-frames', 'epoch', 'wrong-sign', 'no-execution',
    'before-effect', 'untrusted-clock', 'unknown-boundary', 'wrong-cumulative', 'weak-residual', 'not-first-effect'])
def test_second_severe_requires_first_application_and_entirely_new_effect_bounded_evidence(monkeypatch, problem):
    backend, _, now = backend_fixture(monkeypatch)
    first_applied(backend, now)
    evidence, token, times, sign = visual(second=True), (122,), (20.15,), 1
    if problem == 'old-token': token, times = (121,), (8.91,)
    if problem == 'old-frames': evidence = replace(evidence, frame_sequences=(1, 2, 3))
    if problem == 'epoch': evidence = replace(evidence, epoch=1)
    if problem == 'wrong-sign': sign, evidence = -1, visual(-1, second=True)
    if problem == 'no-execution': backend._feedback_input_history = ()
    if problem == 'before-effect': backend._feedback_input_history = (play.NativeFeedbackInput('test', 19., 20.101, 122, 2, .5),)
    if problem == 'untrusted-clock': backend._feedback_input_history = (play.NativeFeedbackInput('test', 20.1, 20.101, 122, 2, 2.),)
    if problem == 'unknown-boundary': backend._publish_phase_status(replace(backend.phase_status_snapshot(), first_adjusted_due_s=None), 'test')
    if problem == 'wrong-cumulative': backend._phase_owner_totals['feedback'] = 60.
    if problem == 'weak-residual': evidence = replace(evidence, lags_ms=(80.,) * 3)
    if problem == 'not-first-effect': backend._publish_phase_status(replace(backend.phase_status_snapshot(), feedback_source='ordinary-single-tap'), 'test')
    assert not request(backend, second=True, sign=sign, evidence=evidence, tokens=token, times=times)
    assert not request(backend, second=True)


def test_severe_failure_consumes_qualification_and_ticket_cannot_enter_ordinary_three(monkeypatch):
    backend, _, _ = backend_fixture(monkeypatch)
    assert not request(backend, evidence=replace(visual(), lags_ms=(50.,) * 3))
    assert not request(backend)
    issue(backend, 122, 16.)
    issue(backend, 123, 16.1)
    assert not backend.request_future_phase(30., 17.31, ordinary_action_tokens=(121, 122, 123))
    assert backend._phase_request_rejection_reason == 'severe-vote-already-consumed'


def test_severe_consume_rechecks_age_switch_and_stop_without_relaxing_touch_gate(monkeypatch):
    backend, calls, now = backend_fixture(monkeypatch)
    assert request(backend)
    backend._compiler.phase_boundary_safe = lambda: False
    backend._consume_phase_candidate()
    assert not calls
    now[0] = 18.8
    backend._consume_phase_candidate()
    assert not calls
    assert backend.phase_status_snapshot().terminal_reason == 'severe-visual-evidence-expired-or-changed'


@pytest.mark.skipif(not native_engine.available(), reason='Native 未构建')
@pytest.mark.parametrize('sign', [-1, 1])
def test_true_cpp_severe_first_forty_five_then_new_evidence_thirty_at_most_twice(monkeypatch, sign):
    backend, _, now = backend_fixture(monkeypatch)
    session = native_engine.playback_session(publish=lambda chunk: True, clock=backend._clock)
    actions = [dict(kind='tap', due_s=at, lane=3, contact=-1, note_index=index,
        target_x=640, flick_direction=None) for index, at in enumerate((0., 20., 30., 40.))]
    assert session.arm(actions, {}) and session.start(0.) and session.publish()
    backend._session = session
    first_applied(backend, now, sign)
    assert session.future_phase_offset_ms == sign * 45.
    assert session.publish()
    assert request(backend, second=True, sign=sign)
    backend._consume_phase_candidate()
    assert backend.phase_status_snapshot().state == 'applied'
    assert session.future_phase_offset_ms == sign * 75.
    assert not request(backend, second=True, sign=sign)
    assert session.future_phase_offset_ms == sign * 75.


@pytest.mark.parametrize('change', ['severe-off', 'joint-off', 'cumulative', 'stop', 'clock'])
def test_severe_consumption_preserves_live_control_and_integrity_checks(monkeypatch, change):
    backend, calls, _ = backend_fixture(monkeypatch)
    assert request(backend)
    if change == 'severe-off': monkeypatch.setattr(play, 'visual_severe_enabled', lambda: False)
    elif change == 'joint-off': monkeypatch.setattr(play, 'visual_joint_enabled', lambda: False)
    elif change == 'cumulative': backend._phase_owner_totals = {'feedback': 15.}
    elif change == 'stop': backend._phase_closed = True
    else: backend._clock_mapping_failure = 'invalid'
    backend._consume_phase_candidate()
    assert not calls
    assert backend._phase_slot is None
    assert backend._phase_slot_joint is None
    assert backend._phase_slot_severe is None


def test_after_severe_only_unused_new_three_votes_use_ordinary_gate(monkeypatch):
    backend, _, now = backend_fixture(monkeypatch)
    first_applied(backend, now)
    issue(backend, 123, 22.)
    issue(backend, 124, 22.1)
    assert not backend.request_future_phase(30., now[0], ordinary_action_tokens=(121, 123, 124))
    assert backend._phase_request_rejection_reason == 'severe-vote-already-consumed'
    assert not backend.request_future_phase(45., now[0], ordinary_action_tokens=(122, 123, 124))
    assert backend.request_future_phase(30., now[0], ordinary_action_tokens=(122, 123, 124))
