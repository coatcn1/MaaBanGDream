from dataclasses import replace
from collections import deque
from types import SimpleNamespace

import pytest

from agent.realtime import native_life_feedback as life, native_play as play, native_engine
from agent.realtime.native_visual_evidence import VisualEvidence
from agent.realtime.native_feedback_ticket import FeedbackTicketStream
from agent.realtime.timing_feedback import TimingFeedback
from test_native_simple_single_tap import fixture, observe, sample_frame
from test_native_life_feedback import _phase_backend


def evidence(run='simple', sign=1, end=2.02):
    return VisualEvidence(run_id=run, epoch=0, frame_sequences=(1, 2, 3),
        times_s=(end - 1.4, end - .7, end), lags_ms=tuple(sign * x for x in (26., 25., 27.)),
        intervals_ms=((5., 45.),) * 3 if sign > 0 else ((-45., -5.),) * 3)


def enabled(monkeypatch):
    monkeypatch.setattr(life, 'visual_joint_enabled', lambda: True)
    monkeypatch.setattr(play, 'visual_joint_enabled', lambda: True)


def first_vote(monkeypatch, *, accepted=True):
    enabled(monkeypatch)
    backend, stream, phase, sampler, requests = fixture()
    if not accepted:
        def reject(*args, **kwargs):
            requests.append((args, kwargs))
            return False
        backend.request_future_phase = reject
    observe(stream, sampler, 1, 1., TimingFeedback.FAST)
    for at in (1.2, 1.45, 1.7):
        sample_frame(sampler, sampler.last_sequence + 1, at, at + .01)
    return backend, stream, phase, sampler, requests


@pytest.mark.parametrize('accepted', [True, False])
def test_joint_second_vote_consumes_both_and_third_never_reissues(monkeypatch, accepted):
    _, stream, _, sampler, requests = first_vote(monkeypatch, accepted=accepted)
    sampler.set_visual_evidence(evidence())
    observe(stream, sampler, 2, 2., TimingFeedback.FAST, refreshed=True)
    assert len(requests) == 1
    assert sampler.summary['joint_requests'] == 1
    assert sampler.summary['joint_accepted_requests' if accepted else 'joint_rejected_requests'] == 1
    assert not sampler.votes and sampler._visual_evidence is None
    sampler.set_visual_evidence(evidence(end=2.3))
    observe(stream, sampler, 3, 2.3, TimingFeedback.FAST, refreshed=True)
    assert len(requests) == 1
    if accepted:
        assert requests[0][0] == 15.
        assert requests[0][2]['ordinary_action_tokens'] == (1, 2)


@pytest.mark.parametrize('problem', ['missing', 'duck', 'stale', 'opposite', 'later-than-second',
    'calibration', 'effect', 'disabled', 'scene', 'duplicate', 'over-ten-seconds', 'stop'])
def test_no_joint_without_original_two_votes_and_live_visual_evidence(monkeypatch, problem):
    backend, _, _, sampler, requests = first_vote(monkeypatch)
    sampler.votes.append((TimingFeedback.FAST, 2, 2.055))
    value = evidence(sign=-1 if problem == 'opposite' else 1,
        end=.5 if problem == 'stale' else 2.1 if problem == 'later-than-second' else 2.02)
    if problem == 'missing': value = None
    if problem == 'duck': value = SimpleNamespace(supports=lambda **kwargs: True)
    sampler.set_visual_evidence(value)
    if problem == 'calibration': sampler._calibration_feedback = True
    if problem == 'effect': sampler._single_tap_first_effect = True
    if problem == 'disabled': monkeypatch.setattr(life, 'visual_joint_enabled', lambda: False)
    if problem == 'scene': sampler.scene_valid = False
    if problem == 'duplicate': sampler.votes[1] = (TimingFeedback.FAST, 1, 2.055)
    if problem == 'over-ten-seconds': sampler.votes[0] = (TimingFeedback.FAST, 1, -9.)
    if problem == 'stop': backend._native_input_stop_requested.set()
    assert not sampler._try_joint_phase(TimingFeedback.FAST, 2.055)
    assert not requests


def test_trend_clear_fences_old_visual_object_until_new_measurements(monkeypatch):
    _, _, _, sampler, _ = first_vote(monkeypatch)
    old = evidence()
    sampler.set_visual_evidence(old)
    sampler._clear_trend('mixed-feedback')
    sampler.set_visual_evidence(old)
    assert sampler._visual_evidence is None
    sampler.set_visual_evidence(evidence(end=2.2))
    assert sampler._visual_evidence.end_s == 2.2


def backend_fixture():
    backend, calls = _phase_backend()
    backend._clock = lambda: 2.055
    backend._simple_single_tap_feedback = True
    backend._feedback_tickets = FeedbackTicketStream('test')
    backend._observed_action_tokens = {1, 2}
    backend._phase_receipts = deque((i, at, 2., 2., at, .5) for i, at in enumerate((1.8, 1.9, 2.), 1))
    for token, at in ((1, 1.), (2, 2.)):
        row = dict(action_token=token, planned_engine_s=at, action_kind='tap', command='d', feedback_single_tap=True)
        backend._feedback_tickets.observe_commit([row], at, 1, .5)
    return backend, calls


def request(backend, *, value=None, delta=15., tokens=(1, 2), times=(1.055, 2.055)):
    return backend.request_future_phase(delta, 2.055, ordinary_action_tokens=tokens,
        joint_visual_evidence=evidence('test', sign=1 if delta > 0 else -1) if value is None else value,
        joint_vote_times=times)


@pytest.mark.parametrize('problem', ['off', 'duplicate', 'not-executed', 'no-ticket', 'stale', 'opposite',
    'later-than-vote', 'calibration', 'effect', 'wrong-step', 'duck', 'no-times', 'random-untrusted'])
def test_backend_independently_rejects_untrusted_joint_without_lowering_three_vote_gate(monkeypatch, problem):
    enabled(monkeypatch)
    backend, _ = backend_fixture()
    tokens, times, value, delta = (1, 2), (1.055, 2.055), evidence('test'), 15.
    if problem == 'off': monkeypatch.setattr(play, 'visual_joint_enabled', lambda: False)
    if problem == 'duplicate': tokens = (1, 1)
    if problem == 'not-executed': backend._observed_action_tokens = {1}
    if problem == 'no-ticket': backend._feedback_tickets = None
    if problem == 'stale': value = evidence('test', end=.4)
    if problem == 'opposite': value = evidence('test', sign=-1)
    if problem == 'later-than-vote': value = evidence('test', end=2.06)
    if problem == 'calibration': backend._calibration_feedback = True
    if problem == 'effect': backend._phase_owner_totals = {'feedback': 15.}
    if problem == 'wrong-step': delta = 30.
    if problem == 'duck': value = SimpleNamespace(supports=lambda **kwargs: True)
    if problem == 'no-times': times = None
    if problem == 'random-untrusted': backend._random_great_feedback_disabled_reason = 'untrusted'
    assert not request(backend, value=value, delta=delta, tokens=tokens, times=times)
    assert not backend.request_future_phase(30., 2.055, ordinary_action_tokens=(1, 2))
    assert backend._phase_slot is None


@pytest.mark.skipif(not native_engine.available(), reason='Native 未构建')
@pytest.mark.parametrize('delta', [-15., 15.])
def test_joint_real_cpp_accepts_fifteen_once_through_original_owner_gates(monkeypatch, delta):
    enabled(monkeypatch)
    backend, _ = backend_fixture()
    session = native_engine.playback_session(publish=lambda chunk: True, clock=backend._clock)
    actions = [dict(kind='tap', due_s=at, lane=3, contact=-1, note_index=index, target_x=640, flick_direction=None)
        for index, at in enumerate((0., 4., 6.))]
    assert session.arm(actions, {}) and session.start(0.) and session.publish()
    backend._session = session
    assert request(backend, delta=delta)
    assert backend.phase_status_snapshot().feedback_source == 'joint-two-vote-visual'
    backend._consume_phase_candidate()
    assert backend.phase_status_snapshot().state == 'applied'
    assert session.future_phase_offset_ms == delta
    backend._consume_phase_candidate()
    assert session.future_phase_offset_ms == delta
    assert not request(backend, delta=delta)


def test_joint_expiring_while_waiting_for_touch_never_applies(monkeypatch):
    enabled(monkeypatch)
    backend, calls = backend_fixture()
    assert request(backend)
    backend._compiler.phase_boundary_safe = lambda: False
    backend._consume_phase_candidate()
    assert not calls
    backend._clock = lambda: 3.6
    backend._consume_phase_candidate()
    assert not calls
    assert backend.phase_status_snapshot().terminal_reason == 'joint-visual-evidence-expired'


def test_after_joint_effect_old_third_vote_is_rejected_and_only_new_three_use_thirty(monkeypatch):
    from agent.realtime.native_play import NativePhaseStatus
    _, stream, phase, sampler, requests = first_vote(monkeypatch)
    sampler.set_visual_evidence(evidence())
    observe(stream, sampler, 2, 2., TimingFeedback.FAST, refreshed=True)
    phase[0] = NativePhaseStatus('simple', 1, state='applied', owner='feedback',
        original_observed_s=requests[0][1], delta_ms=15., cumulative_phase_ms=15.,
        first_adjusted_due_s=2.5, first_affected_chunk_sequence=1,
        first_affected_action_token=4, event_cursor=1)
    sampler.refresh_phase_status(2.2)
    assert sampler._single_tap_first_effect
    observe(stream, sampler, 3, 2.3, TimingFeedback.FAST, refreshed=True)
    assert len(requests) == 1 and not sampler.votes
    for token, at in ((4, 2.6), (5, 2.9), (6, 3.2)):
        sampler.set_visual_evidence(evidence(end=at))
        observe(stream, sampler, token, at, TimingFeedback.FAST, refreshed=True)
    assert len(requests) == 2
    assert [row[0] for row in requests] == [15., 30.]
    assert requests[1][2]['ordinary_action_tokens'] == (4, 5, 6)
    assert sampler.summary['joint_requests'] == 1


@pytest.mark.parametrize('change', ['missing', 'opposite'])
def test_visual_invalidation_revokes_pending_joint_before_owner_apply(monkeypatch, change):
    enabled(monkeypatch)
    backend, calls = backend_fixture()
    assert request(backend)
    sampler = life.NativeLifeFeedback(backend, detector=SimpleNamespace(scores=lambda _: dict(category='GREAT')))
    sampler._phase_status = backend.phase_status_snapshot()
    sampler._joint_attempted = True
    sampler._joint_first_vote_s = 1.055
    sampler._pending_observed_s = 2.055
    sampler._pending_sequence = sampler._phase_status.request_sequence
    sampler._joint_request_sequence = sampler._phase_status.request_sequence
    sampler._joint_request_observed_s = 2.055
    sampler.set_visual_evidence(None if change == 'missing' else evidence('test', sign=-1))
    backend._consume_phase_candidate()
    assert not calls
    assert backend.phase_status_snapshot().state == 'revoked'


def test_backend_after_joint_requires_fresh_three_tokens_and_thirty_step(monkeypatch):
    enabled(monkeypatch)
    backend, _ = backend_fixture()
    backend._joint_phase_applied = True
    backend._joint_consumed_tokens = (1, 2)
    backend.phase_effect_snapshot = lambda: SimpleNamespace(first_affected_action_token=3)
    backend._session.supports_post_random_display_large_step = lambda: True
    for token in (3, 4, 5):
        row = dict(action_token=token, planned_engine_s=2., action_kind='tap', command='d', feedback_single_tap=True)
        backend._feedback_tickets.observe_commit([row], 2., 1, .5)
        backend._observed_action_tokens.add(token)
    assert not backend.request_future_phase(30., 2.055, ordinary_action_tokens=(1, 2, 3))
    assert not backend.request_future_phase(45., 2.055, ordinary_action_tokens=(3, 4, 5))
    assert backend.request_future_phase(30., 2.055, ordinary_action_tokens=(3, 4, 5))


@pytest.mark.parametrize('prior', ['rejected', 'applied', 'unknown-sequence'])
@pytest.mark.parametrize('value', [None, 'opposite'])
def test_visual_invalidation_cannot_revoke_later_ordinary_pending(monkeypatch, prior, value):
    enabled(monkeypatch)
    backend, calls = backend_fixture()
    assert request(backend)
    if prior == 'applied':
        backend._consume_phase_candidate()
    else:
        backend.revoke_future_phase('test-rejected', expected_sequence=1)
    assert backend._phase_slot_joint is None
    assert backend.request_future_phase(15., 2.055)
    status = backend.phase_status_snapshot()
    sampler = life.NativeLifeFeedback(backend, detector=SimpleNamespace(scores=lambda _: dict(category='GREAT')))
    sampler._phase_status = status
    sampler._joint_attempted = True
    sampler._joint_first_vote_s = 1.055
    sampler._pending_observed_s = 2.055
    sampler._pending_sequence = status.request_sequence
    sampler._joint_request_sequence = None if prior == 'unknown-sequence' else 1
    sampler._joint_request_observed_s = 2.055
    slot = backend._phase_slot
    sampler.set_visual_evidence(None if value is None else evidence('test', sign=-1))
    assert backend._phase_slot == slot
    assert backend.phase_status_snapshot().state == 'requested'


def test_sampler_records_real_joint_sequence_before_revocation(monkeypatch):
    enabled(monkeypatch)
    backend, calls = backend_fixture()
    sampler = life.NativeLifeFeedback(backend, detector=SimpleNamespace(scores=lambda _: dict(category='GREAT')))
    sampler.observe_scene(0., visible=True)
    sampler.refresh_phase_status(2.055)
    sampler.votes.append((TimingFeedback.FAST, 1, 1.055))
    sampler._simple_direction_new = True
    sampler.set_visual_evidence(evidence('test'))
    sampler._vote_direction(TimingFeedback.FAST, SimpleNamespace(action_token=2), 2.055)
    assert sampler._joint_request_sequence == backend.phase_status_snapshot().request_sequence == 1
    sampler.set_visual_evidence(None)
    backend._consume_phase_candidate()
    assert not calls
    assert backend.phase_status_snapshot().state == 'revoked'
