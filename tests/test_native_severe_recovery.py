from dataclasses import replace

import pytest

from agent.realtime import native_life_feedback as life
from agent.realtime.native_play import NativePhaseStatus
from agent.realtime.native_visual_evidence import VisualEvidence
from agent.realtime.timing_feedback import TimingFeedback
from test_native_simple_single_tap import fixture, observe, sample_frame


def window(sign=1, end=17.31, shift=0):
    return VisualEvidence('simple', 0, (21 + shift, 22 + shift, 23 + shift),
        (end - 2.20, end - 1.19, end), tuple(sign * v for v in (95., 96.58, 94.7)),
        tuple(tuple(sorted((sign * a, sign * b))) for a, b in ((73., 111.), (67., 112.), (81., 103.))))


@pytest.fixture(autouse=True)
def enable(monkeypatch):
    monkeypatch.setattr(life, 'visual_joint_enabled', lambda: True)
    monkeypatch.setattr(life, 'visual_severe_enabled', lambda: True)


def first(sign=1, *, accept=True):
    backend, stream, state, sampler, requests = fixture()
    def submit(delta, now, **kwargs):
        requests.append((delta, now, kwargs))
        if accept:
            state[0] = NativePhaseStatus('simple', len(requests), owner='feedback',
                state='requested', original_observed_s=now, delta_ms=delta,
                feedback_source='severe-one-vote-visual', cumulative_phase_ms=(len(requests) - 1) * 45. * sign)
        return accept
    backend.request_future_phase = submit
    observe(stream, sampler, 121, 8.855, TimingFeedback.FAST if sign > 0 else TimingFeedback.SLOW)
    assert len(sampler.votes) == 1
    return backend, stream, state, sampler, requests


def keep_fresh(sampler, until):
    # 模拟持续采样，超过半秒的真实断流必须清空之前的票。
    while until - sampler.last_fresh_at > .3:
        at = sampler.last_fresh_at + .25
        sample_frame(sampler, sampler.last_sequence + 1, at - .01, at)


@pytest.mark.parametrize('sign', [1, -1])
def test_one_vote_then_delayed_strong_window_uses_only_fresh_frames_and_new_effect(sign):
    _, stream, state, sampler, requests = first(sign)
    keep_fresh(sampler, 17.31)
    sampler.set_visual_evidence(window(sign))
    sample_frame(sampler, sampler.last_sequence, 17.33, 17.35, reused=True)
    assert not requests
    sample_frame(sampler, sampler.last_sequence + 1, 17.39, 17.403)
    assert len(requests) == 1 and requests[0][0] == 45. * sign
    assert requests[0][2]['severe_recovery'] and requests[0][2]['ordinary_action_tokens'] == (121,)
    assert not sampler.votes and sampler._visual_evidence is None
    state[0] = replace(state[0], state='applied', cumulative_phase_ms=45. * sign, event_cursor=2,
        first_adjusted_due_s=17.9, first_affected_chunk_sequence=1, first_affected_action_token=123)
    sampler.refresh_phase_status(17.8)
    keep_fresh(sampler, 20.5)
    sampler.set_visual_evidence(window(sign, 20.4, 20))
    assert not sampler._try_severe_recovery(20.45, set())
    sampler.set_visual_evidence(None)
    observe(stream, sampler, 124, 20.6, TimingFeedback.FAST if sign > 0 else TimingFeedback.SLOW,
            refreshed=True)
    assert len(sampler.votes) == 1
    # 若输入调整已覆盖了大部分视觉偏移，不能再按原始 70ms 重复发起请求。
    small = replace(window(sign, 21., 30), lags_ms=(70. * sign,) * 3,
                    intervals_ms=(tuple(sorted((64. * sign, 78. * sign))),) * 3)
    sampler.set_visual_evidence(small)
    assert not sampler._try_severe_recovery(21.02, set())
    keep_fresh(sampler, 22.)
    sampler.set_visual_evidence(window(sign, 22., 40))
    sample_frame(sampler, sampler.last_sequence + 1, 22.03, 22.05)
    assert [r[0] for r in requests] == [45. * sign, 30. * sign]
    assert requests[1][2]['ordinary_action_tokens'] == (124,)
    assert sampler.summary['severe_requests'] == 2
    assert not sampler.votes


@pytest.mark.parametrize('problem', ['opposite', 'weak', 'near-zero', 'duplicate', 'cross-run',
    'stale', 'expired-vote', 'two-votes', 'guard', 'pending', 'calibration', 'stop', 'ordinary-applied',
    'disabled', 'mixed', 'joint-tried', 'intentional'])
def test_refused_evidence_does_not_spend_or_create_votes(monkeypatch, problem):
    backend, _, _, sampler, requests = first()
    now, value = 17.4, window()
    if problem == 'opposite': value = window(-1)
    if problem == 'weak': value = replace(value, lags_ms=(60.,) * 3, intervals_ms=((50., 70.),) * 3)
    if problem == 'near-zero': value = replace(value, intervals_ms=((0., 100.),) + value.intervals_ms[1:])
    if problem == 'duplicate': value = replace(value, frame_sequences=(1, 2, 2))
    if problem == 'cross-run': value = replace(value, run_id='another')
    if problem == 'stale': value = window(end=15.)
    if problem == 'expired-vote': now, value = 19., window(end=18.8)
    if problem == 'two-votes': sampler.votes.append((TimingFeedback.FAST, 122, 9.))
    if problem == 'guard': sampler._guard_active = True
    if problem == 'pending': sampler._pending_observed_s = 17.3
    if problem == 'calibration': sampler._calibration_feedback = True
    if problem == 'stop': backend._native_input_stop_requested.set()
    if problem == 'ordinary-applied': sampler._single_tap_first_effect = True
    if problem == 'disabled': monkeypatch.setattr(life, 'visual_severe_enabled', lambda: False)
    if problem == 'joint-tried': sampler._joint_attempted = True
    if problem == 'intentional': backend._random_great_judgement_suppressed = True
    sampler.set_visual_evidence(value)
    before = list(sampler.votes)
    assert not sampler._try_severe_recovery(now, {TimingFeedback.SLOW} if problem == 'mixed' else set())
    assert not requests and list(sampler.votes) == before


def test_rejected_severe_cannot_reissue_with_old_vote_or_erase_ordinary_feedback():
    _, stream, _, sampler, requests = first(accept=False)
    keep_fresh(sampler, 17.4)
    sampler.set_visual_evidence(window())
    assert sampler._try_severe_recovery(17.4, set())
    assert not sampler.votes
    for i in range(3):
        keep_fresh(sampler, 17.7 + i)
        sampler.set_visual_evidence(window(end=17.6 + i, shift=i + 4))
        observe(stream, sampler, 150 + i, 17.7 + i, TimingFeedback.FAST, refreshed=True)
    assert len(requests) == 2
    assert requests[-1][2]['ordinary_action_tokens'] == (150, 151, 152)
    assert not requests[-1][2].get('severe_recovery')


def test_pending_can_only_be_revoked_by_matching_sequence():
    backend, _, _, sampler, requests = first()
    calls = []
    backend.revoke_future_phase = lambda *a, **kw: calls.append(kw)
    sampler.set_visual_evidence(window())
    assert sampler._try_severe_recovery(17.4, set())
    sampler.set_visual_evidence(window(end=17.5))
    assert not calls
    sampler.set_visual_evidence(None)
    assert calls == [dict(owner='feedback', expected_sequence=1)]
    sampler._phase_status = replace(sampler._phase_status, request_sequence=2,
                                   feedback_source='ordinary-single-tap')
    sampler.set_visual_evidence(None)
    assert len(calls) == len(requests) == 1


@pytest.mark.parametrize('pending', [False, True])
def test_opposite_without_ticket_fences_severe_vote_even_after_blank(pending):
    backend, _, _, sampler, requests = first()
    keep_fresh(sampler, 17.31)
    calls = []
    backend.revoke_future_phase = lambda *a, **kw: calls.append(kw)
    sampler.set_visual_evidence(window())
    if pending:
        sample_frame(sampler, sampler.last_sequence + 1, 17.32, 17.34)
        assert len(requests) == 1
    sample_frame(sampler, sampler.last_sequence + 1, 17.36, 17.38, TimingFeedback.SLOW)
    sample_frame(sampler, sampler.last_sequence + 1, 17.4, 17.42)
    assert len(requests) == int(pending)
    assert calls == ([dict(owner='feedback', expected_sequence=1)] if pending else [])
    if not pending:
        assert len(sampler.votes) == 1
        sampler.set_visual_evidence(window(end=17.52, shift=5))
        sample_frame(sampler, sampler.last_sequence + 1, 17.55, 17.57)
        assert not requests
