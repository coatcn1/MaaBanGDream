from collections import deque
from dataclasses import replace
from types import SimpleNamespace

import pytest

from agent.realtime import native_engine, native_play as play, runtime_flags
from agent.realtime.native_visual_evidence import VisualEvidence
from agent.realtime.native_feedback_ticket import FeedbackTicketStream
from agent.realtime.native_life_feedback import NativeLifeFeedback
from test_native_continuous_fast import execute, row
from test_native_joint_feedback import backend_fixture, enabled
from test_native_simple_single_tap import fixture, sample_pixels


def _waits(estimator, values):
    for v in values:
        estimator.observe(dict(command='w 8', cost_ms=8 + v))
    return estimator.estimate(.5)


@pytest.mark.skipif(not native_engine.available(), reason='Native 未构建')
@pytest.mark.parametrize('debt', [-60., 0., 10., 120.])
def test_burst_capacity_spends_only_existing_positive_residual(debt):
    def replay(active):
        compiler = native_engine.touch_script_compiler(offsets={'wait_ms': 1.})
        compiler.set_wait_cost_recovery_enabled(True)
        compiler.set_burst_recovery_enabled(active)
        compiler.add_residual_ms(debt)
        actions = [dict(kind='tap', lane=i % 7, due_s=.05 + .025 * i, contact=-1,
                        target_x=-1., flick_direction=None) for i in range(10)]
        script = compiler.compile(actions, {'judgement_y': 590.}, 0., True, .4)
        return script, compiler.timing_trial_report()['residual_ms']

    original, before = replay(False)
    guarded, after = replay(True)
    if debt <= 10.:
        assert (original, before) == (guarded, after)
    else:
        assert 0. <= after < before
        waits = lambda script: [int(s.split()[1]) for s in script if s.startswith('w ')]
        assert sum(waits(original)) - sum(waits(guarded)) == pytest.approx(before - after, abs=1.)
        assert all(x > 0 for x in waits(guarded))
        assert [s for s in guarded if not s.startswith('w ')] == [s for s in original if not s.startswith('w ')]


@pytest.mark.parametrize('active', [False, True])
def test_mixed_wait_burst_does_not_multiply_without_hiding_sustained_load(monkeypatch, active):
    monkeypatch.setattr(runtime_flags, '_recovery_guard', active)
    estimator = play._WaitCostEstimator()
    base = _waits(estimator, [.2, 1.8] * 32)
    predicted = _waits(estimator, [18., 4., 3., .5] * 10)
    assert predicted == base if active else predicted > 2.
    assert estimator.report()['burst_holds'] == int(active)
    assert _waits(estimator, [4.] * 64) == 4.
    assert _waits(estimator, [1.] * 64) == 1.
    estimator.reset()
    assert estimator.report()['burst_holds'] == 0
    assert _waits(estimator, [3.] * 64) == 3.


def _evidence(run='simple', sign=1):
    return VisualEvidence(run, 0, (10, 20, 30), (2.2, 3.2, 4.2),
        tuple(sign * v for v in (71., 87., 96.)),
        tuple(tuple(sorted((sign * low, sign * high))) for low, high in
              ((37., 105.), (57., 112.), (68., 117.))))


def _effect(run='simple', sign=1, at=.45):
    return play.NativePhaseStatus(run, 1, state='applied', owner='feedback',
        original_observed_s=at, delta_ms=45. * sign, cumulative_phase_ms=45. * sign,
        owner_cumulative_phase_ms=45. * sign, first_adjusted_due_s=.6,
        first_affected_chunk_sequence=1, first_affected_action_token=4,
        event_cursor=3, feedback_source='ordinary-single-tap')


def _tap(stream, sampler, token, at, context=('run', 1), intentional=False):
    sample_pixels(sampler, at - .02, at - .01)
    execute(stream, [row(token, token, at, single=True, intentional=intentional)], at, context=context)
    sampler.capture_due(at + .001)
    sample_pixels(sampler, at + .03, at + .04, fast=2100)


@pytest.mark.parametrize('case', ['ok', 'off', 'clock', 'opposite', 'reused', 'random', 'old', 'missing'])
def test_fresh_visual_after_two_new_votes_cannot_reissue(monkeypatch, case):
    enabled(monkeypatch)
    monkeypatch.setattr(runtime_flags, '_recovery_guard', case != 'off')
    backend, stream, phase, _, requests = fixture()
    backend._continuous_fast_feedback = True
    stream = FeedbackTicketStream('simple', random_great_feedback_guard_enabled=True)
    backend.feedback_observation_snapshot = stream.snapshot
    sampler = NativeLifeFeedback(backend, detector=SimpleNamespace(scores=lambda _: dict(category='GREAT')))
    sampler.observe_scene(0., visible=True)
    for token in range(1, 4):
        _tap(stream, sampler, token, token * .12)
    assert [r[0] for r in requests] == [45.]
    phase[0] = _effect(at=requests[0][1])
    sampler.refresh_phase_status(.55)
    for n in range(2, 7):
        sample_pixels(sampler, n * .3, n * .3 + .01)
    _tap(stream, sampler, 4, 2.)
    for n in range(7, 11):
        sample_pixels(sampler, n * .3, n * .3 + .01)
    _tap(stream, sampler, 5, 3.1, context=('run', 2 if case == 'clock' else 1),
         intentional=case == 'random')
    for n in range(11, 14):
        sample_pixels(sampler, n * .3, n * .3 + .01, slow=2000 if case == 'opposite' and n == 12 else 0)
    if case != 'missing':
        evidence = _evidence()
        if case == 'old':
            evidence = replace(evidence, times_s=(.5, 2.1, 4.2))
        sampler.set_visual_evidence(evidence)
    sample_pixels(sampler, 4.21, 4.22, reused=case == 'reused')
    assert len(requests) == (2 if case == 'ok' else 1)
    if case == 'ok':
        assert requests[-1][0] == 30.
        assert requests[-1][2]['ordinary_action_tokens'] == (4, 5)
        assert not sampler.votes
        sampler.set_visual_evidence(evidence)
        sample_pixels(sampler, 4.31, 4.32, fast=2000)
        assert len(requests) == 2 and sampler.summary['direction_votes'] == 5


def _owner(monkeypatch, sign=1):
    enabled(monkeypatch)
    monkeypatch.setattr(runtime_flags, '_recovery_guard', True)
    b, calls = backend_fixture()
    b._clock = lambda: 4.24
    b._phase_sequence = 1
    b._phase_status = b._phase_last_applied_status = _effect('test', sign)
    b._phase_owner_totals = {'feedback': 45. * sign, 'game-clock': 0.}
    b._phase_receipts = deque((i, at, 2., 2., at, .5) for i, at in enumerate((4., 4.1, 4.2), 1))
    b._session.supports_post_random_display_large_step = lambda: True
    b._session.future_phase_offset_ms = 75. * sign
    b._session.apply_future_phase = lambda *args, **kw: calls.append((args, kw)) or 'applied'
    b._observed_action_tokens = {4, 5}
    b._feedback_input_history = tuple(play.NativeFeedbackInput('test', at, at, t, 1, .5)
        for t, at in ((4, 2.), (5, 3.1)))
    for t, at in ((4, 2.), (5, 3.1)):
        execute(b._feedback_tickets, [row(t, t, at, single=True)], at)
    return b, calls, dict(ordinary_action_tokens=(4, 5), joint_visual_evidence=_evidence('test', sign),
        joint_vote_times=(2.04, 3.14), followup_sequence=1)


@pytest.mark.parametrize('sign', [1, -1])
def test_owner_consumes_once_after_safe_contact_boundary(monkeypatch, sign):
    b, calls, kw = _owner(monkeypatch, sign)
    assert b.request_future_phase(sign * 30., 4.24, **kw)
    b._compiler.phase_boundary_safe = lambda: False
    b._consume_phase_candidate()
    assert not calls
    b._compiler.phase_boundary_safe = lambda: True
    b._consume_phase_candidate()
    b._consume_phase_candidate()
    assert calls == [((sign * 30., .5), dict(post_random_display_large_step=True))]
    assert b.phase_owner_cumulative('feedback') == 75. * sign
    assert not b.request_future_phase(sign * 30., 4.24, **kw)


@pytest.mark.parametrize('case', ['duplicate', 'missing', 'before', 'wrong-sequence', 'opposite',
    'stale', 'weak', 'uncertain', 'falling', 'random', 'calibration', 'pending-change', 'pending-expiry'])
def test_owner_rechecks_new_tokens_and_subtracts_actual_phase(monkeypatch, case):
    b, calls, kw = _owner(monkeypatch)
    e = kw['joint_visual_evidence']
    if case == 'duplicate':
        kw['ordinary_action_tokens'] = (4, 4)
    if case == 'missing':
        b._observed_action_tokens.clear()
    if case == 'before':
        b._feedback_input_history = (replace(b._feedback_input_history[0], actual_s=.5), b._feedback_input_history[1])
    if case == 'wrong-sequence':
        kw['followup_sequence'] = 2
    if case == 'opposite':
        kw['joint_visual_evidence'] = _evidence('test', -1)
    if case == 'stale':
        b._clock = lambda: 5.8
    if case == 'weak':
        kw['joint_visual_evidence'] = replace(e, lags_ms=(70., 74., 75.))
    if case == 'uncertain':
        kw['joint_visual_evidence'] = replace(e, intervals_ms=((40., 105.),) * 3)
    if case == 'falling':
        kw['joint_visual_evidence'] = replace(e, lags_ms=(96., 87., 71.))
    if case == 'random':
        b._random_great_feedback_disabled_reason = 'identity'
    if case == 'calibration':
        b._calibration_feedback = True
    accepted = b.request_future_phase(30., 4.24, **kw)
    assert accepted == case.startswith('pending')
    if case == 'pending-change':
        b._phase_owner_totals['feedback'] = 75.
    if case == 'pending-expiry':
        b._clock = lambda: 5.8
    b._consume_phase_candidate()
    assert not calls
