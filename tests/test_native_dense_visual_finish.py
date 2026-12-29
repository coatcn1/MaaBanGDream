from dataclasses import replace
from types import SimpleNamespace

import pytest

from agent.realtime import native_life_feedback as life
from agent.realtime.native_visual_evidence import VisualEvidence
from agent.realtime.timing_feedback import TimingFeedback
from test_native_continuous_fast import execute, make_sampler, row
from test_native_simple_single_tap import sample_pixels


CONTEXT = ('simple', 0., 'probe-midpoint')


def evidence(**changes):
    value = VisualEvidence('simple', 0, (10, 11, 12), (1.3, 2.5, 3.706),
        (15.7, 25., 36.), ((-13., 44.), (-3., 53.), (7., 65.)))
    return replace(value, **changes)


def supports(value, **changes):
    args = dict(run_id='simple', now=4.15, first_vote_s=1.05, second_vote_s=2.80)
    return value.supports_dense_finish(**{**args, **changes})


def tap(stream, sampler, token, at, pixels=2200, *, clear=False, context=CONTEXT,
        intentional=False, lower=None, direction=TimingFeedback.FAST, reused=False):
    while sampler.last_fresh_at is not None and sampler.last_fresh_at + .4 < at - .06:
        stamp = sampler.last_fresh_at + .35
        sample_pixels(sampler, stamp - .01, stamp, fast=2200)
    if clear:
        sample_pixels(sampler, at - .06, at - .05)
    execute(stream, [row(token, token + 100, at, single=True, intentional=intentional)],
        at, lower=lower, context=context)
    due = sampler.capture_due(at + .001)
    if due is not None and sampler.capture_request_due(due):
        sampler.capture_requested(due)
    sample_pixels(sampler, at + .03, at + .05,
        fast=pixels if direction is TimingFeedback.FAST else 0,
        slow=pixels if direction is TimingFeedback.SLOW else 0, reused=reused)


def setup(monkeypatch, *, random=False):
    monkeypatch.setattr(life, 'recovery_guard_enabled', lambda: True)
    monkeypatch.setattr(life, 'visual_joint_enabled', lambda: True)
    monkeypatch.setattr(life, 'visual_severe_enabled', lambda: False)
    stream, sampler, requests = make_sampler(random=random)
    sampler._feedback_priority = sampler._early_feedback = True
    tap(stream, sampler, 1, 1.)
    tap(stream, sampler, 2, 2.75, clear=True)
    assert sampler.summary['direction_votes'] == 2 and len(sampler.votes) == 2 and not requests
    sampler.set_visual_evidence(evidence())
    return stream, sampler, requests


def test_rising_window_is_only_available_to_dense_finish():
    value = evidence()
    assert supports(value)
    assert not value.supports(run_id='simple', direction='fast', now=4.15, first_vote_s=1.05)
    strong = evidence(lags_ms=(25., 28., 24.), intervals_ms=((3., 47.), (6., 50.), (1., 51.)))
    assert supports(strong)
    assert strong.supports(run_id='simple', direction='fast', now=4.15, first_vote_s=1.05)


@pytest.mark.parametrize('changes', [
    dict(run_id='other'), dict(epoch=-1), dict(frame_sequences=(10, 10, 12)),
    dict(frame_sequences=()), dict(times_s=()), dict(lags_ms=()), dict(intervals_ms=()),
    dict(times_s=(1.3, 3.8, 3.706)), dict(times_s=(2.9, 3., 3.706)),
    dict(lags_ms=(15.7, -25., 36.)), dict(lags_ms=(15.7, 38., 36.)),
    dict(lags_ms=(15.7, 25., 41.)), dict(lags_ms=(15.7, 19., 29.)),
    dict(lags_ms=(15.7, float('nan'), 36.)),
    dict(intervals_ms=((-13., 44.), (-3., 53.), (0., 65.))),
    dict(intervals_ms=((-13., 44.), (-3., 53.), (-1., 65.))),
    dict(intervals_ms=((-13., 44.), (-3., 53.), (7., 35.))),
])
def test_dense_visual_evidence_rejects_ambiguous_windows(changes):
    assert not supports(evidence(**changes))


@pytest.mark.parametrize('changes', [dict(run_id='other'), dict(now=5.207), dict(now=3.705),
    dict(first_vote_s=1.3), dict(first_vote_s=1.4), dict(second_vote_s=3.707), dict(second_vote_s=1.),
    dict(first_vote_s=-6.), dict(second_vote_s=float('nan'))])
def test_dense_visual_evidence_rejects_stale_or_unordered_votes(changes):
    assert not supports(evidence(), **changes)


@pytest.mark.parametrize('random', [False, True])
def test_two_clean_taps_complete_one_third_vote_in_original_arbitration(monkeypatch, random):
    stream, sampler, requests = setup(monkeypatch, random=random)
    tap(stream, sampler, 3, 3.9, 1000)
    assert not requests and sampler.summary['direction_votes'] == 2
    tap(stream, sampler, 4, 4.1, 1400)
    assert len(requests) == 1
    assert requests[0][0] == 45. and requests[0][1] == pytest.approx(4.15)
    assert requests[0][2] == {'ordinary_action_tokens': (1, 2, 4)}
    assert sampler.summary['direction_votes'] == 3
    assert sampler.summary['ordinary_dense_visual_finish_groups'] == 1
    assert not sampler.summary['joint_requests']
    record = sampler.sniff_report()['counted_direction_votes'][-1]
    assert record['source'] == 'dense' and record['action_tokens'] == (3, 4)
    assert record['visual_finish'] and record['visual_frame_sequences'] == (10, 11, 12)
    for at in (4.16, 4.18, 4.20):
        sample_pixels(sampler, at, at + .01, fast=1900)
    sampler.set_visual_evidence(evidence())
    sampler.capture_due(4.22)
    assert len(requests) == 1 and sampler.summary['direction_votes'] == 3


@pytest.mark.parametrize('problem', [
    'early-disabled', 'guard-disabled', 'joint-disabled', 'missing', 'old-run', 'old-fence',
    'expired', 'second-stale', 'one-vote', 'opposite-vote', 'duplicate-vote', 'clock-old-vote',
    'clock-new-key', 'calibration', 'effect', 'joint-attempted', 'scene', 'stop', 'pending',
    'random-intentional', 'random-broken', 'random-suppressed', 'static', 'unknown-grade',
    'mixed', 'reverse', 'reused', 'sequence-gap', 'first-inside-fence', 'first-on-fence',
    'second-inside-fence', 'same-token', 'gap', 'missing-input', 'overlap',
])
def test_two_key_finish_preserves_all_other_gates(monkeypatch, problem):
    stream, sampler, requests = setup(monkeypatch, random=True)
    if problem == 'early-disabled': sampler._early_feedback = False
    if problem == 'guard-disabled': monkeypatch.setattr(life, 'recovery_guard_enabled', lambda: False)
    if problem == 'joint-disabled': monkeypatch.setattr(life, 'visual_joint_enabled', lambda: False)
    if problem == 'missing': sampler.set_visual_evidence(None)
    if problem == 'old-run': sampler.set_visual_evidence(evidence(run_id='other'))
    if problem == 'old-fence':
        sampler.set_visual_evidence(None)
        sampler.set_visual_evidence(evidence())
    if problem == 'expired': sampler.votes[0] = (TimingFeedback.FAST, 1, -7.)
    if problem == 'second-stale': sampler.votes[1] = (TimingFeedback.FAST, 2, .1)
    if problem == 'one-vote': sampler.votes.popleft()
    if problem == 'opposite-vote': sampler.votes[0] = (TimingFeedback.SLOW, 1, 1.05)
    if problem == 'duplicate-vote': sampler.votes[1] = (TimingFeedback.FAST, 1, 2.80)
    if problem == 'clock-old-vote': sampler._counted_vote_records[0]['input_clock_context'] = ('old',)
    if problem == 'calibration': sampler._calibration_feedback = True
    if problem == 'effect': sampler._single_tap_first_effect = True
    if problem == 'joint-attempted': sampler._joint_attempted = True
    if problem == 'scene': sampler.observe_scene(3.8, visible=False)
    if problem == 'stop': sampler.backend._native_input_stop_requested.set()
    if problem == 'random-broken': sampler.backend._random_great_feedback_disabled_reason = 'identity'
    if problem == 'random-suppressed': sampler.backend._random_great_judgement_suppressed = True
    if problem == 'unknown-grade': sampler._grade_extractor = SimpleNamespace(scores=lambda _: dict(category='unknown'))
    if problem == 'missing-input':
        sampler.backend.feedback_observation_snapshot = lambda: replace(stream.snapshot(), input_start_history=())
    # 待决只核本入口，避免伪造状态改变测试流的真实生命周期。
    if problem == 'pending':
        sampler._pending_observed_s = 3.8
        execute(stream, [row(3, 103, 3.9, single=True)], 3.9)
        sampler.frame_evidence = dict(request_s=3.93)
        sampler._frame_upper_s = 3.95
        assert not sampler._dense_direction_candidate(TimingFeedback.FAST,
            stream.snapshot().ticket, stream.snapshot(), 3.95, False)
        return
    first = 3.79 if problem == 'first-inside-fence' else 3.80 if problem == 'first-on-fence' else 3.9
    # 输入时钟含 .002s 保守下界，边界测试直接指定精确水位。
    first_lower = 3.80 if problem == 'first-on-fence' else None
    tap(stream, sampler, 3, first, 1000, lower=first_lower,
        intentional=problem == 'random-intentional')
    if problem == 'mixed': sample_pixels(sampler, 3.98, 3.99, slow=1400, fast=1400)
    if problem == 'reverse': sample_pixels(sampler, 3.98, 3.99, slow=1400)
    if problem == 'sequence-gap': execute(stream, [row(99, 199, 4., single=False)], 4.)
    tap(stream, sampler, 3 if problem == 'same-token' else 4, 4.5 if problem == 'gap' else 4.1,
        1000 if problem == 'static' else 1400,
        lower=3.79 if problem == 'second-inside-fence' else 3.94 if problem == 'overlap' else None,
        context=('new',) if problem == 'clock-new-key' else CONTEXT, reused=problem == 'reused')
    assert not requests
    assert not sampler.summary['ordinary_dense_visual_finish_groups']


def test_same_key_recheck_cannot_replace_two_distinct_taps(monkeypatch):
    stream, sampler, requests = setup(monkeypatch)
    tap(stream, sampler, 3, 3.9, 1000)
    sample_pixels(sampler, 3.97, 3.98, fast=1500)
    assert not requests and len(sampler._dense_group) == 1
    tap(stream, sampler, 4, 4.1, 1400)
    assert len(requests) == 1 and sampler.summary['ordinary_dense_visual_finish_groups'] == 1


def test_failed_visual_lock_keeps_original_three_key_fallback(monkeypatch):
    stream, sampler, requests = setup(monkeypatch)
    sampler.set_visual_evidence(None)
    tap(stream, sampler, 3, 3.9, 1000)
    tap(stream, sampler, 4, 4.1, 1400)
    assert not requests
    tap(stream, sampler, 5, 4.3, 1700)
    assert len(requests) == 1 and requests[0][2]['ordinary_action_tokens'] == (1, 2, 5)
    assert not sampler.summary['ordinary_dense_visual_finish_groups']
