from types import SimpleNamespace

import pytest

from agent.realtime.native_feedback_ticket import FeedbackTicketStream, SingleTapEligibility
from agent.realtime.native_life_feedback import NativeLifeFeedback
from agent.realtime.timing_feedback import TimingFeedback
from test_native_feedback_tickets import action
from test_native_life_feedback import _phase_backend
from test_native_simple_single_tap import fixture, observe, sample_pixels


def pair_actions():
    return [action(due=1.5, note=30, lane=1), action(due=1.5, note=31, lane=5)]


def make_sampler(*, enabled=True, calibration=False, random=True):
    backend, _, state, _, requests = fixture(calibration=calibration)
    backend._continuous_fast_feedback = enabled
    backend._random_great_feedback_enabled = random
    pairs = SingleTapEligibility(pair_actions(), collect_fast_pairs=enabled).fast_pairs
    stream = FeedbackTicketStream('simple', fast_pairs=pairs, random_great_feedback_guard_enabled=random)
    backend.feedback_observation_snapshot = stream.snapshot
    grade = SimpleNamespace(scores=lambda frame: dict(category='GREAT'))
    sampler = NativeLifeFeedback(backend, detector=grade)
    sampler.observe_scene(0., visible=True)
    return stream, sampler, requests


def row(token, note, at, *, single=False, intentional=False):
    return dict(action_token=token, action_kind='tap', command='d', planned_engine_s=at,
                source_note_index=note, note_index=note, feedback_single_tap=single,
                intentional_random_great=intentional, feedback_identity_trusted=True)


def execute(stream, rows, at, *, lower=None, context=('simple', 0., 'probe-midpoint')):
    stream.publish_receipts(rows, final_chunk=True)
    stream.observe_commit(rows, at, 1, 0., device_actual_s=at, execution_engine_s=at,
        execution_engine_uncertainty_ms=.5, input_start_lower_s=at-.002 if lower is None else lower,
        input_clock_context=context)


def two_votes(stream, sampler, clear=True):
    observe(stream, sampler, 1, 1., TimingFeedback.FAST)
    observe(stream, sampler, 2, 1.25, TimingFeedback.FAST, refreshed=True)
    if clear:
        sample_pixels(sampler, 1.32, 1.33)
    assert sampler.summary['direction_votes'] == 2


@pytest.mark.parametrize('random', [True, False])
def test_two_token_commit_completes_only_one_vote_without_capture(random):
    stream, sampler, requests = make_sampler(random=random)
    two_votes(stream, sampler)
    execute(stream, [row(3, 30, 1.5), row(4, 31, 1.5)], 1.5)
    assert stream.snapshot().ticket.passive_fast_pair
    posts = sampler.summary['ordinary_capture_posts']
    assert sampler.capture_due(1.501) is None
    assert not sampler.capture_request_due(1.54)
    sample_pixels(sampler, 1.61, 1.62, fast=2000)
    sample_pixels(sampler, 1.63, 1.64, fast=2000)
    sample_pixels(sampler, 1.65, 1.66)
    sample_pixels(sampler, 1.67, 1.68, fast=2000)
    assert sampler.summary['ordinary_capture_posts'] == posts
    assert sampler.summary['passive_fast_pair_votes'] == 1
    assert sampler.summary['direction_votes'] == 3
    assert len(requests) == 1
    assert requests[0][2]['ordinary_action_tokens'] == (1, 2, 3)
    assert sampler.sniff_report()['counted_direction_votes'][-1]['action_tokens'] == (3, 4)


@pytest.mark.parametrize('problem', ['disabled', 'calibration', 'static', 'early', 'late', 'overlap',
    'no-clock', 'unknown-grade', 'perfect', 'mixed', 'reused', 'stop', 'one-vote', 'opposite',
    'intentional', 'missing-identity', 'broken-chain', 'different-source', 'split', 'duplicate',
    'different-time', 'flick', 'random-guard', 'random-display', 'random-display-boundary'])
def test_ambiguous_or_untrusted_pair_cannot_complete_trend(problem):
    stream, sampler, requests = make_sampler(enabled=problem != 'disabled', calibration=problem == 'calibration')
    if problem in ('random-display', 'random-display-boundary'):
        at = .51 if problem == 'random-display' else .5
        execute(stream, [row(90, 900, at, intentional=True)], at)
    two_votes(stream, sampler, clear=problem != 'static')
    if problem == 'random-guard':
        execute(stream, [row(9, 90, 1.35, intentional=True)], 1.35)
    if problem == 'one-vote':
        sampler.votes.popleft()
    if problem == 'stop':
        sampler.backend._native_input_stop_requested.set()
    if problem == 'broken-chain':
        sampler.backend._random_great_feedback_disabled_reason = 'identity'
    if problem in ('unknown-grade', 'perfect'):
        sampler._grade_extractor.scores = lambda _: dict(category='PERFECT' if problem == 'perfect' else 'unknown')
    pair = [row(3, 30, 1.5), row(4, 31, 1.5)]
    changes = {'intentional': dict(intentional_random_great=True),
               'missing-identity': dict(feedback_identity_trusted=False),
               'different-source': dict(source_note_index=18), 'duplicate': dict(action_token=3),
               'different-time': dict(planned_engine_s=1.49), 'flick': dict(action_kind='flick')}
    pair[1].update(changes.get(problem, {}))
    if problem == 'split':
        execute(stream, pair[:1], 1.5)
        execute(stream, pair[1:], 1.501)
    else:
        execute(stream, pair, 1.5, lower=1.32 if problem == 'overlap' else None,
                context=None if problem == 'no-clock' else ('simple', 0., 'probe-midpoint'))
    sampler.capture_due(1.505)
    start = {'early': 1.52, 'late': 1.71}.get(problem, 1.6)
    sample_pixels(sampler, start, start+.01, fast=0 if problem == 'opposite' else 2000,
                  slow=2000 if problem in ('opposite', 'mixed') else 0, reused=problem == 'reused')
    assert not requests
    assert not sampler.summary['passive_fast_pair_votes']
    assert sampler._target is None


@pytest.mark.parametrize('problem', [None, 'overlap', 'expired', 'context', 'vote-lost'])
def test_pair_near_next_judgement_requires_ordered_successor_input(problem):
    stream, sampler, requests = make_sampler()
    two_votes(stream, sampler)
    execute(stream, [row(3, 30, 1.5), row(4, 31, 1.5)], 1.5)
    successor = row(5, 40, 1.714, single=True)
    stream.publish_receipts([successor], final_chunk=True)
    sample_pixels(sampler, 1.677, 1.686, fast=2000)
    assert sampler._deferred_simple is not None and not requests
    if problem == 'vote-lost':
        sampler.votes.popleft()
    execute(stream, [successor], 1.714, lower=1.684 if problem == 'overlap' else None,
        context=('other',) if problem == 'context' else ('simple', 0., 'probe-midpoint'))
    sampler.capture_due(1.760 if problem == 'expired' else 1.716)
    sampler.capture_due(1.765)
    assert len(requests) == int(problem is None)
    assert sampler.summary['passive_fast_pair_votes'] == int(problem is None)
    assert sampler._deferred_simple is None


@pytest.mark.parametrize('problem', [None, 'missing', 'intentional', 'static', 'slow'])
def test_dense_fast_in_random_plan_requires_clean_identities_and_refresh(problem):
    stream, sampler, requests = make_sampler()
    direction = TimingFeedback.SLOW if problem == 'slow' else TimingFeedback.FAST
    observe(stream, sampler, 1, 1., direction)
    for token, at, pixels in ((2, 1.35, 1000), (3, 1.7, 1300), (4, 2.1, 1600)):
        receipt = row(token, token, at, single=True, intentional=problem == 'intentional' and token == 2)
        if problem == 'missing' and token == 3:
            receipt.pop('feedback_identity_trusted')
        execute(stream, [receipt], at)
        sampler.capture_due(at+.001)
        sample_pixels(sampler, at+.03, at+.04, fast=0 if problem == 'slow' else
                      1000 if problem == 'static' else pixels, slow=pixels if problem == 'slow' else 0)
    assert sampler.summary['ordinary_dense_direction_votes'] == int(problem is None)
    assert not requests


@pytest.mark.parametrize('extra', [[action('down', 1., contact=2, note=4)], [action('flick', 1.6, note=4)],
    [action('up', 1.4, note=4)], [action(due=1.5, note=32)]])
def test_no_passive_pair_during_hold_or_near_flick_or_extra_contact(extra):
    assert not SingleTapEligibility(pair_actions()+extra, collect_fast_pairs=True).fast_pairs


def test_backend_accepts_pair_only_as_one_fast_completion_and_applies_once():
    backend, calls = _phase_backend()
    backend._simple_single_tap_feedback = backend._continuous_fast_feedback = True
    stream = backend._feedback_tickets = FeedbackTicketStream('test', fast_pairs={(30, 31)})
    backend._session.supports_post_random_display_large_step = lambda: True
    backend._session.supports_ordinary_single_tap_45ms = lambda: True
    backend._session.apply_future_phase = lambda *args, **kwargs: calls.append((args, kwargs)) or "applied"
    sampler = NativeLifeFeedback(backend, detector=SimpleNamespace(scores=lambda _: dict(category='GREAT')))
    sampler.observe_scene(0., visible=True)
    observe(stream, sampler, 1, .4, TimingFeedback.FAST)
    observe(stream, sampler, 2, .65, TimingFeedback.FAST, refreshed=True)
    sample_pixels(sampler, .76, .77)
    execute(stream, [row(3, 30, .85), row(4, 31, .85)], .85)
    for delta, tokens in ((45., (1, 3, 4)), (45., (1, 2, 4)), (-45., (1, 2, 3))):
        assert not backend.request_future_phase(delta, .97, ordinary_action_tokens=tokens)
        assert backend._phase_slot is None
    sample_pixels(sampler, .97, .98, fast=2100)
    assert sampler.summary['accepted_requests'] == 1
    assert backend._phase_slot[3] == 45.
    sample_pixels(sampler, .985, .99, fast=2050)
    backend._consume_phase_candidate()
    backend._consume_phase_candidate()
    assert calls == [((45., .5), dict(post_random_display_large_step=True))]
