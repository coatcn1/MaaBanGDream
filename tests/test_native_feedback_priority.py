from types import SimpleNamespace

import pytest

from agent.realtime import runtime_flags
from agent.realtime.native_feedback_ticket import FeedbackReceiptIdentityChain, SingleTapEligibility
from agent.realtime.native_play import NativeMinitouchBackend
from agent.realtime.native_random_great import build_random_great_feedback_plan
from agent.realtime.timing_feedback import TimingFeedback
from test_native_continuous_fast import execute, make_sampler, row
from test_native_random_great import ENABLED, action, requires_native, write_chart
from test_native_simple_single_tap import observe, sample_pixels


def priority_sampler():
    stream, sampler, requests = make_sampler()
    sampler._feedback_priority = True
    return stream, sampler, requests


@pytest.mark.parametrize('direction', [TimingFeedback.FAST, TimingFeedback.SLOW])
def test_first_independent_vote_stops_random_once_without_spending_phase(direction):
    stream, sampler, requests = priority_sampler()
    backend = sampler.backend
    backend._random_restore_rows = ((11, 1.7, 1.64),)
    backend._random_stop_vote = backend._feedback_ticket_disabled_reason = None
    backend.stop_random_great_on_vote = NativeMinitouchBackend.stop_random_great_on_vote.__get__(backend)
    observe(stream, sampler, 1, .5, direction, intentional=True)
    observe(stream, sampler, 2, .6, direction, refreshed=True)
    assert backend._random_stop_vote is None
    observe(stream, sampler, 3, 1., direction, refreshed=True)
    assert backend._random_stop_vote == (3, direction.value, 1.055)
    observe(stream, sampler, 4, 1.25, direction, refreshed=True)
    assert backend._random_stop_vote[0] == 3
    assert sampler.summary['direction_votes'] == 2
    assert not requests
    observe(stream, sampler, 5, 1.5, direction, refreshed=True)
    assert len(requests) == 1
    assert requests[0][2]['ordinary_action_tokens'] == (3, 4, 5)


def make_plan():
    original = [action(1., 1), action(2., 2), action(3., 3)]
    planned = [action(1.048, 1), action(1.952, 2), original[2]]
    chain = FeedbackReceiptIdentityChain(build_random_great_feedback_plan(original, planned), planned)
    eligible = SingleTapEligibility(planned)
    rows = chain.prepare_random_restores(original, eligible)
    return original, planned, chain, eligible, rows


def test_owner_switches_only_unpublished_receipts_before_phase_and_publication():
    original, planned, chain, eligible, rows = make_plan()
    backend = object.__new__(NativeMinitouchBackend)
    order = []

    def restore(request, last):
        assert tuple(request) == rows and last == 3.
        order.append('restore')
        return [2]

    backend._random_restore_rows = rows
    backend._random_stop_vote = (55, 'fast', .67)
    backend._original_last_judgement_s = 3.
    backend._random_great_report = dict(selected=2)
    backend._session = SimpleNamespace(restore_future_random_taps=restore, publish=lambda: order.append('publish'))
    backend._session_state = 'running'
    backend._final_chunk_published = False
    backend._random_great_feedback_identity_chain = chain
    backend._observe_new_logs = lambda: None
    backend._pending_phase_publish_cap = lambda: None
    backend._consume_phase_candidate = lambda: order.append('phase')
    backend._finish_when_fully_published = lambda: True
    chain.register_chunk(0, [dict(action=planned[0], engine_due_s=21.048)])
    backend._drive_session()
    backend._drive_session()
    assert order == ['restore', 'phase', 'publish', 'phase', 'publish']
    report = backend._random_great_report
    assert (report['selected'], report['restored_count'], report['remaining_selected']) == (2, 1, 1)
    assert eligible.eligible(original[1])
    assert chain.identity_for(planned[0]).intentional
    assert not chain.identity_for(original[1]).intentional
    for invalid in (planned[1], dict(original[1], lane=6)):
        with pytest.raises((KeyError, ValueError)):
            chain.identity_for(invalid)
    chain.register_chunk(1, [dict(action=original[1], engine_due_s=22.045)])
    for token, due, intentional in [(1, 21.048, True), (2, 22.045, False)]:
        receipt = chain.bind_receipt(dict(action_token=token, source_note_index=token,
                                          action_kind='tap', source_due_s=due))
        assert receipt['intentional_random_great'] is intentional
        assert receipt['feedback_identity_trusted']
    with pytest.raises(ValueError):
        chain.accept_random_restores([2])


@pytest.mark.parametrize('invalid', [[1], [2, 2], [True], [3], [99]])
def test_restore_identity_never_switches_registered_duplicate_or_non_random(invalid):
    _, planned, chain, _, _ = make_plan()
    chain.register_chunk(1, [dict(action=planned[0], engine_due_s=1.048)])
    with pytest.raises((KeyError, ValueError)):
        chain.accept_random_restores(invalid)
    assert all(chain.identity_for(item).intentional for item in planned[:2])


@requires_native
@pytest.mark.parametrize('supports_restore', [True, False])
def test_prearm_freezes_verified_rows_or_keeps_original_on_old_native(tmp_path, monkeypatch, supports_restore):
    for flag in ('_adaptive_random_great', '_feedback_priority', '_continuous_fast'):
        monkeypatch.setattr(runtime_flags, flag, True)
    session = SimpleNamespace(apply_future_phase=lambda *_: None)
    if supports_restore:
        session.restore_future_random_taps = lambda *_: []
    backend = NativeMinitouchBackend(write_chart(tmp_path), adb_path='unused', serial='unused',
        device=SimpleNamespace(request_reset=lambda: True), life_feedback_enabled=True,
        random_great_options=ENABLED, start_gate_mode='versus', chart_level=26, expected_notes=100,
        run_id='priority', session_factory=lambda **kwargs: session, observation_clock_trial_enabled=False)
    report = backend._random_great_report
    assert report['selected'] == 2
    assert backend._feedback_ticket_disabled_reason is None
    assert backend._feedback_priority
    assert report['remaining_selected'] == len(backend._random_restore_rows) == (2 if supports_restore else 0)
    assert (backend._actions != list(backend._timeline.compile_actions({}))) is supports_restore
    if not supports_restore:
        assert report['priority_status'] == 'prearm-fallback'
        assert not backend._random_great_identity_enabled


@pytest.mark.parametrize('problem', [None, 'disabled', 'overlap', 'expired', 'clock', 'static', 'random',
                                     'mixed', 'reused', 'missing-grade', 'stopped'])
def test_deferred_same_colour_requires_successor_proof_and_only_forms_one_group_vote(problem):
    stream, sampler, requests = priority_sampler()
    sampler._feedback_priority = problem != 'disabled'
    observe(stream, sampler, 1, 1., TimingFeedback.FAST)
    if problem == 'random':
        execute(stream, [row(8, 8, 1.1, intentional=True)], 1.1)
    posts = sampler.summary['ordinary_capture_posts']
    for token, at, pixels in [(2, 1.91, 1100), (3, 2.01, 1400), (4, 2.11, 1900)]:
        if token == 2:
            execute(stream, [row(token, token, at, single=True)], at)
        sampler.capture_due(at + .001)
        # 下一键已发布，最早可能执行时间落进当前曝光窗。只有真实回执可解除歧义。
        following = row(token+1, token+1, at+.085, single=True)
        stream.publish_receipts([following], final_chunk=True)
        if problem == 'missing-grade' and token == 3:
            sampler._grade_extractor.scores = lambda _: dict(category='unknown')
        sample_pixels(sampler, at+.05, at+.06, fast=1200 if problem == 'static' else pixels,
                      slow=1600 if problem == 'mixed' and token == 3 else 0,
                      reused=problem == 'reused' and token == 3)
        assert sampler.summary['direction_votes'] == 1
        if problem == 'stopped' and token == 4:
            sampler.backend._native_input_stop_requested.set()
        next_at = at + .10
        execute(stream, [following], next_at, lower=at+.059 if problem == 'overlap' and token == 3 else at+.08,
                context=('other',) if problem == 'clock' and token == 3 else ('simple', 0., 'probe-midpoint'))
        sampler.capture_due(at + (.28 if problem == 'expired' and token == 4 else .10))
    sampler.capture_due(2.41)
    assert sampler.summary['ordinary_dense_direction_votes'] == int(problem is None)
    assert sampler.summary['ordinary_capture_posts'] == posts
    assert not requests
    if problem is None:
        assert sampler.summary['ordinary_dense_deferred_proven'] == 3
        assert sampler.sniff_report()['counted_direction_votes'][-1]['action_tokens'] == (2, 3, 4)


@pytest.mark.parametrize('problem', [None, 'disabled', 'expired-image', 'overlap', 'slow', 'random-display'])
def test_delayed_receipt_never_renews_frame_age_or_counts_a_vote_twice(problem):
    stream, sampler, requests = priority_sampler()
    sampler._feedback_priority = problem != 'disabled'
    if problem == 'random-display':
        execute(stream, [row(9, 9, .55, intentional=True)], .55)
    execute(stream, [row(12, 12, 1., single=True)], 1.)
    successor = row(13, 13, 1.214, single=True)
    stream.publish_receipts([successor], final_chunk=True)
    sampler.capture_due(1.005)
    sample_pixels(sampler, 1.177, 1.186, fast=0 if problem == 'slow' else 2000,
                  slow=2000 if problem == 'slow' else 0)
    assert sampler._deferred_simple is not None
    execute(stream, [successor], 1.214, lower=1.185 if problem == 'overlap' else None)
    sampler.capture_due(1.26 if problem == 'expired-image' else 1.216)
    sampler.capture_due(1.27)
    assert sampler.summary['direction_votes'] == int(problem is None)
    assert not requests
    if problem is None:
        record, = sampler.sniff_report()['counted_direction_votes']
        assert (record['action_token'], record['observed_s'], record['confirmed_s']) == (12, 1.186, 1.216)
