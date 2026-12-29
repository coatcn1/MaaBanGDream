from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest

from agent.realtime import native_life_feedback as life, runtime_flags
from agent.realtime.debug_recorder import RealtimeDebugRecorder
from agent.realtime.native_feedback_ticket import FeedbackTicketStream
from agent.realtime.native_play import NativePhaseStatus
from agent.realtime.vision_io import imread_unicode
from test_native_continuous_fast import row
from test_native_life_feedback import _phase_backend
from test_native_simple_single_tap import sample_pixels


def setup(monkeypatch, *, enabled=True, calibration=False):
    backend, calls = _phase_backend()
    monkeypatch.setattr(runtime_flags, '_recovery_guard', True)
    monkeypatch.setattr(runtime_flags, '_early_feedback', True)
    backend._simple_single_tap_feedback = backend._continuous_fast_feedback = True
    backend._calibration_feedback = calibration
    backend._feedback_priority = backend._random_great_feedback_enabled = True
    backend._life_feedback_initial_step_ms = 45
    backend._feedback_tickets = FeedbackTicketStream('test', random_great_feedback_guard_enabled=True,
        rapid_enabled=enabled)
    backend._session.supports_post_random_display_large_step = lambda: True
    backend._session.supports_ordinary_single_tap_45ms = lambda: True
    backend._session.apply_future_phase = lambda delta, contact, **kw: calls.append((delta, kw)) or 'applied'
    backend._session.future_phase_offset_ms = 45.
    sampler = life.NativeLifeFeedback(backend, detector=SimpleNamespace(scores=lambda _: dict(category='GREAT')))
    sampler.observe_scene(0., visible=True)
    def frame(t, grade='GREAT', *, fast=True, reused=False, sequence=None):
        backend._clock = lambda: t
        monkeypatch.setattr(life, 'rapid_judgement_grade', lambda *_, **kw: grade)
        sample_pixels(sampler, t-.01, t, reused=reused, sequence=sequence,
            fast=2000 if grade and fast else 0, slow=2000 if grade and not fast else 0)
    def hit(token, t, *, random=False, chord=False, single=False, **overrides):
        first = row(token, token, t, single=single, intentional=random)
        rows = [first, row(token+1, token+1, t)] if chord else [first]
        stream = backend._feedback_tickets
        stream.publish_receipts(rows, final_chunk=True)
        kwargs = dict(device_actual_s=t, execution_engine_s=t, execution_engine_uncertainty_ms=.5,
            input_start_lower_s=t-.002, input_clock_context=('test', 0., 'probe-midpoint'))
        stream.observe_commit(rows, t, 1, 0., **{**kwargs, **overrides})
    return backend, sampler, hit, frame, calls


@pytest.mark.parametrize('grades', [('GOOD', 'BAD'), ('BAD', 'GREAT'), ('GREAT', 'GOOD')])
@pytest.mark.parametrize('fast', [True, False])
def test_changed_severe_grade_and_new_commit_use_one_real_slot(monkeypatch, grades, fast):
    backend, sampler, hit, frame, calls = setup(monkeypatch)
    hit(1, .6, chord=True)
    frame(.70, grades[0], fast=fast)
    frame(.75, grades[1], fast=fast)
    assert not backend._phase_slot
    hit(3, .87)
    frame(1., grades[1], fast=fast)
    assert backend.phase_status_snapshot().feedback_source == 'rapid-judgement'
    assert sampler.summary['direction_votes'] == 0
    assert sampler.summary['accepted_requests'] == 1
    assert backend._phase_events[-1]['rapid_action_tokens'] == (1, 3)
    assert sampler.sniff_report()['rapid']['decisions'][-1]['decision_ms'] < 500
    assert not calls
    backend._compiler.phase_boundary_safe = lambda: False
    backend._consume_phase_candidate()
    assert not calls and backend.phase_status_snapshot().state == 'waiting-touch-boundary'
    hit(4, 1.02)
    frame(1.08, grades[0], fast=fast)
    backend._compiler.phase_boundary_safe = lambda: True
    backend._consume_phase_candidate()
    backend._consume_phase_candidate()
    assert calls == [(45 if fast else -45, dict(post_random_display_large_step=True))]


def test_no_vote_for_same_bar_same_receipt_or_reused_frame(monkeypatch):
    backend, sampler, hit, frame, _ = setup(monkeypatch)
    hit(1, .1)
    frame(.2, 'GOOD')
    for i in range(2, 9):
        hit(i, .1*i + .02)
        frame(.1*i + .08, 'GOOD')
    frame(.90, 'BAD', reused=True)
    frame(.93, 'BAD', sequence=sampler.last_sequence)
    assert not backend._phase_slot and len(sampler._rapid.displays) == 1
    hit(9, 1.2)
    frame(1.3, 'GOOD')
    assert backend._phase_events[-1]['rapid_action_tokens'] == (1, 9)


def test_three_reappearing_greats_cannot_stack_with_ordinary_votes(monkeypatch):
    backend, sampler, hit, frame, _ = setup(monkeypatch)
    for token in (1, 2, 3):
        at = token * .3
        frame(at-.06, None)
        hit(token, at, single=True)
        sampler.capture_due(at+.001)
        frame(at+.08)
    assert backend._phase_events[-1]['rapid_action_tokens'] == (1, 2, 3)
    assert sampler.summary['requests'] == 1
    assert not sampler.votes and sampler._deferred_simple is None
    assert len({v['action_token'] for v in sampler._counted_vote_records}) == sampler.summary['direction_votes']


@pytest.mark.parametrize('case', ['opening', 'short', 'late', 'wrong-direction', 'no-label', 'chord'])
def test_only_two_verified_opening_fast_taps_can_trigger_before_third(monkeypatch, case):
    backend, sampler, hit, frame, calls = setup(monkeypatch)
    hit(1, .1, single=True)
    sampler.capture_due(.101)
    frame(.15, 'direction-only', fast=case != 'wrong-direction')
    second = {'short': .9, 'late': 5.2}.get(case, 2.83)
    t = .3
    while t < second:
        frame(t, None)
        t += .25
    hit(2, second, single=case != 'chord', chord=case == 'chord')
    sampler.capture_due(second+.001)
    if case == 'no-label':
        monkeypatch.setattr(life, 'rapid_judgement_grade', lambda *_args, **_kw: None)
        backend._clock = lambda: second+.05
        sample_pixels(sampler, second+.04, second+.05, fast=2000)
    else:
        frame(second+.05, 'direction-only', fast=case != 'wrong-direction')
    if case == 'opening':
        assert backend._phase_slot_rapid.opening
        assert backend._phase_slot[3] == 45
        assert sampler.summary['direction_votes'] == 2
        assert sampler.summary['requests'] == 1 and not sampler.votes and not calls
    else:
        assert not backend._phase_slot


@pytest.mark.parametrize('invalid', [
    dict(random=True), dict(input_start_lower_s=None), dict(input_clock_context=None),
    dict(input_clock_context=('test', .002, 'probe-midpoint')),
    dict(execution_engine_uncertainty_ms=1.1), dict(input_start_lower_s=.45),
    dict(execution_engine_s=float('nan')), dict(device_actual_s=None),
])
def test_untrusted_or_overlapping_commit_cannot_finish_window(monkeypatch, invalid):
    backend, sampler, hit, frame, _ = setup(monkeypatch)
    hit(1, .4)
    frame(.5, 'GOOD')
    hit(2, .7, **invalid)
    frame(.8, 'BAD')
    assert not backend._phase_slot


def test_random_discontinuity_between_frames_and_its_display_cannot_count(monkeypatch):
    backend, sampler, hit, frame, _ = setup(monkeypatch)
    hit(1, .4)
    frame(.5, 'GOOD')
    hit(2, .61, random=True)
    hit(3, .8)
    frame(.91, 'BAD')
    frame(1.3, 'GOOD')
    hit(4, 1.6)
    frame(1.7, 'BAD')
    hit(5, 1.75)
    frame(1.9, 'GOOD')
    assert not backend._phase_slot and len(sampler._rapid.displays) == 1


def test_five_second_deadline_does_not_slide_or_use_vote_grace(monkeypatch):
    backend, sampler, hit, frame, _ = setup(monkeypatch)
    hit(1, .1, single=True)
    sampler.capture_due(.11)
    frame(.2)
    for i in range(1, 13):
        frame(.2 + i*.4, None)
    hit(2, 5.11)
    frame(5.25, 'BAD')
    assert not backend._phase_slot and not sampler.votes
    assert sampler._rapid.summary['insufficient'] == 1
    assert len(sampler._rapid.displays) == 1
    assert sampler._rapid.decisions[0]['deadline_s'] == pytest.approx(5.19)


def test_second_and_third_correction_require_fresh_effect_and_only_add_one_step(monkeypatch):
    backend, sampler, hit, frame, _ = setup(monkeypatch)
    for i in range(3):
        t = i * 2.
        hit(10*i+1, t+.4)
        frame(t+.5, 'BAD')
        hit(10*i+2, t+.6)
        frame(t+.7, 'GOOD')
        assert backend._phase_slot and backend._phase_slot[3] == (30 if i else 45)
        status = replace(backend.phase_status_snapshot(), state='applied', cumulative_phase_ms=45.+30*i,
            first_adjusted_due_s=t+1., first_affected_chunk_sequence=1, first_affected_action_token=10*i+3)
        backend._phase_slot = None
        backend._publish_phase_status(status, 'applied')
        sampler.refresh_phase_status(t+.8)
        hit(10*i+3, t+.98)
        frame(t+1.1, 'GOOD')
        hit(10*i+4, t+1.2)
        frame(t+1.3, 'BAD')
        assert not backend._phase_slot
    assert sampler.summary['requests'] == sampler.summary['applied_requests'] == 3


@pytest.mark.parametrize('reason', ['off', 'calibration', 'reversed', 'missing', 'guard', 'gap', 'stopped'])
def test_no_rapid_action_across_boundaries(monkeypatch, reason):
    backend, sampler, hit, frame, _ = setup(monkeypatch, enabled=reason != 'off', calibration=reason == 'calibration')
    hit(1, .2)
    frame(.3, 'GOOD')
    if reason == 'missing':
        backend._feedback_ticket_disabled_reason = 'clock'
    if reason == 'guard':
        backend._visual_phase_guard_requested = True
    if reason == 'stopped':
        backend._native_input_stop_requested = SimpleNamespace(is_set=lambda: True)
    t = .9 if reason == 'gap' else .5
    hit(2, t)
    frame(t+.09, 'BAD', fast=reason != 'reversed')
    assert not backend._phase_slot


def test_pending_changed_random_epoch_revokes_only_rapid_source(monkeypatch):
    backend, sampler, hit, frame, calls = setup(monkeypatch)
    hit(1, .5)
    frame(.6, 'GOOD')
    hit(2, .8)
    frame(1., 'BAD')
    evidence = backend._phase_slot_rapid
    assert evidence and not backend.request_future_phase(45., 1., rapid_evidence=evidence)
    hit(3, 1.01, random=True)
    backend._clock = lambda: 1.02
    backend._consume_phase_candidate()
    assert not calls
    assert backend.phase_status_snapshot().terminal_reason == 'rapid-evidence-changed'
    assert not backend.request_future_phase(45., 1., rapid_evidence=evidence)


def test_foreign_effect_already_applied_does_not_repeat_initial_step(monkeypatch):
    backend, sampler, hit, frame, _ = setup(monkeypatch)
    effect = NativePhaseStatus('test', 1, state='applied', owner='game-clock', delta_ms=15,
        cumulative_phase_ms=15., original_observed_s=.1, first_adjusted_due_s=.4,
        first_affected_chunk_sequence=1, first_affected_action_token=1)
    backend._phase_sequence = 1
    backend._publish_phase_status(effect, 'applied')
    sampler.refresh_phase_status(.3)
    hit(1, 1.5)
    frame(1.6, 'GOOD')
    hit(2, 1.8)
    frame(1.9, 'BAD')
    assert not sampler._single_tap_first_effect
    assert backend._phase_slot[3] == 30.
    assert backend._phase_slot_rapid.effect_sequence == 1


def test_complete_text_upgrades_same_label_without_a_second_count(monkeypatch):
    backend, sampler, hit, frame, _ = setup(monkeypatch)
    hit(1, .2)
    frame(.3, 'direction-only')
    frame(.34, 'GOOD')
    assert sampler._rapid.summary['displays'] == 1 and not backend._phase_slot
    hit(2, .5)
    frame(.6, 'direction-only')
    assert len(sampler._rapid.displays) == 1
    frame(.64, 'GREAT')
    assert backend._phase_events[-1]['rapid_grades'] == ('GOOD', 'GREAT')


def test_occluded_grade_alone_cannot_trigger_a_correction(monkeypatch):
    backend, sampler, hit, frame, _ = setup(monkeypatch)
    for token in range(1, 6):
        t = token * .3
        frame(t-.08, None)
        hit(token, t)
        frame(t+.12, 'direction-only')
    assert not backend._phase_slot
    frame(1.72, 'GREAT')
    assert backend._phase_events[-1]['rapid_action_tokens'] == (3, 4, 5)


def test_unknown_grade_deadline_starts_with_first_direction_not_last(monkeypatch):
    backend, sampler, hit, frame, _ = setup(monkeypatch)
    monkeypatch.setattr(life, 'rapid_judgement_grade', lambda *_args, **_kwargs: None)
    for token in range(1, 28):
        hit(token, token * .2)
        sample_pixels(sampler, token * .2 + .06, token * .2 + .07, fast=2000)
    assert not backend._phase_slot
    assert sampler._rapid.decisions[0]['started_s'] == pytest.approx(.26)
    assert sampler._rapid.decisions[0]['displays'] == 0


def test_old_commit_cannot_restart_after_guard_release(monkeypatch):
    backend, sampler, hit, frame, _ = setup(monkeypatch)
    hit(1, .1)
    backend._visual_phase_guard_requested = True
    frame(.2, 'GREAT')
    backend._visual_phase_guard_requested = False
    frame(.3, 'GOOD')
    hit(2, .4)
    frame(.5, 'BAD')
    assert not backend._phase_slot and len(sampler._rapid.displays) == 1


@pytest.mark.parametrize('outcome', ['valid', 'overlap', 'too-late', 'random', 'missing-lower'])
def test_dense_display_requires_actual_successor_start_after_exposure(monkeypatch, outcome):
    backend, sampler, hit, frame, _ = setup(monkeypatch)
    hit(1, .1)
    frame(.2, 'GOOD')
    hit(2, .3)
    backend._feedback_tickets.publish_receipts([row(3, 3, .4)], final_chunk=True)
    frame(.38, 'BAD')
    assert sampler._rapid.pending is not None and not backend._phase_slot
    lower = {'overlap': .375, 'missing-lower': None}.get(outcome, .397)
    hit(3, .4, random=outcome == 'random', input_start_lower_s=lower)
    at = .46 if outcome == 'too-late' else .405
    backend._clock = lambda: at
    sampler.capture_due(at)
    if outcome == 'valid':
        assert backend._phase_events[-1]['rapid_action_tokens'] == (1, 2)
        assert sampler._rapid.summary['deferred_confirmed'] == 1
    else:
        assert not backend._phase_slot and sampler._rapid.pending is None


def test_forged_or_changed_proof_cannot_be_accepted(monkeypatch):
    backend, sampler, hit, frame, _ = setup(monkeypatch)
    hit(1, .2)
    frame(.3, 'GOOD')
    hit(2, .4)
    frame(.5, 'GREAT')
    evidence = backend._phase_slot_rapid
    other, _, other_hit, _, _ = setup(monkeypatch)
    other_hit(1, .2)
    other_hit(2, .4)
    other._clock = lambda: .5
    assert not other.request_future_phase(45., .5, rapid_evidence=evidence)
    assert not other.request_future_phase(45., .5, rapid_evidence=evidence, ordinary_action_tokens=(1, 2, 3))
    assert not other.request_future_phase(45., .5, rapid_evidence=evidence, owner='game-clock')


def test_only_key_frames_keep_the_whole_grade_and_direction(monkeypatch, tmp_path):
    _, sampler, hit, frame, _ = setup(monkeypatch)
    hit(1, .4)
    frame(.48, 'GOOD')
    assert sampler.roi_worthy and sampler.last_sniff['rapid_roi']
    recorder = RealtimeDebugRecorder(tmp_path, video_enabled=False)
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    image[482:534, 546:734] = 201
    metadata = dict(sequence=1, feedback_sniff=sampler.last_sniff)
    recorder.record_native_feedback(image, .48, metadata, .48)
    image[:] = 0
    recorder.close()
    event = json.loads((recorder.output_dir / 'events.jsonl').read_text(encoding='utf-8'))
    assert event['frame_metadata']['roi'] == [515, 475, 765, 562]
    crop = imread_unicode(recorder.output_dir / event['screenshot'])
    assert crop.shape == (87, 250, 3) and np.all(crop[7:59, 31:219] == 201)
    frame(.53, 'GOOD')
    assert not sampler.roi_worthy
    frame(.6, None)
    assert sampler.roi_worthy
    frame(.7, None)
    assert not sampler.roi_worthy
