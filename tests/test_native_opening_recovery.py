from collections import deque
from dataclasses import replace

import pytest

from agent.realtime.native_minitouch import NativeMinitouchDevice
from agent.realtime.native_play import NativePhaseStatus
from agent.realtime.timing_feedback import TimingFeedback
from test_native_rapid_feedback import setup
from test_native_simple_single_tap import sample_pixels


def _receipts(*times, uncertainty=.5):
    return deque((i, t, 2., 2., t - .002, uncertainty) for i, t in enumerate(times, 1))


def _sparse_chords(monkeypatch):
    backend, sampler, hit, frame, calls = setup(monkeypatch)
    # 真实疏双押的间距约 857 毫秒，同组不能被拆成两个执行样本。
    hit(1, .1, chord=True)
    frame(.17)
    frame(.5, None)
    frame(.8, None)
    hit(3, .957, chord=True)
    frame(1.03)
    frame(1.4, None)
    frame(1.7, None)
    hit(5, 1.814, chord=True)
    frame(2., None)
    frame(2.35, None)
    frame(2.6, None)
    hit(7, 2.671, chord=True)
    frame(2.8, 'direction-only')
    assert backend._phase_slot_rapid is not None
    assert backend._phase_events[-1]['rapid_action_tokens'] == (1, 3, 7)
    backend._phase_receipts = _receipts(.1, .957, 1.814, 2.671)
    return backend, sampler, calls


def test_sparse_first_request_uses_three_receipts_once_without_extending_ticket(monkeypatch):
    backend, _, calls = _sparse_chords(monkeypatch)
    assert len(backend._phase_receipt_window(2.8)[0]) == 2
    before = backend._phase_slot
    backend._compiler.phase_boundary_safe = lambda: False
    backend._consume_phase_candidate()
    assert not calls and backend._phase_slot == before
    backend._compiler.phase_boundary_safe = lambda: True
    backend._consume_phase_candidate()
    backend._consume_phase_candidate()
    diagnostic = backend._phase_receipt_diagnostics[-1]
    assert diagnostic['unique_commits'] == 3 and diagnostic['window_seconds'] == 2.
    assert not diagnostic['failed_checks']
    assert calls == [(45, dict(post_random_display_large_step=True))]


@pytest.mark.parametrize("case", ("same-commit", "old", "bounds", "stale", "high", "bad-clock",
                                  "late-start", "expired", "changed-epoch", "already-adjusted"))
def test_sparse_expansion_cannot_bypass_freshness_or_execution_checks(monkeypatch, case):
    backend, _, calls = _sparse_chords(monkeypatch)
    receipts = backend._phase_receipts
    if case == 'same-commit':
        receipts[1] = (3, *receipts[1][1:])
    elif case == 'old':
        receipts[1] = (2, .799, *receipts[1][2:])
    elif case == 'bounds':
        receipts[1] = (2, .8001, *receipts[1][2:])
    elif case == 'stale':
        receipts[-1] = (4, 2.3, *receipts[-1][2:])
    elif case == 'high':
        receipts[1] = (2, .957, 41., 41., .957, .5)
    elif case == 'bad-clock':
        backend._clock_uncertainty_ms = 21.
    elif case == 'late-start':
        backend._feedback_tickets.rapid_start_s -= 6
    elif case == 'expired':
        backend._clock = lambda: 4.801
    elif case == 'changed-epoch':
        backend._feedback_tickets._rapid_generation += 1
    elif case == 'already-adjusted':
        backend._phase_slot_rapid = replace(backend._phase_slot_rapid, phase_sequence=1)
    backend._consume_phase_candidate()
    assert not calls


def test_normal_density_keeps_default_window(monkeypatch):
    backend, _, calls = _sparse_chords(monkeypatch)
    backend._phase_receipts.append((5, 2.72, 2., 2., 2.72, .5))
    backend._consume_phase_candidate()
    assert backend._phase_receipt_diagnostics[-1]['window_seconds'] == 1.5
    assert len(calls) == 1


@pytest.mark.parametrize("fast", (True, False))
@pytest.mark.parametrize("case", ("bad", "good", "reversal", "foreign", "recent", "late", "improving",
                                  "custom", "limit", "unsupported", "hidden"))
def test_shock_needs_two_complete_fresh_labels_and_one_shared_slot(monkeypatch, fast, case):
    backend, sampler, hit, frame, calls = setup(monkeypatch)
    sign = 1 if fast else -1
    if case == 'custom':
        sampler._initial_step_ms = backend._life_feedback_initial_step_ms = 37
        backend._session.supports_ordinary_single_tap_step_range = lambda: True
    if case == 'unsupported':
        backend._session.supports_ordinary_single_tap_45ms = lambda: False
    effect = NativePhaseStatus('test', 1, state='applied',
        owner='game-clock' if case == 'foreign' else 'feedback',
        delta_ms=(-sign if case == 'reversal' else sign) * 45.,
        cumulative_phase_ms=sign * (165. if case == 'limit' else 45.), original_observed_s=.3,
        first_adjusted_due_s=1. if case != 'recent' else 2.,
        first_affected_chunk_sequence=1, first_affected_action_token=1)
    backend._phase_sequence = 1
    backend._publish_phase_status(effect, 'applied')
    sampler.refresh_phase_status(.8)
    hit(2, 6.1)
    first = {'hidden': 'direction-only', 'improving': 'BAD'}.get(case, 'GREAT')
    frame(6.2, first, fast=fast)
    if case == 'late':
        for at in (6.6, 7., 7.4, 7.8, 8.2):
            frame(at, None)
    last = 8.45 if case == 'late' else 6.5
    hit(3, last-.06)
    frame(last, {'improving': 'GREAT', 'good': 'GOOD'}.get(case, 'BAD'), fast=fast)
    if case in ('unsupported', 'hidden'):
        assert backend._phase_slot is None and not calls
        return
    expected = sign * {'bad': 45., 'good': 45., 'custom': 37.}.get(case, 30.)
    assert backend._phase_slot[3] == expected
    assert backend._phase_events[-1]['rapid_accelerated'] is (abs(expected) > 30)
    assert backend._phase_events[-1]['rapid_action_tokens'] == (2, 3)
    backend._phase_receipts = _receipts(last-.4, last-.2, last-.04)
    backend._consume_phase_candidate()
    backend._consume_phase_candidate()
    assert calls == [(expected, dict(post_random_display_large_step=True))]
    assert sampler.summary['requests'] == 1


@pytest.mark.parametrize("case", ("valid", "overlap", "random", "earlier-clock", "hole", "expired"))
def test_capture_observed_after_new_input_preserves_only_proven_previous_ticket(monkeypatch, case):
    backend, sampler, hit, frame, _ = setup(monkeypatch)
    hit(1, .1)
    frame(.2, 'GREAT')
    hit(2, .3)
    hit(3, .409, input_start_lower_s=.399 if case == 'overlap' else .405, random=case == 'random')
    hit(4, .41, input_clock_context=('test', .02 if case == 'earlier-clock' else 0., 'probe-midpoint'))
    stream = backend._feedback_tickets
    if case == 'hole':
        state = stream.snapshot()
        stream._snapshot = replace(state, input_start_history=state.input_start_history[:-2] + state.input_start_history[-1:])
    monkeypatch.setattr('agent.realtime.native_life_feedback.rapid_judgement_grade',
                        lambda *args, **kw: 'BAD')
    now = .49 if case == 'expired' else .415
    backend._clock = lambda: now
    sample_pixels(sampler, .39, .40, fast=2000, now=now)
    if case == 'random':
        assert stream.snapshot().rapid_commit is None
    else:
        assert stream.snapshot().rapid_commit.token == 4
    if case == 'valid':
        assert backend._phase_events[-1]['rapid_action_tokens'] == (1, 2)
        assert sampler._rapid.summary['capture_before_new_input'] == 1
        assert sampler.summary['requests'] == 1
    else:
        assert not backend._phase_slot


@pytest.mark.parametrize("direction, expected", ((True, 30.), (False, -45.)))
def test_inherited_timing_changes_anchor_once_and_does_not_create_phase(monkeypatch, direction, expected):
    backend, sampler, hit, frame, _ = setup(monkeypatch)
    backend._state, backend._config = 'armed', {}
    backend.configure_timing_offset(63)
    backend.configure_task_opening_shift(45)
    assert backend._frozen_timing_offset_ms == backend._config['press_bias_ms'] == 63
    assert backend.phase_effect_snapshot() is None and not backend._phase_events
    assert sampler._direction_step_ms(TimingFeedback.FAST if direction else TimingFeedback.SLOW) == abs(expected)
    backend._state = 'running'
    with pytest.raises(ValueError):
        backend.configure_task_opening_shift(45)
    for token in (1, 2, 3):
        at = token * .3
        frame(at-.06, None)
        hit(token, at)
        frame(at+.08, fast=direction)
    assert backend._phase_slot[3] == expected
    assert sampler.summary['requests'] == 1


@pytest.mark.parametrize('suffix, valid', [
    ('', False), ('\nbad\nbuild', False), ('\n00000000-0000-0000-0000-000000000000\nbuild', False),
    ('\n01234567-8901-2345-6789-abcdef012345\nbuild', True),
    ('\n01234567-8901-2345-6789-abcdef012345\nbuild\nnoise', False),
])
def test_optional_identity_shares_one_abi_query_without_reusing_old_identity(suffix, valid):
    device = NativeMinitouchDevice('unused', 'offline')
    device.collect_opening_identity = True
    device.opening_identity = ('old', 'old')
    calls = []
    device._run_adb = lambda *args: calls.append(args) or 'x86_64' + suffix
    assert device._detect_abi() == 'x86_64'
    assert len(calls) == 1
    assert (device.opening_identity is not None) is valid
    if valid:
        assert device.opening_identity[1] == 'build'
    device.collect_opening_identity = False
    device._run_adb = lambda *args: calls.append(args) or 'x86_64'
    assert device._detect_abi() == 'x86_64'
    assert calls[-1] == ('shell', 'getprop', 'ro.product.cpu.abi')
    assert device.opening_identity is None
