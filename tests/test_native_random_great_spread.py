import random

import pytest

from agent.realtime import native_random_great as great, runtime_flags
from agent.realtime.native_feedback_ticket import SingleTapEligibility
from test_native_random_great import action, plan
from test_native_random_great_adaptive import assert_safe


@pytest.fixture(autouse=True)
def priority(monkeypatch):
    monkeypatch.setattr(runtime_flags, 'adaptive_random_great_enabled', lambda: True)
    monkeypatch.setattr(runtime_flags, 'feedback_priority_enabled', lambda: True, raising=False)


def assert_reserved(rows, shifted, report):
    reserved = set(report['feedback_reserved_note_indices'])
    selected = {a['note_index'] for a, b in zip(rows, shifted) if a != b}
    assert not reserved & selected
    times = sorted(round(b['due_s'] * 1e9) for a, b in zip(rows, shifted) if a != b)
    eligibility = SingleTapEligibility(shifted)
    for original, actual in zip(rows, shifted):
        if original['note_index'] in reserved:
            assert original == actual and eligibility.eligible(actual)
            assert not great._within_feedback_mask(times, actual['due_s'])
    minimum = round(report['random_minimum_spacing_s'] * 1e9)
    assert all(b-a > minimum for a, b in zip(times, times[1:]))
    originals = sorted(a['due_s'] for a, b in zip(rows, shifted) if a != b)
    assert all(b-a > report['random_minimum_spacing_s'] for a, b in zip(originals, originals[1:]))
    assert report['feedback_remaining'] >= report['feedback_reserved']


def test_preplanning_keeps_majority_feedback_and_spreads_random_keys():
    rows = [action(i * .25, i) for i in range(401)]
    shifted, report = plan(rows, level=30, total_judgements=400)
    assert report['selected'] == report['desired']
    assert report['feedback_remaining'] >= report['feedback_opportunities'] * .66
    assert report['selected_before_preferred_tail'] > 0
    assert_reserved(rows, shifted, report)
    assert_safe(rows, shifted, report)


def test_shortfall_prefer_feedback_to_consuming_reserved_keys():
    rows = [action(i, i) for i in range(16)]
    shifted, report = plan(rows, level=40, total_judgements=400)
    assert report['selected'] < report['desired']
    assert report['shortfall_reason'] == 'feedback-priority-or-safe-capacity'
    assert_reserved(rows, shifted, report)


def test_shortfall_uses_six_hundred_ms_only_after_one_second_search():
    rows = [action(i * .8, i) for i in range(201)]
    shifted, report = plan(rows, level=40, total_judgements=400)
    assert report['random_spacing_fill_selected'] > 0
    assert report['random_minimum_spacing_s'] == .6
    stages = report['selection_stages']
    first_extra = next(i for i, stage in enumerate(stages) if stage['minimum_spacing_s'] == .6)
    assert all(stage['minimum_spacing_s'] == 1. for stage in stages[:first_extra])
    assert all(stage['minimum_spacing_s'] == .6 for stage in stages[first_extra:])
    assert sum(stage['added'] for stage in stages[first_extra:]) == report['random_spacing_fill_selected']
    assert report['random_minimum_original_gap_s'] > .6
    assert report['random_minimum_planned_gap_s'] > .6
    assert_reserved(rows, shifted, report)


def test_random_mask_is_inclusive_and_uses_shifted_direction():
    rows = [action(20., 0), action(20.34, 1)]
    pool = [(0, (-1, 1), False)]
    # 延后会遮挡20.34的预留键，提前仍然有安全间距。
    assert great._feedback_safe_candidates(pool, rows, [rows[1]], .048) == [(0, (-1,), False)]
    assert great._within_feedback_mask([20_000_000_000], 20.3)
    assert not great._within_feedback_mask([20_000_000_000], 20.300000001)


def test_priority_off_preserves_prior_adaptive_policy(monkeypatch):
    rows = [action(i * .25, i) for i in range(401)]
    monkeypatch.setattr(runtime_flags, 'feedback_priority_enabled', lambda: False)
    before, report = plan(rows, total_judgements=400)
    assert report['selection_policy'] == 'tail-expand-v2'
    assert 'feedback_reserved' not in report
    assert before == plan(rows, total_judgements=400)[0]


def test_randomized_plans_keep_reservations_and_complete_identity():
    for seed in range(30):
        rng = random.Random(seed)
        rows, due = [], 0.
        for i in range(300):
            due += rng.choice([.125, .25, .5])
            rows.append(action(due, i))
        shifted, report = plan(rows, total_judgements=300, level=30, run_id=str(seed))
        assert_reserved(rows, shifted, report)
        assert_safe(rows, shifted, report)
        identity = great.build_random_great_feedback_plan(rows, shifted)
        assert len(identity.random_note_indices) == report['selected']
