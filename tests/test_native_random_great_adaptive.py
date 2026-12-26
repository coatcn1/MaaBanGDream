import random
import json

import pytest

from agent.realtime import native_random_great as great
from agent.realtime import runtime_flags
from test_native_random_great import ENABLED, action, plan


@pytest.fixture(autouse=True)
def adaptive(monkeypatch):
    monkeypatch.setattr(runtime_flags, 'adaptive_random_great_enabled', lambda: True)


def assert_safe(original, shifted, report):
    changed = [(a, b) for a, b in zip(original, shifted) if a != b]
    assert len(changed) == report['selected'] <= report['desired']
    assert len({a['note_index'] for a, _ in changed}) == len(changed)
    first = min(a['due_s'] for a in original)
    for a, b in changed:
        assert a['kind'] == 'tap' and a | {'due_s': b['due_s']} == b
        assert a['due_s'] >= first + 12 and b['due_s'] >= first + 12
        assert sum(abs(round(b['due_s'] * 1e9) - round(r['due_s'] * 1e9)) <= 70_000_000
                   for r in shifted if r['kind'] != 'move') == 1
    identity = great.build_random_great_feedback_plan(original, shifted)
    assert identity.random_note_indices == {a['note_index'] for a, _ in changed}


def test_full_tail_keeps_old_seed_and_actions(monkeypatch):
    rows = [action(i, i) for i in range(101)]
    monkeypatch.setattr(runtime_flags, 'adaptive_random_great_enabled', lambda: False)
    before, old = plan(rows)
    monkeypatch.setattr(runtime_flags, 'adaptive_random_great_enabled', lambda: True)
    after, report = plan(rows)
    assert before == after and old['selected_notes'] == report['selected_notes']
    assert report['selection_stages'] == [] and report['supplemental_selected'] == 0
    assert_safe(rows, after, report)


def test_expansion_keeps_all_original_tail_keys_and_only_fills_missing(monkeypatch):
    rows = [action(i, i) for i in range(61)]
    options = ENABLED | {'native_random_great_base_percent': 20, 'native_random_great_max_percent': 20}
    monkeypatch.setattr(runtime_flags, 'adaptive_random_great_enabled', lambda: False)
    old, baseline = plan(rows, options=options)
    monkeypatch.setattr(runtime_flags, 'adaptive_random_great_enabled', lambda: True)
    shifted, report = plan(rows, options=options)
    assert baseline['selected'] == 12
    assert report['selected'] == 20 and report['shortfall'] == 0
    assert report['selected_in_preferred_tail'] == 12
    for a, b, new in zip(rows, old, shifted):
        if a != b:
            assert b == new
    assert [stage['start_percent'] for stage in report['selection_stages']] == [80, 70, 60]
    assert abs(report['fast'] - report['slow']) <= 1
    assert_safe(rows, shifted, report)


def test_dense_tail_uses_separated_subset_before_expanding():
    rows = [action(0, 0)] + [action(80 + i * .15625, i + 1) for i in range(80)] + [action(100, 81)]
    shifted, report = plan(rows)
    assert report['original_tail_selected'] == 0
    assert report['selected'] == 2 and report['selected_before_preferred_tail'] == 0
    assert report['strict_tail_pool'] == 0
    assert report['selection_pool'] == report['eligible_in_preferred_tail'] >= report['selected']
    assert report['selection_stages'] == [{'start_percent': 80, 'start_s': 80., 'added': 2}]
    assert_safe(rows, shifted, report)


def test_short_chart_cannot_expand_into_opening():
    rows = [action(i * .25, i) for i in range(30)]
    shifted, report = plan(rows)
    assert report['selected'] == 0 and shifted == rows
    assert report['shortfall'] == report['desired']


def test_no_duplicates_shared_times_or_non_taps_in_randomized_dense_plans():
    for seed in range(50):
        rng = random.Random(seed)
        times, at = [0.], 0.
        for _ in range(399):
            at += rng.choice([.125, .15625, .25, .5, 1.])
            times.append(at)
        rows = [action(at, i) for i, at in enumerate(times)]
        for i in range(3, len(rows)-1, 13):
            rows[i]['due_s'] = rows[i-1]['due_s']
        for i in range(5, len(rows)-1, 17):
            rows[i]['kind'] = 'flick'
        shifted, report = plan(rows, total_judgements=400, run_id=str(seed), level=32)
        assert (shifted, report) == plan(rows, total_judgements=400, run_id=str(seed), level=32)
        assert shifted[0] == rows[0] and shifted[-1] == rows[-1]
        assert_safe(rows, shifted, report)


def test_adaptive_validation_failure_keeps_original_tail_plan(monkeypatch):
    rows = [action(i, i) for i in range(61)]
    options = ENABLED | {'native_random_great_base_percent': 20, 'native_random_great_max_percent': 20}
    original = great._verify_selected_plan
    calls = 0
    def fail_trial(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ValueError('候选验证失败')
        return original(*args, **kwargs)
    monkeypatch.setattr(great, '_verify_selected_plan', fail_trial)
    shifted, report = plan(rows, options=options)
    assert report['selected'] == 12 and report['selected_before_preferred_tail'] == 0
    assert report['supplemental_selected'] == 0
    assert report['adaptive_fallback_reason'] == '候选验证失败'
    assert_safe(rows, shifted, report)


def test_expansion_balances_new_one_sided_keys_without_replacing_tail():
    rows = [action(i, i) for i in range(61)]
    baseline = [((55, (-1,), False), -1), ((56, (-1,), False), -1)]
    selected, stages = great._adaptive_selection(rows,
        [(i, (1,), False) for i in (40, 41)], [], baseline,
        first=0, last=60, desired=4, offset=.048, rng=random.Random(3))
    assert selected[:2] == baseline
    assert sum(sign == -1 for _, sign in selected) == 2
    assert {row[0] for row, _ in selected} == {40, 41, 55, 56}
    assert stages[-1]['start_percent'] == 60


def test_final_one_way_taps_balance_only_new_flexible_keys():
    rows = [action(i, i) for i in range(101)]
    selected, _ = great._adaptive_selection(rows,
        [(i, (-1, 1), False) for i in (73, 74)] + [(i, (-1,), False) for i in (62, 63)],
        [], [], first=0, last=100, desired=4, offset=.048, rng=random.Random(3))
    assert len(selected) == 4 and sum(sign for _, sign in selected) == 0
    assert all(sign in row[1] for row, sign in selected)


def test_expanded_plan_stays_separate_from_later_jitter(tmp_path):
    from agent.realtime import native_engine
    from agent.realtime.native_cooperative_jitter import plan_cooperative_jitter

    if not native_engine.available():
        pytest.skip('Native 未构建')
    source = tmp_path / 'expert.json'
    notes = [{'type': 'BPM', 'beat': 0, 'bpm': 120}]
    notes += [{'type': 'Single', 'beat': i, 'lane': i % 7} for i in range(100)]
    notes += [{'type': 'Long', 'connections': [{'beat': 100, 'lane': 2}, {'beat': 105, 'lane': 2}]}]
    notes += [{'type': 'Single', 'beat': 106, 'lane': 0, 'flick': True},
              {'type': 'Single', 'beat': 107, 'lane': 1}]
    source.write_text(json.dumps({'schema_version': 1, 'chart': notes}), encoding='utf-8')
    rows = native_engine.compile_chart(source).compile_actions({})
    ordinary, total = great.chart_random_great_inputs(source)
    options = ENABLED | {'native_random_great_base_percent': 20, 'native_random_great_max_percent': 20}
    shifted, report = plan(rows, options=options, total_judgements=total,
        ordinary_single_note_indices=ordinary, safety_context=great.build_random_great_safety_context(source, rows))
    identity = great.build_random_great_feedback_plan(rows, shifted)
    assert report['selected_before_preferred_tail'] > 0
    jittered, jitter = plan_cooperative_jitter(shifted, chart_path=source,
        run_id='adaptive-jitter', enabled=True, mode='cooperative',
        protected_note_indices=identity.random_note_indices)
    remaining = {row['note_index']: row for row in jittered if row['kind'] == 'tap'}
    for row in identity.actions:
        if row.intentional:
            assert remaining[row.note_index]['due_s'] == row.planned_due_s
    assert len(identity.random_note_indices) == report['selected']
    assert jitter['selected'] >= 0
