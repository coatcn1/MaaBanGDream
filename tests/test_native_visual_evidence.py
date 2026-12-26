from dataclasses import replace
from types import SimpleNamespace

import pytest

from agent.realtime import native_game_clock_matcher as matching
from agent.realtime.native_visual_evidence import VisualEvidence
from agent.realtime.native_visual_observer import NativeVisualObserver
from test_native_visual_observer import Matcher, drain, submit


def evidence():
    return VisualEvidence("run", 0, (1, 3, 6), (12., 13., 14.), (25., 28., 24.),
                          ((3., 47.), (6., 50.), (-3., 51.)))


def supports(value, **kwargs):
    args = dict(run_id="run", direction="fast", now=14.01, first_vote_s=13.)
    return value.supports(**{**args, **kwargs})


def test_only_a_fresh_consistent_window_can_support_a_vote():
    value = evidence()
    assert value.lag_ms == 25 and value.bounds_ms == (3., 50.)
    assert supports(value)
    assert not supports(value, run_id="other")
    assert not supports(value, first_vote_s=14.001)
    assert not supports(value, now=13.99)
    assert not supports(value, now=15.51)
    assert not supports(value, direction="slow")
    opposite = replace(value, lags_ms=(-25., -28., -24.),
                       intervals_ms=tuple((-hi, -lo) for lo, hi in value.intervals_ms))
    assert supports(opposite, direction="slow")


@pytest.mark.parametrize("change", [
    dict(frame_sequences=(1, 1, 2)), dict(times_s=(12., 11., 14.)),
    dict(times_s=(13.4, 13.7, 14.)), dict(times_s=(9., 13., 14.)),
    dict(lags_ms=(25., 28., -24.)), dict(lags_ms=(14., 15., 24.)),
    dict(lags_ms=(25., 28., 50.)), dict(lags_ms=(25., 11., 24.)),
    dict(lags_ms=(25., float("nan"), 24.)), dict(intervals_ms=((-2., 50.),) * 3),
    dict(intervals_ms=((0., 50.),) * 3), dict(intervals_ms=((1., 2.),) * 3),
    dict(intervals_ms=((2., float("inf")),) * 3), dict(epoch=-1)
])
def test_invalid_ambiguous_and_reused_visual_windows_fail_closed(change):
    assert not supports(replace(evidence(), **change))


def test_opening_retry_after_budget_uses_only_fresh_work():
    class Retry(Matcher):
        def observe(self, *args):
            from agent.realtime.native_visual_observer import ObservationWorkBudgetExceeded
            if not self.calls:
                self.calls.append("overloaded")
                raise ObservationWorkBudgetExceeded()
            return super().observe(*args)

    observer = NativeVisualObserver(matcher=Retry(), run_id='test')
    try:
        assert submit(observer)
        assert drain(observer)['summary']['opening_budget_retries'] == 1
        assert not submit(observer, 2, 1.4)
        assert submit(observer, 3, 2.)
        assert drain(observer)['ever_calibrated']
    finally:
        observer.close(3., 'terminal')


@pytest.mark.parametrize("seeds,at,accepted", [(0, 8.2, False), (1, 8.2, True), (1, 12.1, False)])
def test_extended_opening_requires_a_real_seed(seeds, at, accepted):
    class Sparse(Matcher):
        opening = [1] * seeds

        def observe(self, *args):
            return dict(status="unknown", reason="opening-needs-multiple-frames")

    observer = NativeVisualObserver(matcher=Sparse(), run_id='run')
    try:
        assert submit(observer, at=7.3)
        drain(observer)
        assert submit(observer, 2, at) is accepted
        if accepted:
            assert drain(observer)['opening_extended']
        else:
            assert observer.report()['disabled_reason'] == 'opening-calibration-unavailable'
    finally:
        observer.close(13., 'terminal')


@pytest.mark.parametrize('extra_result', ['matched', 'ambiguous', 'timeout'])
def test_two_late_seeds_get_one_extra_new_frame_and_keep_scheduled_slot(extra_result):
    from agent.realtime.native_visual_observer import ObservationWorkBudgetExceeded

    class Sparse(matching.NativeGameClockMatcher):
        def observe(self, image, request, upper, anchor, **kwargs):
            if request in (7.89, 10.49):
                self.opening.append(request)
            if request == 10.89:
                self.opening.append(request)
                if extra_result == 'timeout':
                    raise ObservationWorkBudgetExceeded()
                if extra_result == 'matched':
                    self.projection = {}
                    return dict(status='matched', relative_lag_ms=1., capture_bounds_ms=(-10., 12.))
            return dict(status='unknown', reason='opening-needs-multiple-frames')

    observer = NativeVisualObserver(matcher=Sparse(), run_id='late')
    try:
        for i, stamp in enumerate((7.89, 8.29, 9.30, 10.49), 1):
            assert submit(observer, i, stamp)
            drain(observer)
        assert not submit(observer, 5, 10.7)
        assert not submit(observer, 6, 10.86, reused=True)
        assert submit(observer, 7, 10.89)
        report = drain(observer)
        assert report['summary']['opening_extra_submitted'] == 1
        assert report['events'][-1]['opening_extra']
        assert observer.current_evidence() is None
        assert not submit(observer, 8, 11.05)
        if extra_result == 'matched':
            assert report['ever_calibrated']
            assert not submit(observer, 9, 11.5)
        else:
            assert report['disabled_reason'] is None
            assert report['events'][-1]['opening_seeds'] == 2
            assert submit(observer, 9, 11.5)
            drain(observer)
            assert not submit(observer, 10, 11.9)
            assert not submit(observer, 11, 12.2)
    finally:
        observer.close(13., 'terminal')


def test_observer_exports_three_ordered_frames_and_discards_gaps():
    class Precise(Matcher):
        def observe(self, image, request, upper, anchor):
            self.projection = {}
            if request == 5.:
                return dict(status="unknown", reason="ambiguous-or-insufficient-heads")
            return dict(status="matched", relative_lag_ms=25., capture_bounds_ms=(-3., 51.),
                        median_capture_bounds_ms=(4., 45.))

    observer = NativeVisualObserver(matcher=Precise(), run_id='run', joint_enabled=True)
    try:
        for i in range(1, 5):
            assert submit(observer, i, float(i))
            report = drain(observer)
        assert report['mode'] == 'joint-feedback'
        value = observer.current_evidence()
        assert value.frame_sequences == (2, 3, 4)
        assert supports(value, first_vote_s=2., now=4.1)
        assert value.bounds_ms == (4., 45.)
        assert report['events'][-1]['relative_lag_bounds_ms'] == (-3., 51.)
        assert submit(observer, 5, 5.)
        drain(observer)
        assert observer.current_evidence() is None
        assert submit(observer, 6, 6.)
        drain(observer)
        assert observer.current_evidence() is None
    finally:
        observer.close(7., 'terminal')


def test_vectorized_candidates_and_projection_family_preserve_reference():
    heads = [dict(kind="cyan", y=y, lane=i) for i, y in enumerate((150., 250., 350., 470.))]
    notes = [SimpleNamespace(kind="tap", time_s=2.3 + 628.6 / (x["y"] + 177),
                             lane=x["lane"], note_index=i) for i, x in enumerate(heads)]
    host = 2.3 + 628.6 / (590 + 177)
    reference = matching.bootstrap(heads, notes, host)
    candidate = matching.bootstrap(heads, notes, host, checkpoint=lambda: None)
    assert candidate == reference and candidate['status'] == 'matched'
    family = [dict(a=628.6, h=h) for h in (-180., -177., -170.)]
    pairs = candidate["best"]["pairs"]
    matcher = matching.NativeGameClockMatcher()
    assert matcher._family_times(pairs, family) == pytest.approx(
        [matcher._game_for_pairs(pairs, p) for p in family], abs=1e-10, rel=0.)


@pytest.mark.parametrize("frames", [3, 6])
def test_observer_joint_fit_matches_per_frame_least_squares(frames):
    heads = [dict(kind="cyan", y=y, lane=i) for i, y in enumerate((150., 250., 350., 470., 500.))]
    notes = [SimpleNamespace(kind="tap", time_s=2.3 + 628.6 / (x["y"] + 177),
                             lane=x["lane"], note_index=i) for i, x in enumerate(heads)]
    host = 2.3 + 628.6 / (590 + 177)
    inputs = [dict(heads=[dict(x, y=x["y"] + i * (1 + x["lane"] / 3.)) for x in heads],
                   host_estimate_s=host + i * .005) for i in range(frames)]
    seeds = [matching.bootstrap(frame["heads"], notes, frame["host_estimate_s"]) for frame in inputs]
    old = matching.aggregate_bootstrap(inputs, notes, seed_results=seeds)
    new = matching.aggregate_bootstrap(inputs, notes, seed_results=seeds, checkpoint=lambda: None)
    assert old["status"] == new["status"] == "matched"
    a, b = old["projection"], new["projection"]
    for key in ("a", "h", "rms_s", "frame_intercepts"):
        assert a[key] == pytest.approx(b[key], rel=0., abs=1e-8)
    assert [p["h"] for p in a["family"]] == [p["h"] for p in b["family"]]
    assert [p["a"] for p in a["family"]] == pytest.approx([p["a"] for p in b["family"]], rel=0., abs=1e-8)
