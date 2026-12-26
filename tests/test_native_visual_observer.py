from types import SimpleNamespace
import json
import threading
import time

import numpy as np
import pytest

from agent.realtime.native_visual_observer import NativeVisualObserver


class Matcher:
    projection = None

    def __init__(self):
        self.calls = []

    def reset(self, **kwargs):
        pass

    def observe(self, image, request, upper, anchor):
        self.calls.append((image, request, upper, anchor))
        self.projection = {}
        return dict(status='matched', relative_lag_ms=np.float64(12.), capture_bounds_ms=(-1., np.float64(25.)))


def submit(observer, sequence=1, at=1., **kwargs):
    return observer.submit(kwargs.pop('image', np.zeros((720, 1280, 3), dtype=np.uint8)),
        dict(sequence=sequence, request_s=at, first_done_observed_s=at + .02,
            reused=kwargs.pop('reused', False)), at + .03,
        visible=kwargs.pop('visible', True), anchor_s=kwargs.pop('anchor', 0.))


def drain(observer):
    deadline = time.perf_counter() + 2
    while observer._results.empty() and time.perf_counter() < deadline:
        time.sleep(.001)
    assert not observer._results.empty()
    return observer.report()


def test_observer_reports_only_readonly_match_and_host_enclosure():
    matcher = Matcher()
    observer = NativeVisualObserver(matcher=matcher, run_id='test')
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    assert submit(observer, image=image)
    report = drain(observer)
    assert matcher.calls[0][0] is not image
    assert matcher.calls[0][1:] == (1., 1.02, 0.)
    assert report['mode'] == 'observe-only'
    record = report['events'][0]
    assert record['frame_sequence'] == 1
    assert record['relative_lag_ms'] == 12.
    assert record['capture_lower_s'] == 1.
    assert record['capture_upper_s'] == 1.02
    assert 'backend' not in observer.__dict__
    json.dumps(report, allow_nan=False)
    observer.close(1.1, 'terminal')


def test_busy_worker_drops_before_copy_and_close_never_waits():
    entered, release = threading.Event(), threading.Event()
    class Blocking(Matcher):
        def observe(self, *args):
            entered.set()
            release.wait(2)
            return super().observe(*args)
    class NoCopy(np.ndarray):
        def copy(self, *args, **kwargs):
            pytest.fail('忙时不得复制图像')
    observer = NativeVisualObserver(matcher=Blocking(), run_id='test')
    try:
        assert submit(observer)
        assert entered.wait(1)
        assert not submit(observer, 2, 1.3, image=np.zeros((720, 1280, 3), dtype=np.uint8).view(NoCopy))
        started = time.perf_counter()
        observer.close(1.4, 'stopped')
        assert time.perf_counter() - started < .1
        assert observer.report()['closed']
        assert not submit(observer, 3, 1.6)
    finally:
        release.set()


@pytest.mark.parametrize('reason', ['unsupported-environment', 'opening-calibration-unavailable', 'exception', 'nonfinite'])
def test_observer_failure_disables_only_diagnostics(reason):
    class Failed(Matcher):
        def observe(self, *args):
            if reason == 'exception':
                raise RuntimeError('test')
            if reason == 'nonfinite':
                return dict(status='matched', relative_lag_ms=float('nan'), capture_bounds_ms=(0., 1.))
            return dict(status='unknown', reason=reason)
    observer = NativeVisualObserver(matcher=Failed(), run_id='test')
    assert submit(observer)
    report = drain(observer)
    assert report['disabled_reason']
    assert not submit(observer, 2, 1.3)
    observer.close(1.4, 'terminal')


def test_reused_polls_do_not_overwrite_opening_evidence_and_rate_is_bounded():
    observer = NativeVisualObserver(matcher=Matcher(), run_id='test')
    assert submit(observer)
    drain(observer)
    for _ in range(1000):
        assert not submit(observer, reused=True)
    assert len(observer.events) == 1
    assert len(observer.report()['opening_events']) == 1
    assert not submit(observer, 2, 1.1)
    assert submit(observer, 3, 1.3)
    drain(observer)
    assert submit(observer, 4, 9.)
    drain(observer)
    assert not submit(observer, 5, 9.4)
    observer.close(10., 'terminal')


def test_invalid_scene_results_and_changed_anchor_are_not_reused():
    observer = NativeVisualObserver(matcher=Matcher(), run_id='test')
    assert submit(observer)
    drain(observer)
    assert not submit(observer, 2, 1.3, visible=False)
    assert submit(observer, 3, 1.6)
    drain(observer)
    assert not submit(observer, 4, 2., anchor=.01)
    assert observer.report()['disabled_reason'] == 'anchor-changed'
    observer.close(2.1, 'terminal')


@pytest.mark.parametrize('enabled,joint,calibration,expected', [
    (False, False, False, 0), (True, False, False, 1), (True, False, True, 0),
    (False, True, False, 1), (False, True, True, 0),
])
def test_engine_simple_feedback_keeps_controller_isolated_and_opt_in_observer(
        monkeypatch, enabled, joint, calibration, expected):
    from agent.realtime import engine as module
    from test_native_life_feedback import _virtual_feedback_engine
    original = module.NativeLifeFeedback
    instances = []
    received = []
    def feedback(backend):
        backend._simple_single_tap_feedback = True
        backend._calibration_feedback = calibration
        backend.first_action_anchor_s = .1
        obj = original(backend)
        setter = obj.set_visual_evidence
        def capture(value, **kwargs):
            if value is not None:
                received.append(value)
            setter(value, **kwargs)
        obj.set_visual_evidence = capture
        return obj
    class Spy:
        def __init__(self, **kwargs):
            assert set(kwargs) == {'matcher', 'run_id', 'joint_enabled'}
            assert kwargs['joint_enabled'] == joint
            self.submits = []
            self.closed = False
            instances.append(self)
        def submit(self, image, metadata, now, **kwargs):
            self.submits.append(kwargs)
        def current_evidence(self):
            return 'test-evidence'
        def close(self, *args):
            self.closed = True
        def report(self):
            return dict(mode='observe-only', closed=self.closed)
    monkeypatch.setattr(module, 'NativeLifeFeedback', feedback)
    monkeypatch.setattr(module, 'NativeVisualObserver', Spy)
    monkeypatch.setattr(module, 'visual_observe_only_enabled', lambda: enabled)
    monkeypatch.setattr(module, 'visual_joint_enabled', lambda: joint)
    monkeypatch.setattr(module, 'NativeGameClockController', lambda *a, **k: pytest.fail('simple不得启用控制器'))
    stats, _, backend = _virtual_feedback_engine(monkeypatch, terminal='stop')
    assert stats.stopped
    assert len(instances) == expected
    assert bool(received) == (joint and not calibration)
    if expected:
        assert instances[0].submits
        assert instances[0].closed
        assert backend._game_clock_report == dict(mode='observe-only', closed=True)


def test_opening_deadline_does_not_cancel_already_running_opening_frame():
    entered, release = threading.Event(), threading.Event()
    class Blocking(Matcher):
        def observe(self, *args):
            entered.set()
            release.wait(1)
            return super().observe(*args)
    observer = NativeVisualObserver(matcher=Blocking(), run_id='test')
    try:
        assert submit(observer, at=7.9)
        assert entered.wait(1)
        assert not submit(observer, 2, 8.2)
        assert observer.report()['disabled_reason'] is None
        release.set()
        assert drain(observer)['calibrated']
        assert submit(observer, 3, 9.)
        drain(observer)
    finally:
        release.set()
        observer.close(10., 'terminal')


def test_real_matcher_work_budget_discards_partial_state():
    from agent.realtime.native_game_clock_matcher import NativeGameClockMatcher
    matcher = NativeGameClockMatcher(chart=SimpleNamespace())
    observer = NativeVisualObserver(matcher=matcher, run_id='test')
    observer.WORK_BUDGET_S = -1
    assert submit(observer)
    report = drain(observer)
    assert report['disabled_reason'] is None
    assert report['summary']['opening_budget_retries'] == 1
    assert not submit(observer, 2, 1.3)
    assert submit(observer, 3, 1.8)
    report = drain(observer)
    assert report['disabled_reason'] == 'matcher-work-budget-exceeded'
    assert matcher.projection is None and not matcher.opening
    assert not report['relative_drift_curve']
    assert not submit(observer, 4, 2.4)
    observer.close(2.5, 'terminal')


def test_checkpoint_can_abort_real_bootstrap_without_returning_partial_match():
    from agent.realtime.native_game_clock_matcher import bootstrap
    from agent.realtime.native_visual_observer import ObservationWorkBudgetExceeded
    heads = [dict(kind='cyan', y=y, lane=lane) for lane, y in enumerate((180, 280, 380, 480))]
    notes = [SimpleNamespace(kind='tap', time_s=1. + lane * .1, lane=lane, note_index=lane) for lane in range(4)]
    def checkpoint():
        raise ObservationWorkBudgetExceeded()
    with pytest.raises(ObservationWorkBudgetExceeded):
        bootstrap(heads, notes, 1., checkpoint=checkpoint)


def test_curve_retains_whole_run_by_bounded_compaction():
    observer = NativeVisualObserver(matcher=Matcher(), run_id='test')
    for at in range(700):
        observer._event('matched', float(at), relative_anchor_s=float(at), relative_lag_ms=12.)
    report = observer.report()
    assert len(report['relative_drift_curve']) <= 256
    assert report['relative_drift_curve'][0]['observed_s'] == 0.
    assert report['relative_drift_curve'][-1]['observed_s'] > 690.
    assert len(report['opening_events']) == 9
    assert len(report['events']) == 128
    observer.close(700., 'terminal')


def test_budget_checkpoint_on_stop_exits_without_waiting_for_pending_job():
    from agent.realtime.native_game_clock_matcher import NativeGameClockMatcher
    entered, release, exited = threading.Event(), threading.Event(), threading.Event()
    class Cancellable(NativeGameClockMatcher):
        def observe(self, *args, checkpoint=None):
            entered.set()
            release.wait(1)
            try:
                checkpoint()
            finally:
                exited.set()
    observer = NativeVisualObserver(matcher=Cancellable(), run_id='test')
    try:
        assert submit(observer)
        assert entered.wait(1)
        observer.close(1.2, 'stopped')
        release.set()
        assert exited.wait(1)
        assert not observer.report()['relative_drift_curve']
    finally:
        release.set()
