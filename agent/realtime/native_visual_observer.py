"""开发用视觉旁观器：只消费现有截图，不持有任何输入或纠偏接口。"""

from collections import Counter, deque
from copy import copy
import math
import queue
import threading
import time

import numpy as np

from .native_game_clock_matcher import NativeGameClockMatcher
from .native_visual_evidence import VisualEvidence


class ObservationWorkBudgetExceeded(RuntimeError):
    pass


class NativeVisualObserver:
    CAPACITY = 128
    OPENING_INTERVAL_S = .25
    TRACKING_INTERVAL_S = 1.
    EXTRA_OPENING_DELAY_S = .35
    SLOW_MATCH_S = .25
    STOP_MATCH_S = 2.
    # 将原先单张开场图的半秒预算拆成两次有间隔的尝试。
    WORK_BUDGET_S = .25

    def __init__(self, *, matcher, run_id, joint_enabled=False):
        self._matcher = matcher
        self.run_id = str(run_id)
        self._joint_enabled = joint_enabled
        self._frames = queue.Queue(maxsize=1)
        self._results = queue.Queue(maxsize=1)
        self._busy = threading.Event()
        self._stop = threading.Event()
        self._thread = None
        self._closed = False
        self._disabled_reason = None
        self._epoch = 0
        self._visible = False
        self._anchor = None
        self._last_sequence = -1
        self._last_upper = float('-inf')
        self._last_request = float('-inf')
        self._next_s = float('-inf')
        self._slow = False
        self._calibrated = False
        self._opening_seeds = 0
        self._late_opening = False
        self._recent = deque(maxlen=3)
        self._evidence = None
        self.summary = Counter()
        self.events = deque(maxlen=self.CAPACITY)
        self._opening_events = deque(maxlen=40)
        self._curve = deque(maxlen=256)
        self._curve_period_s = 1.
        self._opening_baselines = deque(maxlen=4)

    def _event(self, reason, now, **fields):
        self.summary[reason] += 1
        if len(self.events) == self.CAPACITY:
            self.summary['events_dropped'] += 1
        record = dict(reason=reason, observed_s=now, **fields)
        self.events.append(record)
        if fields.get('relative_anchor_s', float('inf')) <= (12 if self._late_opening else 8):
            self._opening_events.append(record)
        if reason == 'matched' and (not self._curve or now - self._curve[-1]['observed_s'] >= self._curve_period_s):
            if len(self._curve) == self._curve.maxlen:
                self._curve = deque(list(self._curve)[::2], maxlen=256)
                self._curve_period_s *= 2
            self._curve.append(record)

    def current_evidence(self):
        if self._closed or self._disabled_reason or not self._calibrated or not self._visible:
            return None
        return self._evidence

    def _update_window(self, reason, now, record):
        self._evidence = None
        if reason != 'matched' or not self._calibrated:
            self._recent.clear()
            return
        bounds = record.get('median_lag_bounds_ms', record['relative_lag_bounds_ms'])
        self._recent.append((record['frame_sequence'], now, record['relative_lag_ms'], bounds))
        if len(self._recent) == 3:
            evidence = VisualEvidence(self.run_id, self._epoch, *zip(*self._recent))
            self._evidence = evidence
            record['window_lag_ms'] = evidence.lag_ms
            record['window_bounds_ms'] = evidence.bounds_ms

    def _drain(self):
        try:
            epoch, record = self._results.get_nowait()
        except queue.Empty:
            return
        self._busy.clear()
        if self._closed or epoch != self._epoch:
            self.summary['stale_results'] += 1
            return
        was_calibrated = self._calibrated
        self._calibrated = record.pop('calibrated')
        self._opening_seeds = record['opening_seeds']
        baseline = record.get('opening_baseline')
        if baseline is not None and (not self._opening_baselines or self._opening_baselines[-1]['epoch'] != epoch):
            self._opening_baselines.append(dict(epoch=epoch, anchor_s=self._anchor, **baseline))
        elapsed = record['elapsed_ms'] / 1000
        reason, now = record.pop('reason'), record.pop('observed_s')
        if record.get('opening_extra') and self._calibrated:
            self._next_s = max(self._next_s, now + self.TRACKING_INTERVAL_S)
        self._update_window(reason, now, record)
        self._event(reason, now, **record)
        if (reason == 'matcher-work-budget-exceeded' and not was_calibrated
                and self.summary[reason] == 1 and record['relative_anchor_s'] < 7
                and 0 < elapsed <= self.STOP_MATCH_S):
            # 仅首次开场超时可重试，worker 已清空未完成的投影与种子。
            self.summary['opening_budget_retries'] += 1
            self._next_s = max(self._next_s, now + elapsed + .5)
        elif reason in {'unsupported-environment', 'opening-calibration-unavailable'}:
            self._disabled_reason = reason
            self._stop.set()
        elif reason.startswith('matcher-error:') or reason == 'matcher-work-budget-exceeded' or elapsed > self.STOP_MATCH_S:
            self._disabled_reason = reason if reason.startswith('matcher-') else 'matcher-overload'
            self._stop.set()
        elif elapsed > self.SLOW_MATCH_S:
            self._slow = True
            self.summary['overload_downshifts'] += 1

    def submit(self, image, metadata, now, *, visible, anchor_s):
        self._drain()
        if self._closed or self._disabled_reason:
            return False
        if not visible:
            if self._visible:
                self._epoch += 1
                self._calibrated = False
                self._opening_seeds = 0
                self._recent.clear()
                self._evidence = None
                self._event('invalid-scene', now)
            self._visible = False
            return False
        self._visible = True
        sequence, request = metadata.get('sequence'), metadata.get('request_s')
        upper = metadata.get('first_done_observed_s', now)
        finite = lambda value: type(value) in {int, float} and math.isfinite(value)
        previous_sequence = self._last_sequence
        if type(sequence) is int:
            self._last_sequence = max(sequence, self._last_sequence)
        if (type(sequence) is not int or sequence <= previous_sequence or metadata.get('reused', True)
                or not all(finite(value) for value in (now, request, upper, anchor_s))
                or not anchor_s <= request <= upper <= now or not 0 <= now - request <= .080):
            self.summary['invalid-or-reused-frame'] += 1
            return False
        self._last_sequence = sequence
        if request <= self._last_request or upper <= self._last_upper or request < self._last_upper:
            self._event('unordered-frame', now, frame_sequence=sequence)
            return False
        self._last_request, self._last_upper = request, upper
        if self._anchor is None:
            self._anchor = float(anchor_s)
        elif self._anchor != anchor_s:
            self._disabled_reason = 'anchor-changed'
            self._stop.set()
            self._event('anchor-changed', now)
            return False
        if now - self._anchor > 8 and not self._calibrated:
            if self._busy.is_set():
                self.summary['awaiting_opening_result'] += 1
                return False
            if not self._opening_seeds or now - self._anchor > 12:
                self._disabled_reason = 'opening-calibration-unavailable'
                self._stop.set()
                self._event(self._disabled_reason, now)
                return False
            # 只有已有开场匹配才允许延长。保留原来每秒一次的采样点。
            self._late_opening = True
        # 只差第三张时，在两个常规采样点间再选一张已有新图。距下次常规采样
        # 至少留出一次计算预算，避免固定节拍连续错过可辨认的音符组合。
        extra = (self._late_opening and not self._calibrated and not self._slow
                 and self._opening_seeds == 2 and not self.summary['opening_extra_submitted']
                 and self._next_s - self.TRACKING_INTERVAL_S > self._anchor + 8
                 and self.WORK_BUDGET_S + .05 <= self._next_s - now
                 <= self.TRACKING_INTERVAL_S - self.EXTRA_OPENING_DELAY_S)
        if now < self._next_s and not extra:
            self.summary['rate_limited'] += 1
            return False
        # 忙时在复制前丢弃，不能在后台运行之外再积累一张大图。
        if self._busy.is_set():
            self.summary['busy_dropped'] += 1
            return False
        if not isinstance(image, np.ndarray) or image.shape != (720, 1280, 3) or image.dtype != np.uint8:
            self._event('unsupported-frame', now)
            return False
        interval = self.TRACKING_INTERVAL_S if self._slow or now - self._anchor > 8 else self.OPENING_INTERVAL_S
        if not extra:
            self._next_s = now + interval
        self._busy.set()
        try:
            owned = image.copy()
            evidence = dict(frame_sequence=sequence, request_s=request, capture_lower_s=request,
                capture_upper_s=upper, observed_s=now, anchor_s=self._anchor,
                relative_anchor_s=now - self._anchor, epoch=self._epoch)
            if extra:
                evidence['opening_extra'] = True
                self.summary['opening_extra_submitted'] += 1
            self._frames.put_nowait((self._epoch, owned, evidence))
            if self._thread is None:
                self._thread = threading.Thread(target=self._worker, name='native-visual-observe-only', daemon=True)
                self._thread.start()
        except Exception as exc:
            self._busy.clear()
            self._disabled_reason = 'enqueue-error:' + type(exc).__name__
            self._stop.set()
            self._event(self._disabled_reason, now)
            return False
        self.summary['submitted'] += 1
        return True

    def _worker(self):
        worker_epoch = -1
        while not self._stop.is_set():
            try:
                epoch, image, evidence = self._frames.get(timeout=.1)
            except queue.Empty:
                continue
            if self._stop.is_set():
                self._busy.clear()
                return
            started = time.perf_counter()
            yielded = started
            def checkpoint():
                nonlocal yielded
                current = time.perf_counter()
                if self._stop.is_set() or current - started > self.WORK_BUDGET_S:
                    raise ObservationWorkBudgetExceeded()
                if current - yielded >= .002:
                    # 主动归还GIL，不改进程级线程或OpenCV参数。
                    time.sleep(0)
                    yielded = time.perf_counter()
            try:
                # matcher只归本线程；前台仅用epoch使旧结果失效，不并发reset。
                if epoch != worker_epoch:
                    self._matcher.reset(full=True)
                    worker_epoch = epoch
                if self._stop.is_set():
                    self._busy.clear()
                    return
                options = {'checkpoint': checkpoint} if isinstance(self._matcher, NativeGameClockMatcher) else {}
                matcher = self._matcher
                if evidence.get('opening_extra') and isinstance(matcher, NativeGameClockMatcher):
                    # 补测在独立的候选队列上拟合；失败或超时不污染原来的两帧基准。
                    matcher = copy(matcher)
                    matcher.opening = self._matcher.opening.copy()
                result = matcher.observe(image, evidence['request_s'],
                    evidence['capture_upper_s'], evidence['anchor_s'], **options)
                if matcher is not self._matcher and matcher.projection is not None:
                    self._matcher = matcher
                reason = 'matched' if result.get('status') == 'matched' else str(result.get('reason', 'unknown'))[:120]
                selected = {}
                lag, bounds = result.get('relative_lag_ms'), result.get('capture_bounds_ms')
                if reason == 'matched':
                    number = lambda value: isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)) and math.isfinite(value)
                    if (not number(lag)
                            or not isinstance(bounds, (tuple, list)) or len(bounds) != 2
                            or any(not number(value) for value in bounds)
                            or bounds[0] > bounds[1]):
                        raise ValueError('invalid-match-bounds')
                    selected = dict(relative_lag_ms=float(lag), relative_lag_bounds_ms=tuple(float(value) for value in bounds))
                    refined = result.get('median_capture_bounds_ms')
                    if refined is not None:
                        if (len(refined) != 2 or not all(map(number, refined))
                                or not refined[0] <= lag <= refined[1]):
                            raise ValueError('invalid-median-bounds')
                        selected['median_lag_bounds_ms'] = tuple(map(float, refined))
                calibrated = getattr(self._matcher, 'projection', None) is not None
                baseline_lag = getattr(self._matcher, 'baseline_lag', None)
                baseline_interval = getattr(self._matcher, 'baseline_interval', None)
                if calibrated and baseline_lag is not None and baseline_interval is not None:
                    values = tuple(float(value) for value in (baseline_lag, *baseline_interval))
                    if len(values) != 3 or not all(math.isfinite(value) for value in values):
                        raise ValueError('invalid-opening-baseline')
                    selected['opening_baseline'] = dict(baseline_lag_ms=values[0] * 1000,
                        baseline_interval_ms=tuple(value * 1000 for value in values[1:]))
            except ObservationWorkBudgetExceeded:
                if evidence.get('opening_extra'):
                    reason, selected, calibrated = 'opening-extra-budget-exceeded', {}, False
                else:
                    self._matcher.reset(full=True)
                    reason, selected, calibrated = 'matcher-work-budget-exceeded', {}, False
            except Exception as exc:
                reason, selected, calibrated = 'matcher-error:' + type(exc).__name__, {}, False
            record = dict(evidence, **selected, reason=reason, calibrated=calibrated,
                opening_seeds=len(getattr(self._matcher, 'opening', ())),
                elapsed_ms=(time.perf_counter() - started) * 1000)
            if not self._stop.is_set():
                self._results.put_nowait((epoch, record))
            else:
                self._busy.clear()
            del image

    def close(self, now, reason):
        if self._closed:
            return
        self._drain()
        self._closed = True
        self._stop.set()
        self._event('closed', now, terminal_reason=str(reason)[:120])
        # 不join或等待正在运行的匹配；停止和触点释放始终优先。
        try:
            self._frames.get_nowait()
        except queue.Empty:
            pass

    def report(self):
        self._drain()
        return dict(mode='joint-feedback' if self._joint_enabled else 'observe-only',
            run_id=self.run_id, closed=self._closed,
            disabled_reason=self._disabled_reason, anchor_s=self._anchor, calibrated=self._calibrated,
            ever_calibrated=bool(self._opening_baselines or self.summary['matched']),
            opening_extended=self._late_opening,
            worker_busy=self._busy.is_set(), queue_capacity=1, event_capacity=self.CAPACITY,
            rate_hz=dict(opening=4, tracking=1, downshifted=self._slow),
            summary=dict(self.summary), events=list(self.events), opening_events=list(self._opening_events),
            opening_baselines=list(self._opening_baselines),
            relative_drift_curve=list(self._curve), curve_capacity=256, curve_period_s=self._curve_period_s)
