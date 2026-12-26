from __future__ import annotations

import ctypes
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np

from .controller_touch import ControllerTouchDispatcher
from .note_detector import NoteDetector
from .life_monitor import LifeDetector, LifeGuard, LifeStatus, PlayfieldCompletionGuard
from .live_failed_detector import LiveFailedPopupDetector
from .playfield_monitor import PlayfieldLifecycleMonitor
from .timing_feedback import AdaptiveTimingController, TimingFeedbackDetector
from .native_life_feedback import NativeLifeFeedback
from .native_game_clock import NativeGameClockController
from .native_game_clock_matcher import NativeGameClockMatcher
from .native_visual_observer import NativeVisualObserver
from .runtime_flags import visual_joint_enabled, visual_observe_only_enabled
from .optional_diagnostics import OptionalDiagnostics, warning, safe_print as print
from .touch_planner import ActionKind, RealtimePlanner


_HOT_PATH_STAGES = (
    "capture",
    "touch_advance",
    "life",
    "playfield_monitor",
    "detector",
    "planner",
    "native_backend",
    "timing_feedback",
    "dispatch",
    "recorder_enqueue",
)
_STAGE_SAMPLE_CAPACITY = 120 * 600
_FRAME_INTERVAL_SAMPLE_CAPACITY = 120 * 600


class DebugRecorder:
    def record(
        self, image, timestamp, notes, actions, life_status,
        diagnostics=None, timing_state=None, life_value=None, touch_state=None,
    ): ...
    def close(self): ...


@dataclass(frozen=True)
class EngineStats:
    processed_frames: int
    dispatched_actions: int
    stopped: bool
    aborted_for_life: bool = False
    completed: bool = False
    life_depleted: bool = False
    life_failed: bool = False
    jump_requested: bool = False
    timing_feedback_fast: int = 0
    timing_feedback_slow: int = 0
    initial_timing_offset_ms: int = 0
    final_timing_offset_ms: int = 0
    timing_feedback_valid: int = 0
    timing_feedback_ignored: int = 0
    timing_feedback_ignored_reasons: dict[str, int] = field(default_factory=dict)
    timing_feedback_sightings: int = 0
    timing_feedback_reports: int = 0
    filtered_adjacent_artifacts: int = 0
    rejected_hold_candidates: int = 0
    terminal_reason: str = ""
    action_counts: dict[str, int] = field(default_factory=dict)
    frame_interval_p50_ms: float = 0.0
    frame_interval_p95_ms: float = 0.0
    frame_interval_max_ms: float = 0.0
    effective_fps: float = 0.0
    recovered_contacts: int = 0
    down_recoveries: int = 0
    stale_move_recoveries: int = 0
    touch_resets: int = 0
    input_wait_count: int = 0
    input_wait_total_ms: float = 0.0
    input_wait_max_ms: float = 0.0
    stage_timings_ms: dict[str, dict[str, object]] = field(default_factory=dict)
    frame_interval_outliers: tuple[dict[str, object], ...] = ()
    cleanup_failed: bool = False
    cleanup_errors: tuple[str, ...] = ()
    recorder_error: str | None = None
    startup_timed_out: bool = False
    engine_mode: str = "legacy"
    native_report: dict[str, object] = field(default_factory=dict)
    # 仅调试记录开启时填充；用于说明数值生命监控为何没有确认归零。
    life_monitor_diagnostics: dict[str, object] = field(default_factory=dict)


class _LifeMonitorDiagnostics:
    """有界汇总生命读数，不向实时循环引入同步磁盘写入。"""

    def __init__(self) -> None:
        self.visible_samples = 0
        self.invisible_samples = 0
        self.minimum_value: int | None = None
        self.low_life_candidate_samples = 0
        self.max_low_life_streak = 0
        self.first_low_life_timestamp: float | None = None
        self.first_low_life_value: int | None = None
        self.first_low_life_evidence_requested = False

    def observe(
        self,
        reading,
        guard: LifeGuard,
        timestamp: float,
    ) -> dict[str, object] | None:
        if not reading.visible:
            self.invisible_samples += 1
            return None
        self.visible_samples += 1
        self.minimum_value = (
            int(reading.value)
            if self.minimum_value is None
            else min(self.minimum_value, int(reading.value))
        )
        if reading.value >= 20:
            return None
        self.low_life_candidate_samples += 1
        self.max_low_life_streak = max(
            self.max_low_life_streak,
            int(guard.zero_streak),
        )
        if self.first_low_life_timestamp is not None:
            return None
        self.first_low_life_timestamp = float(timestamp)
        self.first_low_life_value = int(reading.value)
        self.first_low_life_evidence_requested = True
        # record() 由 recorder 工作线程落盘；热路径只把当前帧加入既有队列。
        return {
            "event": "life_low_candidate",
            "timestamp": float(timestamp),
            "life_value": int(reading.value),
            "zero_streak": int(guard.zero_streak),
            "confirm_frames": int(guard.confirm_frames),
            "evidence_screenshot": True,
        }

    def report(self, guard: LifeGuard, *, life_depleted: bool) -> dict[str, object]:
        # dead_confirmed 只描述数值生命条经 LifeGuard 确认的归零；失败弹窗
        # 也会把引擎标为 life_depleted，但不能伪装成数值读数已经确认。
        dead_confirmed = guard.status is LifeStatus.DEAD
        if dead_confirmed:
            reason = "life-depleted-confirmed"
        elif life_depleted:
            reason = "life-depleted-without-numeric-confirmation"
        elif self.visible_samples == 0:
            reason = "no-visible-life-samples"
        elif not guard.alive_confirmed:
            reason = "alive-not-confirmed"
        elif self.low_life_candidate_samples == 0:
            reason = "no-low-life-candidate"
        else:
            reason = "zero-streak-not-confirmed"
        return {
            "enabled": True,
            "visible_samples": self.visible_samples,
            "invisible_samples": self.invisible_samples,
            "minimum_value": self.minimum_value,
            "low_life_candidate_samples": self.low_life_candidate_samples,
            "max_low_life_streak": self.max_low_life_streak,
            "final_zero_streak": int(guard.zero_streak),
            "alive_confirmed": bool(guard.alive_confirmed),
            "dead_confirmed": dead_confirmed,
            "first_low_life_timestamp": self.first_low_life_timestamp,
            "first_low_life_value": self.first_low_life_value,
            "first_low_life_evidence_requested": (
                self.first_low_life_evidence_requested
            ),
            "life_depleted_reason": reason,
        }


class RealtimeEngine:
    """Own the realtime lifecycle and guarantee touch cleanup on every exit."""

    def __init__(
        self,
        detector: NoteDetector,
        planner: RealtimePlanner,
        touch: ControllerTouchDispatcher,
        clock: Callable[[], float] = time.perf_counter,
        life_detector: LifeDetector | None = None,
        life_guard: LifeGuard | None = None,
        completion_guard: PlayfieldCompletionGuard | None = None,
        debug_recorder: DebugRecorder | None = None,
        timing_feedback_detector: TimingFeedbackDetector | None = None,
        timing_controller: AdaptiveTimingController | None = None,
        native_backend: object | None = None,
        playfield_monitor: PlayfieldLifecycleMonitor | None = None,
        live_failed_detector: LiveFailedPopupDetector | None = None,
    ) -> None:
        self.detector = detector
        self.planner = planner
        self.touch = touch
        # 注意：默认时钟必须是 perf_counter（QPC）。本机 CPython 的
        # time.monotonic 是 GetTickCount64，分辨率只有 15.625ms，会把
        # 帧定速与谱面按压重新量化到 15.6ms 网格上。
        self.clock = clock
        self.life_detector = life_detector
        self.life_guard = life_guard
        self.completion_guard = completion_guard
        self.debug_recorder = debug_recorder
        self.timing_feedback_detector = timing_feedback_detector
        self.timing_controller = timing_controller
        # Native minitouch 整曲后端（默认关闭）。激活期间谱面触控全部由
        # 设备端脚本接管，本引擎只保留视觉检测、生命/结算与收尾职责。
        self.native_backend = native_backend
        self.playfield_monitor = playfield_monitor
        self.live_failed_detector = live_failed_detector
        # 谱面按压（reason=chart-predicted）按到期时刻派发，避免绑定到 60fps
        # 截图帧造成 ±8ms 的量化抖动；见 run() 中的等待间隙派发。
        self._scheduled_actions: list = []

    def native_backend_takeover(self) -> bool:
        """Native 后端是否独占谱面触控。"""
        backend = self.native_backend
        return bool(
            backend is not None
            and (
                getattr(backend, "exclusive", False)
                or getattr(backend, "takeover", False)
            )
        )

    def _handoff_native_feedback_rois(self,native_feedback):
        """只确认诊断FIFO接收；单项失败不关闭控制观察或阻塞输入。"""
        record_roi=getattr(self.debug_recorder,'record_native_feedback_roi',None)
        for evidence in native_feedback.take_roi_evidence():
            accepted=False
            try:
                if callable(record_roi):
                    accepted=record_roi(evidence['image'],evidence['timestamp'],
                        evidence['metadata'],evidence['window_start_s'])
            except Exception:
                accepted=False
            acknowledge=getattr(native_feedback,'acknowledge_roi_evidence',None)
            if callable(acknowledge):
                try:
                    acknowledge(evidence['metadata']['sequence'],accepted)
                except Exception:
                    pass

    def run(
        self,
        capture: Callable[[], np.ndarray],
        stopping: Callable[[], bool],
        *,
        duration_seconds: float | None,
        target_fps: int,
        continue_after_life_depleted: bool = False,
        on_life_depleted: Callable[[object], None] | None = None,
        touch_reset_life_threshold: int = 300,
        touch_reset_cooldown_seconds: float = 5.0,
        touch_reset_recent_action_seconds: float = 0.35,
        touch_reset_drop_threshold: int = 180,
        touch_reset_drop_window_seconds: float = 2.0,
        startup_timeout_seconds: float = 20.0,
    ) -> EngineStats:
        if duration_seconds is not None and not 1 <= duration_seconds <= 600:
            raise ValueError("duration_seconds 必须在 1..600 之间")
        if not 15 <= target_fps <= 120:
            raise ValueError("target_fps 必须在 15..120 之间")
        if not 1 <= startup_timeout_seconds <= 120:
            raise ValueError("startup_timeout_seconds 必须在 1..120 之间")
        # Windows 默认计时器粒度约 15.6ms，会吞掉到期派发需要的 1~2ms 精度。
        # 提升到 1ms 只影响本进程，是节奏类实时循环的标准做法。
        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
        except Exception:
            pass
        interval = 1 / target_fps
        started_at = self.clock()
        deadline = (
            float("inf")
            if duration_seconds is None
            else started_at + duration_seconds
        )
        next_frame = started_at
        frames = actions_count = 0
        was_stopped = False
        aborted_for_life = False
        completed = False
        life_depleted = False
        life_failed = False
        jump_requested = False
        startup_timed_out = False
        touch_resets = 0
        last_touch_reset_at = float("-inf")
        touch_reset_life_samples: deque[tuple[float, int]] = deque()
        reading = None
        base_stats: EngineStats | None = None
        run_error: Exception | None = None
        cleanup_errors: list[str] = []
        recorder_error: str | None = None
        action_counts: dict[str, int] = {}
        frame_interval_samples_ms: deque[float] = deque(
            maxlen=_FRAME_INTERVAL_SAMPLE_CAPACITY
        )
        frame_interval_sample_count = 0
        frame_interval_max_ms = 0.0
        first_processed_at: float | None = None
        previous_processed_at: float | None = None
        last_processed_at: float | None = None
        stage_samples_ms: dict[str, deque[float]] = {
            stage: deque(maxlen=_STAGE_SAMPLE_CAPACITY)
            for stage in _HOT_PATH_STAGES
        }
        stage_sample_counts = {stage: 0 for stage in _HOT_PATH_STAGES}
        stage_max_ms = {stage: 0.0 for stage in _HOT_PATH_STAGES}
        frame_interval_outliers: list[dict[str, object]] = []
        previous_tail_stage_ms: dict[str, float] = {}
        previous_frame_context: dict[str, int] | None = None
        initial_timing_offset_ms = int(
            getattr(self.planner, "timing_offset_ms", 0)
        )
        last_transient_action_at = float("-inf")
        # 仅保存最近一次实际派发的瞬态输入。FAST/SLOW 是画面延迟出现的
        # 反馈，不能把同帧尚未派发的动作冒充为它的归属。
        recent_transient_input: dict[str, object] | None = None
        hold_feedback_block_until = float("-inf")
        scheduled_actions = self._scheduled_actions
        scheduled_actions.clear()
        native_exclusive = self.native_backend_takeover()
        native_started = False
        optional_diagnostics = OptionalDiagnostics(stopping)
        native_feedback = (optional_diagnostics.call("native-feedback-init", lambda: NativeLifeFeedback(self.native_backend))
                           if native_exclusive and getattr(
                               self.native_backend, "life_feedback_enabled", False) else None)
        joint_visual = visual_joint_enabled()
        visual_observer = (optional_diagnostics.call('native-visual-observer-init', lambda: NativeVisualObserver(
            run_id=getattr(self.native_backend, '_run_id', ''), joint_enabled=joint_visual,
            matcher=NativeGameClockMatcher(
                chart_path=getattr(self.native_backend, '_game_clock_chart_path', None),
                environment=getattr(self.native_backend, '_game_clock_environment', None))))
            if native_feedback is not None and (visual_observe_only_enabled() or joint_visual)
            and getattr(self.native_backend, '_simple_single_tap_feedback', False)
            and not getattr(self.native_backend, '_calibration_feedback', False) else None)
        game_clock = (optional_diagnostics.call("native-game-clock-init", lambda: NativeGameClockController(
            self.native_backend, matcher=NativeGameClockMatcher(
                chart_path=getattr(self.native_backend, "_game_clock_chart_path", None),
                environment=getattr(self.native_backend, "_game_clock_environment", None))))
            if native_feedback is not None and not getattr(self.native_backend, "_simple_single_tap_feedback", False) and callable(getattr(self.native_backend, "set_visual_phase_guard", None)) else None)
        def feedback_call(callback, default=None):
            nonlocal native_feedback
            if native_feedback is None or native_feedback.disabled_reason or stopping():
                return default
            try:
                return callback()
            except Exception as exc:
                if isinstance(exc, InterruptedError) and stopping():
                    raise
                reason = f"{type(exc).__name__}: {exc}"
                try:
                    native_feedback.disable(self.clock(), reason)
                except Exception:
                    native_feedback.disabled_reason = reason
                self.native_backend._life_feedback_disabled_reason = reason
                optional_diagnostics.call("native-feedback-revoke", lambda: self.native_backend.revoke_future_phase("feedback-error"), during_cleanup=True)
                if not stopping():
                    warning(f"NativeLifeFeedback disabled=true error={type(exc).__name__}: {exc}")
                return default

        capture_peek_failed = False

        def peek_capture_ready():
            nonlocal capture_peek_failed
            if capture_peek_failed or stopping():
                return False
            try:
                peek = getattr(capture, "has_ready_frame", None)
                return bool(peek()) if callable(peek) else None
            except Exception as exc:
                # 辅助就绪查询失败仅退回基础节拍，不关闭输入或判定反馈。
                capture_peek_failed = True
                if not stopping():
                    warning(f"NativeCaptureReady fallback=base error={type(exc).__name__}")
                return False

        capture_prefetch_failed_target = None
        capture_prefetch_warned = False

        def prefetch_base_capture(target_s):
            nonlocal capture_prefetch_failed_target, capture_prefetch_warned
            if stopping() or capture_prefetch_failed_target == target_s:
                return False
            prefetch = getattr(capture, "prefetch_fresh", None)
            if not callable(prefetch):
                return False
            if native_feedback is not None and not native_feedback.disabled_reason:
                result = feedback_call(lambda: prefetch(target_s), False)
                if native_feedback.disabled_reason:
                    capture_prefetch_failed_target = target_s
                return result
            # 反馈降级后，基础生命/终点监控仍使用同一非阻塞截图流；不能让
            # 已禁用的反馈回调跳过预取，导致lazy缓存永远重复最后一张图。
            try:
                return prefetch(target_s)
            except Exception as exc:
                if isinstance(exc, InterruptedError) and stopping():
                    raise
                # 同一基础节拍至多失败一次，下个节拍才重试，避免热循环刷屏。
                capture_prefetch_failed_target = target_s
                if not capture_prefetch_warned and not stopping():
                    capture_prefetch_warned = True
                    warning(f"NativeCapturePrefetch fallback=base error={type(exc).__name__}")
                return False

        native_monitor_due = started_at
        native_feedback_scene_valid = False
        frame_metadata: dict[str, object] = {}

        def mark_opening_first_note(timestamp):
            with optional_diagnostics.guard("first-note-marker") as diagnostic_enabled:
                if diagnostic_enabled:
                    method = getattr(self.debug_recorder, "mark_first_note", None)
                    if callable(method):
                        method(timestamp)

        def recorder_frame_kwargs():
            if native_exclusive and getattr(self.debug_recorder, "supports_frame_metadata", False):
                return {"frame_metadata": frame_metadata}
            return {}

        life_monitor_diagnostics = (
            _LifeMonitorDiagnostics()
            if (
                self.debug_recorder is not None
                and self.life_detector is not None
                and self.life_guard is not None
            )
            else None
        )
        startup_marker = (
            "演奏场"
            if self.playfield_monitor is not None
            else "生命条"
        )

        def record_stage_sample(stage: str, elapsed_ms: float) -> None:
            stage_samples_ms[stage].append(elapsed_ms)
            stage_sample_counts[stage] += 1
            stage_max_ms[stage] = max(stage_max_ms[stage], elapsed_ms)

        def record_terminal_life_frame(
            image: np.ndarray,
            now: float,
            *,
            life_status: str,
            life_value: int,
            reason: str,
        ) -> None:
            """Persist the fatal reading before the life guard exits the loop."""
            if self.debug_recorder is None:
                return
            with optional_diagnostics.guard("terminal-life-frame") as diagnostic_enabled:
                if diagnostic_enabled:
                    trace_state = getattr(self.touch, "trace_state", None)
                    touch_state = trace_state() if trace_state is not None else {
                        "active_contacts": sorted(
                            getattr(self.touch, "active_contacts", ())
                        ),
                    }
                    timing_state = (
                        {
                            "initial_offset_ms": initial_timing_offset_ms,
                            "current_offset_ms": self.timing_controller.current_offset_ms,
                            "valid_samples": self.timing_controller.valid_samples,
                            "ignored_samples": self.timing_controller.ignored_samples,
                            "ignored_reasons": self.timing_controller.ignored_reasons,
                        }
                        if self.timing_controller is not None else {}
                    )
                    self.debug_recorder.record(
                        image,
                        now,
                        [],
                        [],
                        life_status,
                        [{
                            "event": "life_terminal",
                            "timestamp": now,
                            "reason": reason,
                            "life_value": life_value,
                        }],
                        timing_state,
                        life_value,
                        touch_state,
                        **recorder_frame_kwargs(),
                    )

        def record_startup_timeout_frame(
            image: np.ndarray,
            now: float,
            *,
            life_status: str,
        ) -> None:
            """Persist one diagnostic frame before normal trace capture starts."""
            if self.debug_recorder is None:
                return
            with optional_diagnostics.guard("startup-timeout-frame") as diagnostic_enabled:
                if diagnostic_enabled:
                    trace_state = getattr(self.touch, "trace_state", None)
                    touch_state = trace_state() if trace_state is not None else {
                        "active_contacts": sorted(
                            getattr(self.touch, "active_contacts", ())
                        ),
                    }
                    self.debug_recorder.record(
                        image,
                        now,
                        [],
                        [],
                        life_status,
                        [{
                            "event": "playfield_start_timeout",
                            "timestamp": now,
                            "timeout_seconds": startup_timeout_seconds,
                            "reason": (
                                f"{startup_marker} was never confirmed after live start"
                            ),
                        }],
                        {},
                        None,
                        touch_state,
                        **recorder_frame_kwargs(),
                    )

        def snapshot_stats(terminal_reason: str) -> EngineStats:
            measured_seconds = (
                last_processed_at - first_processed_at
                if (
                    first_processed_at is not None
                    and last_processed_at is not None
                    and frame_interval_sample_count > 0
                )
                else 0.0
            )
            stage_timings_ms = {
                stage: {
                    "p50": (
                        float(np.percentile(samples, 50)) if samples else 0.0
                    ),
                    "p95": (
                        float(np.percentile(samples, 95)) if samples else 0.0
                    ),
                    "max": stage_max_ms[stage],
                    "sample_count": stage_sample_counts[stage],
                    "retained_samples": len(samples),
                    "percentile_scope": (
                        "full_run"
                        if stage_sample_counts[stage] == len(samples)
                        else "recent_window"
                    ),
                }
                for stage, samples in stage_samples_ms.items()
                if samples
            }
            return EngineStats(
                processed_frames=frames,
                dispatched_actions=actions_count,
                stopped=was_stopped,
                aborted_for_life=aborted_for_life,
                completed=completed,
                life_depleted=life_depleted,
                life_failed=life_failed,
                jump_requested=jump_requested,
                timing_feedback_fast=(
                    native_feedback.summary["fast_votes"] if native_feedback is not None else
                    self.timing_controller.fast_samples
                    if self.timing_controller is not None else 0
                ),
                timing_feedback_slow=(
                    native_feedback.summary["slow_votes"] if native_feedback is not None else
                    self.timing_controller.slow_samples
                    if self.timing_controller is not None else 0
                ),
                initial_timing_offset_ms=initial_timing_offset_ms,
                final_timing_offset_ms=(
                    initial_timing_offset_ms
                    if native_exclusive
                    else self.timing_controller.current_offset_ms
                    if self.timing_controller is not None
                    else int(getattr(self.planner, "timing_offset_ms", 0))
                ),
                timing_feedback_valid=(
                    native_feedback.summary["direction_votes"] if native_feedback is not None else
                    self.timing_controller.valid_samples
                    if self.timing_controller is not None else 0
                ),
                timing_feedback_ignored=(
                    native_feedback.summary["ignored_events"] if native_feedback is not None else
                    self.timing_controller.ignored_samples
                    if self.timing_controller is not None else 0
                ),
                timing_feedback_ignored_reasons=(
                    dict(native_feedback.ignored_reasons) if native_feedback is not None else
                    self.timing_controller.ignored_reasons
                    if self.timing_controller is not None else {}
                ),
                timing_feedback_sightings=int(
                    native_feedback.summary["sightings"] if native_feedback is not None else
                    getattr(self.timing_feedback_detector, "sightings", 0)
                ),
                timing_feedback_reports=int(
                    native_feedback.summary["debounced_reports"] if native_feedback is not None else
                    getattr(self.timing_feedback_detector, "reports", 0)
                ),
                filtered_adjacent_artifacts=int(
                    getattr(self.planner, "filtered_adjacent_artifacts", 0)
                ),
                rejected_hold_candidates=int(
                    getattr(self.planner, "rejected_hold_candidates", 0)
                ),
                terminal_reason=terminal_reason,
                action_counts=action_counts,
                frame_interval_p50_ms=(
                    float(np.percentile(frame_interval_samples_ms, 50))
                    if frame_interval_samples_ms else 0.0
                ),
                frame_interval_p95_ms=(
                    float(np.percentile(frame_interval_samples_ms, 95))
                    if frame_interval_samples_ms else 0.0
                ),
                frame_interval_max_ms=frame_interval_max_ms,
                effective_fps=(
                    frame_interval_sample_count / measured_seconds
                    if measured_seconds > 0 else 0.0
                ),
                recovered_contacts=int(
                    getattr(self.touch, "recovered_contacts", 0)
                ),
                down_recoveries=int(
                    getattr(self.touch, "down_recoveries", 0)
                ),
                stale_move_recoveries=int(
                    getattr(self.touch, "stale_move_recoveries", 0)
                ),
                touch_resets=touch_resets,
                input_wait_count=int(
                    getattr(self.touch, "wait_count", 0)
                ),
                input_wait_total_ms=float(
                    getattr(self.touch, "wait_seconds_total", 0.0)
                ) * 1000.0,
                input_wait_max_ms=float(
                    getattr(self.touch, "wait_max_seconds", 0.0)
                ) * 1000.0,
                stage_timings_ms=stage_timings_ms,
                frame_interval_outliers=tuple(frame_interval_outliers),
                startup_timed_out=startup_timed_out,
                engine_mode="native" if native_exclusive else "legacy",
                life_monitor_diagnostics=(
                    life_monitor_diagnostics.report(
                        self.life_guard,
                        life_depleted=life_depleted,
                    )
                    if life_monitor_diagnostics is not None
                    and self.life_guard is not None
                    else {}
                ),
            )

        synchronize_touch = getattr(self.touch, "synchronize", None)
        try:
            if native_exclusive:
                arm_native = getattr(self.native_backend, "arm", None)
                if arm_native is None:
                    raise RuntimeError("Native 后端缺少 arm() 会话接口")
                arm_native()
            elif synchronize_touch is not None:
                synchronize_touch()
            while self.clock() < deadline:
                if stopping():
                    was_stopped = True
                    break
                now = self.clock()
                # 无论本轮是等待还是捕获，都先派发已到期的谱面按压，避免把
                # 按压重新量化到截图帧上。
                due_now = [
                    action for action in scheduled_actions
                    if action.timestamp <= now
                ]
                if due_now:
                    scheduled_actions[:] = [
                        action for action in scheduled_actions
                        if action.timestamp > now
                    ]
                    if not native_exclusive:
                        self.touch.dispatch(due_now)
                        actions_count += len(due_now)
                        for action in due_now:
                            kind = action.kind.value
                            action_counts[kind] = (
                                action_counts.get(kind, 0) + 1
                            )
                        if any(
                            action.kind.value in {"tap", "flick"}
                            for action in due_now
                        ):
                            last_transient_action_at = now
                capture_deadline = next_frame
                ticket_due = None
                if native_feedback is not None and native_started:
                    ready = peek_capture_ready()
                    if stopping():
                        was_stopped = True
                        break
                    if ready:
                        # 请求额度只管post；已完成图优先消费，本轮不能再预取覆盖它。
                        capture_deadline = now
                    elif not capture_peek_failed:
                        ticket_due = feedback_call(lambda: native_feedback.capture_due(now))
                        if ticket_due is not None:
                            prefetch = getattr(capture, "prefetch_fresh", None)
                            if callable(prefetch) and feedback_call(lambda: native_feedback.capture_request_due(now), False):
                                # False表示未发新请求，不能消费目标的两次post额度。
                                if feedback_call(lambda: prefetch(now), False) is True:
                                    feedback_call(lambda: native_feedback.capture_requested(now))
                                ticket_due = feedback_call(lambda: native_feedback.capture_due(now))
                            if stopping():
                                was_stopped = True
                                break
                            if ready is None:
                                # 不支持peek的旧capture保留原deadline兼容路径。
                                if ticket_due is not None:
                                    capture_deadline = min(next_frame, ticket_due)
                            elif peek_capture_ready():
                                capture_deadline = now
                            if stopping():
                                was_stopped = True
                                break
                if now < capture_deadline:
                    if (native_feedback is not None and native_started and not capture_peek_failed
                            and ticket_due is None and next_frame - now <= .060):
                        prefetch_base_capture(next_frame)
                        if stopping():
                            was_stopped = True
                            break
                    # Pace BEFORE capturing. Capturing first and then
                    # discarding the frame whenever the loop is early wastes
                    # a full screenshot; once per-frame work crosses the
                    # 60 Hz budget that waste halves the effective rate.
                    # 等待目标取下一帧与最早到期按压的较小者，确保到期
                    # 按压在计时器粒度内派发。
                    wait_target = capture_deadline
                    if scheduled_actions:
                        wait_target = min(
                            wait_target,
                            scheduled_actions[0].timestamp,
                        )
                    time.sleep(min(0.002, wait_target - now))
                    continue
                if capture_peek_failed and native_feedback is not None and native_started:
                    # 未知done只能在基础周期走旧取图/异常策略，不再提前get或消耗目标额度。
                    prefetch_base_capture(next_frame)
                    if stopping():
                        was_stopped = True
                        break
                capture_interval = (
                    .2
                    if native_exclusive and native_started else interval
                )
                if not (native_exclusive and native_started) or now >= next_frame:
                    next_frame += capture_interval
                    if now - next_frame > capture_interval:
                        next_frame = now + capture_interval
                stage_started = self.clock()
                image = capture()
                now = self.clock()
                if native_exclusive:
                    # 同一次 capture 返回的图和元数据绑定；请求时刻不能冒充游戏渲染时刻。
                    frame_metadata = dict(getattr(capture, "frame_metadata", {}) or {})
                    frame_metadata["observed_s"] = now
                record_stage_sample("capture", (now - stage_started) * 1000)
                if stopping():
                    was_stopped = True
                    break
                terminal_sample = (native_feedback is None or not native_started or now >= native_monitor_due
                                   or feedback_call(lambda: native_feedback.finish_due(now), False))
                if terminal_sample:
                    native_monitor_due = now + .2
                if native_exclusive and not native_started:
                    observe_start = getattr(
                        self.native_backend, "observe_start_frame", None
                    )
                    if observe_start is None:
                        raise RuntimeError(
                            "Native 后端缺少 observe_start_frame() photogate 接口"
                        )
                    observe_metadata = getattr(self.native_backend, "observe_start_frame_metadata", None)
                    if callable(observe_metadata):
                        observe_metadata(frame_metadata)
                    try:
                        first_action_anchor = observe_start(image, now)
                    finally:
                        with optional_diagnostics.guard("native-first-note-frame") as diagnostic_enabled:
                            if diagnostic_enabled:
                                phase_recorder = getattr(self.debug_recorder, "record_phase", None)
                                if callable(phase_recorder) and getattr(self.debug_recorder, "opening_seconds", None) is not None:
                                    snapshot = getattr(self.native_backend, "opening_gate_snapshot", None)
                                    details = snapshot() if callable(snapshot) else {}
                                    phase_recorder(image, now, "native-first-note-gate", frame_metadata=frame_metadata,
                                        diagnostics=[{"event": "native-start-observation", **details}])
                    if first_action_anchor is None:
                        frames += 1
                        if now - started_at >= startup_timeout_seconds:
                            startup_timed_out = True
                            record_startup_timeout_frame(
                                image,
                                now,
                                life_status=LifeStatus.UNKNOWN.value,
                            )
                            break
                        # 触发前保持目标高帧率，只做截图和 photogate；不得
                        # 启动 Legacy detector/planner/touch 或生命监控。
                        continue
                    start_native = getattr(self.native_backend, "start", None)
                    if start_native is None:
                        raise RuntimeError("Native 后端缺少 start() 会话接口")
                    start_native(float(first_action_anchor))
                    native_started = True
                    mark_opening_first_note(now)
                    if native_feedback is not None:
                        enable_prefetch = getattr(capture, "enable_fresh_prefetch", None)
                        if callable(enable_prefetch):
                            feedback_call(enable_prefetch)
                    if self.playfield_monitor is not None:
                        self.playfield_monitor.mark_active(now)
                    # 首拍之后截图只服务生命和终态识别，固定降到约 5Hz。
                    next_frame = now + 0.2
                    native_monitor_due = now + .2
                # 死亡弹窗监控不依赖数值生命条；演奏场成立后以约 5Hz 检查
                # “演出失败”弹窗，必须先于演奏场消失判定，否则弹窗遮挡会
                # 被误判成“进入结算”。
                playfield_active = (
                    self.playfield_monitor is not None
                    and bool(getattr(self.playfield_monitor, "active", False))
                )
                if (
                    self.live_failed_detector is not None
                    and terminal_sample
                    and playfield_active
                    and self.live_failed_detector.observe(image, now)
                ):
                    life_failed = True
                    life_depleted = True
                    record_terminal_life_frame(
                        image,
                        now,
                        life_status=LifeStatus.DEAD.value,
                        life_value=0,
                        reason="life-failed-popup",
                    )
                    break
                if (
                    self.playfield_monitor is not None
                    and terminal_sample
                    and (not native_exclusive or native_started)
                ):
                    stage_started = self.clock()
                    playfield_state = self.playfield_monitor.observe(image, now)
                    native_feedback_scene_valid = playfield_state == "active"
                    if native_feedback is not None and playfield_state != "active":
                        feedback_call(lambda: native_feedback.close(now, "invalid-scene"))
                    record_stage_sample(
                        "playfield_monitor",
                        (self.clock() - stage_started) * 1000,
                    )
                    if playfield_state == "waiting":
                        with optional_diagnostics.guard("legacy-first-note-frame") as diagnostic_enabled:
                            if diagnostic_enabled:
                                gate = getattr(self.playfield_monitor, "start_gate", None)
                                record_phase = getattr(self.debug_recorder, "record_phase", None)
                                if gate is not None and callable(record_phase):
                                    record_phase(image, now, "first-note-gate", diagnostics=[{
                                        "event": "waiting-first-note",
                                        **gate.report(),
                                    }])
                        frames += 1
                        if now - started_at >= startup_timeout_seconds:
                            startup_timed_out = True
                            record_startup_timeout_frame(
                                image,
                                now,
                                life_status=LifeStatus.UNKNOWN.value,
                            )
                            break
                        continue
                    if playfield_state == "active":
                        mark_opening_first_note(now)
                    if playfield_state == "completed":
                        completed = True
                        break
                    if playfield_state == "missing" and not native_exclusive:
                        # 结算转场不得再送入 Legacy 音符检测，避免白色动画
                        # 被误判为最后一批音符；Native 仍需继续轮询设备回执。
                        frames += 1
                        continue
                # Flick gestures span several game frames. Progress them here
                # so input never sleeps inside dispatch and blocks capture.
                advance_touch = getattr(self.touch, "advance", None)
                stage_started = self.clock()
                if advance_touch is not None and not native_exclusive:
                    advance_touch(now)
                record_stage_sample(
                    "touch_advance", (self.clock() - stage_started) * 1000
                )
                life_status = None
                life_diagnostic_events: list[dict[str, object]] = []
                stage_started = self.clock()
                try:
                    if terminal_sample and self.life_detector is not None and self.life_guard is not None:
                        reading = self.life_detector.detect(image)
                        status = self.life_guard.update(reading)
                        life_status = status.value
                        if native_feedback is not None and native_started:
                            feedback_call(lambda: native_feedback.observe_life(reading.value, now, visible=reading.visible))
                            if self.playfield_monitor is None:
                                native_feedback_scene_valid = reading.visible
                        if native_exclusive and native_started:
                            with optional_diagnostics.guard("native-life-frame") as diagnostic_enabled:
                                if diagnostic_enabled:
                                    record_native_life = getattr(
                                        self.debug_recorder, "record_native_life", None
                                    )
                                    if callable(record_native_life):
                                        record_native_life(
                                            image, now, reading.value,
                                            visible=reading.visible,
                                            alive_confirmed=self.life_guard.alive_confirmed,
                                            **recorder_frame_kwargs(),
                                        )
                        with optional_diagnostics.guard("life-monitor-diagnostic") as diagnostic_enabled:
                            if diagnostic_enabled:
                                if life_monitor_diagnostics is not None:
                                    candidate = life_monitor_diagnostics.observe(
                                        reading,
                                        self.life_guard,
                                        now,
                                    )
                                    if candidate is not None:
                                        life_diagnostic_events.append(candidate)
                        if (
                            self.completion_guard is not None
                            and self.completion_guard.update(
                                reading, alive_confirmed=self.life_guard.alive_confirmed
                            )
                        ):
                            completed = True
                            break
                        if status is LifeStatus.DEAD:
                            life_depleted = True
                            if on_life_depleted is not None:
                                # 联机“跳车”：生命归零立即请求跳出演奏
                                # 循环，由外层执行跳车流程。回调只触发一次，
                                # 随后终止本局，绝不继续向判定线发送按压。
                                if not jump_requested:
                                    jump_requested = True
                                    try:
                                        on_life_depleted(reading)
                                    except Exception as exc:  # noqa: BLE001
                                        print(
                                            "RealtimeEngine "
                                            "on_life_depleted_error="
                                            f"{type(exc).__name__}: {exc}",
                                            flush=True,
                                        )
                                    record_terminal_life_frame(
                                        image,
                                        now,
                                        life_status=status.value,
                                        life_value=reading.value,
                                        reason="life-dead-jump-requested",
                                    )
                                    break
                            if not continue_after_life_depleted:
                                aborted_for_life = True
                                record_terminal_life_frame(
                                    image,
                                    now,
                                    life_status=status.value,
                                    life_value=reading.value,
                                    reason="life-dead",
                                )
                                break
                        if reading.visible and self.life_guard.alive_confirmed:
                            touch_reset_life_samples.append((now, reading.value))
                            while (
                                touch_reset_life_samples
                                and now - touch_reset_life_samples[0][0]
                                > touch_reset_drop_window_seconds
                            ):
                                touch_reset_life_samples.popleft()
                        # Never interpret transition pixels as notes until a
                        # non-zero life bar has been confirmed.
                        if not self.life_guard.alive_confirmed:
                            frames += 1
                            if now - started_at >= startup_timeout_seconds:
                                startup_timed_out = True
                                record_startup_timeout_frame(
                                    image,
                                    now,
                                    life_status=(
                                        life_status or LifeStatus.UNKNOWN.value
                                    ),
                                )
                                break
                            continue
                finally:
                    record_stage_sample(
                        "life", (self.clock() - stage_started) * 1000
                    )
                if native_exclusive and native_started:
                    if visual_observer is not None and not stopping():
                        try:
                            visual_observer.submit(image, frame_metadata, now,
                                visible=native_feedback_scene_valid,
                                anchor_s=getattr(self.native_backend, 'first_action_anchor_s', None))
                            if joint_visual:
                                # 只传当前已完成的不可变测量，发起请求仍由判定反馈独占。
                                native_feedback.set_visual_evidence(visual_observer.current_evidence())
                        except Exception:
                            if joint_visual:
                                optional_diagnostics.call('native-visual-evidence-clear',
                                    lambda: native_feedback.set_visual_evidence(None), during_cleanup=True)
                            optional_diagnostics.call('native-visual-observer-close',
                                lambda: visual_observer.close(now, 'observer-error'), during_cleanup=True)
                            self.native_backend._game_clock_report = optional_diagnostics.call(
                                'native-visual-observer-report', visual_observer.report, during_cleanup=True)
                            visual_observer = None
                    if game_clock is not None and not stopping():
                        try:
                            game_clock.submit(image, frame_metadata, now, visible=native_feedback_scene_valid)
                        except Exception as exc:
                            with optional_diagnostics.guard("native-game-clock-error", during_cleanup=True) as diagnostic_enabled:
                                if diagnostic_enabled:
                                    game_clock.close(now, "observer-error:" + type(exc).__name__)
                                    self.native_backend._game_clock_report = game_clock.report()
                            # 观察器清理自身异常也不能让视觉租约继续压制旧反馈。
                            optional_diagnostics.call("native-game-clock-release", lambda: self.native_backend.set_visual_phase_guard(False), during_cleanup=True)
                            game_clock = None
                    # 到期点只调度取图；现成图须交给既有图龄、渲染和归属门禁，避免提前消费后丢失新图。
                    if native_feedback is not None:
                        feedback_call(lambda: native_feedback.refresh_phase_status(now))
                        fresh_feedback_frame = feedback_call(lambda: native_feedback.fresh(frame_metadata, now), False)
                        # 目标已在截图前绑定；无目标的基础图仅建立空白基准，不产生方向票。
                        if native_feedback is not None and (fresh_feedback_frame or not native_feedback_scene_valid):
                            feedback_call(lambda: native_feedback.observe_scene(now, visible=native_feedback_scene_valid))
                        if native_feedback is not None and fresh_feedback_frame and native_feedback.scene_valid:
                            feedback_call(lambda: native_feedback.observe_frame(image, now))
                            with optional_diagnostics.guard("native-feedback-frame") as diagnostic_enabled:
                                if diagnostic_enabled:
                                    record_feedback = getattr(self.debug_recorder, "record_native_feedback", None)
                                    if native_feedback is not None and getattr(native_feedback,'direction_window_mode',False):
                                        self._handoff_native_feedback_rois(native_feedback)
                                    elif native_feedback is not None and native_feedback.roi_worthy and callable(record_feedback):
                                        record_feedback(image, now,
                                            dict(frame_metadata, feedback_sniff=native_feedback.last_sniff),
                                            native_feedback.burst_started_at if native_feedback.burst_started_at is not None else now)
                        if feedback_call(lambda: native_feedback.active(now), False):
                            next_frame = min(next_frame, now + native_feedback.SAMPLE_INTERVAL_SECONDS)
                    poll_native = getattr(self.native_backend, "poll", None)
                    if poll_native is None:
                        raise RuntimeError("Native 后端缺少 poll() 会话接口")
                    stage_started = self.clock()
                    poll_native(now)
                    record_stage_sample(
                        "native_backend",
                        (self.clock() - stage_started) * 1000,
                    )

                diagnostics: list[dict[str, object]] = life_diagnostic_events
                reset_touch = getattr(
                    self.touch, "emergency_release_all", None
                )
                if reset_touch is not None and not native_exclusive:
                    has_live_touches = getattr(
                        self.touch,
                        "has_active_or_pending_contacts",
                        True,
                    )
                    if callable(has_live_touches):
                        has_live_touches = has_live_touches()
                    recent_peak_life = max(
                        (
                            value
                            for _sample_at, value in touch_reset_life_samples
                        ),
                        default=(reading.value if reading is not None else 0),
                    )
                    rapid_life_drop = (
                        reading is not None
                        and reading.visible
                        and recent_peak_life - reading.value
                        >= touch_reset_drop_threshold
                    )
                    life_drop_reset = (
                        self.life_guard is not None
                        and self.life_guard.alive_confirmed
                        and reading is not None
                        and rapid_life_drop
                        and bool(has_live_touches)
                        and now - last_transient_action_at
                        <= touch_reset_recent_action_seconds
                        and now - last_touch_reset_at
                        >= touch_reset_cooldown_seconds
                    )
                    if life_drop_reset:
                        # Device and planner touch state form one boundary.  A
                        # device-only release leaves the next planned MOVE
                        # referring to a contact that no longer exists; the
                        # controller then has to guess a DOWN and the gesture
                        # can remain broken for the rest of the hold.
                        reset_touch()
                        recover_planner = getattr(
                            self.planner, "recover_touch_state", None
                        )
                        if recover_planner is not None:
                            recover_planner(now)
                        touch_resets += 1
                        last_touch_reset_at = now
                        diagnostics.append({
                            "event": "touch_reset",
                            "timestamp": now,
                            "reason": "rapid-life-drop",
                            "life_value": reading.value,
                            "recent_peak_life": recent_peak_life,
                            "life_drop": recent_peak_life - reading.value,
                        })
                        touch_reset_life_samples.clear()
                        touch_reset_life_samples.append((now, reading.value))
                        print(
                            "RealtimeTouchReset reason=rapid-life-drop"
                            + f" life_value={reading.value}"
                            + f" recent_peak={recent_peak_life}",
                            flush=True,
                        )
                if native_exclusive:
                    # Native 从第 0 帧独占输入；Python 只保留生命与终态监控。
                    notes = []
                    actions = []
                    scheduled_actions.clear()
                else:
                    stage_started = self.clock()
                    notes = self.detector.detect(image, now)
                    record_stage_sample(
                        "detector", (self.clock() - stage_started) * 1000
                    )
                    stage_started = self.clock()
                    actions = self.planner.update(notes, now)
                    diagnostics.extend(self.planner.drain_diagnostics())
                    record_stage_sample(
                        "planner", (self.clock() - stage_started) * 1000
                    )
                # 谱面动作拆成“立即”与“到期派发”。DOWN/MOVE 必须立即派发
                # 以维持 hold 触点生命周期与视觉跟随 MOVE 的因果顺序；
                # TAP/FLICK/UP 按到期时刻毫秒级发送，消除帧对齐量化。
                recorded_actions = actions
                scheduled_now = [
                    action for action in actions
                    if (
                        action.reason in {"chart-predicted", "chart-tail"}
                        and action.kind not in {
                            ActionKind.DOWN,
                            ActionKind.MOVE,
                        }
                        and action.timestamp > now + 0.002
                    )
                ]
                if scheduled_now:
                    scheduled_ids = {id(action) for action in scheduled_now}
                    actions = [
                        action for action in actions
                        if id(action) not in scheduled_ids
                    ]
                    scheduled_actions.extend(scheduled_now)
                    scheduled_actions.sort(
                        key=lambda action: action.timestamp
                    )
                current_processed_at = now
                frame_interval_ms = None
                if first_processed_at is None:
                    first_processed_at = current_processed_at
                if previous_processed_at is not None:
                    frame_interval_ms = (
                        current_processed_at - previous_processed_at
                    ) * 1000
                    frame_interval_samples_ms.append(frame_interval_ms)
                    frame_interval_sample_count += 1
                    frame_interval_max_ms = max(
                        frame_interval_max_ms, frame_interval_ms
                    )
                previous_processed_at = current_processed_at
                last_processed_at = current_processed_at
                if any(
                    action.kind.value in {"tap", "flick"}
                    for action in recorded_actions
                ):
                    last_transient_action_at = now
                if any(
                    action.kind.value == "up"
                    for action in recorded_actions
                ):
                    hold_feedback_block_until = max(
                        hold_feedback_block_until, now + .15
                    )
                stage_started = self.clock()
                if (
                    not native_exclusive
                    and
                    self.timing_feedback_detector is not None
                    and self.timing_controller is not None
                ):
                    feedback = self.timing_feedback_detector.detect(image)
                    # hold 常驻期间普通 TAP 的 FAST/SLOW 判定条仍是有效信号；
                    # 整段丢弃会让 drift 完全失去局内修正（实机曾出现 10 个
                    # FAST 全程 valid=0）。hold 尾判定假信号由下方
                    # recent_hold_release 窗口单独屏蔽。
                    if now < hold_feedback_block_until:
                        eligible = False
                        ignored_reason = "recent_hold_release"
                    elif now - last_transient_action_at > .6:
                        eligible = False
                        ignored_reason = "no_recent_transient_input"
                    else:
                        eligible = True
                        ignored_reason = ""
                    valid_samples_before = getattr(
                        self.timing_controller, "valid_samples", None,
                    )
                    adjusted = self.timing_controller.update(
                        feedback,
                        now,
                        eligible=eligible,
                        ignored_reason=ignored_reason,
                    )
                    if (
                        feedback is not None
                        and eligible
                        and valid_samples_before is not None
                        and getattr(
                            self.timing_controller, "valid_samples", None,
                        ) != valid_samples_before
                    ):
                        diagnostics.append({
                            "event": "timing_feedback_accepted",
                            "timestamp": now,
                            "feedback": getattr(feedback, "value", str(feedback)),
                            "input_origin": (
                                recent_transient_input["origin"]
                                if recent_transient_input is not None else None
                            ),
                            "input_kind": (
                                recent_transient_input["kind"]
                                if recent_transient_input is not None else None
                            ),
                            "input_reason": (
                                recent_transient_input["reason"]
                                if recent_transient_input is not None else None
                            ),
                            "input_planned_timestamp": (
                                recent_transient_input["planned_timestamp"]
                                if recent_transient_input is not None else None
                            ),
                            "dispatcher_started_at": (
                                recent_transient_input["dispatch_started_at"]
                                if recent_transient_input is not None else None
                            ),
                            "dispatcher_finished_at": (
                                recent_transient_input["dispatch_finished_at"]
                                if recent_transient_input is not None else None
                            ),
                            "timing_offset_adjusted_ms": adjusted,
                        })
                    if adjusted is not None:
                        self.planner.set_timing_offset_ms(adjusted)
                record_stage_sample(
                    "timing_feedback", (self.clock() - stage_started) * 1000
                )
                stage_started = self.clock()
                if actions and not native_exclusive:
                    dispatch_started_at = self.clock()
                    self.touch.dispatch(actions)
                    dispatch_finished_at = self.clock()
                    transient_actions = [
                        action for action in actions
                        if action.kind in {ActionKind.TAP, ActionKind.FLICK}
                    ]
                    if transient_actions:
                        action = transient_actions[-1]
                        recent_transient_input = {
                            "origin": (
                                "chart" if action.reason.startswith("chart-")
                                else "visual"
                            ),
                            "kind": action.kind.value,
                            "reason": action.reason,
                            "planned_timestamp": action.timestamp,
                            "dispatch_started_at": dispatch_started_at,
                            "dispatch_finished_at": dispatch_finished_at,
                        }
                    actions_count += len(actions)
                    for action in actions:
                        kind = action.kind.value
                        action_counts[kind] = action_counts.get(kind, 0) + 1
                record_stage_sample(
                    "dispatch", (self.clock() - stage_started) * 1000
                )
                stage_started = self.clock()
                if self.debug_recorder is not None:
                    with optional_diagnostics.guard("realtime-frame") as diagnostic_enabled:
                        if diagnostic_enabled:
                            timing_state = (
                                {
                                    "initial_offset_ms": initial_timing_offset_ms,
                                    "current_offset_ms": self.timing_controller.current_offset_ms,
                                    "valid_samples": self.timing_controller.valid_samples,
                                    "ignored_samples": self.timing_controller.ignored_samples,
                                    "ignored_reasons": self.timing_controller.ignored_reasons,
                                }
                                if self.timing_controller is not None else {}
                            )
                            trace_state = getattr(self.touch, "trace_state", None)
                            touch_state = trace_state() if trace_state is not None else {
                                "active_contacts": sorted(
                                    getattr(self.touch, "active_contacts", ())
                                ),
                            }
                            life_value = (
                                reading.value
                                if reading is not None and reading.visible
                                else None
                            )
                            self.debug_recorder.record(
                                image, now, notes, recorded_actions, life_status,
                                diagnostics, timing_state, life_value, touch_state,
                                **recorder_frame_kwargs(),
                            )
                record_stage_sample(
                    "recorder_enqueue", (self.clock() - stage_started) * 1000
                )
                active_contacts = len(
                    getattr(self.touch, "active_contacts", ())
                )
                current_frame_context = {
                    "frame": frames,
                    "notes": len(notes),
                    "actions": len(recorded_actions),
                    "active_contacts": active_contacts,
                }
                if frame_interval_ms is not None:
                    if frame_interval_ms > 100:
                        interval_stage_ms = {
                            "capture": stage_samples_ms["capture"][-1],
                            **previous_tail_stage_ms,
                        }
                        unattributed_ms = max(
                            0.0,
                            frame_interval_ms - sum(interval_stage_ms.values()),
                        )
                        interval_stage_ms["unattributed"] = unattributed_ms
                        dominant_stage = max(
                            interval_stage_ms,
                            key=interval_stage_ms.__getitem__,
                        )
                        dominant_context = current_frame_context
                        if (
                            dominant_stage in previous_tail_stage_ms
                            and previous_frame_context is not None
                        ):
                            dominant_context = previous_frame_context
                        frame_interval_outliers.append({
                            "frame": frames,
                            "dominant_stage_frame": dominant_context["frame"],
                            "elapsed_ms": (current_processed_at - started_at) * 1000,
                            "interval_ms": frame_interval_ms,
                            "dominant_stage": dominant_stage,
                            "dominant_stage_ms": interval_stage_ms[dominant_stage],
                            "unattributed_ms": unattributed_ms,
                            "notes": dominant_context["notes"],
                            "actions": dominant_context["actions"],
                            "active_contacts": dominant_context["active_contacts"],
                        })
                        frame_interval_outliers.sort(
                            key=lambda event: float(event["interval_ms"]),
                            reverse=True,
                        )
                        del frame_interval_outliers[8:]
                previous_tail_stage_ms = {
                    stage: stage_samples_ms[stage][-1]
                    for stage in _HOT_PATH_STAGES
                    if stage != "capture" and stage_samples_ms[stage]
                }
                previous_frame_context = current_frame_context
                frames += 1
            # 演奏已进入终态：丢弃尚未派发的谱面按压，绝不在结算/停止后补发。
            scheduled_actions.clear()
            if was_stopped:
                terminal_reason = "用户已停止任务"
            elif jump_requested:
                terminal_reason = "生命归零，请手动跳车"
            elif aborted_for_life:
                terminal_reason = "演出失败：生命值归零"
            elif life_failed:
                terminal_reason = "演出失败：生命值归零"
            elif completed:
                terminal_reason = "已识别演奏结束并进入结算"
            elif startup_timed_out:
                terminal_reason = (
                    f"开演后 {startup_timeout_seconds:g} 秒仍未识别到"
                    f"{startup_marker}，"
                    "可能停留在加载页、网络弹窗或非演奏画面"
                )
            elif duration_seconds is not None:
                terminal_reason = (
                    f"演奏超过安全时限 {duration_seconds:g} 秒，"
                    "仍未识别到结算画面"
                )
            else:
                terminal_reason = "持续监听演奏已结束"
            base_stats = snapshot_stats(terminal_reason)
        except Exception as exc:
            run_error = exc
            base_stats = snapshot_stats(
                "实时演奏引擎异常: "
                f"{type(exc).__name__}: {exc}"
            )
        finally:
            with optional_diagnostics.guard('native-visual-observer-terminal', during_cleanup=True) as diagnostic_enabled:
                if diagnostic_enabled and visual_observer is not None:
                    visual_observer.close(self.clock(), 'stopped' if stopping() else 'terminal')
                    self.native_backend._game_clock_report = visual_observer.report()
            with optional_diagnostics.guard("native-game-clock-terminal", during_cleanup=True) as diagnostic_enabled:
                if diagnostic_enabled and game_clock is not None:
                    game_clock.close(self.clock(), "stopped" if stopping() else "terminal")
                    self.native_backend._game_clock_report = game_clock.report()
            with optional_diagnostics.guard("native-feedback-terminal", during_cleanup=True) as diagnostic_enabled:
                if diagnostic_enabled:
                    if native_feedback is not None:
                        native_feedback.close(self.clock(), "terminal")
                        self.native_backend._life_feedback_report = list(native_feedback.events)
                        self.native_backend._life_feedback_summary = dict(native_feedback.summary)
                        self.native_backend._life_feedback_sniff = native_feedback.sniff_report()
            if not native_exclusive:
                try:
                    cleanup = self.planner.reset(self.clock())
                except Exception as exc:
                    cleanup = []
                    cleanup_errors.append(
                        f"planner_reset={type(exc).__name__}: {exc}"
                    )
                try:
                    if cleanup:
                        self.touch.dispatch(cleanup)
                except Exception as exc:
                    cleanup_errors.append(
                        f"cleanup_dispatch={type(exc).__name__}: {exc}"
                    )
            if self.native_backend is not None:
                try:
                    set_terminal_reason = getattr(
                        self.native_backend, "set_terminal_reason", None
                    )
                    if set_terminal_reason is not None and base_stats is not None:
                        set_terminal_reason(base_stats.terminal_reason)
                except Exception as exc:
                    if not stopping():
                        warning(f"RealtimeEngine native_terminal_reason_warning={type(exc).__name__}: {exc}")
                try:
                    self.native_backend.stop()
                except Exception as exc:
                    cleanup_errors.append(
                        f"native_backend_stop={type(exc).__name__}: {exc}"
                    )
            try:
                self.touch.close()
            except Exception as exc:
                cleanup_errors.append(
                    f"touch_close={type(exc).__name__}: {exc}"
                )
            if self.debug_recorder is not None:
                try:
                    # 只在输入已清理且未归零时压缩诊断留存，异常默认保留已有缓存。
                    mark_normal = getattr(self.debug_recorder, "mark_normal_completion", None)
                    if (callable(mark_normal) and base_stats is not None
                        and base_stats.completed and not base_stats.stopped
                        and not base_stats.life_depleted and not cleanup_errors
                        and run_error is None and not stopping()):
                        mark_normal()
                    self.debug_recorder.close()
                except Exception as exc:
                    recorder_error = f"{type(exc).__name__}: {exc}"
                    warning(
                        "RealtimeEngine recorder_error=" + recorder_error,
                    )
        if base_stats is None:
            raise RuntimeError("realtime engine finished without statistics")
        terminal_reason = base_stats.terminal_reason
        if cleanup_errors:
            detail = "; ".join(cleanup_errors)
            terminal_reason = (
                f"{terminal_reason}; 实时触控收尾失败: {detail}"
                if terminal_reason
                else f"实时触控收尾失败: {detail}"
            )
        native_report: dict[str, object] = {}
        if native_exclusive and self.native_backend is not None:
            try:
                native_report = dict(self.native_backend.report())
            except Exception as exc:
                cleanup_errors.append(
                    f"native_backend_report={type(exc).__name__}: {exc}"
                )
        final_stats = replace(
            base_stats,
            timing_feedback_ignored=(native_feedback.summary["ignored_events"]
                                     if native_feedback is not None else base_stats.timing_feedback_ignored),
            timing_feedback_ignored_reasons=(dict(native_feedback.ignored_reasons)
                                            if native_feedback is not None else base_stats.timing_feedback_ignored_reasons),
            terminal_reason=terminal_reason,
            cleanup_failed=bool(cleanup_errors),
            cleanup_errors=tuple(cleanup_errors),
            recorder_error=recorder_error,
            dispatched_actions=(
                int(native_report.get("sent", 0))
                if native_exclusive else base_stats.dispatched_actions
            ),
            action_counts=(
                dict(native_report.get("action_counts", {}))
                if native_exclusive else base_stats.action_counts
            ),
            native_report=native_report,
        )
        if run_error is not None:
            run_error.realtime_stats = final_stats
            raise run_error
        if self.timing_feedback_detector is not None and not native_exclusive:
            detector = self.timing_feedback_detector
            print(
                "RealtimeTimingFeedback "
                f"sightings={getattr(detector, 'sightings', -1)} "
                f"reports={getattr(detector, 'reports', -1)}",
                flush=True,
            )
        return final_stats
