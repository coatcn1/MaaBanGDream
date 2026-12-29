from __future__ import annotations

# 日志通道是附加功能，输出故障不得改变演出、停止或清理结果。
from .optional_diagnostics import safe_print as print, safe_traceback

import json
import math
import os
import time
import traceback
from functools import wraps
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
from pathlib import Path

import cv2

try:
    from ..foreground_guard import require_game_foreground
    from ..task_reporting import record_failure_reason, current_task_opening_state
except ImportError:  # AgentServer imports realtime as a top-level package.
    from foreground_guard import require_game_foreground
    from task_reporting import record_failure_reason, current_task_opening_state

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

from .controller_touch import ControllerTouchDispatcher
from .optional_diagnostics import OptionalDiagnostics
from .debug_recorder import RealtimeDebugRecorder, append_lifecycle_event as _append_lifecycle_event
from .engine import EngineStats, RealtimeEngine
from .final_cover import (
    FinalCoverGate, FinalCoverResolution, FinalCoverResolver, FinalCoverStartupFailure, FinalCoverIdentityConflict,
    is_member_loading_screen, preparation_identity_is_trusted, final_cover_frame_digest,
)
from .life_monitor import LifeDetector, LifeGuard, PlayfieldCompletionGuard
from .live_failed_detector import (
    LiveFailedPopupDetector,
    exit_failed_live,
)
from .live_session import (
    catalog_record_fields,
    LiveRunContext,
    current_live_run,
    effective_difficulty_for_current_run,
    reset_live_run,
    update_live_run,
)
from .note_detector import NoteDetector
from .vision_io import imread_unicode, imwrite_unicode
from .profile_action import PROJECT_ROOT
from .profile_store import (
    EnvironmentSignature,
    RealtimeProfileStore,
    RuntimeSettings,
    engine_from_native_flag,
)
from .display import LOGICAL_SIZE, device_resolution, display_metrics
from .rehearsal_action import frame_resolution
from .result_title_screen import identify_result_title_screen
from .result_navigation import (
    RESULT_ANIMATION_SKIP_POINT,
    ResultNavigationStatus,
    accelerated_back,
    navigate_result_pages,
    handle_story_page,
)
from .result_parser import CooperativeResultParser, LiveResult, ResultParser, adjusted_timing_offset
from .run_reporting import (
    PreflightPerformanceSnapshot,
    result_report_payload as _result_report_payload,
    write_json_atomic as _write_json_atomic,
    write_preflight_terminal_result,
)
from .timing_feedback import AdaptiveTimingController, TimingFeedbackDetector
from .touch_planner import RealtimePlanner, sliding_holds_enabled
from .runtime_options import adaptive_diagnostics_enabled, debug_recording_enabled, diagnostic_trace_enabled, opening_recording_enabled
from .song_title_ocr import (
    FINAL_COVER_TITLE_ROI,
    recognize_song_title,
)
from .performance_settings_action import verified_settings
from .chart_repository import ChartResolution, LocalChartRepository
from .native_prearm import (
    consume_prearmed_backend,
    controller_adb_endpoint,
    discard_prearmed_backend,
    prepare_native_for_settings_gate,
    frozen_native_runtime_options,
    resolve_confirmed_chart,
)
from .playfield_monitor import PlayfieldDetector, PlayfieldLifecycleMonitor
from .performance_state import performance_window
from .native_feedback_audit import save_native_feedback_audit
from .task_opening_offset import (
    opening_trial_enabled, task_opening_binding,
)


REWARD_CONFIRM_TEMPLATE = PROJECT_ROOT / "resource" / "image" / "result_reward_confirm.png"
REWARD_OK_TEMPLATE = PROJECT_ROOT / "resource" / "image" / "result_reward_ok.png"
RESULT_RANK_NEXT_TEMPLATE = (
    PROJECT_ROOT / "resource" / "image" / "result_rank_next.png"
)
JUDGEMENT_DETAILS_TEMPLATE = (
    PROJECT_ROOT / "resource" / "image" / "result_judgement_details.png"
)
ACTIVITY_POINTS_TEMPLATE = (
    PROJECT_ROOT / "resource" / "image" / "result_activity_points.png"
)
ACHIEVEMENT_LIST_CLOSE_TEMPLATE = (
    PROJECT_ROOT / "resource" / "image" / "common_close.png"
)
QUIT_CONFIRM_CANCEL_TEMPLATE = (
    PROJECT_ROOT / "resource" / "image" / "quit_confirm_cancel.png"
)
# “要退出游戏吗”确认框里“取消”按钮所在的归一化区域（对应 pipeline 的
# QuitConfirmCancel ROI [360,510,560,140]），用于在主页结算导航时点取消
# 而不是继续按返回键来回切换。
QUIT_CONFIRM_CANCEL_REGION = (0.28, 0.71, 0.72, 0.90)
# Kept as a compatibility alias for callers/tests that override this template.
RESULT_NEXT_TEMPLATE = RESULT_RANK_NEXT_TEMPLATE
REWARD_TEMPLATE_THRESHOLD = 0.85
REWARD_DISMISS_LIMIT = 4
REWARD_CLICK_DELAY_SECONDS = 1.0
ACHIEVEMENT_LIST_CLOSE_TEMPLATE_THRESHOLD = 0.9
ACHIEVEMENT_LIST_CLOSE_CLICK_LIMIT = 2
ACHIEVEMENT_LIST_CLOSE_CLICK_DELAY_SECONDS = 1.0
RESULT_NEXT_TEMPLATE_THRESHOLD = 0.9
RESULT_NEXT_CLICK_LIMIT = 2
RESULT_NEXT_CLICK_DELAY_SECONDS = 1.0
# The judgement labels animate in before their final colours settle.  The
# captured 2026-08-31 loading frame scores 0.776 against the final marker,
# then 0.999 once the counts appear.  Keep the lower loading threshold safe by
# searching only the fixed judgement-panel region below.
JUDGEMENT_DETAILS_TEMPLATE_THRESHOLD = 0.75
JUDGEMENT_DETAILS_MARKER_REGION = (0.58, 0.34, 0.68, 0.70)
ACTIVITY_POINTS_TEMPLATE_THRESHOLD = 0.9
ACTIVITY_POINTS_CLICK_DELAY_SECONDS = 1.0
ACTIVITY_POINTS_CLICK_LIMIT = 2
# The activity-points template is a page identity marker in the score panel,
# not an actionable control.  The pink confirmation button occupies this
# stable normalised position on the 1280x720 result layout (1067, 644).
ACTIVITY_POINTS_CONFIRM_X_RATIO = 1067 / 1280
ACTIVITY_POINTS_CONFIRM_Y_RATIO = 644 / 720
# Compatibility alias retained for callers/tests that imported the old name.
COOPERATIVE_RESULT_ANIMATION_SKIP_POINT = RESULT_ANIMATION_SKIP_POINT
# The same white "confirm" control appears throughout the result UI.  A real
# modal acknowledgement is always centred in the lower part of the 1280x720
# screen; score-page achievement entries live outside this region.  Template
# text alone is therefore never sufficient to classify a reward popup.
REWARD_POPUP_BUTTON_REGION = (0.40, 0.68, 0.60, 0.90)
# Song achievement details have a dedicated Chinese "close" control at the
# bottom centre.  Recognising this page lets result collection recover from a
# stale/legacy accidental navigation without pressing Back or guessing.
ACHIEVEMENT_LIST_CLOSE_REGION = (0.40, 0.80, 0.60, 0.94)


def _native_adb_endpoint(controller) -> tuple[str, str]:
    """从当前 Maa controller 取 Native 设备端点，缺失时禁止猜测本机路径。"""
    return controller_adb_endpoint(controller)


def _completion_missing_frames(
    configured_frames: int,
    *,
    native: bool,
    target_fps: int,
) -> int:
    """Native 降至 5Hz 后保持结算缺帧门槛的原有时长。"""
    frames = max(1, int(configured_frames))
    if not native:
        return frames
    return max(1, math.ceil(frames * 5.0 / max(1, int(target_fps))))


def _native_execution_gate_failures(
    native_report: dict[str, object],
    *,
    expected_jump_cancel: bool = False,
    expected_life_cancel: bool = False,
) -> list[str]:
    """校验完整播放或已确认游戏终态后的安全取消，不把取消视为演出成功。"""
    expected_cancel = expected_jump_cancel or expected_life_cancel
    planned = int(native_report.get("planned", 0))
    sent = int(native_report.get("sent", 0))
    executed = int(native_report.get("executed", 0))
    underflows = int(native_report.get("underflows", 0))
    failures = []
    state = str(native_report.get("state") or "<missing>").lower()
    session_state = str(
        native_report.get("session_state") or "<missing>"
    ).lower()
    if expected_cancel:
        if state != "cancelled" or session_state != "cancelled":
            failures.append(
                f"terminal_state={state} session_state={session_state}"
            )
        if not (0 <= executed <= sent <= planned):
            failures.append(
                f"planned/sent/executed={planned}/{sent}/{executed}"
            )
        if native_report.get("reset_executed") is not True:
            failures.append("reset_executed=false")
    elif state != "finished" or session_state != "finished":
        failures.append(
            f"terminal_state={state} session_state={session_state}"
        )
    if (
        not expected_cancel
        and (planned <= 0 or sent != planned or executed != planned)
    ):
        failures.append(
            f"planned/sent/executed={planned}/{sent}/{executed}"
        )
    if (
        not bool(native_report.get("executed_observation_complete", False))
        and not expected_cancel
    ):
        failures.append(
            "device evidence incomplete: "
            + str(native_report.get("executed_observation_reason", "unknown"))
        )
    if underflows != 0:
        failures.append(f"queue_underflows={underflows}")
    for field in (
        "publisher_error",
        "publish_error",
        "device_error",
        "observation_error",
        "release_error",
    ):
        value = native_report.get(field)
        if value:
            failures.append(f"{field}={value}")
    if native_report.get("release_confirmed") is not True:
        failures.append("release_confirmed=false")
    release_scope = native_report.get("release_scope")
    no_touch_release = (native_report.get("release_proof") == "no-touch-possible-and-cleanup"
                        and native_report.get("reset_requested") is False
                        and native_report.get("reset_sent") is False
                        and native_report.get("reset_executed") is False)
    if release_scope != "injected-device-release" and (
        release_scope == "minitouch-protocol-and-cleanup" or "reset_requested" in native_report
    ) and not no_touch_release:
        if release_scope != "minitouch-protocol-and-cleanup":
            failures.append("release scope missing or invalid")
        if native_report.get("release_sequence_confirmed") is not True:
            failures.append("release_sequence_confirmed=false")
        if native_report.get("reset_sent") is not True:
            failures.append("release sequence send unconfirmed")
        if native_report.get("reset_requested") is not True or native_report.get("reset_executed") is not True:
            failures.append("release sequence request/execution unconfirmed")
        contacts = native_report.get("release_contacts")
        if (not isinstance(contacts, list) or not 1 <= len(contacts) <= 10
            or any(type(contact) is not int for contact in contacts)
            or contacts != list(range(len(contacts)))):
            failures.append("release contacts invalid or missing")
    try:
        stop_latency_ms = float(native_report["stop_latency_ms"])
    except (KeyError, TypeError, ValueError):
        failures.append("stop_latency_ms=invalid")
    else:
        if not math.isfinite(stop_latency_ms) or stop_latency_ms > 1000.0:
            failures.append(f"stop_latency_ms={stop_latency_ms}")
    return failures


def resolve_local_chart_for_run(
    live_run: LiveRunContext | None,
    difficulty: str,
    *,
    repository: LocalChartRepository | None = None,
) -> ChartResolution:
    """只解析本轮准备页已经确认过的本地谱面。"""
    return resolve_confirmed_chart(
        live_run,
        difficulty,
        repository=repository,
        project_root=PROJECT_ROOT,
    )


def _effective_native_chart_selection(
    selected: Any,
    prepared: Any,
) -> Any:
    """校验最终封面谱面与 Native 预武装谱面，返回本轮实际消费的谱面。

    协力漏键抖动会基于同一首歌生成 run 特定的 jittered 副本；副本路径
    不同但歌曲身份一致，必须以预武装副本为准，否则正式消费会因缓存键
    不一致而失败。真正的歌曲/难度不一致仍必须硬失败。
    """
    if prepared is None:
        raise RuntimeError("最终封面确认后的 Native 预武装谱面不一致")
    if getattr(prepared, "path", None) == getattr(selected, "path", None):
        return selected
    same_song = (
        getattr(prepared, "bestdori_song_id", None)
        == getattr(selected, "bestdori_song_id", None)
        and str(getattr(prepared, "difficulty", "")).strip().lower()
        == str(getattr(selected, "difficulty", "")).strip().lower()
    )
    prepared_level = getattr(prepared, "level", None)
    selected_level = getattr(selected, "level", None)
    same_level = (
        prepared_level is None
        or selected_level is None
        or int(prepared_level) == int(selected_level)
    )
    if not same_song or not same_level:
        raise RuntimeError("最终封面确认后的 Native 预武装谱面不一致")
    return prepared


@dataclass(frozen=True, slots=True)
class FinalCoverWaitOutcome:
    status: str
    resolution: FinalCoverResolution | None
    reason: str
    frames: int
    playfield_seen: bool
    image: object | None = None


BLACK_BURST_SECONDS = 0.6


def _frame_is_black(image) -> bool:
    """识别协力进入演出前的整屏黑场转场。"""
    if image is None or getattr(image, "ndim", 0) != 3:
        return False
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return bool(float(gray.mean()) < 6.0 and float(gray.std()) < 6.0)


def _final_cover_diagnostic(resolver) -> dict:
    """保留缓存标题的实读来源，所有模式都能核对最终身份判定。"""
    from .startup_diagnostics import cover_diagnostic
    detail = cover_diagnostic(resolver)
    detail["title_observation"] = {
        **resolver.last_title_reading_diagnostic, **resolver.last_title_diagnostic,
    }
    detail["identity_guard"] = {
        "requires_final_title": resolver.requires_final_title,
        "trusted_preparation_song_id": resolver._prepared_song_id,
        "cover_candidate_ids": resolver._cover_candidate_ids,
    }
    return detail


def _save_final_cover_failure(live_run, resolver, image, error) -> None:
    """只保存导致失败的已有帧与小型判定记录，不增加截图或演奏热路径 IO。"""
    reason = f"{type(error).__name__}: {error}"
    current = current_live_run()
    if current is not None and current.run_id == getattr(live_run, "run_id", None):
        update_live_run(final_cover_confirmed=False, final_cover_status="error", final_cover_reason=reason)
    detail = _final_cover_diagnostic(resolver)
    selected = resolver.last_selection
    detail.update({
        "error": reason, "run_id": getattr(live_run, "run_id", None),
        "mode": getattr(live_run, "mode", None), "difficulty": str(getattr(live_run, "difficulty", resolver.difficulty)),
        "observed_level": resolver.observed_level,
        "preparation_title": getattr(live_run, "song_title", None),
        "candidate_bestdori_song_id": getattr(selected, "bestdori_song_id", None),
        "candidate_title": getattr(selected, "title", None),
        "candidate_level": getattr(selected, "level", None), "image": None,
    })
    try:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        output = PROJECT_ROOT / "debug" / "recordings" / f"final-cover-failure-{stamp}"
        output.mkdir(parents=True, exist_ok=False)
        if image is not None:
            try:
                if not imwrite_unicode(output / "decision.png", image):
                    raise OSError("最终封面失败原图写入未成功")
                detail["image"] = "decision.png"
            except InterruptedError:
                raise
            except Exception as exc:
                # PNG 失败时仍保存读数与判定；诊断错误不能替换原始身份失败。
                detail["image_error"] = f"{type(exc).__name__}: {exc}"
        _write_json_atomic(output / "decision.json", detail)
        print(f"RealtimeFinalCover failure_evidence={output}", flush=True)
    except InterruptedError:
        raise
    except Exception as exc:
        print(f"RealtimeFinalCover diagnostics_warning={type(exc).__name__}: {exc}", flush=True)


def wait_for_final_cover(
    controller,
    live_run: LiveRunContext,
    selection,
    difficulty: str,
    stopping,
    *,
    repository: LocalChartRepository | None = None,
    timeout_seconds: float = 60.0,
    poll_interval_seconds: float = 0.02,
    observer=None,
    fallback_selection_available: bool | None = None,
    require_black_transition: bool = False,
    initial_image=None,
    initial_resolution: FinalCoverResolution | None = None,
    require_observed_title: bool = False,
    ignore_preparation_level: bool = False,
    cooperative_member_loading_guard_enabled: bool = True,
) -> FinalCoverWaitOutcome:
    """确认最终封面；识别缺失时保留准备页谱面或降级到视觉演奏。"""
    if not 1 <= float(timeout_seconds) <= 180:
        raise ValueError("final_cover_timeout_seconds 必须在 1..180 之间")
    if not isinstance(cooperative_member_loading_guard_enabled, bool):
        raise ValueError("cooperative_member_loading_guard_enabled 必须是布尔值")
    cooperative = getattr(live_run, "mode", "") in ("cooperative", "versus")
    if cooperative:
        from .startup_diagnostics import startup_recorder
        startup = startup_recorder(getattr(live_run, "run_id", None))
        previous_observer = observer

        def observe_startup(image, timestamp, details):
            if startup is not None:
                try:
                    startup.record(image, timestamp, {"phase": "final-cover-wait", **details})
                except Exception as exc:
                    print(f"CooperativeStartup diagnostics_warning={type(exc).__name__}: {exc}", flush=True)
            if previous_observer is not None:
                previous_observer(image, timestamp, details)

        observer = observe_startup
    if bool(getattr(selection, "level_drift_tolerated", False)):
        # 等级容忍后的准备页谱面不得成为最终确认失败时的旧谱面回退依据。
        selection = None
        repository = repository or LocalChartRepository(PROJECT_ROOT / "resource" / "charts")
        fallback_selection_available = False
        require_observed_title = True
    if bool(getattr(repository, "regional_level_drift_enabled", False)):
        require_observed_title = True
        fallback_selection_available = False
    if (
        initial_resolution is not None
        and (
            bool(getattr(initial_resolution.selection, "level_drift_tolerated", False))
            or (
                bool(getattr(repository, "regional_level_drift_enabled", False))
                and not bool(getattr(initial_resolution, "unique_cover_confirmed", False))
            )
        )
        and not initial_resolution.final_title_confirmed
    ):
        # 可信唯一封面的确认可交接；等级容忍仍须实读标题，不能借此跳过等级复核。
        initial_resolution = None
    resolver = FinalCoverResolver(
        difficulty=difficulty,
        observed_level=(
            None if ignore_preparation_level else live_run.song_level
        ),
        observed_title=(
            None if ignore_preparation_level else live_run.song_title
        ),
        observed_title_confidence=(
            float(getattr(live_run, "song_title_confidence", None))
            if (
                not ignore_preparation_level
                and getattr(live_run, "song_title_confidence", None) is not None
            )
            else 0.0
        ),
        selection=selection,
        repository=repository,
        require_observed_title=require_observed_title,
        allow_missing_level=ignore_preparation_level,
        reject_member_loading=(
            getattr(live_run, "mode", "") in ("cooperative", "versus")
            and cooperative_member_loading_guard_enabled
        ),
        trust_preparation_identity=preparation_identity_is_trusted(live_run, difficulty),
        preparation_song_fingerprint=getattr(live_run, "song_id", None),
        allow_full=not cooperative,
    )
    def save_failure(error, image):
        try:
            _save_final_cover_failure(live_run, resolver, image, error)
        except InterruptedError:
            raise
        except Exception as diagnostic_error:
            # 包括诊断构造与会话更新失败；证据缺失不能遮蔽原始身份异常。
            print(f"RealtimeFinalCover diagnostics_warning={type(diagnostic_error).__name__}: {diagnostic_error}", flush=True)

    def fail(error, image=None):
        # 异常、超时与停止竞态中，停止必须先行且不能保存新的业务失败。
        if stopping():
            raise InterruptedError("用户已停止任务")
        save_failure(error, image)
        if stopping():
            raise InterruptedError("用户已停止任务")
        raise error

    evidence_reason = resolver.evidence_reason()
    if evidence_reason is not None:
        fail(RuntimeError(f"最终封面确认缺少准备页证据：{evidence_reason}"), initial_image)
    if initial_resolution is not None:
        if initial_image is None:
            raise ValueError("预确认封面结果缺少对应画面")
        if stopping():
            raise InterruptedError("用户已停止任务")
        if resolver.reject_member_loading and is_member_loading_screen(initial_image):
            # 交接必须对应真实封面帧；加载图标存在时废弃预确认，继续本局检测。
            initial_resolution = None
        elif isinstance(getattr(resolver, "repository", None), LocalChartRepository):
            # 交接布尔标志不能替代当前全库近邻及准备身份约束；重走本轮门禁。
            from .song_identity import identify_final_song, same_song as final_cover_same_song
            actual_fingerprint = identify_final_song(initial_image).song_id
            candidates = resolver.repository.cover_candidates(actual_fingerprint)
            prepared_id = resolver.trusted_preparation_song_id(actual_fingerprint)
            selected_id = initial_resolution.selection.bestdori_song_id
            title_identity = None
            frame_bound = (
                actual_fingerprint == initial_resolution.confirmation.song_id
                and initial_resolution.frame_digest == final_cover_frame_digest(initial_image)
            )
            if (frame_bound and initial_resolution.final_title_confirmed
                and initial_resolution.observed_title_confidence >= 0.7
                and initial_resolution.observed_title):
                title_identity = resolver.repository.identify_by_cover_title(
                    actual_fingerprint, initial_resolution.observed_title,
                    full_badge=(None if resolver.allow_full else False),
                ).identity
            if (title_identity is not None and prepared_id is not None
                and title_identity.bestdori_song_id != prepared_id):
                fail(FinalCoverIdentityConflict("最终封面歌曲身份冲突：准备页歌曲与交接的最终实读标题不一致"), initial_image)
            safe_unique = (len(candidates) == 1
                           and candidates[0].bestdori_song_id == selected_id
                           and any(final_cover_same_song(actual_fingerprint, item)
                                   for item in candidates[0].fingerprints)
                           and initial_resolution.unique_cover_confirmed)
            safe_title = title_identity is not None and title_identity.bestdori_song_id == selected_id
            current_selection = resolver.repository.resolve(
                actual_fingerprint, difficulty, level=resolver.observed_level,
                title=initial_resolution.observed_title if safe_title else None,
                allow_full=resolver.allow_full,
            ).selection
            cached_gate = FinalCoverGate(
                initial_resolution.selection, difficulty=difficulty,
                observed_level=resolver.observed_level,
                observed_title=initial_resolution.observed_title,
                allow_missing_level=ignore_preparation_level,
                require_matching_title=safe_title,
            )
            if (not frame_bound
                or current_selection is None
                or current_selection.path != initial_resolution.selection.path
                or current_selection.bestdori_song_id != selected_id
                or current_selection.chart_sha256 != getattr(initial_resolution.selection, "chart_sha256", None)
                or not (safe_unique or safe_title)
                or cached_gate.observe(initial_image) is None
                or (prepared_id is not None and selected_id != prepared_id)):
                initial_resolution = None
                resolver.requires_final_title = True
    if initial_resolution is not None:
        if observer is not None:
            observer(
                initial_image,
                time.monotonic(),
                {
                    "event": "final_cover_observation",
                    "status": "confirmed",
                    "source": "preconfirmed-transition",
                    "frames": 2,
                    "playfield_streak": 0,
                    "reason": "confirmed before black transition was observed",
                },
            )
        print(
            "RealtimeFinalCover confirmed=true "
            "source=preconfirmed-transition "
            "bestdori_song_id="
            f"{initial_resolution.confirmation.bestdori_song_id} frames=2",
            flush=True,
        )
        return FinalCoverWaitOutcome(
            status="confirmed",
            resolution=initial_resolution,
            reason="confirmed",
            frames=2,
            playfield_seen=False,
            image=initial_image,
        )
    playfield_detector = PlayfieldDetector()
    playfield_streak = 0
    black_burst_until = float("-inf")
    black_seen = False
    last_image = None
    can_keep_selection = (
        selection is not None
        if fallback_selection_available is None
        else bool(fallback_selection_available)
    )
    deadline = time.monotonic() + float(timeout_seconds)
    while time.monotonic() < deadline:
        if stopping():
            raise InterruptedError("用户已停止任务")
        capture_ms = None
        if initial_image is not None:
            image, initial_image = initial_image, None
        else:
            capture_started_at = time.monotonic()
            image = controller.post_screencap().wait().get()
            capture_ms = (time.monotonic() - capture_started_at) * 1000
        last_image = image
        now_mono = time.monotonic()
        if _frame_is_black(image):
            black_seen = True
            # 协力在封面出现前会先整屏黑一下，随后封面或演奏场淡入。黑场
            # 清空演奏场计数，并进入一小段无 sleep 的密集采样窗口，给短暂
            # 出现的封面留出匹配机会，而不是在淡入首帧就放弃。
            playfield_streak = 0
            black_burst_until = now_mono + BLACK_BURST_SECONDS
        if require_black_transition and (not black_seen or _frame_is_black(image)):
            # 准备页也可能同时命中生命条与白色轨道，不能用它提前启动或结束。
            if observer is not None:
                observer(image, now_mono, {
                    "event": "final_cover_observation",
                    "status": "black-transition" if black_seen else "waiting-black",
                    "frames": resolver.frames,
                    "playfield_streak": 0,
                    "reason": "等待全黑后的歌曲封面" if black_seen else "尚未观察到全黑开演转场",
                })
            if not black_seen and poll_interval_seconds > 0:
                time.sleep(float(poll_interval_seconds))
            continue
        resolve_started_at = time.monotonic()
        try:
            resolution = resolver.observe(
                image, refresh_title=not _frame_is_black(image),
                title_reader=recognize_song_title,
            )
        except InterruptedError:
            raise
        except Exception as exc:
            if stopping():
                raise InterruptedError("用户已停止任务") from exc
            save_failure(exc, image)
            if stopping():
                raise InterruptedError("用户已停止任务") from exc
            if observer is not None:
                try:
                    observer(image, now_mono, {
                        "event": "final_cover_observation", "status": "error",
                        **_final_cover_diagnostic(resolver),
                        "reason": f"{type(exc).__name__}: {exc}",
                        "error": f"{type(exc).__name__}: {exc}",
                    })
                except InterruptedError:
                    raise
                except Exception as diagnostic_error:
                    print(f"RealtimeFinalCover diagnostics_warning={type(diagnostic_error).__name__}: {diagnostic_error}", flush=True)
            if stopping():
                raise InterruptedError("用户已停止任务") from exc
            raise
        resolver_ms = (time.monotonic() - resolve_started_at) * 1000
        playfield_visible = False
        if not resolver.last_member_loading_detected and not (cooperative and resolution is not None):
            try:
                playfield_visible = bool(playfield_detector(image))
            except Exception as exc:
                if not cooperative:
                    raise
                # 协力身份确认之前只记录演奏场诊断，不能让它抢占最终封面门禁。
                print(f"CooperativeStartup diagnostics_warning={type(exc).__name__}: {exc}", flush=True)
                playfield_visible = None
        playfield_streak = playfield_streak + 1 if playfield_visible else 0
        if observer is not None:
            observer(
                image,
                now_mono,
                {
                    "event": "final_cover_observation",
                    "status": "confirmed" if resolution is not None else "observing",
                    "frames": resolver.frames,
                    "playfield_streak": playfield_streak,
                    "reason": resolver.last_reason,
                    "capture_ms": capture_ms,
                    "resolver_ms": resolver_ms,
                    "playfield_visible": playfield_visible,
                    "black": _frame_is_black(image),
                    **_final_cover_diagnostic(resolver),
                },
            )
        if resolution is not None:
            print(
                "RealtimeFinalCover confirmed=true "
                "bestdori_song_id="
                f"{resolution.confirmation.bestdori_song_id} "
                f"frames={resolver.frames}",
                flush=True,
            )
            return FinalCoverWaitOutcome(
                status="confirmed",
                resolution=resolution,
                reason="confirmed",
                frames=resolver.frames,
                playfield_seen=playfield_streak > 0,
                image=image,
            )
        if not cooperative and playfield_streak >= 2 and now_mono >= black_burst_until:
            if require_observed_title or resolver.requires_final_title:
                fail(FinalCoverStartupFailure(
                    "最终封面页标题未确认，已在发送演奏触控前停止："
                    f"{resolver.last_reason}"
                ), image)
            status = (
                "degraded-selected-chart"
                if can_keep_selection else "degraded-visual-legacy"
            )
            print(
                "RealtimeFinalCover confirmed=false fallback="
                f"{status} frames={resolver.frames} reason={resolver.last_reason}",
                flush=True,
            )
            return FinalCoverWaitOutcome(
                status=status,
                resolution=None,
                reason=resolver.last_reason,
                frames=resolver.frames,
                playfield_seen=True,
                image=image,
            )
        if poll_interval_seconds > 0 and now_mono >= black_burst_until:
            time.sleep(float(poll_interval_seconds))
    if require_black_transition:
        stage = "全黑开演转场" if not black_seen else "黑场后的歌曲封面或完整演奏场"
        fail(FinalCoverStartupFailure(f"启动阶段超时：{float(timeout_seconds):g} 秒内未确认{stage}；未启动输入或结算"), last_image)
    if cooperative:
        fail(FinalCoverStartupFailure(
            f"最终封面确认超时：{float(timeout_seconds):g} 秒内未确认本局歌曲封面与标题："
            f"{resolver.last_reason}；未启动演奏输入"
        ), last_image)
    if require_observed_title or resolver.requires_final_title:
        fail(FinalCoverStartupFailure(
            "最终封面页标题未确认，已在发送演奏触控前停止："
            f"{resolver.last_reason}"
        ), last_image)
    status = (
        "degraded-selected-chart"
        if can_keep_selection else "degraded-visual-legacy"
    )
    print(
        "RealtimeFinalCover confirmed=false fallback="
        f"{status} frames={resolver.frames} timeout=true reason={resolver.last_reason}",
        flush=True,
    )
    return FinalCoverWaitOutcome(
        status=status,
        resolution=None,
        reason=(
            f"{float(timeout_seconds):g} 秒内未确认最终歌曲封面："
            f"{resolver.last_reason}"
        ),
        frames=resolver.frames,
        playfield_seen=False,
        image=last_image,
    )


class StallSafeCapture:
    """Screencap wrapper that never blocks the engine for a full stall.

    LDPlayer's EmulatorExtras screencap can freeze for 200-400 ms under
    load.  A blocking capture stalls the whole engine loop, so every note
    due during that window goes unhit and the song fails.  This wrapper
    double-buffers: it returns the latest completed frame immediately and
    posts the next capture right away so the screencap overlaps the engine's
    detection/planning work.  When the backend is stuck, the wrapper reuses
    the last completed frame instead of blocking, so the engine clock and
    the chart-timeline after-due rescues keep advancing.
    """

    def __init__(self, controller, *, timeout_seconds: float = 0.05):
        self._controller = controller
        self._timeout_seconds = float(timeout_seconds)
        self._last_image = None
        self._pending = None
        self.stall_count = 0
        self._sequence = 0
        self._last_consumed_sequence = 0
        self._pending_request_s = None
        self._image_request_s = None
        self._reused = True
        self._pending_metadata = {}
        self._image_metadata = {}
        self._lazy_prefetch = False
        self._prefetch_target_s = None

    def enable_fresh_prefetch(self):
        self._lazy_prefetch = True

    def _post(self):
        self._pending_request_s = time.perf_counter()
        job = self._controller.post_screencap()
        post_return_s = time.perf_counter()
        try:
            job_id = job.job_id
        except Exception:
            job_id = None
        self._pending_metadata = {
            "request_s": self._pending_request_s,
            "post_return_s": post_return_s,
            "screenshot_job_id": job_id,
            "first_done_observed_s": None,
            "render_s": None,
            "capture_completed_s": None,
            "clock": "perf_counter",
            "done_time_semantics": "first observation upper bound; not device capture completion",
        }
        return job

    def _get(self, job):
        self._pending_metadata["get_begin_s"] = time.perf_counter()
        try:
            return job.get()
        finally:
            self._pending_metadata["get_end_s"] = time.perf_counter()

    def _accept(self, image):
        if image is not None:
            self._last_image = image
            self._sequence += 1
            self._image_request_s = self._pending_request_s
            self._image_metadata = dict(self._pending_metadata)
            self._image_metadata["accept_s"] = time.perf_counter()
            self._image_metadata["first_return_s"] = None

    def prefetch_fresh(self, target_s):
        """同一消费者提前请求，不等待截图完成；每个目标节拍最多发一次。"""
        if (not self._lazy_prefetch or self._prefetch_target_s == target_s
                or self._sequence > self._last_consumed_sequence):
            return False
        if self._pending is not None:
            if not self._job_done(self._pending):
                return False
            try:
                self._accept(self._get(self._pending))
            except Exception:
                pass
            self._pending = None
        self._pending = self._post()
        self._prefetch_target_s = target_s
        return True

    def has_ready_frame(self):
        """只查未读缓存或作业状态；不取图、不发请求、不等待。"""
        return (self._sequence > self._last_consumed_sequence
                or self._pending is not None and self._job_done(self._pending, strict=True))

    @property
    def frame_metadata(self):
        return {**self._image_metadata, "sequence": self._sequence,
                "request_s": self._image_request_s, "reused": self._reused}

    def _job_done(self, job, *, strict=False) -> bool:
        try:
            done = bool(job.done)
        except Exception:
            if strict:
                # 加速peek不能把未知状态当就绪；交引擎退回基础节拍。
                raise
            return True
        if done and self._pending_metadata.get("first_done_observed_s") is None:
            self._pending_metadata["first_done_observed_s"] = time.perf_counter()
        return done

    def __call__(self):
        image = self._capture()
        # 预取可能已接收新图；是否复用必须与消费者上一次实际返回的帧比较。
        self._reused = self._sequence == self._last_consumed_sequence
        self._last_consumed_sequence = self._sequence
        if image is not None and self._image_metadata.get("first_return_s") is None:
            self._image_metadata["first_return_s"] = time.perf_counter()
        return image

    def _capture(self):
        if self._sequence > self._last_consumed_sequence:
            # 已接收的第一张图先交消费者；不能让第二张完成图覆盖未读缓存。
            return self._last_image
        if self._pending is not None and self._job_done(self._pending):
            try:
                image = self._get(self._pending)
                if image is not None:
                    self._accept(image)
            except Exception:
                pass
            self._pending = None
        if self._pending is None and (not self._lazy_prefetch or self._last_image is None):
            # Start the next capture immediately so it overlaps the engine's
            # detection/planning work (true double buffering).
            self._pending = self._post()
        if self._pending is None:
            return self._last_image
        if self._last_image is None and not self._job_done(self._pending):
            # The very first frame must exist before the detector can run;
            # blocking once here is unavoidable and only happens at startup.
            self._pending.wait()
            self._pending_metadata["first_done_observed_s"] = time.perf_counter()
            self._accept(self._get(self._pending))
            self._pending = None if self._lazy_prefetch else self._post()
            return self._last_image
        if self._job_done(self._pending):
            try:
                image = self._get(self._pending)
            except Exception:
                image = None
            new_frame = image is not None
            if image is None:
                if self._last_image is None:
                    # First frame must exist before the detector can run.
                    fallback = self._post().wait()
                    self._pending_metadata["first_done_observed_s"] = time.perf_counter()
                    image = self._get(fallback)
                    new_frame = image is not None
                else:
                    image = self._last_image
            if new_frame:
                self._accept(image)
            # Pre-post the next capture for the following frame.
            self._pending = None if self._lazy_prefetch else self._post()
            return image
        # The in-flight capture has not finished: reuse the last completed
        # frame so the engine clock and chart rescues keep advancing.
        self.stall_count += 1
        return self._last_image

    @property
    def last_image(self):
        """Latest completed capture, retained for terminal diagnostics."""
        return self._last_image


def _run_mode(params: dict, *, is_rehearsal: bool) -> str:
    explicit = params.get("run_mode")
    if explicit:
        return str(explicit)
    if params.get("calibration_report"):
        return "calibration"
    if params.get("ignore_note_speed"):
        return "continuous"
    return "rehearsal" if is_rehearsal else "formal"


def _save_challenge_life_failure(capture, stats, live_run, timing_offset_ms):
    reason = "演出失败：生命值归零"
    record_failure_reason(reason)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{live_run.run_id[:8]}"
    output = PROJECT_ROOT / "screencap"
    payload = _result_report_payload(
        None, stats, timing_offset_ms=timing_offset_ms,
        suggested_timing_offset_ms=None, run_context=live_run,
        result_status="life_failed", reason=reason)
    if stats.native_report:
        failures = _native_execution_gate_failures(stats.native_report, expected_life_cancel=True)
        payload["native_cleanup_warnings"] = failures
        if failures:
            print(f"RealtimeProfilePlay life_failed_native_warning={failures}", flush=True)
    # 引擎已停止并清理触点；仅保存现有缓存，保存失败不能替换真实死亡原因。
    try:
        image = capture.last_image
        if image is not None:
            path = output / f"realtime-life-failed-{stamp}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            if not imwrite_unicode(path, image):
                raise OSError("生命归零缓存截图保存失败")
            payload["failure_screenshot"] = _relative_artifact_path(path)
    except Exception as exc:
        print(f"RealtimeProfilePlay life_failed_save_warning={type(exc).__name__}: {exc}", flush=True)
    try:
        output.mkdir(parents=True, exist_ok=True)
        _write_json_atomic(output / f"realtime-result-{stamp}.json", payload)
    except Exception as exc:
        print(f"RealtimeProfilePlay life_failed_report_warning={type(exc).__name__}: {exc}", flush=True)
    if stats.cleanup_failed:
        print(f"RealtimeProfilePlay life_failed_cleanup_warning={stats.cleanup_errors}", flush=True)
    print(f"[任务][实时演奏][演奏][ERROR] {reason}", flush=True)


_RECORDING_KIND_BY_RUN_MODE = {
    "cooperative": "coop",
    "versus": "versus",
    "challenge": "challenge",
    "formal": "single-formal",
    "rehearsal": "single-rehearsal",
    "calibration": "calibration",
    "calibration-rehearsal": "calibration-rehearsal",
    "calibration-formal": "calibration-formal",
    "continuous": "continuous",
    "medley": "medley",
}


def _recording_kind(run_mode: str) -> str:
    """把演奏类型映射成录像目录前缀；未知值原样保留以便排查。"""
    value = str(run_mode or "").strip()
    return _RECORDING_KIND_BY_RUN_MODE.get(value, value or "realtime")


def _relative_artifact_path(path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _fresh_foreground_controller(context):
    """前台保护和嵌套任务可替换代理；只在既有安全边界重新获取。"""
    if context.tasker.stopping:
        raise InterruptedError("用户已停止任务")
    require_game_foreground(context.tasker.controller)
    if context.tasker.stopping:
        raise InterruptedError("用户已停止任务")
    return context.tasker.controller


def _opening_native_wait_kwargs(context, recorder, enabled):
    if not enabled or recorder is None:
        return {}
    diagnostics = OptionalDiagnostics(lambda: context.tasker.stopping)
    def observe_native_prearm():
        try:
            from ..screen_refresh import capture_image, ScreenRefreshCancelled
        except ImportError:
            from screen_refresh import capture_image, ScreenRefreshCancelled
        if context.tasker.stopping:
            raise InterruptedError("用户已停止任务")
        try:
            image = capture_image(context)
        except ScreenRefreshCancelled as exc:
            raise InterruptedError("用户已停止任务") from exc
        captured_at = time.monotonic()
        if context.tasker.stopping:
            raise InterruptedError("用户已停止任务")
        diagnostics.call("native-prearm-record", lambda: recorder.record_phase(
            image, captured_at, "native-prearm",
            frame_metadata={"source": "existing-common-refresh", "timestamp_kind": "capture-return-upper-bound"}))
    return {"wait_observer": observe_native_prearm, "should_stop": lambda: bool(context.tasker.stopping)}


def _create_debug_recorder(*args, **kwargs):
    try:
        return RealtimeDebugRecorder(*args, **kwargs)
    except Exception as exc:
        print(f"RealtimeDiagnostics create_warning={type(exc).__name__}: {exc}",flush=True)
        return None


def append_lifecycle_event(*args, **kwargs):
    try:
        return _append_lifecycle_event(*args, **kwargs)
    except Exception as exc:
        print(f"RealtimeDiagnostics lifecycle_warning={exc}",flush=True)
        return None


def _recorder_checkpoint(
    recorder,
    image,
    phase: str,
    status: str,
    *,
    details: dict[str, object] | None = None,
) -> None:
    method = getattr(recorder, "save_checkpoint", None)
    if callable(method):
        try:
            method(image, phase, status, details=details)
        except Exception as exc:
            print(f"RealtimeDiagnostics checkpoint_warning={exc}",flush=True)


def _recorder_update_metadata(recorder, live_run: LiveRunContext) -> None:
    method = getattr(recorder, "update_session_metadata", None)
    if callable(method):
        try:
            method(live_run.to_mapping())
        except Exception as exc:
            print(f"RealtimeDiagnostics metadata_warning={exc}",flush=True)


def resolve_life_policy(
    params: dict,
) -> tuple[bool, bool]:
    """返回排练模式及生命归零后是否继续等待结算。"""
    require_profile = bool(params.get("require_profile", True))
    is_rehearsal = bool(params.get("rehearsal_mode", not require_profile))
    continue_after_depleted = bool(params.get(
        "continue_after_life_depleted",
        is_rehearsal,
    ))
    return is_rehearsal, continue_after_depleted


def resolve_life_monitor_enabled(
    params: dict,
) -> bool:
    """数值生命只负责开演确认、归零终态和协力跳车。"""
    return bool(params.get("monitor_life", True))


def _write_calibration_report(
    path,
    *,
    result,
    stats,
    timing_offset_ms,
    song_id="unknown",
    run_context: LiveRunContext | None = None,
):
    payload = _result_report_payload(
        result,
        stats,
        timing_offset_ms=stats.initial_timing_offset_ms,
        suggested_timing_offset_ms=int(timing_offset_ms),
        run_context=run_context,
        result_status="stable",
    )
    payload.update({
        "timing_offset_ms": int(timing_offset_ms),
        "initial_timing_offset_ms": stats.initial_timing_offset_ms,
        "survived": not stats.life_depleted,
        "completed": bool(stats.completed),
    })
    if run_context is None:
        payload["song_id"] = str(song_id)
    _write_json_atomic(path, payload)


def _persist_profile_timing_offset(
    settings: RuntimeSettings,
    offset_ms: int,
) -> None:
    """把结算建议的时序偏移写回已验收 Profile。

    模拟器侧的输入延迟会随会话漂移 10~20ms，固定偏移会让整局落在判定窗
    的慢/快边缘。正式演奏结算稳定后，把 bounded 建议写回同一 Profile 的
    settings.timing_offset_ms，下一次开演即从修正后的偏移开始；使用
    replace 原子替换以保留 accepted 状态，不产生需要重新验收的草稿。
    任何写回失败只记录日志，绝不影响本局结果与任务状态。
    """
    _persist_profile_timing_offset_by_name(
        settings.profile_path.name,
        offset_ms,
    )


def _persist_profile_timing_offset_by_name(
    profile_name: str,
    offset_ms: int,
) -> None:
    """按文件名回写已验收 Profile，供延迟结算流程复用。"""
    try:
        store = RealtimeProfileStore(PROJECT_ROOT / "profiles")
        payload = store.load(profile_name)
        payload.pop("_path", None)
        current = payload.get("settings")
        if not isinstance(current, dict):
            print(
                "RealtimeProfilePlay timing_offset_persist_skipped="
                "profile settings missing",
                flush=True,
            )
            return
        current["timing_offset_ms"] = int(offset_ms)
        payload["settings"] = current
        payload["modified_at"] = datetime.now().isoformat(timespec="seconds")
        store.replace(profile_name, payload)
        print(
            "RealtimeProfilePlay timing_offset_persisted="
            f"{offset_ms} profile={profile_name}",
            flush=True,
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(
            "RealtimeProfilePlay timing_offset_persist_failed="
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )


def finalize_deferred_result(
    report_path: str | Path,
    result: LiveResult,
    *,
    result_image=None,
    save_screenshot: bool = True,
) -> dict:
    """用稍后出现的 PGGBM 补全一首组曲的演奏报告。"""
    path = Path(report_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    try:
        path.resolve().relative_to((PROJECT_ROOT / "screencap").resolve())
    except ValueError as exc:
        raise ValueError("延迟结算报告必须位于 screencap 目录") from exc
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取延迟结算报告：{exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("延迟结算报告顶层必须是 JSON 对象")
    status = payload.get("result_status")
    if status == "stable":
        existing = tuple(
            int(payload.get(key, -1))
            for key in ("perfect", "great", "good", "bad", "miss", "fast", "slow")
        )
        if existing == _result_counts(result):
            return payload
        raise ValueError("延迟结算报告已补全，但判定数字与当前页面不一致")
    if status != "medley_result_pending":
        raise ValueError(
            "延迟结算报告状态不正确："
            f"{status!r}"
        )
    current_offset = int(payload.get("current_timing_offset_ms", 0))
    initial_offset = int(payload.get("initial_timing_offset_ms", current_offset))
    engine_mode = str(payload.get("engine_mode", "legacy"))
    suggestion = (
        current_offset
        if engine_mode == "native"
        else adjusted_timing_offset(current_offset, result)
    )
    payload.update(result.to_dict())
    payload.update({
        "valid": True,
        "result_status": "stable",
        "eligible_for_profile_acceptance": True,
        "suggested_timing_offset_ms": suggestion,
        "initial_timing_offset_ms": initial_offset,
    })
    payload.pop("reason", None)
    screenshot_error = None
    if save_screenshot and result_image is not None:
        screenshot_path = path.with_suffix(".png")
        try:
            if not imwrite_unicode(screenshot_path, result_image):
                screenshot_error = f"无法保存结算截图: {screenshot_path}"
        except Exception as exc:
            screenshot_error = (
                "保存结算截图异常: "
                f"{type(exc).__name__}: {exc}"
            )
    if screenshot_error is not None:
        payload["result_screenshot_error"] = screenshot_error
    _write_json_atomic(path, payload)
    profile_name = str(payload.get("profile") or "").strip()
    if (
        profile_name
        and engine_mode != "native"
        and suggestion != current_offset
    ):
        _persist_profile_timing_offset_by_name(profile_name, suggestion)
    return payload


def _result_counts(result: LiveResult) -> tuple[int, ...]:
    return (
        result.perfect, result.great, result.good, result.bad,
        result.miss, result.fast, result.slow,
    )


class ResultCollectionStatus(str, Enum):
    INTERRUPTED = "title_interrupted"
    STABLE = "stable"
    ADVANCED = "advanced"
    TIMED_OUT = "timed_out"
    STOPPED = "stopped"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class ResultCollectionOutcome:
    status: ResultCollectionStatus
    result: LiveResult | None = None
    image: object | None = None
    elapsed_seconds: float = 0.0
    page_state: str = "unknown"
    reason: str | None = None


def _wait_until(deadline, stopping, *, clock, sleeper) -> bool:
    while clock() < deadline:
        if stopping():
            return False
        sleeper(min(.1, max(0.0, deadline - clock())))
    return not stopping()


def _dismiss_reward_popup(
    controller,
    image,
    *,
    before_input=lambda: None,
    templates=(REWARD_CONFIRM_TEMPLATE, REWARD_OK_TEMPLATE),
    threshold: float = REWARD_TEMPLATE_THRESHOLD,
) -> bool:
    """识别结果弹窗后只执行统一安全像素/BACK节拍。"""
    best_point = _template_click_point(
        image,
        templates,
        threshold,
        center_region=REWARD_POPUP_BUTTON_REGION,
    )
    if best_point is None:
        return False
    accelerated_back(
        controller,
        before_input=before_input,
        phase="reward-popup",
        log_prefix="RealtimeResult",
    )
    return True


def _template_click_point(
    image,
    template_paths,
    threshold: float,
    *,
    center_region: tuple[float, float, float, float] | None = None,
) -> tuple[int, int] | None:
    best_score = threshold
    best_point = None
    for template_path in template_paths:
        template = imread_unicode(template_path)
        if template is None:
            continue
        if (
            image.shape[0] < template.shape[0]
            or image.shape[1] < template.shape[1]
        ):
            continue
        matched = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
        search = matched
        offset_x = offset_y = 0
        if center_region is not None:
            image_height, image_width = image.shape[:2]
            template_height, template_width = template.shape[:2]
            min_x, min_y, max_x, max_y = center_region
            left = max(0, round(image_width * min_x - template_width / 2))
            top = max(0, round(image_height * min_y - template_height / 2))
            right = min(
                matched.shape[1],
                round(image_width * max_x - template_width / 2) + 1,
            )
            bottom = min(
                matched.shape[0],
                round(image_height * max_y - template_height / 2) + 1,
            )
            if right <= left or bottom <= top:
                continue
            search = matched[top:bottom, left:right]
            offset_x, offset_y = left, top
        _, score, _, location = cv2.minMaxLoc(search)
        if score > best_score:
            best_score = score
            height, width = template.shape[:2]
            best_point = (
                offset_x + location[0] + width // 2,
                offset_y + location[1] + height // 2,
            )
    return best_point


def _dismiss_quit_confirm(
    image,
    controller,
    *,
    stopping,
    before_input=lambda: None,
) -> bool:
    """主页“要退出游戏吗”确认框：点“取消”而非按返回键，避免来回切换。"""
    point = _template_click_point(
        image,
        (QUIT_CONFIRM_CANCEL_TEMPLATE,),
        0.9,
        center_region=QUIT_CONFIRM_CANCEL_REGION,
    )
    if point is None:
        return False
    if stopping():
        return True
    before_input()
    (controller() if callable(controller) else controller).post_click(*point).wait()
    return True


def _activity_points_confirm_point(
    image,
    template_path,
    threshold: float,
) -> tuple[int, int] | None:
    """Return the real confirm button after the activity page is identified.

    ``result_activity_points.png`` deliberately contains a distinctive page
    label.  Clicking the centre of that label does nothing; only use it as the
    recognition gate, then scale the known lower-right confirm position to the
    captured resolution.
    """
    marker = _template_click_point(image, (template_path,), threshold)
    if marker is None:
        return None
    height, width = image.shape[:2]
    return (
        round(width * ACTIVITY_POINTS_CONFIRM_X_RATIO),
        round(height * ACTIVITY_POINTS_CONFIRM_Y_RATIO),
    )


def _plausible_result(
    result: LiveResult,
    *,
    expected_notes: int | None,
    maximum_notes: int,
) -> tuple[bool, str | None]:
    if result.total <= 0:
        return False, "judgement total is zero"
    if result.total > maximum_notes:
        return False, f"judgement total {result.total} exceeds {maximum_notes}"
    if expected_notes is not None and result.total != expected_notes:
        return False, (
            f"judgement total {result.total} does not match chart "
            f"expected_notes {expected_notes}"
        )
    if result.confidence < 0.30:
        return False, f"result confidence {result.confidence:.3f} is too low"
    if result.fast < 0 or result.slow < 0 or result.fast + result.slow > result.total:
        return False, "FAST/SLOW counts are inconsistent with judgement total"
    return True, None


RESULT_JUDGEMENT_READ_TIMEOUT_SECONDS = 3.0


def _result_parser_for_run(run_mode, settings, params):
    # 正式局用已核验的 Profile，校准轮次用准备页核验过的设备尺寸。
    # 竞演沿用协力导航，但成绩面板与单人共用布局。
    environment = getattr(settings, "environment", None)
    resolution = getattr(environment, "resolution", params.get("calibration_resolution", LOGICAL_SIZE))
    parser_type = CooperativeResultParser if run_mode == "cooperative" else ResultParser
    return parser_type(high_resolution=tuple(resolution) != LOGICAL_SIZE)


def _read_stable_cooperative_judgements(
    controller, stopping, first_image, *, parser, expected_notes, maximum_notes,
    deadline, stability_interval_seconds, is_result_page, clock, sleeper,
) -> tuple[LiveResult | None, object]:
    """有界读取稳定协力数字，任何技术故障都只放弃统计，不打断结算。"""
    candidate = None
    candidate_at = 0.0
    image = first_image
    interval = max(0.05, float(stability_interval_seconds))
    read_deadline = min(deadline, clock() + RESULT_JUDGEMENT_READ_TIMEOUT_SECONDS)
    last_reason = "no judgement sample within read budget"

    def unreadable(reason):
        # 统计和诊断均为附加功能；只在最终放弃时汇总，日志异常不能阻断结算。
        if stopping():
            return None, image
        try:
            print(f"RealtimeResult cooperative_judgement_unreadable={reason}", flush=True)
        except Exception:
            pass
        return None, image

    while clock() < read_deadline:
        if stopping():
            return None, image
        now = clock()
        try:
            result = parser.parse(image)
            if expected_notes is not None and result.total != expected_notes:
                resolver = getattr(parser, "resolve_expected_total", None)
                if callable(resolver):
                    try:
                        result = resolver(image, expected_notes=expected_notes, fallback=result)
                    except ValueError:
                        # 与普通结算一致：恢复失败仍由原始读数给出严格校验原因。
                        pass
            plausible, validation_reason = _plausible_result(
                result, expected_notes=expected_notes, maximum_notes=maximum_notes,
            )
        except ValueError as exc:
            result, plausible = None, False
            validation_reason = f"parse failed: {exc}"
        except Exception as exc:
            return unreadable(f"parser error: {type(exc).__name__}: {exc}")
        if plausible:
            if (
                candidate is not None
                and now - candidate_at >= interval
                and _result_counts(result) == _result_counts(candidate)
            ):
                return result, image
            if candidate is None or _result_counts(result) != _result_counts(candidate):
                candidate, candidate_at = result, now
            last_reason = "judgement samples did not remain stable within read budget"
        else:
            candidate = None
            last_reason = validation_reason
        if not _wait_until(
            min(read_deadline, now + interval), stopping, clock=clock, sleeper=sleeper,
        ) or clock() >= read_deadline:
            return (None, image) if stopping() else unreadable(last_reason)
        if stopping():
            return None, image
        try:
            current_controller = controller() if callable(controller) else controller
            image = current_controller.post_screencap().wait().get()
            if stopping():
                return None, image
            if not is_result_page(image):
                return unreadable(f"result page left before stable judgements; last={last_reason}")
        except Exception as exc:
            return unreadable(f"capture/page check failed: {type(exc).__name__}: {exc}")
    return (None, image) if stopping() else unreadable(last_reason)


def _advance_result_rank_page(
    controller,
    image,
    *,
    before_input=lambda: None,
    template_path=RESULT_NEXT_TEMPLATE,
    threshold: float = RESULT_NEXT_TEMPLATE_THRESHOLD,
) -> bool:
    """识别排名页后执行统一安全像素/BACK节拍。"""
    template = imread_unicode(template_path)
    if template is None:
        return False
    matched = cv2.matchTemplate(image, template, cv2.TM_CCOEFF_NORMED)
    _, score, _, location = cv2.minMaxLoc(matched)
    if score < threshold:
        return False
    accelerated_back(
        controller,
        before_input=before_input,
        phase="rank-page",
        log_prefix="RealtimeResult",
    )
    return True


def collect_result(
    controller,
    stopping,
    *,
    parser: ResultParser | None = None,
    sleeper=time.sleep,
    clock=time.monotonic,
    before_input=lambda: None,
    timeout_seconds: float = 60.0,
    pggbm_read_timeout_seconds: float | None = None,
    slow_phase_seconds: float = 30.0,
    slow_interval_seconds: float = 1.5,
    medium_interval_seconds: float = 1.0,
    stability_interval_seconds: float = 1.0,
    reward_templates=(REWARD_CONFIRM_TEMPLATE, REWARD_OK_TEMPLATE),
    reward_threshold: float = REWARD_TEMPLATE_THRESHOLD,
    reward_dismiss_limit: int = REWARD_DISMISS_LIMIT,
    reward_click_delay_seconds: float = REWARD_CLICK_DELAY_SECONDS,
    result_next_template=RESULT_NEXT_TEMPLATE,
    result_next_threshold: float = RESULT_NEXT_TEMPLATE_THRESHOLD,
    result_next_click_limit: int = RESULT_NEXT_CLICK_LIMIT,
    result_next_click_delay_seconds: float = RESULT_NEXT_CLICK_DELAY_SECONDS,
    judgement_details_template=JUDGEMENT_DETAILS_TEMPLATE,
    judgement_details_threshold: float = JUDGEMENT_DETAILS_TEMPLATE_THRESHOLD,
    activity_points_template=ACTIVITY_POINTS_TEMPLATE,
    activity_points_threshold: float = ACTIVITY_POINTS_TEMPLATE_THRESHOLD,
    activity_points_click_delay_seconds: float = (
        ACTIVITY_POINTS_CLICK_DELAY_SECONDS
    ),
    activity_points_click_limit: int = ACTIVITY_POINTS_CLICK_LIMIT,
    achievement_close_template=ACHIEVEMENT_LIST_CLOSE_TEMPLATE,
    achievement_close_threshold: float = (
        ACHIEVEMENT_LIST_CLOSE_TEMPLATE_THRESHOLD
    ),
    achievement_close_click_delay_seconds: float = (
        ACHIEVEMENT_LIST_CLOSE_CLICK_DELAY_SECONDS
    ),
    achievement_close_click_limit: int = (
        ACHIEVEMENT_LIST_CLOSE_CLICK_LIMIT
    ),
    unknown_back_grace_seconds: float = 20.0,
    unknown_back_interval_seconds: float = 1.0,
    unknown_back_limit: int = 12,
    expected_notes: int | None = None,
    maximum_notes: int = 3000,
    cooperative_mode: bool = False,
    robust_navigation: bool = False,
    handle_intermediate=lambda _image: False,
) -> ResultCollectionOutcome:
    """Reach PGGBM, read single-live counts, and advance result pages.

    Production runs use the shared accelerated navigator for both single and
    cooperative lives.  It never needs to name intermediate score, reward, or
    loading pages; the safe click/Back loop continues until PGGBM is identified.
    The older page-specific path remains available only for focused parser and
    compatibility tests.
    """
    # 所有共用入口的身份已在开演前确认；结算只检查 PGGBM 页面和
    # 判定数字，不再识别歌曲标题、等级或难度来反判本局身份。
    parser = parser or (CooperativeResultParser() if cooperative_mode else ResultParser())
    started_at = clock()
    deadline = started_at + timeout_seconds
    candidate: LiveResult | None = None
    candidate_at = 0.0
    last_image = None
    dismissals = 0
    result_next_clicks = 0
    activity_points_clicks = 0
    achievement_close_clicks = 0
    unknown_back_presses = 0
    unknown_since: float | None = None
    page_state = "unknown"
    last_reason: str | None = None
    pending_image = None

    if robust_navigation or cooperative_mode:
        # Single and cooperative lives share the same result transition.  The
        # playfield/life-bar disappearance starts this loop, but does not prove
        # that the network-backed first score page has loaded.  Intermediate
        # pages are intentionally not classified: safe click -> recognise ->
        # Back -> safe click repeats until the fully loaded PGGBM marker wins.
        terminal_threshold = max(0.9, judgement_details_threshold)

        def identify_terminal(image) -> str | None:
            if judgement_details_template is None:
                return None
            marker = _template_click_point(
                image,
                (judgement_details_template,),
                terminal_threshold,
                center_region=JUDGEMENT_DETAILS_MARKER_REGION,
            )
            return "pggbm" if marker is not None else None

        navigation = navigate_result_pages(
            controller,
            stopping,
            identify_terminal,
            before_input=before_input,
            handle_intermediate=handle_intermediate,
            timeout_seconds=max(0.0, deadline - clock()),
            clock=clock,
            sleeper=sleeper,
            log_prefix="RealtimeResult",
        )
        last_image = navigation.image
        if navigation.status is ResultNavigationStatus.STOPPED:
            return ResultCollectionOutcome(
                ResultCollectionStatus.STOPPED,
                image=navigation.image,
                elapsed_seconds=clock() - started_at,
                page_state=navigation.page_state,
                reason=navigation.reason,
            )
        if navigation.status is ResultNavigationStatus.INTERRUPTED:
            return ResultCollectionOutcome(
                ResultCollectionStatus.INTERRUPTED, image=navigation.image,
                elapsed_seconds=clock() - started_at, page_state=navigation.page_state,
                reason="结算期间已返回标题页，停止推进并恢复登录",
            )
        if navigation.status is ResultNavigationStatus.TIMED_OUT:
            return ResultCollectionOutcome(
                ResultCollectionStatus.TIMED_OUT,
                image=navigation.image,
                elapsed_seconds=clock() - started_at,
                page_state="result-navigation",
                reason=navigation.reason,
            )
        pending_image = navigation.image
        if cooperative_mode:
            # 数字只在短预算内尝试；读不到时仍推进，不能重演已完成的演出。
            cooperative_result, cooperative_image = _read_stable_cooperative_judgements(
                controller, stopping, navigation.image, parser=parser,
                expected_notes=expected_notes, maximum_notes=maximum_notes,
                deadline=deadline, stability_interval_seconds=stability_interval_seconds,
                is_result_page=lambda image: identify_terminal(image) == "pggbm",
                clock=clock, sleeper=sleeper,
            )
            if stopping():
                return ResultCollectionOutcome(
                    ResultCollectionStatus.STOPPED, image=cooperative_image,
                    elapsed_seconds=clock() - started_at, page_state="pggbm",
                    reason="用户在协力结算读取期间停止任务",
                )
            if cooperative_result is not None:
                counts = " ".join(
                    f"{name}={getattr(cooperative_result, name)}"
                    for name in ("perfect", "great", "good", "bad", "miss", "fast", "slow", "total")
                )
                print(f"RealtimeProfilePlay cooperative_judgements {counts} status=stable", flush=True)
            else:
                print("RealtimeProfilePlay cooperative_judgements=unreadable", flush=True)
            # 保留协力统一节拍，由外层继续推进至最终房间或主页。
            accelerated_back(
                controller,
                before_input=before_input,
                phase="pggbm",
                log_prefix="RealtimeResult",
            )
            return ResultCollectionOutcome(
                ResultCollectionStatus.ADVANCED,
                result=cooperative_result,
                image=cooperative_image,
                elapsed_seconds=clock() - started_at,
                page_state="pggbm",
                reason=(
                    "协力结算已循环推进至PGGBM并完成返回操作；"
                    f"中间返回{navigation.back_attempts}次"
                ),
            )
        if pggbm_read_timeout_seconds is not None:
            # 页面已确认，读分失稳不能占满等待结算页出现的预算。
            deadline = min(deadline, clock() + pggbm_read_timeout_seconds)
            last_reason = "PGGBM 已识别，判定数字未在读取时限内稳定"

    def post_result_back() -> None:
        accelerated_back(
            controller,
            before_input=before_input,
            phase="compatibility-result",
            log_prefix="RealtimeResult",
        )

    while clock() < deadline:
        if stopping():
            return ResultCollectionOutcome(
                ResultCollectionStatus.STOPPED,
                elapsed_seconds=clock() - started_at,
                page_state=page_state,
                reason="user stopped result collection",
            )
        if pending_image is not None:
            image = pending_image
            pending_image = None
        else:
            image = (controller() if callable(controller) else controller).post_screencap().wait().get()
        last_image = image
        now = clock()
        interruption = identify_result_title_screen(image)
        if interruption is not None:
            return ResultCollectionOutcome(
                ResultCollectionStatus.STOPPED if stopping() else ResultCollectionStatus.INTERRUPTED,
                image=image, elapsed_seconds=now - started_at, page_state=interruption,
                reason="结算期间已返回标题页，停止推进并恢复登录",
            )
        if _dismiss_quit_confirm(
            image,
            controller,
            stopping=stopping,
            before_input=before_input,
        ):
            page_state = "quit-confirm"
            candidate = None
            print("RealtimeResult state=quit-confirm action=cancel", flush=True)
            if not _wait_until(
                min(deadline, now + medium_interval_seconds),
                stopping,
                clock=clock,
                sleeper=sleeper,
            ):
                return ResultCollectionOutcome(
                    ResultCollectionStatus.STOPPED,
                    elapsed_seconds=clock() - started_at,
                    page_state=page_state,
                    reason="user stopped result collection",
                )
            continue
        details_marker_visible = (
            judgement_details_template is not None
            and _template_click_point(
                image,
                (judgement_details_template,),
                judgement_details_threshold,
                center_region=JUDGEMENT_DETAILS_MARKER_REGION,
            ) is not None
        )

        achievement_close_point = (
            _template_click_point(
                image,
                (achievement_close_template,),
                achievement_close_threshold,
                center_region=ACHIEVEMENT_LIST_CLOSE_REGION,
            )
            if (
                achievement_close_template is not None
                and not details_marker_visible
            ) else None
        )
        if achievement_close_point is not None:
            if achievement_close_clicks >= achievement_close_click_limit:
                return ResultCollectionOutcome(
                    ResultCollectionStatus.BLOCKED,
                    image=image,
                    elapsed_seconds=now - started_at,
                    page_state="achievement-list",
                    reason=(
                        "已识别达成报酬一览，但"
                        f"{achievement_close_clicks}次返回后页面仍未消失"
                    ),
                )
            post_result_back()
            achievement_close_clicks += 1
            unknown_since = None
            page_state = "achievement-list"
            candidate = None
            print(
                "RealtimeResult state=achievement-list action=back"
                + f" attempt={achievement_close_clicks}",
                flush=True,
            )
            if not _wait_until(
                min(deadline, now + achievement_close_click_delay_seconds),
                stopping,
                clock=clock,
                sleeper=sleeper,
            ):
                return ResultCollectionOutcome(
                    ResultCollectionStatus.STOPPED,
                    elapsed_seconds=clock() - started_at,
                    page_state=page_state,
                    reason="user stopped result collection",
                )
            continue

        reward_point = (
            _template_click_point(
                image,
                reward_templates,
                reward_threshold,
                center_region=REWARD_POPUP_BUTTON_REGION,
            )
            if not details_marker_visible else None
        )
        if reward_point is not None:
            if dismissals >= reward_dismiss_limit:
                return ResultCollectionOutcome(
                    ResultCollectionStatus.BLOCKED,
                    image=image,
                    elapsed_seconds=now - started_at,
                    page_state="reward-popup",
                    reason=(
                        "recognised reward popup did not disappear after "
                        f"{dismissals} Back attempts"
                    ),
                )
            # Daily-first-live and seven-day streak rewards can appear as two
            # consecutive popups with the same dedicated confirm/OK marker.
            # Dismiss each recognised popup, with a strict sequence limit that
            # also bounds retries if the emulator drops an input.
            post_result_back()
            dismissals += 1
            unknown_since = None
            print(
                "RealtimeResult state=reward-popup action=back"
                + f" attempt={dismissals}",
                flush=True,
            )
            page_state = "reward-popup"
            candidate = None
            if not _wait_until(
                min(deadline, now + reward_click_delay_seconds),
                stopping,
                clock=clock,
                sleeper=sleeper,
            ):
                return ResultCollectionOutcome(
                    ResultCollectionStatus.STOPPED,
                    elapsed_seconds=clock() - started_at,
                    page_state=page_state,
                    reason="user stopped result collection",
                )
            continue

        activity_points_point = (
            _activity_points_confirm_point(
                image, activity_points_template, activity_points_threshold,
            )
            if (
                activity_points_template is not None
                and not details_marker_visible
            )
            else None
        )
        if activity_points_point is not None:
            # A normal, boost-consuming live can insert the event points page
            # before the score/judgement page.  Calibration rehearsals often
            # skip it, which previously made the formal round look as if its
            # judgement details had already been lost.  Advance only after the
            # dedicated page marker matches.  Some emulator frames accept the
            # first Back job but do not deliver it to the game; retry the same
            # safe shortcut once, then fail closed if the marker persists.
            if activity_points_clicks >= activity_points_click_limit:
                return ResultCollectionOutcome(
                    ResultCollectionStatus.BLOCKED,
                    image=image,
                    elapsed_seconds=now - started_at,
                    page_state="activity-points",
                    reason=(
                        "已识别活动点数页，但"
                        f"{activity_points_clicks}次返回推进后页面仍未消失"
                    ),
                )
            post_result_back()
            activity_points_clicks += 1
            unknown_since = None
            page_state = "activity-points"
            candidate = None
            print(
                "RealtimeResult state=activity-points action=back"
                + f" attempt={activity_points_clicks}",
                flush=True,
            )
            if not _wait_until(
                min(deadline, now + activity_points_click_delay_seconds),
                stopping,
                clock=clock,
                sleeper=sleeper,
            ):
                return ResultCollectionOutcome(
                    ResultCollectionStatus.STOPPED,
                    elapsed_seconds=clock() - started_at,
                    page_state=page_state,
                    reason="user stopped result collection",
                )
            continue

        rank_point = (
            _template_click_point(
                image, (result_next_template,), result_next_threshold,
            )
            if not details_marker_visible and not cooperative_mode else None
        )
        if rank_point is not None:
            if result_next_clicks >= result_next_click_limit:
                return ResultCollectionOutcome(
                    ResultCollectionStatus.BLOCKED,
                    image=image,
                    elapsed_seconds=now - started_at,
                    page_state="rank-page",
                    reason=(
                        "已识别排名结算页，但"
                        f"{result_next_clicks}次返回推进后页面仍未消失"
                    ),
                )
            post_result_back()
            result_next_clicks += 1
            unknown_since = None
            page_state = "rank-page"
            candidate = None
            print(
                "RealtimeResult state=rank-page action=back"
                + f" attempt={result_next_clicks}",
                flush=True,
            )
            if not _wait_until(
                min(deadline, now + result_next_click_delay_seconds),
                stopping,
                clock=clock,
                sleeper=sleeper,
            ):
                return ResultCollectionOutcome(
                    ResultCollectionStatus.STOPPED,
                    elapsed_seconds=clock() - started_at,
                    page_state=page_state,
                    reason="user stopped result collection",
                )
            continue

        details_visible = (
            judgement_details_template is None
            or details_marker_visible
        )
        if not details_visible:
            # Fixed digit ROIs overlap unrelated score/rank-page elements.
            # Never invoke the parser until the dedicated judgement-page
            # identity marker is visible.  The game can spend roughly five
            # seconds animating the PGGBM counts after the score page appears,
            # and the preceding result transition starts even earlier.  Treat
            # that marker-less interval as loading before attempting recovery.
            candidate = None
            if unknown_since is None:
                unknown_since = now
                print(
                    "RealtimeResult state=result-loading action=wait"
                    + f" grace_seconds={unknown_back_grace_seconds:.1f}",
                    flush=True,
                )
            if now - unknown_since >= unknown_back_grace_seconds:
                page_state = "unknown"
                if unknown_back_presses >= unknown_back_limit:
                    return ResultCollectionOutcome(
                        ResultCollectionStatus.BLOCKED,
                        image=image,
                        elapsed_seconds=now - started_at,
                        page_state=page_state,
                        reason=(
                            "结算后未知页面在"
                            f"{unknown_back_presses}次返回后仍未消失"
                        ),
                    )
                post_result_back()
                unknown_back_presses += 1
                print(
                    "RealtimeResult state=unknown action=back"
                    + f" attempt={unknown_back_presses}",
                    flush=True,
                )
                interval = unknown_back_interval_seconds
            else:
                page_state = "result-loading"
                interval = min(
                    slow_interval_seconds,
                    medium_interval_seconds,
                )
            if not _wait_until(
                min(deadline, now + interval),
                stopping,
                clock=clock,
                sleeper=sleeper,
            ):
                return ResultCollectionOutcome(
                    ResultCollectionStatus.STOPPED,
                    elapsed_seconds=clock() - started_at,
                    page_state=page_state,
                    reason="user stopped result collection",
                )
            continue

        unknown_since = None

        try:
            result = parser.parse(image)
        except ValueError:
            result = None

        if result is not None:
            if expected_notes is not None and result.total != expected_notes:
                resolver = getattr(parser, "resolve_expected_total", None)
                if callable(resolver):
                    try:
                        result = resolver(
                            image,
                            expected_notes=expected_notes,
                            fallback=result,
                        )
                    except ValueError:
                        # Preserve the original parse so the normal plausibility
                        # path reports a precise expected-total mismatch.
                        pass
            plausible, validation_reason = _plausible_result(
                result,
                expected_notes=expected_notes,
                maximum_notes=maximum_notes,
            )
            if not plausible:
                candidate = None
                page_state = "judgement-details-invalid"
                last_reason = validation_reason
                if not _wait_until(
                    min(deadline, now + stability_interval_seconds),
                    stopping,
                    clock=clock,
                    sleeper=sleeper,
                ):
                    return ResultCollectionOutcome(
                        ResultCollectionStatus.STOPPED,
                        elapsed_seconds=clock() - started_at,
                        page_state=page_state,
                        reason="user stopped result collection",
                    )
                continue
            page_state = "judgement-details"
            if (
                candidate is not None
                and now - candidate_at >= stability_interval_seconds
                and _result_counts(result) == _result_counts(candidate)
            ):
                if robust_navigation:
                    accelerated_back(
                        controller,
                        before_input=before_input,
                        phase="pggbm-stable",
                        log_prefix="RealtimeResult",
                    )
                return ResultCollectionOutcome(
                    ResultCollectionStatus.STABLE,
                    result=result,
                    image=image,
                    elapsed_seconds=now - started_at,
                    page_state=page_state,
                )
            if candidate is None or _result_counts(result) != _result_counts(candidate):
                candidate = result
                candidate_at = now
            if not _wait_until(
                min(deadline, now + stability_interval_seconds),
                stopping,
                clock=clock,
                sleeper=sleeper,
            ):
                return ResultCollectionOutcome(
                    ResultCollectionStatus.STOPPED,
                    elapsed_seconds=clock() - started_at,
                    page_state=page_state,
                    reason="user stopped result collection",
                )
            continue
        candidate = None
        page_state = "judgement-details-invalid" if details_marker_visible else "unknown"
        interval = min(slow_interval_seconds, medium_interval_seconds)
        if not _wait_until(
            min(deadline, now + interval),
            stopping,
            clock=clock,
            sleeper=sleeper,
        ):
            return ResultCollectionOutcome(
                ResultCollectionStatus.STOPPED,
                elapsed_seconds=clock() - started_at,
                page_state=page_state,
                reason="user stopped result collection",
            )

    return ResultCollectionOutcome(
        ResultCollectionStatus.TIMED_OUT,
        image=last_image,
        elapsed_seconds=clock() - started_at,
        page_state=page_state,
        reason=last_reason or "result page was not recognised before timeout",
    )


def resolve_profile_for_settings_gate(
    context: Context,
    params: dict,
    *,
    controller=None,
):
    controller = controller or context.tasker.controller
    store = RealtimeProfileStore(PROJECT_ROOT / "profiles")
    source = controller() if callable(controller) else controller
    image = source.post_screencap().wait().get()
    if context.tasker.stopping:
        raise InterruptedError("用户已停止任务")
    options = store.runtime_options()
    resolution, dpi = display_metrics(
        source, frame_resolution(image), options, int(params.get("dpi", 240)),
    )
    signature = EnvironmentSignature(
        resolution, dpi,
        int(params.get("game_fps", 60)),
        str(params.get("render_quality", "standard")),
        1.0,
        engine=engine_from_native_flag(
            options.get("native_realtime_enabled", False)
        ),
    )
    return store.resolve_latest_for_environment(
        difficulty=str(params.get("difficulty", "Easy")),
        current_signature=signature,
    )


def resolve_profile(context: Context, params: dict, *, controller=None):
    controller = controller or context.tasker.controller
    difficulty = str(params.get("difficulty", "Easy"))
    verified = verified_settings(difficulty)
    if bool(params.get("settings_gate_required", False)) and verified is None:
        raise RuntimeError("本次开演前尚未实际验证游戏流速")
    note_speed = (
        verified.actual_note_speed
        if verified is not None
        else float(params.get("note_speed", 2.0))
    )
    store = RealtimeProfileStore(PROJECT_ROOT / "profiles")
    source = controller() if callable(controller) else controller
    image = source.post_screencap().wait().get()
    if context.tasker.stopping:
        raise InterruptedError("用户已停止任务")
    options = store.runtime_options()
    resolution, dpi = display_metrics(
        source, frame_resolution(image), options, int(params.get("dpi", 240)),
    )
    signature = EnvironmentSignature(
        resolution, dpi,
        int(params.get("game_fps", 60)),
        str(params.get("render_quality", "standard")),
        note_speed,
        engine=engine_from_native_flag(
            options.get("native_realtime_enabled", False)
        ),
    )
    if verified is not None and verified.profile:
        return store.resolve(
            verified.profile,
            difficulty=difficulty,
            current_signature=signature,
        )
    return store.resolve_latest(
        difficulty=difficulty,
        current_signature=signature,
    )


@AgentServer.custom_action("RealtimeProfileCheck")
class RealtimeProfileCheck(CustomAction):
    """Refuse to start a live before its accepted Profile is available."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params: dict = {}
        try:
            if context.tasker.stopping:
                return True
            params = json.loads(argv.custom_action_param or "{}")
            settings = resolve_profile_for_settings_gate(context, params)
            print(
                "RealtimeProfileCheck "
                f"profile={settings.profile_path.name} "
                f"expected_speed={settings.note_speed:.2f}",
                flush=True,
            )
            return True
        except Exception as exc:
            if context.tasker.stopping:
                print("RealtimeProfileCheck stopped=true", flush=True)
                return True
            reason = f"{type(exc).__name__}: {exc}"
            record_failure_reason(reason)
            try:
                write_preflight_terminal_result(
                    output_dir=PROJECT_ROOT / "screencap",
                    params=params,
                    terminal_stage="profile_check",
                    reason=reason,
                )
            except Exception as artifact_error:
                print(
                    "RealtimeProfileCheck artifact_failed="
                    f"{type(artifact_error).__name__}: {artifact_error}",
                    flush=True,
                )
                safe_traceback()
            safe_traceback()
            print(f"RealtimeProfileCheck failed={type(exc).__name__}: {exc}", flush=True)
            return False


def _recover_completed_result(context, *, title_return=False):
    try:
        from ..common_recover import CompletedLiveRecover
    except ImportError:
        from common_recover import CompletedLiveRecover
    from types import SimpleNamespace

    params = {
        "home_node": "AutoLiveHomeMarker",
        "back_only": not title_return,
        "back_acceleration_click_point": [1279, 719],
        "modal_cancel_nodes": ["QuitConfirmCancel"],
        "back_only_click_nodes": list((
            "AutoLiveStorySkipConfirmLarge", "AutoLiveStorySkipConfirm",
            "AutoLiveStorySkip", "AutoLiveStoryMenu",
        )),
        "escape_interval_ms": 500,
        "escape_timeout_ms": 60000,
        "restart_limit": 1,
    }
    if title_return:
        # 标题页已脱离结算，交回通用登录流程，下载确认优先于通用取消。
        params.update(
            login_start_node="AutoLiveLoginScreenMarker", login_start_target=[640, 635],
            login_marker_priority_attempts=3, escape_interval_ms=1500,
            escape_after_login_start=True, result_title_guard=True,
            click_nodes=["AutoLiveLoginTap", "AutoLiveLoginNext", "AutoLiveCommonClose",
                         *params["back_only_click_nodes"]],
        )
    return CompletedLiveRecover().run(context, SimpleNamespace(custom_action_param=json.dumps(params)))


def _continue_after_completed_play(method):
    """本局完成凭据只存在于当前调用，避免跨局或并发复用成功状态。"""
    @wraps(method)
    def guarded(self, context, argv):
        completed = False

        def confirm_completed():
            nonlocal completed
            completed = True
            update_live_run(play_completed=True)

        try:
            return method(self, context, argv, confirm_completed=confirm_completed)
        except Exception as exc:
            if context.tasker.stopping:
                return True
            if not completed:
                raise
            # 数字、截图、报告及 Profile 回写都不能否决已经完成的演出。
            safe_traceback()
            print(
                "[任务][实时演奏][结算][WARNING] 已确认演出结束，"
                f"后处理异常不终止任务：{type(exc).__name__}: {exc}",
                flush=True,
            )
            params = json.loads(argv.custom_action_param or "{}")
            if params.get("run_mode") not in ("cooperative", "versus") and not params.get("defer_result_collection"):
                try:
                    _recover_completed_result(context)
                except Exception as recovery_error:
                    print(f"RealtimeProfilePlay recovery_warning={recovery_error}", flush=True)
            return True
    return guarded


@AgentServer.custom_action("RealtimeProfilePlay")
class RealtimeProfilePlay(CustomAction):
    """Run a bounded rehearsal using only a matching accepted local profile."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        # MaaFramework 的 ctypes 回调必须得到布尔结果，不能让 Python 异常越过边界。
        return self._run_guarded(context, argv, propagate_startup_failure=False)

    def run_for_flow(self, context: Context, argv: CustomAction.RunArg) -> bool:
        # 仅供协力和竞演的 Python 外层调用，让类型化启动失败进入本局恢复策略。
        return self._run_guarded(context, argv, propagate_startup_failure=True)

    def _run_guarded(self, context, argv, *, propagate_startup_failure: bool) -> bool:
        try:
            if getattr(self, "task_opening_state", None) is None:
                try:
                    self.task_opening_state = current_task_opening_state(argv)
                except Exception as opening_error:
                    self.task_opening_state = None
                    print(f"RealtimeProfilePlay task_opening_warning={type(opening_error).__name__}: {opening_error}", flush=True)
            success = self._run(context, argv)
            opening_state = getattr(self, "task_opening_state", None)
            if opening_state is not None and (not success or context.tasker.stopping):
                opening_state.reset("stopped" if context.tasker.stopping else "play-failed")
            return success
        except Exception as exc:
            opening_state = getattr(self, "task_opening_state", None)
            if opening_state is not None:
                opening_state.reset("stopped" if context.tasker.stopping else "play-failed")
            if context.tasker.stopping:
                return True
            if propagate_startup_failure and isinstance(exc, FinalCoverStartupFailure):
                raise
            record_failure_reason(f"{type(exc).__name__}: {exc}")
            safe_traceback()
            print(f"RealtimeProfilePlay failed={type(exc).__name__}: {exc}", flush=True)
            return False
        finally:
            # Maa 注册的 Action 可跨任务复用；拥有者始终留在外层任务，Action 不留旧引用。
            self.task_opening_state = None

    @_continue_after_completed_play
    def _run(self, context: Context, argv: CustomAction.RunArg, *, confirm_completed) -> bool:
        params = json.loads(argv.custom_action_param or "{}")
        if context.tasker.stopping:
            return True
        if current_live_run() is not None:
            update_live_run(play_completed=False)
        verified = None
        settings = None
        recorder = None
        diagnostics = OptionalDiagnostics(lambda: context.tasker.stopping)
        try:
            controller = context.tasker.controller
            require_profile = bool(params.get("require_profile", True))
            requested_difficulty = str(params.get("difficulty", "Easy"))
            difficulty = effective_difficulty_for_current_run(
                requested_difficulty
            )
            if difficulty != requested_difficulty:
                params = dict(params)
                params["difficulty"] = difficulty
                print(
                    "RealtimeProfilePlay difficulty_fallback=true "
                    f"requested={requested_difficulty} "
                    f"effective={difficulty}",
                    flush=True,
                )
            special_requires_chart = difficulty.casefold() == "special"
            ignore_note_speed = bool(params.get("ignore_note_speed", False))
            verified = (
                None if ignore_note_speed else verified_settings(difficulty)
            )
            if (
                bool(params.get("settings_gate_required", False))
                and verified is None
            ):
                raise RuntimeError("本次开演前尚未实际验证游戏流速")
            settings = (
                (
                    resolve_profile_for_settings_gate(
                        context, params, controller=controller,
                    )
                    if ignore_note_speed
                    else resolve_profile(context, params, controller=controller)
                )
                if require_profile else None
            )
            if context.tasker.stopping:
                return True
            target_fps = (
                settings.target_fps
                if settings else int(params.get("target_fps", 60))
            )
            timing_offset_ms = (
                settings.timing_offset_ms
                if settings else int(params.get("timing_offset_ms", 0))
            )
            runtime_options = RealtimeProfileStore(
                PROJECT_ROOT / "profiles"
            ).runtime_options()
            if "calibration_resolution" in params:
                # DPI 已在准备页复核，黑场前只读已有设备尺寸，不额外发起 shell 请求。
                if device_resolution(controller, runtime_options) != tuple(params["calibration_resolution"]):
                    raise ValueError("校准开演前分辨率已改变，请重新校准")
            snapshot_run = current_live_run()
            if snapshot_run is not None and snapshot_run.prepared_for_play:
                runtime_options = frozen_native_runtime_options(snapshot_run, runtime_options)
            cooperative_member_loading_guard_enabled = params.get(
                "cooperative_member_loading_guard_enabled",
                params.get(
                    "versus_member_loading_guard_enabled",
                    runtime_options.get("cooperative_member_loading_guard_enabled", True),
                ),
            )
            if not isinstance(cooperative_member_loading_guard_enabled, bool):
                raise ValueError("cooperative_member_loading_guard_enabled 必须是布尔值")
            if params.get("run_mode") in ("cooperative", "versus"):
                print(
                    "RealtimeProfilePlay cooperative_member_loading_guard_enabled="
                    f"{cooperative_member_loading_guard_enabled} source=task_snapshot",
                    flush=True,
                )
            chart_prediction_enabled = (
                bool(runtime_options.get("chart_prediction_enabled", False))
            )
            chart_predict_presses = bool(
                runtime_options.get("chart_predict_presses", False)
            )
            native_requested = bool(
                runtime_options.get("native_realtime_enabled", False)
            )
            preparation_title_pending_final_cover = bool(
                getattr(
                    current_live_run(),
                    "preparation_title_pending_final_cover",
                    False,
                )
            )
            preparation_identity_pending_final_cover = bool(
                getattr(
                    current_live_run(),
                    "preparation_identity_pending_final_cover",
                    False,
                )
            )
            preparation_final_cover_required = (
                preparation_title_pending_final_cover
                or preparation_identity_pending_final_cover
            )
            final_cover_required = bool(
                params.get(
                    "confirm_final_cover",
                    params.get("settings_gate_required", False),
                )
            ) or preparation_final_cover_required
            ordered_startup = os.environ.get("MAABANGDREAM_ORDERED_STARTUP", "0") == "1"
            preflight_image = None
            native_prearm_deferred = bool(
                native_requested
                and final_cover_required
                and (
                    params.get("native_prearm_deferred", False)
                    or preparation_final_cover_required
                )
            )
            chart_timeline = None
            selected_chart = None
            if (
                chart_prediction_enabled
                or native_requested
                or final_cover_required
                or special_requires_chart
            ):
                live_run = current_live_run()
                try:
                    resolution = resolve_local_chart_for_run(
                        live_run,
                        difficulty,
                    )
                except Exception as exc:
                    if native_requested:
                        discard_prearmed_backend(
                            "profile-chart-resolution-failed"
                        )
                    if native_requested or final_cover_required:
                        raise RuntimeError(
                            "开演前本地谱面解析失败："
                            f"{type(exc).__name__}: {exc}"
                        ) from exc
                    if not isinstance(
                        exc,
                        (OSError, ValueError, KeyError, TypeError),
                    ):
                        raise
                    chart_prediction_enabled = False
                    print(
                        "RealtimeProfilePlay chart_prediction=off "
                        f"reason=local chart repository invalid: {exc}",
                        flush=True,
                    )
                else:
                    chart_reason = resolution.reason
                    if resolution.selection is not None:
                        selected_chart = resolution.selection
                        chart_timeline = selected_chart.timeline
                        if special_requires_chart:
                            # 纯视觉检测无法可靠判断 Directional 的左右方向；
                            # Special 即使走 Legacy，也必须启用可信谱面的语义恢复。
                            chart_prediction_enabled = True
                        if chart_prediction_enabled:
                            print(
                                "RealtimeProfilePlay chart_prediction=on "
                                "bestdori_song_id="
                                f"{selected_chart.bestdori_song_id} "
                                f"difficulty={selected_chart.difficulty} "
                                f"song={live_run.song_id}",
                                flush=True,
                            )
                        elif native_requested:
                            print(
                                "RealtimeProfilePlay native_chart=resolved "
                                f"chart={selected_chart.path}",
                                flush=True,
                            )
                    elif special_requires_chart and not final_cover_required:
                        if native_requested:
                            discard_prearmed_backend(
                                "special-chart-resolution-missing"
                            )
                        raise RuntimeError(
                            "Special 必须使用可信本地谱面，禁止按视觉回退演奏："
                            f"{chart_reason}"
                        )
                    elif native_requested and not native_prearm_deferred:
                        discard_prearmed_backend(
                            "profile-chart-resolution-missing"
                        )
                        # 没有可信本地谱面（如 Easy/Normal 未收录）时整局
                        # 回退 Legacy 视觉演奏；不得中途再切回 Native。
                        native_requested = False
                        chart_prediction_enabled = False
                        chart_predict_presses = False
                        print(
                            "RealtimeProfilePlay native_disabled="
                            "legacy-fallback "
                            f"reason={chart_reason}",
                            flush=True,
                        )
                    elif final_cover_required:
                        print(
                            "RealtimeProfilePlay chart_resolution=deferred "
                            f"reason={chart_reason}",
                            flush=True,
                        )
                    else:
                        chart_prediction_enabled = False
                        print(
                            "RealtimeProfilePlay chart_prediction=off "
                            f"reason={chart_reason}",
                            flush=True,
                        )
            is_rehearsal, continue_after_depleted = resolve_life_policy(params)
            numeric_life_monitor_enabled = resolve_life_monitor_enabled(params)
            # 联机“跳车”必须保留数值生命监视，让引擎在生命归零帧
            # 发出一次性跳车信号。
            disconnect_jump_request = bool(
                params.get("life_depleted_jump_request", False)
            )
            numeric_life_monitor_enabled = (
                numeric_life_monitor_enabled or disconnect_jump_request
            )
            debug_recording = bool(
                params.get("debug_recording", False) or debug_recording_enabled(argv)
            )
            opening_recording = params.get("opening_recording", False) is True or opening_recording_enabled(argv)
            adaptive_diagnostics = params.get("adaptive_diagnostics", False) is True or adaptive_diagnostics_enabled(argv)
            diagnostic_trace = bool(
                opening_recording or debug_recording
                or params.get(
                    "diagnostic_trace",
                    diagnostic_trace_enabled(),
                )
            )
            run_mode = _run_mode(params, is_rehearsal=is_rehearsal)
            expected_note_speed = (
                verified.expected_note_speed
                if verified is not None
                else float(
                    getattr(
                        settings,
                        "note_speed",
                        params.get("note_speed", 2.0),
                    )
                )
            )
            actual_note_speed = (
                verified.actual_note_speed if verified is not None else None
            )
            live_run = current_live_run()
            if (
                live_run is None
                or not live_run.prepared_for_play
            ):
                live_run = reset_live_run(
                    mode=run_mode,
                    difficulty=difficulty,
                )
            else:
                live_run = update_live_run(prepared_for_play=False)
            if not final_cover_required and selected_chart is not None:
                live_run = update_live_run(**catalog_record_fields(selected_chart))
            live_run = update_live_run(
                mode=run_mode,
                difficulty=difficulty,
                profile_name=(settings.profile_path.name if settings else None),
                expected_note_speed=expected_note_speed,
                actual_note_speed=actual_note_speed,
                debug_recording=debug_recording,
                recording_path=None,
            )
            runtime_options = frozen_native_runtime_options(live_run, runtime_options)
            live_run = current_live_run()
            if debug_recording:
                recorder = _create_debug_recorder(
                    PROJECT_ROOT / "debug" / "recordings",
                    session_kind=_recording_kind(run_mode),
                )
            elif opening_recording:
                try:
                    recorder = _create_debug_recorder(
                        PROJECT_ROOT / "debug" / "recordings",
                        opening_seconds=20.0, session_kind=_recording_kind(run_mode),
                        compact_on_success=adaptive_diagnostics,
                        normal_completion_gate=lambda: (
                            not native_requested or not _native_execution_gate_failures(
                                dict(native_backend.report())
                            )
                        ),
                    )
                except Exception as exc:
                    print(f"OpeningRecorder create_warning={exc}",flush=True)
            elif diagnostic_trace:
                recorder = _create_debug_recorder(
                    PROJECT_ROOT / "debug" / "recordings",
                    video_enabled=False,
                    session_kind=_recording_kind(run_mode),
                )
            with diagnostics.guard("profile-recorder-init") as diagnostic_enabled:
                if diagnostic_enabled:
                    if recorder is not None:
                        live_run = update_live_run(
                            recording_path=_relative_artifact_path(recorder.output_dir),
                        )
                        try:
                            recorder.set_session_metadata(live_run.to_mapping())
                        except Exception as exc:
                            print(f"RealtimeDiagnostics metadata_warning={exc}",flush=True)
                        append_lifecycle_event(
                            recorder.output_dir,
                            "preflight",
                            "ready",
                            details={
                                "song_id": live_run.song_id,
                                "song_id_method": live_run.song_id_method,
                                "song_level": live_run.song_level,
                                "song_title": live_run.song_title,
                                "profile_name": live_run.profile_name,
                                "expected_note_speed": live_run.expected_note_speed,
                                "actual_note_speed": live_run.actual_note_speed,
                            },
                        )
                        try:
                            if opening_recording:
                                for observed_image, captured_at, phase, metadata in live_run.opening_observed_frames:
                                    recorder.record_phase(observed_image, captured_at, phase, frame_metadata=metadata)
                                update_live_run(opening_observed_frames=())
                            if live_run.preparation_identity_image is not None:
                                _recorder_checkpoint(
                                    recorder, live_run.preparation_identity_image,
                                    "preparation-identity", "confirmed",
                                    details={"title": live_run.song_title, "level": live_run.song_level},
                                )
                            if context.tasker.stopping:
                                raise InterruptedError("用户已停止任务")
                            controller = context.tasker.controller
                            preflight_image = controller.post_screencap().wait().get()
                            preflight_captured_at = time.monotonic()
                            if opening_recording:
                                recorder.record_phase(preflight_image, preflight_captured_at, "preflight-ready",
                                    frame_metadata={"source": "existing-preflight-capture", "timestamp_kind": "capture-completed-upper-bound"})
                            _recorder_checkpoint(
                                recorder,
                                preflight_image,
                                "preflight",
                                "ready",
                                details={
                                    "song_id": live_run.song_id,
                                    "difficulty": live_run.difficulty,
                                },
                            )
                        except InterruptedError:
                            raise
                        except Exception as checkpoint_error:
                            append_lifecycle_event(
                                recorder.output_dir,
                                "preflight",
                                "checkpoint-error",
                                details={
                                    "reason": (
                                        f"{type(checkpoint_error).__name__}: "
                                        f"{checkpoint_error}"
                                    ),
                                },
                            )
                        print(
                            "RealtimeProfilePlay diagnostics="
                            f"{recorder.output_dir} "
                            f"mode={getattr(recorder, 'recording_mode', 'opening-screenshots+trace' if opening_recording else 'video' if debug_recording else 'trace-only')}",
                            flush=True,
                        )
            if final_cover_required:
                # 协力准备页的歌曲身份可能受随机选曲和网络阶段影响，最终封面
                # 必须独立解析谱面，不能被早先的候选结果锁死。
                startup_cover_resolution = (
                    live_run.startup_final_cover_resolution
                    if isinstance(
                        live_run.startup_final_cover_resolution,
                        FinalCoverResolution,
                    )
                    else None
                )
                startup_cover_image = (
                    live_run.startup_final_cover_image
                    if startup_cover_resolution is not None
                    else None
                )
                require_final_cover_title = bool(
                    params.get("require_final_cover_title", False)
                    or preparation_title_pending_final_cover
                    or preparation_identity_pending_final_cover
                )
                cover_selection = (
                    None
                    if (
                        live_run.mode in ("cooperative", "versus")
                        or require_final_cover_title
                        or preparation_identity_pending_final_cover
                    )
                    else selected_chart
                )
                cover_checkpoint_stages = set()

                def observe_final_cover(image, timestamp, diagnostic) -> None:
                    with diagnostics.guard("final-cover-observer") as diagnostic_enabled:
                        if diagnostic_enabled:
                            assert recorder is not None
                            record_phase = getattr(recorder, "record_phase", None)
                            if callable(record_phase):
                                record_phase(
                                    image,
                                    timestamp,
                                    "final-cover",
                                    diagnostics=[diagnostic],
                                )
                            stage = diagnostic["status"]
                            if stage not in cover_checkpoint_stages:
                                _recorder_checkpoint(
                                    recorder,
                                    image,
                                    "final-cover",
                                    stage,
                                    details=diagnostic,
                                )
                                cover_checkpoint_stages.add(stage)

                cover_outcome = wait_for_final_cover(
                    controller,
                    live_run,
                    cover_selection,
                    difficulty,
                    lambda: context.tasker.stopping,
                    repository=(
                        LocalChartRepository(
                            PROJECT_ROOT / "resource" / "charts"
                        )
                        if cover_selection is None else None
                    ),
                    timeout_seconds=float(
                        params.get("final_cover_timeout_seconds", 60.0)
                    ),
                    observer=(
                        observe_final_cover if recorder is not None else None
                    ),
                    fallback_selection_available=selected_chart is not None,
                    require_black_transition=ordered_startup,
                    initial_image=(
                        startup_cover_image
                        if startup_cover_image is not None
                        else (preflight_image if ordered_startup else None)
                    ),
                    initial_resolution=startup_cover_resolution,
                    cooperative_member_loading_guard_enabled=cooperative_member_loading_guard_enabled,
                    require_observed_title=require_final_cover_title,
                    ignore_preparation_level=preparation_identity_pending_final_cover,
                )
                if recorder is not None and cover_outcome.image is not None:
                    _recorder_checkpoint(
                        recorder,
                        cover_outcome.image,
                        "final-cover",
                        cover_outcome.status,
                        details={
                            "reason": cover_outcome.reason,
                            "frames": cover_outcome.frames,
                            "playfield_seen": cover_outcome.playfield_seen,
                        },
                    )
                if cover_outcome.resolution is not None:
                    confirmation = cover_outcome.resolution.confirmation
                    selected_chart = cover_outcome.resolution.selection
                    chart_timeline = selected_chart.timeline
                    if special_requires_chart:
                        # 最终封面确认得到的 Special 谱面同样必须驱动 Legacy
                        # 方向语义，不能退回无方向的通用视觉 FLICK。
                        chart_prediction_enabled = True
                    cover_updates = {
                        **catalog_record_fields(selected_chart),
                        "song_id": confirmation.song_id,
                        "song_id_method": confirmation.song_id_method,
                        "final_cover_confirmed": True,
                        "final_cover_song_id": confirmation.song_id,
                        "final_cover_status": "confirmed",
                        "final_cover_reason": None,
                        "prepared_for_play": True,
                        "song_level": selected_chart.level,
                        "preparation_title_pending_final_cover": False,
                        "preparation_identity_pending_final_cover": False,
                        "preparation_identity_pending_reason": None,
                        "startup_final_cover_image": None,
                        "startup_final_cover_resolution": None,
                    }
                    if cover_outcome.resolution.observed_title:
                        # 组曲准备页读不到标题时，必须把最终歌曲信息页实际
                        # OCR 到的标题交还外层会话，不能只保存曲库标准标题。
                        cover_updates.update({
                            "song_title": cover_outcome.resolution.observed_title,
                            "song_title_confidence": (
                                cover_outcome.resolution.observed_title_confidence
                            ),
                        })
                    live_run = update_live_run(**cover_updates)
                else:
                    if preparation_final_cover_required:
                        if native_requested:
                            discard_prearmed_backend(
                                "required-final-cover-identity-unconfirmed"
                            )
                        raise RuntimeError(
                            "最终封面未确认准备页延迟的歌曲身份，"
                            "已在发送演奏触控前停止："
                            f"{cover_outcome.reason}"
                        )
                    if special_requires_chart:
                        if native_requested:
                            discard_prearmed_backend(
                                "special-final-cover-unconfirmed"
                            )
                        raise RuntimeError(
                            "Special 最终封面未确认，已在发送演奏触控前停止："
                            f"{cover_outcome.reason}"
                        )
                    live_run = update_live_run(
                        final_cover_confirmed=False,
                        final_cover_song_id=None,
                        final_cover_status=cover_outcome.status,
                        final_cover_reason=cover_outcome.reason,
                        prepared_for_play=selected_chart is not None,
                        startup_final_cover_image=None,
                        startup_final_cover_resolution=None,
                    )
                    if selected_chart is None:
                        chart_timeline = None
                        chart_prediction_enabled = False
                        chart_predict_presses = False
                        if native_requested:
                            discard_prearmed_backend(
                                "final-cover-visual-legacy-fallback"
                            )
                        native_requested = False
                    print(
                        "RealtimeProfilePlay cover_confirmation=degraded "
                        f"fallback={cover_outcome.status} "
                        f"reason={cover_outcome.reason}",
                        flush=True,
                    )
                if (
                    native_requested
                    and native_prearm_deferred
                    and selected_chart is not None
                ):
                    opening_wait_kwargs = _opening_native_wait_kwargs(context, recorder, opening_recording)
                    prepared_selection = prepare_native_for_settings_gate(
                        **opening_wait_kwargs,
                        controller=controller,
                        live_run=live_run,
                        difficulty=difficulty,
                        project_root=PROJECT_ROOT,
                        runtime_options=runtime_options,
                        ready_timeout_s=float(
                            params.get("native_ready_timeout_seconds", 4.0)
                        ),
                        ttl_s=float(
                            params.get("native_prearm_ttl_seconds", 30.0)
                        ),
                    )
                    try:
                        selected_chart = _effective_native_chart_selection(
                            selected_chart,
                            prepared_selection,
                        )
                    except RuntimeError:
                        discard_prearmed_backend(
                            "final-cover-prearm-chart-mismatch"
                        )
                        raise
                    chart_timeline = selected_chart.timeline
                live_run = update_live_run(prepared_for_play=False)
                if recorder is not None:
                    _recorder_update_metadata(recorder, live_run)
                    append_lifecycle_event(
                        recorder.output_dir,
                        "final-cover",
                        cover_outcome.status,
                        details={
                            "reason": cover_outcome.reason,
                            "frames": cover_outcome.frames,
                            "playfield_seen": cover_outcome.playfield_seen,
                        },
                    )
        except Exception as exc:
            if context.tasker.stopping:
                if recorder is not None:
                    try:
                        recorder.close()
                    except Exception as close_error:
                        print(f"Opening stop_close_warning={type(close_error).__name__}: {close_error}", flush=True)
                return True
            reason = f"{type(exc).__name__}: {exc}"
            performance_snapshot = None
            if verified is not None:
                performance_snapshot = PreflightPerformanceSnapshot(
                    expected_note_speed=float(verified.expected_note_speed),
                    actual_note_speed=float(verified.actual_note_speed),
                    profile=(
                        verified.profile
                        or (
                            settings.profile_path.name
                            if settings is not None else None
                        )
                    ),
                )
            elif settings is not None:
                performance_snapshot = PreflightPerformanceSnapshot(
                    expected_note_speed=float(
                        getattr(
                            settings,
                            "note_speed",
                            params.get("note_speed", 2.0),
                        )
                    ),
                    profile=settings.profile_path.name,
                )
            try:
                if recorder is not None:
                    latest_run = current_live_run()
                    if latest_run is not None and latest_run.run_id == live_run.run_id:
                        # 最终封面失败会更新本局状态；旧快照不能把 summary 写回未观察。
                        live_run = latest_run
                    try:
                        _recorder_update_metadata(recorder, live_run)
                    except Exception:
                        pass
                    try:
                        if context.tasker.stopping:
                            raise InterruptedError("用户已停止任务")
                        failure_image = context.tasker.controller.post_screencap().wait().get()
                        _recorder_checkpoint(
                            recorder,
                            failure_image,
                            "preflight",
                            "error",
                            details={"reason": reason},
                        )
                    except Exception:
                        pass
                    recorder.close()
                write_preflight_terminal_result(
                    output_dir=PROJECT_ROOT / "screencap",
                    params=params,
                    terminal_stage="profile_play_preflight",
                    reason=reason,
                    performance_snapshot=performance_snapshot,
                )
            except Exception as artifact_error:
                print(
                    "RealtimeProfilePlay preflight_artifact_failed="
                    f"{type(artifact_error).__name__}: {artifact_error}",
                    flush=True,
                )
                safe_traceback()
            raise

        def write_failure_artifacts(
            stats: EngineStats,
            *,
            result_status: str,
            reason: str,
        ) -> None:
            calibration_report = params.get("calibration_report")
            if not params.get("save_result_frame") and not calibration_report:
                return
            payload = _result_report_payload(
                None,
                stats,
                timing_offset_ms=timing_offset_ms,
                suggested_timing_offset_ms=None,
                run_context=live_run,
                result_status=result_status,
                reason=reason,
            )
            if params.get("save_result_frame"):
                output = PROJECT_ROOT / "screencap"
                output.mkdir(parents=True, exist_ok=True)
                stamp = (
                    datetime.now().strftime("%Y%m%d-%H%M%S")
                    + f"-{live_run.run_id[:8]}"
                )
                _write_json_atomic(
                    output / f"realtime-result-{stamp}.json", payload,
                )
            if calibration_report:
                report_path = PROJECT_ROOT / str(calibration_report)
                report_path.parent.mkdir(parents=True, exist_ok=True)
                _write_json_atomic(report_path, {
                    **payload,
                    "timing_offset_ms": stats.final_timing_offset_ms,
                    "survived": not stats.life_depleted,
                    "completed": bool(stats.completed),
                })

        mode = f"profile={settings.profile_path.name}" if settings else "mode=rehearsal-defaults"
        speed_message = (
            f"actual_speed={verified.actual_note_speed:.2f} "
            f"expected_speed={verified.expected_note_speed:.2f}"
            if verified is not None
            else f"declared_speed={float(params.get('note_speed', 2.0)):.2f}"
        )
        print(f"RealtimeProfilePlay {mode} {speed_message}", flush=True)
        if ignore_note_speed and settings is not None:
            print(
                "RealtimeProfilePlay listener_mode=true "
                f"profile_speed={settings.note_speed:.2f} "
                "actual game note speed must match the accepted Profile",
                flush=True,
            )
        touch = None
        native_backend = None
        opening_start = None
        opening_state = getattr(self, "task_opening_state", None)
        try:
            if native_requested:
                if selected_chart is None:
                    discard_prearmed_backend("profile-native-chart-missing")
                    raise RuntimeError(
                        "Native 已显式启用，但当前歌曲没有经过确认的本地谱面"
                    )
                try:
                    native_backend = consume_prearmed_backend(
                        live_run.run_id,
                        selected_chart.path,
                    )
                    if opening_state is not None:
                        try:
                            enabled = opening_trial_enabled(
                                native=native_requested, rehearsal=is_rehearsal,
                                params=params, runtime_options=runtime_options,
                            )
                            identity_reader = getattr(native_backend, "task_opening_device_identity", None)
                            binding = task_opening_binding(
                                argv, settings, runtime_options, mode=run_mode, difficulty=difficulty,
                                device_identity=(identity_reader() if enabled and callable(identity_reader) else None),
                            ) if enabled else None
                            opening_start = opening_state.begin(
                                run_id=live_run.run_id, binding=binding,
                                original_offset_ms=timing_offset_ms, enabled=enabled,
                            )
                            timing_offset_ms = opening_start.effective_offset_ms
                            if opening_start.inherited_shift_ms and not callable(
                                getattr(native_backend, "configure_task_opening_shift", None)
                            ):
                                raise RuntimeError("Native 缺少任务内开场补偿接口")
                            print(f"RealtimeProfilePlay task_opening_offset={opening_state.report(opening_start)}", flush=True)
                        except Exception as opening_error:
                            # 候选是附加功能；读取或绑定失败退回原 Profile，不影响输入完整性门禁。
                            opening_state.reset("opening-setup-error")
                            timing_offset_ms = settings.timing_offset_ms
                            opening_start = None
                            print(f"RealtimeProfilePlay task_opening_warning={type(opening_error).__name__}: {opening_error}", flush=True)
                    if opening_start is not None and opening_start.inherited_shift_ms:
                        try:
                            native_backend.configure_timing_offset(timing_offset_ms)
                            native_backend.configure_task_opening_shift(opening_start.inherited_shift_ms)
                        except Exception as opening_error:
                            # 恢复冻结偏移也会清除 Native 内的借入量，不能留下半配置来源。
                            opening_state.reset("opening-configure-error")
                            timing_offset_ms = settings.timing_offset_ms
                            opening_start = None
                            native_backend.configure_timing_offset(timing_offset_ms)
                            print(f"RealtimeProfilePlay task_opening_warning={type(opening_error).__name__}: {opening_error}", flush=True)
                    else:
                        native_backend.configure_timing_offset(timing_offset_ms)
                    configure_environment = getattr(native_backend, "configure_environment", None)
                    if callable(configure_environment):
                        configure_environment(getattr(settings, "environment", None))
                    print(
                        "RealtimeProfilePlay native_prearmed=consumed "
                        f"chart={selected_chart.path} "
                        f"timing_offset_ms={timing_offset_ms}",
                        flush=True,
                    )
                except Exception as exc:
                    raise RuntimeError(
                        "Native 预武装消费失败；已禁止回退 Legacy，"
                        "且禁止开演后重新构造："
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
            controller = _fresh_foreground_controller(context)
            if not native_requested and opening_state is not None:
                opening_state.reset("legacy-run")
            # 仅在正式setup边界确认前台并重取代理，触控热路径不增加前台查询。
            touch = ControllerTouchDispatcher(
                controller,
                lambda: context.tasker.stopping,
            )
            playfield_monitor = None
            if final_cover_required and (ordered_startup or not numeric_life_monitor_enabled):
                completion_missing_checks = None
                if params.get("wait_for_completion") and not numeric_life_monitor_enabled:
                    completion_seconds = (
                        int(params.get("completion_missing_frames", 120))
                        / max(1, target_fps)
                    )
                    completion_missing_checks = max(
                        3,
                        math.ceil(completion_seconds / 0.2),
                    )
                start_gate = None
                if ordered_startup and not native_requested:
                    # Legacy 也必须等演奏场、等待弹窗消失和首音，才能接管输入与结算。
                    from .native_play import NativeStartPhotogate, resolve_native_start_gate_policy
                    policy = resolve_native_start_gate_policy(live_run.mode)
                    start_gate = NativeStartPhotogate(
                        mode=policy.mode,
                        stable_duration_ms=policy.stable_duration_ms,
                        grace_ms=policy.grace_ms,
                    )
                playfield_monitor = PlayfieldLifecycleMonitor(
                    start_gate=start_gate,
                    confirm_checks=2,
                    missing_checks=completion_missing_checks,
                    active_check_interval_seconds=0.2,
                )
            engine = RealtimeEngine(
                NoteDetector(),
                RealtimePlanner(
                    judgement_y=565,
                    timing_offset_ms=timing_offset_ms,
                    rescue_first_visible=True,
                    enable_slide=sliding_holds_enabled(
                        str(params.get("difficulty", "Easy"))
                    ),
                    chart_timeline=chart_timeline,
                    chart_prediction=chart_prediction_enabled,
                    chart_predict_presses=(
                        chart_predict_presses
                        and chart_prediction_enabled
                    ),
                    # 协力局演奏场出现后还要等“其他成员准备中”结束，歌曲
                    # 可能晚十几秒才开始；放宽校准候选窗的下限，否则真实
                    # 相位被排除后会在周期性段落锁到假相位。单人/挑战等
                    # 模式演奏场与歌曲几乎同时开始，保持默认 12 秒。
                    chart_prelude_window_s=(
                        60.0 if run_mode in ("cooperative", "versus") else 12.0
                    ),
                ),
                touch,
                life_detector=(
                    LifeDetector() if numeric_life_monitor_enabled else None
                ),
                life_guard=(
                    LifeGuard() if numeric_life_monitor_enabled else None
                ),
                completion_guard=(
                    PlayfieldCompletionGuard(
                        _completion_missing_frames(
                            int(params.get("completion_missing_frames", 120)),
                            native=native_requested,
                            target_fps=target_fps,
                        )
                    )
                    if (
                        numeric_life_monitor_enabled
                        and params.get("wait_for_completion")
                    )
                    else None
                ),
                debug_recorder=recorder,
                timing_feedback_detector=TimingFeedbackDetector(),
                timing_controller=AdaptiveTimingController(
                    timing_offset_ms,
                    # Hard+ sessions drift their game-side input latency by
                    # 10-20 ms run to run; adapt faster and wider so the
                    # finale does not play at the wrong end of the window.
                    # Normal keeps the gentler defaults.
                    **(
                        {
                            # 判定条 2/3 窗口检测后信号可信；单局常只有 3-4 个
                            # 非 PERFECT 判定，首个判定条即小幅修正，同向持续
                            # 再加大步长，尽早跟上逐局 10-30ms 的输入延迟漂移。
                            "step_ms": 2,
                            "unanimous_step_ms": 4,
                            "minimum_samples": 1,
                            "imbalance": 1,
                            "window_size": 4,
                            "adjustment_cooldown_seconds": 0.5,
                            "maximum_live_adjustment_ms": 35,
                        }
                        if sliding_holds_enabled(
                            str(params.get("difficulty", "Easy"))
                        )
                        else {}
                    ),
                ),
                native_backend=native_backend,
                playfield_monitor=playfield_monitor,
                live_failed_detector=LiveFailedPopupDetector(),
            )
        except Exception as setup_error:
            cleanup_errors = []
            recorder_error = None
            if touch is not None:
                try:
                    touch.close()
                except Exception as cleanup_error:
                    cleanup_errors.append(
                        f"touch_close={type(cleanup_error).__name__}: {cleanup_error}"
                    )
            if native_backend is not None:
                try:
                    native_backend.stop()
                except Exception as cleanup_error:
                    cleanup_errors.append(
                        "native_backend_stop="
                        f"{type(cleanup_error).__name__}: {cleanup_error}"
                    )
            if recorder is not None:
                try:
                    recorder.close()
                except Exception as cleanup_error:
                    recorder_error = (
                        f"{type(cleanup_error).__name__}: {cleanup_error}"
                    )
            if context.tasker.stopping:
                if cleanup_errors or recorder_error:
                    print(f"RealtimeProfilePlay stop_cleanup_warning errors={cleanup_errors!r} recorder_error={recorder_error!r}", flush=True)
                return True
            reason = f"preflight error: {type(setup_error).__name__}: {setup_error}"
            preflight_stats = EngineStats(
                0,
                0,
                False,
                initial_timing_offset_ms=timing_offset_ms,
                final_timing_offset_ms=timing_offset_ms,
                terminal_reason=reason,
                cleanup_failed=bool(cleanup_errors),
                cleanup_errors=tuple(cleanup_errors),
                recorder_error=recorder_error,
                engine_mode="native" if native_requested else "legacy",
            )
            try:
                write_failure_artifacts(
                    preflight_stats,
                    result_status="preflight_error",
                    reason=reason,
                )
            except Exception as artifact_error:
                setup_error.add_note(
                    "preflight artifact write failed: "
                    f"{type(artifact_error).__name__}: {artifact_error}"
                )
            raise
        save_screenshot = debug_recording or (diagnostic_trace and params.get('save_result_frame') is True)
        print(
            "RealtimeProfilePlay life_policy "
            f"rehearsal={is_rehearsal} "
            f"continue_after_depleted={continue_after_depleted} "
            f"numeric_monitor={numeric_life_monitor_enabled} "
            f"playfield_monitor={playfield_monitor is not None}",
            flush=True,
        )

        duration_value = params.get("duration_seconds", 30)
        duration_seconds = (
            None if duration_value is None else float(duration_value)
        )
        startup_timeout_seconds = float(
            params.get("startup_timeout_seconds", 60)
        )
        try:
            stall_safe_capture = StallSafeCapture(controller)

            def request_disconnect_jump(_reading) -> None:
                update_live_run(disconnect_jump_requested=True)

            with performance_window(argv):
                stats = engine.run(
                    stall_safe_capture,
                    lambda: context.tasker.stopping,
                    duration_seconds=duration_seconds,
                    target_fps=target_fps,
                    continue_after_life_depleted=continue_after_depleted,
                    on_life_depleted=(
                        request_disconnect_jump
                        if disconnect_jump_request else None
                    ),
                    startup_timeout_seconds=startup_timeout_seconds,
                )
            save_native_feedback_audit(PROJECT_ROOT, stats, live_run, timing_offset_ms,
                                       stopping=context.tasker.stopping)
            if run_mode == "challenge":
                if stats.stopped or context.tasker.stopping:
                    return True
                if stats.life_failed or stats.aborted_for_life:
                    _save_challenge_life_failure(
                        stall_safe_capture, stats, live_run, timing_offset_ms)
                    return False
            with diagnostics.guard("profile-engine-checkpoint") as diagnostic_enabled:
                if diagnostic_enabled:
                    if recorder is not None and stall_safe_capture.last_image is not None:
                        _recorder_checkpoint(
                            recorder,
                            stall_safe_capture.last_image,
                            "engine",
                            "completed" if stats.completed else "incomplete",
                            details={
                                "processed_frames": stats.processed_frames,
                                "dispatched_actions": stats.dispatched_actions,
                                "terminal_reason": stats.terminal_reason,
                            },
                        )
                        _recorder_checkpoint(
                            recorder,
                            stall_safe_capture.last_image,
                            "cleanup",
                            "failed" if stats.cleanup_failed else "completed",
                            details={
                                "cleanup_errors": list(stats.cleanup_errors),
                                "stopped": stats.stopped,
                            },
                        )
                        append_lifecycle_event(
                            recorder.output_dir,
                            "cleanup",
                            "failed" if stats.cleanup_failed else "completed",
                            details={
                                "cleanup_errors": list(stats.cleanup_errors),
                                "stopped": stats.stopped,
                            },
                        )
            if native_requested and not stats.stopped:
                native_report = dict(stats.native_report)
                native_failures = _native_execution_gate_failures(
                    native_report,
                    expected_jump_cancel=(
                        stats.jump_requested and stats.life_depleted
                    ),
                    # 真实死亡必然中断剩余谱面，但仍须证明 reset、触点释放
                    # 和设备清理完成；通过此门禁只允许进入死亡处理，不是成功。
                    expected_life_cancel=(
                        (stats.life_failed or stats.aborted_for_life)
                        and stats.life_depleted
                        and not stats.completed and not stats.cleanup_failed
                    ),
                )
                print(
                    "RealtimeProfilePlay native_timing "
                    f"gate_passed={native_report.get('timing_gate_passed')} "
                    f"absolute_valid={native_report.get('absolute_drift_valid')} "
                    f"drift_p95_ms={native_report.get('drift_p95_ms')} "
                    f"drift_max_ms={native_report.get('drift_max_ms')} "
                    f"clock_uncertainty_ms={native_report.get('clock_uncertainty_ms')} "
                    "scope=device-execution-not-game-judgements",
                    flush=True,
                )
                if native_failures:
                    native_error = RuntimeError(
                        "Native 演奏未通过完整性门禁："
                        + "; ".join(native_failures)
                    )
                    native_error.realtime_stats = stats
                    raise native_error
            if opening_state is not None and opening_start is not None:
                try:
                    opening_report = opening_state.observe(
                        opening_start, stats.native_report,
                        completed=(stats.completed and not stats.cleanup_failed
                                   and not stats.life_depleted and not stats.aborted_for_life
                                   and not stats.life_failed),
                        stopped=stats.stopped or context.tasker.stopping,
                    )
                    stats.native_report["task_opening_offset"] = opening_report
                    print(f"RealtimeProfilePlay task_opening_offset={opening_report}", flush=True)
                except Exception as opening_error:
                    opening_state.reset("opening-observation-error")
                    print(f"RealtimeProfilePlay task_opening_warning={type(opening_error).__name__}: {opening_error}", flush=True)
            if (
                stats.completed and not stats.cleanup_failed
                and not stats.aborted_for_life and not stats.life_failed
                and not stats.stopped
            ):
                confirm_completed()
        except Exception as exc:
            error_stats = getattr(exc, "realtime_stats", None)
            if error_stats is not locals().get("stats"):
                save_native_feedback_audit(PROJECT_ROOT, error_stats, live_run, timing_offset_ms,
                                           stopping=context.tasker.stopping)
            if run_mode == "challenge":
                if context.tasker.stopping or (error_stats is not None and error_stats.stopped):
                    return True
                if error_stats is not None and (error_stats.life_failed or error_stats.aborted_for_life):
                    _save_challenge_life_failure(
                        stall_safe_capture, error_stats, live_run, timing_offset_ms)
                    return False
            if (
                recorder is not None
                and "stall_safe_capture" in locals()
                and stall_safe_capture.last_image is not None
            ):
                try:
                    _recorder_checkpoint(
                        recorder,
                        stall_safe_capture.last_image,
                        "engine",
                        "error",
                        details={
                            "reason": f"{type(exc).__name__}: {exc}",
                        },
                    )
                except Exception:
                    pass
            error_stats = getattr(exc, "realtime_stats", None)
            if error_stats is not None and context.tasker.stopping:
                stopped_reason = "用户已停止任务"
                stopped_stats = replace(
                    error_stats,
                    stopped=True,
                    terminal_reason=stopped_reason,
                )
                write_failure_artifacts(
                    stopped_stats,
                    result_status="stopped",
                    reason=stopped_reason,
                )
                return True
            if error_stats is None:
                cleanup_errors = []
                recorder_error = None
                if recorder is not None:
                    try:
                        recorder.close()
                    except Exception as cleanup_error:
                        recorder_error = (
                            f"{type(cleanup_error).__name__}: {cleanup_error}"
                        )
                if touch is not None:
                    try:
                        touch.close()
                    except Exception as cleanup_error:
                        cleanup_errors.append(
                            "touch_close="
                            f"{type(cleanup_error).__name__}: {cleanup_error}"
                        )
                reason = f"preflight error: {type(exc).__name__}: {exc}"
                error_stats = EngineStats(
                    0,
                    0,
                    False,
                    initial_timing_offset_ms=timing_offset_ms,
                    final_timing_offset_ms=timing_offset_ms,
                    terminal_reason=reason,
                    cleanup_failed=bool(cleanup_errors),
                    cleanup_errors=tuple(cleanup_errors),
                    recorder_error=recorder_error,
                    engine_mode="native" if native_requested else "legacy",
                )
                status = "preflight_error"
            else:
                reason = (
                    error_stats.terminal_reason
                    or f"{type(exc).__name__}: {exc}"
                )
                status = "engine_error"
            write_failure_artifacts(
                error_stats,
                result_status=status,
                reason=reason,
            )
            raise
        capture_metrics = stats.stage_timings_ms.get("capture", {})
        print(
            "RealtimeProfilePlay "
            f"song_title={live_run.catalog_song_title or live_run.song_title!r} "
            f"frames={stats.processed_frames} actions={stats.dispatched_actions} "
            f"stopped={stats.stopped} life_abort={stats.aborted_for_life} "
            f"life_depleted={stats.life_depleted} completed={stats.completed} "
            f"life_failed={stats.life_failed} "
            f"feedback_fast={stats.timing_feedback_fast} "
            f"feedback_slow={stats.timing_feedback_slow} "
            f"feedback_valid={stats.timing_feedback_valid} "
            f"feedback_ignored={stats.timing_feedback_ignored} "
            f"filtered_adjacent={stats.filtered_adjacent_artifacts} "
            f"rejected_holds={stats.rejected_hold_candidates} "
            f"timing_offset={stats.initial_timing_offset_ms}"
            f"->{stats.final_timing_offset_ms} "
            f"tap={stats.action_counts.get('tap', 0)} "
            f"flick={stats.action_counts.get('flick', 0)} "
            f"hold={stats.action_counts.get('down', 0)} "
            f"frame_ms_p50={stats.frame_interval_p50_ms:.2f} "
            f"frame_ms_p95={stats.frame_interval_p95_ms:.2f} "
            f"frame_ms_max={stats.frame_interval_max_ms:.2f} "
            f"effective_fps={stats.effective_fps:.2f} "
            f"capture_ms_p95={capture_metrics.get('p95', 0.0):.2f} "
            f"capture_ms_max={capture_metrics.get('max', 0.0):.2f} "
            f"frame_outliers={len(stats.frame_interval_outliers)} "
            f"actual_speed={live_run.actual_note_speed} "
            f"expected_speed={live_run.expected_note_speed} "
            f"touch_recoveries={stats.recovered_contacts} "
            f"down_recoveries={stats.down_recoveries} "
            f"stale_move_recoveries={stats.stale_move_recoveries} "
            f"touch_resets={stats.touch_resets} "
            f"input_wait_count={stats.input_wait_count} "
            f"input_wait_total_ms={stats.input_wait_total_ms:.1f} "
            f"input_wait_max_ms={stats.input_wait_max_ms:.1f} "
            f"reason={stats.terminal_reason}",
            flush=True,
        )
        result_output = PROJECT_ROOT / "screencap"
        result_stamp = (
            datetime.now().strftime("%Y%m%d-%H%M%S")
            + f"-{live_run.run_id[:8]}"
        )
        save_result = bool(params.get("save_result_frame"))
        skip_result_check = bool(runtime_options.get("skip_result_check", False)) and not params.get("calibration_report")
        if (
            skip_result_check and not params.get("defer_result_collection")
            and stats.completed and not stats.life_failed and not stats.aborted_for_life
            and not stats.cleanup_failed and not stats.stopped
        ):
            # 跳过数字检查不推进未知页面，由各模式外层继续必要的结算导航。
            save_result = False
            print("RealtimeProfilePlay result_check=skipped", flush=True)
            if run_mode not in ("cooperative", "versus") and stats.completed and not stats.cleanup_failed:
                _recover_completed_result(context)
        deferred_report_value = str(
            params.get("deferred_result_report") or ""
        ).strip()
        if deferred_report_value:
            requested_report = Path(deferred_report_value)
            result_report_path = (
                requested_report
                if requested_report.is_absolute()
                else PROJECT_ROOT / requested_report
            )
            try:
                result_report_path.resolve().relative_to(
                    result_output.resolve()
                )
            except ValueError as exc:
                raise ValueError(
                    "延迟结算报告必须位于 screencap 目录"
                ) from exc
        else:
            result_report_path = (
                result_output / f"realtime-result-{result_stamp}.json"
            )

        def write_calibration_payload(payload: dict) -> None:
            calibration_report = params.get("calibration_report")
            if not calibration_report:
                return
            report_path = PROJECT_ROOT / str(calibration_report)
            report_path.parent.mkdir(parents=True, exist_ok=True)
            _write_json_atomic(report_path, {
                **payload,
                "timing_offset_ms": stats.final_timing_offset_ms,
                "survived": not stats.life_depleted,
                "completed": bool(stats.completed),
            })

        if stats.jump_requested:
            # 联机“跳车”：本局以“请求跳车”结束，不做结算解析与退出
            # 导航；跳车流程由外层协力流程读取 live run 信号后执行。
            print(
                "RealtimeProfilePlay disconnect_jump_requested=true "
                "round_ended_early=true",
                flush=True,
            )
            if save_result:
                _write_json_atomic(
                    result_report_path,
                    _result_report_payload(
                        None,
                        stats,
                        timing_offset_ms=timing_offset_ms,
                        suggested_timing_offset_ms=None,
                        run_context=live_run,
                        result_status="disconnect_jump_requested",
                        reason="生命归零，请手动跳车",
                    ),
                )
            return True

        if (stats.life_failed or stats.aborted_for_life) and not stats.stopped:
            result_output.mkdir(parents=True, exist_ok=True)
            # 生命归零：先把失败现场落盘，再有界退出到主页。退出导航失败时
            # 不掩盖“演出失败”这一真实原因，后续 CommonRecover 仍可兜底。
            reason = "演出失败：生命值归零"
            record_failure_reason(reason)
            failed_payload = _result_report_payload(
                None,
                stats,
                timing_offset_ms=timing_offset_ms,
                suggested_timing_offset_ms=None,
                run_context=live_run,
                result_status="life_failed",
                reason=reason,
            )
            _write_json_atomic(result_report_path, failed_payload)
            write_calibration_payload(failed_payload)
            if recorder is not None and stall_safe_capture.last_image is not None:
                _recorder_checkpoint(
                    recorder,
                    stall_safe_capture.last_image,
                    "result",
                    "life-failed",
                    details={"reason": reason},
                )
            navigation_ok = False
            try:
                # 组曲由外层按整组三首的预算和专用两层退出状态机恢复，
                # 单曲回调不能先用普通退出节点改变现场。
                if run_mode != "medley":
                    navigation_ok = exit_failed_live(context)
            except Exception as nav_error:
                print(
                    "RealtimeProfilePlay life_failed_exit_error="
                    f"{type(nav_error).__name__}: {nav_error}",
                    flush=True,
                )
            exit_navigation = (
                "deferred-medley" if run_mode == "medley"
                else "ok" if navigation_ok else "failed"
            )
            print(
                "RealtimeProfilePlay life_failed "
                f"exit_navigation={exit_navigation}",
                flush=True,
            )
            print(
                f"[任务][实时演奏][演奏][ERROR] {reason}",
                flush=True,
            )
            return False

        if save_result and stats.stopped:
            result_output.mkdir(parents=True, exist_ok=True)
            stopped_payload = _result_report_payload(
                None,
                stats,
                timing_offset_ms=timing_offset_ms,
                suggested_timing_offset_ms=None,
                run_context=live_run,
                result_status="stopped",
                reason=stats.terminal_reason or "用户已停止任务",
            )
            _write_json_atomic(result_report_path, stopped_payload)
            write_calibration_payload(stopped_payload)

        if save_result and (
            not stats.completed or stats.cleanup_failed
        ) and not stats.stopped:
            result_output.mkdir(parents=True, exist_ok=True)
            status = (
                "playfield_start_timeout" if stats.startup_timed_out
                else "life_depleted" if stats.aborted_for_life
                else "cleanup_failed" if stats.cleanup_failed
                else "engine_incomplete"
            )
            failed_payload = _result_report_payload(
                None,
                stats,
                timing_offset_ms=timing_offset_ms,
                suggested_timing_offset_ms=None,
                run_context=live_run,
                result_status=status,
                reason=stats.terminal_reason or "实时演奏引擎未完成",
            )
            if stats.startup_timed_out and stall_safe_capture.last_image is not None:
                startup_diagnostic = result_output / (
                    f"realtime-startup-timeout-{result_stamp}.png"
                )
                try:
                    if imwrite_unicode(
                        startup_diagnostic, stall_safe_capture.last_image,
                    ):
                        failed_payload["startup_diagnostic_frame"] = str(
                            startup_diagnostic.relative_to(PROJECT_ROOT).as_posix()
                        )
                    else:
                        failed_payload["startup_diagnostic_error"] = (
                            f"无法保存开演失败现场: {startup_diagnostic}"
                        )
                except Exception as exc:
                    failed_payload["startup_diagnostic_error"] = (
                        "保存开演失败现场异常: "
                        f"{type(exc).__name__}: {exc}"
                    )
            _write_json_atomic(result_report_path, failed_payload)
            write_calibration_payload(failed_payload)

        if (
            save_result
            and bool(params.get("defer_result_collection", False))
            and stats.completed
            and not stats.cleanup_failed
            and not stats.stopped
        ):
            pending_payload = _result_report_payload(
                None,
                stats,
                timing_offset_ms=timing_offset_ms,
                suggested_timing_offset_ms=None,
                run_context=live_run,
                result_status="medley_result_pending",
                reason="组曲判定详情将在第三曲后逐首读取",
            )
            pending_payload.update({
                "completed": True,
                "survived": not stats.life_depleted,
            })
            result_output.mkdir(parents=True, exist_ok=True)
            _write_json_atomic(result_report_path, pending_payload)
            print(
                "RealtimeProfilePlay result_collection=deferred "
                f"report={result_report_path.name}",
                flush=True,
            )
            return True

        if stats.completed and not stats.cleanup_failed and save_result:
            result_output.mkdir(parents=True, exist_ok=True)
            try:
                def recognise_story(image, node):
                    result = context.run_recognition(node, image)
                    return result.box if result and result.hit else None

                def click_story(point):
                    if context.tasker.stopping:
                        return
                    current_controller = _fresh_foreground_controller(context)
                    if not context.tasker.stopping:
                        current_controller.post_click(*point).wait()

                outcome = collect_result(
                    lambda: context.tasker.controller,
                    lambda: context.tasker.stopping,
                    before_input=lambda: _fresh_foreground_controller(context),
                    timeout_seconds=180.0,
                    # 校准也只在成绩页短时复读，缺少可信成绩时保留当前校准阶段。
                    pggbm_read_timeout_seconds=RESULT_JUDGEMENT_READ_TIMEOUT_SECONDS,
                    expected_notes=(
                        selected_chart.expected_notes
                        if selected_chart is not None else None
                    ),
                    parser=_result_parser_for_run(run_mode, settings, params),
                    cooperative_mode=(run_mode in ("cooperative", "versus")),
                    robust_navigation=True,
                    handle_intermediate=lambda image: handle_story_page(
                        image, recognise=recognise_story, click=click_story,
                        stopping=lambda: context.tasker.stopping,
                    ),
                )
                if recorder is not None and outcome.image is not None and not (
                    adaptive_diagnostics and outcome.status is ResultCollectionStatus.STABLE
                ):
                    _recorder_checkpoint(
                        recorder,
                        outcome.image,
                        "result",
                        outcome.status.value,
                        details={
                            "page_state": outcome.page_state,
                            "reason": outcome.reason,
                        },
                    )
            except Exception as exc:
                reason = (
                    "结算读取异常: "
                    f"{type(exc).__name__}: {exc}"
                )
                collection_error_payload = _result_report_payload(
                    None,
                    stats,
                    timing_offset_ms=timing_offset_ms,
                    suggested_timing_offset_ms=None,
                    run_context=live_run,
                    result_status="result_collection_error",
                    reason=reason,
                )
                _write_json_atomic(
                    result_report_path, collection_error_payload,
                )
                write_calibration_payload(collection_error_payload)
                raise
            if outcome.status is ResultCollectionStatus.ADVANCED:
                advanced_payload = _result_report_payload(
                    outcome.result,
                    stats,
                    timing_offset_ms=timing_offset_ms,
                    suggested_timing_offset_ms=None,
                    run_context=live_run,
                    result_status="cooperative_result_advanced",
                    reason=outcome.reason or "协力总分页已推进",
                )
                # 页面推进状态与数字统计分开记录；协力结果不参与自动接受 Profile。
                advanced_payload["cooperative_judgements_status"] = (
                    "stable" if outcome.result is not None else "unreadable"
                )
                _write_json_atomic(result_report_path, advanced_payload)
                print(
                    "RealtimeProfilePlay cooperative_result=advanced",
                    flush=True,
                )
                return True
            if outcome.status is ResultCollectionStatus.STOPPED:
                stopped_payload = _result_report_payload(
                    None,
                    stats,
                    timing_offset_ms=timing_offset_ms,
                    suggested_timing_offset_ms=None,
                    run_context=live_run,
                    result_status="stopped",
                    reason="用户在结算读取期间停止任务",
                )
                _write_json_atomic(result_report_path, stopped_payload)
                write_calibration_payload(stopped_payload)
                print("RealtimeProfilePlay result collection stopped by user", flush=True)
                return True
            if outcome.status in {
                ResultCollectionStatus.INTERRUPTED,
                ResultCollectionStatus.TIMED_OUT,
                ResultCollectionStatus.BLOCKED,
            }:
                title_return = outcome.status is ResultCollectionStatus.INTERRUPTED
                diagnostic_kind = "title" if title_return else "timeout"
                diagnostic = result_output / (
                    f"realtime-result-{diagnostic_kind}-{result_stamp}.png"
                )
                diagnostic_error = None
                diagnostic_saved = False
                if outcome.image is not None:
                    try:
                        diagnostic_saved = bool(
                            imwrite_unicode(diagnostic, outcome.image)
                        )
                        if not diagnostic_saved:
                            diagnostic_error = (
                                f"无法保存结算失败现场: {diagnostic}"
                            )
                    except Exception as exc:
                        diagnostic_error = (
                            "保存结算失败现场异常: "
                            f"{type(exc).__name__}: {exc}"
                        )
                reason = outcome.reason or "结算读取超时或受阻"
                timeout_payload = _result_report_payload(
                    None,
                    stats,
                    timing_offset_ms=timing_offset_ms,
                    suggested_timing_offset_ms=None,
                    run_context=live_run,
                    result_status=outcome.status.value,
                    reason=reason,
                )
                if title_return:
                    timeout_payload["result_page_state"] = outcome.page_state
                if diagnostic_saved:
                    timeout_payload["result_diagnostic_frame"] = str(
                        diagnostic.relative_to(PROJECT_ROOT).as_posix()
                    )
                if diagnostic_error is not None:
                    timeout_payload["result_diagnostic_error"] = diagnostic_error
                _write_json_atomic(result_report_path, timeout_payload)
                write_calibration_payload(timeout_payload)
                print(
                    f"RealtimeProfilePlay result_{diagnostic_kind}=true "
                    f"diagnostic={diagnostic.name if diagnostic_saved else 'none'} "
                    f"reason={reason}",
                    flush=True,
                )
                failure_reason = (
                    f"结算读取失败（{outcome.page_state}）：{reason}"
                )
                print(
                    f"[任务][实时演奏][结算][WARNING] {failure_reason}；演出已结束，继续后续步骤",
                    flush=True,
                )
                if context.tasker.stopping:
                    return True
                if title_return:
                    _recover_completed_result(context, title_return=True)
                elif not params.get("calibration_report") and run_mode not in ("cooperative", "versus"):
                    _recover_completed_result(context)
                return True
            result_data = outcome.result
            result = outcome.image
            if result_data is None or result is None:
                reason = "结算读取返回 stable，但判定数据或画面不完整"
                incomplete_payload = _result_report_payload(
                    None,
                    stats,
                    timing_offset_ms=timing_offset_ms,
                    suggested_timing_offset_ms=None,
                    run_context=live_run,
                    result_status="result_collection_error",
                    reason=reason,
                )
                _write_json_atomic(result_report_path, incomplete_payload)
                write_calibration_payload(incomplete_payload)
                raise RuntimeError(reason)
            screenshot_path = result_output / f"realtime-result-{result_stamp}.png"
            screenshot_error = None
            if save_screenshot:
                try:
                    if not imwrite_unicode(screenshot_path, result):
                        screenshot_error = (
                            f"无法保存结算截图: {screenshot_path}"
                        )
                except Exception as exc:
                    screenshot_error = (
                        "保存结算截图异常: "
                        f"{type(exc).__name__}: {exc}"
                    )
            effective_timing_offset_ms = stats.final_timing_offset_ms
            suggestion = (
                effective_timing_offset_ms
                if stats.engine_mode == "native"
                else adjusted_timing_offset(
                    effective_timing_offset_ms, result_data,
                )
            )
            stable_payload = _result_report_payload(
                result_data,
                stats,
                timing_offset_ms=timing_offset_ms,
                suggested_timing_offset_ms=suggestion,
                run_context=live_run,
                result_status="stable",
            )
            if screenshot_error is not None:
                if adaptive_diagnostics and recorder is not None:
                    _recorder_checkpoint(
                        recorder, result, "result", "screenshot-error",
                        details={"reason": screenshot_error},
                    )
                stable_payload["result_screenshot_error"] = screenshot_error
            _write_json_atomic(result_report_path, stable_payload)
            if screenshot_error is not None:
                print(
                    "RealtimeProfilePlay screenshot_error="
                    + screenshot_error,
                    flush=True,
                )
            print(
                "RealtimeProfilePlay "
                "result_frame="
                f"{screenshot_path.name if save_screenshot and screenshot_error is None else 'none'} "
                f"perfect={result_data.perfect} great={result_data.great} "
                f"good={result_data.good} bad={result_data.bad} miss={result_data.miss} "
                f"fast={result_data.fast} slow={result_data.slow} "
                f"timing_offset={timing_offset_ms}"
                f"->{effective_timing_offset_ms}->{stable_payload['suggested_timing_offset_ms']}",
                flush=True,
            )
            # 正式演奏（非排练/校准）在结算稳定后把建议写回 Profile，
            # 修正会话输入延迟漂移；下一次开演即使用修正后的起始偏移。
            if (
                settings is not None
                and stats.engine_mode != "native"
                and not is_rehearsal
                and run_mode
                not in {
                    "calibration-rehearsal",
                    "calibration-formal",
                }
                and suggestion != timing_offset_ms
            ):
                _persist_profile_timing_offset(settings, suggestion)
            calibration_report = params.get("calibration_report")
            if calibration_report:
                from .calibration_action import current_song_id

                report_path = PROJECT_ROOT / str(calibration_report)
                report_path.parent.mkdir(parents=True, exist_ok=True)
                _write_calibration_report(
                    report_path,
                    result=result_data,
                    stats=stats,
                    timing_offset_ms=effective_timing_offset_ms,
                    song_id=current_song_id(),
                    run_context=live_run,
                )
        if stats.stopped:
            print("[任务][实时演奏][结束][INFO] 用户已停止任务", flush=True)
            return True
        success = not stats.aborted_for_life and not stats.life_failed and not stats.cleanup_failed
        if params.get("require_completion"):
            success = success and stats.completed
        if not success:
            if (
                run_mode in {"calibration-rehearsal", "calibration-formal"}
                and not stats.cleanup_failed
            ):
                print(
                    "RealtimeProfilePlay calibration_round_retry=true "
                    f"reason={stats.terminal_reason or '实时演奏引擎未完成'}",
                    flush=True,
                )
                return True
            reason = stats.terminal_reason or "实时演奏引擎未完成"
            record_failure_reason(reason)
            print(f"[任务][实时演奏][演奏][ERROR] {reason}", flush=True)
        return success
