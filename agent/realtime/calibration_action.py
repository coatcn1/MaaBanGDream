from __future__ import annotations

# 日志通道是附加功能，输出故障不得改变演出、停止或清理结果。
from .optional_diagnostics import safe_print as print, safe_traceback, OptionalDiagnostics

import json
import statistics
import traceback
from datetime import datetime
from pathlib import Path

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

try:
    from ..task_reporting import log_task, record_failure_reason
except ImportError:  # AgentServer imports realtime as a top-level package.
    from task_reporting import log_task, record_failure_reason

from .profile_action import PROJECT_ROOT
from .profile_store import (
    EnvironmentSignature,
    RealtimeProfileStore,
    engine_from_native_flag,
)
from .calibration_session import (
    CalibrationSessionStore,
    FORMAL_STAGE,
    REHEARSAL_STAGES,
)
from .display import display_metrics
from .rehearsal_action import frame_resolution
from .calibration_offset import rehearsal_suggestion
from .result_parser import LiveResult, adjusted_timing_offset
from .runtime_options import (
    calibration_difficulty,
    calibration_resume_mode,
    calibration_song_mode,
    debug_enabled,
    diagnostic_trace_enabled,
    opening_recording_enabled,
    adaptive_diagnostics_enabled,
)
from .difficulty_action import DIFFICULTY_TARGETS
from .live_session import append_current_run_event, current_song_id, current_live_run, update_live_run
from .song_identity import UNKNOWN_SONG_ID


PLAY_NODES = {
    "Easy": "RealtimeLivePlay", "Normal": "RealtimeLivePlayNormal",
    "Hard": "RealtimeLivePlayHard", "Expert": "RealtimeLivePlayExpert",
    "Special": "RealtimeLivePlaySpecial",
}
CALIBRATION_ROUND_ENTRY = "RealtimeCalibrationSingleLive"


def _warm_start_offset(
    store: RealtimeProfileStore,
    difficulty: str,
    fallback: int,
    environment: EnvironmentSignature | None = None,
) -> int:
    """从已钉选/已接受的 Profile 热启动时序偏移，避免每次从 0 重新收敛。

    模拟器输入延迟会随会话漂移 10~30ms，但很少从最优值整体跳变到 0。
    从旧 Profile 起步后，排练结果仍会按 fast/slow 修正，因此热启动只缩短
    收敛路径，不会固化旧值。
    """
    names: list[str] = []
    pinned = store.pinned_profile(difficulty)
    if pinned:
        names.append(pinned)
    names.extend(
        profile["_path"].name
        for profile in store.list_profiles(accepted_only=True)
        if profile.get("difficulty") == difficulty
    )
    for name in names:
        if not name:
            continue
        try:
            profile = store.load(name)
            if environment is not None:
                saved = EnvironmentSignature.from_mapping(profile["environment"])
                if (profile.get("accepted") is not True
                        or not store._same_non_speed_environment(saved, environment)
                        or saved.note_speed != environment.note_speed):
                    continue
        except (OSError, ValueError):
            continue
        settings = profile.get("settings")
        if isinstance(settings, dict) and isinstance(
            settings.get("timing_offset_ms"), (int, float)
        ):
            offset = max(-250, min(250, int(settings["timing_offset_ms"])))
            print(
                f"RealtimeCalibration warm_start={offset} "
                f"profile={name}",
                flush=True,
            )
            return offset
    return int(fallback)


def calibration_round_plan(
    *,
    difficulty: str,
    note_speed: float,
    calibration_debug: bool,
    formal: bool,
    play_node: str,
    offset: int,
    report_path: Path,
    song_mode: str = "current",
    excluded_song_ids: list[str] | None = None,
    diagnostic_trace: bool = True,
    opening_recording: bool = False,
    adaptive_diagnostics: bool = False,
) -> tuple[dict, dict]:
    """Build the self-contained pipeline override for one calibration round."""
    play_params = {
        "difficulty": difficulty, "require_profile": False,
        "target_fps": 60, "timing_offset_ms": offset,
        "debug_recording": calibration_debug,
        "diagnostic_trace": diagnostic_trace,
        "opening_recording": opening_recording,
        "adaptive_diagnostics": adaptive_diagnostics,
        "duration_seconds": 600, "dpi": 240, "game_fps": 60,
        "render_quality": "standard", "note_speed": note_speed,
        "settings_gate_required": True,
        "run_mode": (
            "calibration-formal"
            if formal else "calibration-rehearsal"
        ),
        "wait_for_completion": True, "completion_missing_frames": 120,
        "require_completion": True, "save_result_frame": True,
        "result_back_attempts": 30, "result_back_interval_seconds": 1.5,
        "rehearsal_mode": not formal,
        "calibration_report": str(report_path),
    }
    start_next = [play_node]
    override = {
        "RealtimeLiveFreeLive": {
            "next": ["RealtimeLiveSongSelectMarker"]
        },
        "RealtimeLiveSongSelectMarker": {
            "next": [
                "RealtimeLiveRandomSong"
                if song_mode == "random" else "RealtimeLiveDifficulty"
            ]
        },
        "RealtimeLiveDifficulty": {
            "custom_action_param": {
                "defer_song_title_to_preparation": True,
                "difficulty": difficulty,
                "max_attempts": 3,
                "mode": (
                    "calibration-formal"
                    if formal else "calibration-rehearsal"
                ),
                "note_speed": note_speed,
                "debug_recording": calibration_debug,
                "opening_recording": opening_recording,
            }
        },
        "RealtimeLiveFormalSettingsGate": {
            "custom_action_param": {
                "confirm_preparation_identity": True,
                "difficulty": difficulty,
                "require_profile": False,
                "dpi": 240,
                "game_fps": 60,
                "render_quality": "standard",
            }
        },
        "RealtimeLiveRehearsalSettingsGate": {
            "custom_action_param": {
                "confirm_preparation_identity": True,
                "difficulty": difficulty,
                "require_profile": False,
                "dpi": 240,
                "game_fps": 60,
                "render_quality": "standard",
            }
        },
        "RealtimeLiveRehearsalStart": {"next": start_next},
        "RealtimeLiveFormalStart": {"next": start_next},
        "RealtimeLiveReturnHome": {
            "next": ["RealtimeCalibrationRoundComplete"]
        },
        play_node: {"custom_action_param": play_params},
    }
    if song_mode == "random":
        override["RealtimeLiveRandomSong"] = {
            "custom_action_param": {
                "max_attempts": 12,
                "preserve_filter": True,
                "excluded_song_ids": list(excluded_song_ids or []),
            }
        }
    if formal:
        override["RealtimeLiveFormalModeGate"] = {
            "next": ["RealtimeLiveRehearsalToFormal", "RealtimeLiveFormalReady"]
        }
    return play_params, override


def result_report_snapshot(root: Path) -> dict[str, tuple[int, int]]:
    return {
        path.name: (path.stat().st_mtime_ns, path.stat().st_size)
        for path in root.glob("realtime-result-*.json")
    }


def latest_result_report_since(
    root: Path,
    before: dict[str, tuple[int, int]],
    song_id: str,
) -> dict:
    candidates = sorted(
        root.glob("realtime-result-*.json"),
        key=lambda path: path.name,
        reverse=True,
    )
    for path in candidates:
        signature = (path.stat().st_mtime_ns, path.stat().st_size)
        if before.get(path.name) == signature:
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        return {**result, "song_id": song_id, "survived": True, "completed": True}
    raise RuntimeError("校准单轮未找到本轮已保存的结算报告")


def _persistence_failure(error):
    # Profile Store 会把读取错误包装为 ValueError；只沿原始原因识别实际 IO。
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, (OSError, json.JSONDecodeError)):
            return True
        error = error.__cause__ or error.__context__
    return False


def result_from_mapping(value: dict) -> LiveResult:
    return LiveResult(**{key: value[key] for key in ("perfect", "great", "good", "bad", "miss", "fast", "slow")}, confidence=float(value.get("confidence", 1)))


def formal_validation_passed(
    result: LiveResult,
    *,
    survived: bool,
    completed: bool,
) -> bool:
    return bool(survived and completed and result.miss < 10)


def _activate_accepted_profile(
    store: RealtimeProfileStore,
    session: dict,
    difficulty: str,
) -> str:
    """把正式验证通过的候选设为当前难度实际使用的 Profile。"""

    if session.get("status") != "accepted":
        raise ValueError("只有已通过正式验证的候选 Profile 才能自动启用")
    candidate = str(session.get("candidate_profile") or "").strip()
    if not candidate:
        raise ValueError("校准会话缺少候选 Profile")
    store.pin(difficulty, candidate)
    return candidate


class CalibrationRunner:
    """Pure fixed 3+1 runner used by unit tests and non-persistent callers."""

    def __init__(self, run_round, *, max_attempts: int | None = None):
        self.run_round = run_round
        self.max_attempts = max(1, int(max_attempts or 1))

    def _run_valid_round(self, formal: bool, offset: int, label: str) -> dict:
        last_record: dict = {}
        for attempt in range(1, self.max_attempts + 1):
            last_record = self.run_round(formal, offset)
            if (
                last_record.get("valid") is not False
                and last_record.get("completed") is True
            ):
                return {**last_record, "play_attempt": attempt}
        raise RuntimeError(
            f"{label}结算无效，已尝试 {self.max_attempts} 次"
        )

    def run(self, initial_offset: int = 0):
        offset = int(initial_offset)
        rehearsals: list[dict] = []
        suggestions: list[int] = []
        for index in range(3):
            record = self._run_valid_round(
                False,
                offset,
                f"排练{index + 1}",
            )
            result = result_from_mapping(record)
            round_initial_offset = offset
            effective_offset = int(record.get("timing_offset_ms", round_initial_offset))
            suggested_offset = adjusted_timing_offset(effective_offset, result)
            offset = max(
                round_initial_offset - 15,
                min(round_initial_offset + 15, suggested_offset),
            )
            record = {
                **record,
                "passed": True,
                "initial_timing_offset_ms": round_initial_offset,
                "suggested_timing_offset_ms": offset,
            }
            rehearsals.append(record)
            suggestions.append(offset)
        offset = int(round(statistics.median(suggestions)))
        candidate = self._run_valid_round(True, offset, "正式验证")
        result = result_from_mapping(candidate)
        formal = {
            **candidate,
            "passed": formal_validation_passed(
                result,
                survived=bool(candidate["survived"]),
                completed=bool(candidate["completed"]),
            ),
        }
        return offset, rehearsals, formal


@AgentServer.custom_action("RealtimeCalibrationRun")
class RealtimeCalibration(CustomAction):
    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        try:
            params = json.loads(argv.custom_action_param or "{}")
            params["opening_recording"] = opening_recording_enabled(argv)
            params["adaptive_diagnostics"] = adaptive_diagnostics_enabled(argv)
            return self._run(context, params)
        except InterruptedError as exc:
            if context.tasker.stopping:
                print(
                    f"RealtimeCalibration stopped=true reason={exc}",
                    flush=True,
                )
                return True
            safe_traceback()
            record_failure_reason(f"实时演奏校准中断：{exc}")
            print(f"RealtimeCalibration failed=InterruptedError: {exc}", flush=True)
            return False
        except Exception as exc:
            if context.tasker.stopping:
                return True
            safe_traceback()
            record_failure_reason(
                f"实时演奏校准异常：{type(exc).__name__}: {exc}"
            )
            print(f"RealtimeCalibration failed={type(exc).__name__}: {exc}", flush=True)
            return False

    def _run(self, context: Context, params: dict) -> bool:
        difficulty = calibration_difficulty()
        if difficulty not in DIFFICULTY_TARGETS:
            raise ValueError(f"不支持的难度: {difficulty}")
        store = RealtimeProfileStore(PROJECT_ROOT / "profiles")
        runtime_options = store.runtime_options()
        note_speed = float(runtime_options["calibration_note_speeds"][difficulty])
        play_failure_retry_count = int(
            runtime_options.get("play_failure_retry_count", 1)
        )
        play_node = PLAY_NODES[difficulty]
        calibration_debug = debug_enabled()
        calibration_trace = diagnostic_trace_enabled()
        song_mode = calibration_song_mode()
        resume_mode = calibration_resume_mode()
        round_number = 0

        controller = context.tasker.controller
        image = controller.post_screencap().wait().get()
        if context.tasker.stopping:
            raise InterruptedError("校准已停止")
        resolution, dpi = display_metrics(controller, frame_resolution(image), runtime_options)
        if context.tasker.stopping:
            raise InterruptedError("校准已停止")
        signature = EnvironmentSignature(
            resolution, dpi, 60, "standard", note_speed,
            engine=engine_from_native_flag(
                runtime_options.get("native_realtime_enabled", False)
            ),
        )
        session_store = CalibrationSessionStore(
            PROJECT_ROOT / "profiles" / "calibration-sessions",
            store,
        )
        selected_song = current_song_id()
        if selected_song == UNKNOWN_SONG_ID:
            selected_song = None
        initial_offset_ms = _warm_start_offset(
            store,
            difficulty,
            int(params.get("timing_offset_ms", 0)),
            environment=signature,
        )
        session = session_store.start(
            difficulty=difficulty,
            song_mode=song_mode,
            environment=signature,
            initial_offset_ms=initial_offset_ms,
            current_song_id=selected_song,
            resume_mode=resume_mode,
        )
        print(
            f"RealtimeCalibration session={session['session_id']} "
            f"resume={resume_mode} next={session['next_stage']} "
            f"profile={session['candidate_profile']}",
            flush=True,
        )

        def run_round(
            formal: bool,
            offset: int,
            report_path: Path,
        ) -> dict:
            nonlocal round_number
            round_number += 1
            if context.tasker.stopping:
                raise InterruptedError("校准已停止")
            print(
                f"RealtimeCalibration round={round_number} start "
                f"mode={'formal' if formal else 'rehearsal'} "
                f"entry={CALIBRATION_ROUND_ENTRY} offset={offset}ms",
                flush=True,
            )
            if current_live_run() is not None:
                update_live_run(play_completed=False)
            try:
                reports_before = result_report_snapshot(PROJECT_ROOT / "screencap")
            except OSError as exc:
                reports_before = None
                print(f"RealtimeCalibration report_baseline_warning={exc}", flush=True)
            play_params, override = calibration_round_plan(
                difficulty=difficulty,
                note_speed=note_speed,
                calibration_debug=calibration_debug,
                diagnostic_trace=calibration_trace,
                opening_recording=bool(params.get("opening_recording",False)),
                adaptive_diagnostics=bool(params.get("adaptive_diagnostics", False)),
                formal=formal,
                play_node=play_node,
                offset=offset,
                report_path=report_path,
                song_mode=song_mode,
                excluded_song_ids=list(session.get("used_song_ids", [])),
            )
            for node in ("RealtimeLiveFormalSettingsGate", "RealtimeLiveRehearsalSettingsGate", play_node):
                override[node]["custom_action_param"].update(
                    calibration_resolution=list(signature.resolution), dpi=signature.dpi,
                )
            detail = context.run_task(CALIBRATION_ROUND_ENTRY, override)
            if context.tasker.stopping:
                raise InterruptedError("校准已停止")
            if detail is None or not detail.status.succeeded:
                # 生命归零是游戏结果而不是技术故障：先读本轮报告，命中时
                # 直接返回，避免把死亡误判成可重试的技术失败。
                try:
                    if report_path.exists():
                        report = json.loads(
                            report_path.read_text(encoding="utf-8")
                        )
                        if report.get("result_status") == "life_failed":
                            report["valid"] = False
                            report["completed"] = False
                            report["life_failed"] = True
                            return report
                except (OSError, json.JSONDecodeError):
                    pass
                status = None if detail is None else detail.status
                return {
                    "valid": False,
                    "completed": bool(current_live_run() and current_live_run().play_completed),
                    "technical_reason": f"校准单轮 Maa 任务执行失败: {status}",
                }
            try:
                if not report_path.exists() and reports_before is None:
                    raise OSError("缺少本轮报告且历史报告基线不可用，拒绝复用旧报告")
                report = (
                    json.loads(report_path.read_text(encoding="utf-8"))
                    if report_path.exists()
                    else latest_result_report_since(
                        PROJECT_ROOT / "screencap", reports_before,
                        current_song_id(),
                    )
                )
            except Exception as exc:
                return {
                    "valid": False,
                    "completed": bool(current_live_run() and current_live_run().play_completed),
                    "technical_reason": f"结算报告不可用: {type(exc).__name__}: {exc}",
                }
            report["valid"] = bool(
                report.get("valid", report.get("result_status", "stable") == "stable")
            )
            print(
                f"RealtimeCalibration round={round_number} complete "
                f"song={report['song_id']} hit_rate={report.get('hit_rate')}",
                flush=True,
            )
            return report

        try:
            while session.get("next_stage") is not None:
                stage = str(session["next_stage"])
                formal = stage == FORMAL_STAGE
                offset = int(session.get("current_offset_ms", 0))
                report_path = PROJECT_ROOT / (
                    "screencap/calibration-round-"
                    f"{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}.json"
                )
                try:
                    session = session_store.begin_round(
                        session,
                        stage,
                        offset,
                        report_path=str(report_path),
                    )
                except Exception as exc:
                    if context.tasker.stopping:
                        return True
                    if not _persistence_failure(exc):
                        raise
                    pending = session.get("attempts", [])
                    if not pending or pending[-1].get("status") != "running" or pending[-1].get("stage") != stage:
                        raise
                    print(f"RealtimeCalibration begin_round_warning={type(exc).__name__}: {exc}; memory_stage={stage}", flush=True)
                record = None
                for play_attempt in range(1, play_failure_retry_count + 2):
                    attempt_report_path = (
                        report_path
                        if play_attempt == 1
                        else PROJECT_ROOT / (
                            "screencap/calibration-round-"
                            f"{datetime.now().strftime('%Y%m%d-%H%M%S-%f')}"
                            f"-retry-{play_attempt - 1}.json"
                        )
                    )
                    try:
                        record = run_round(
                            formal,
                            offset,
                            attempt_report_path,
                        )
                    except InterruptedError:
                        raise
                    except Exception as exc:
                        record = {
                            "valid": False,
                            "completed": bool(current_live_run() and current_live_run().play_completed),
                            "technical_reason": (
                                f"{type(exc).__name__}: {exc}"
                            ),
                        }
                    record["play_attempt"] = play_attempt
                    record["play_attempt_limit"] = play_failure_retry_count + 1
                    if record.get("life_failed"):
                        break
                    if record.get("completed") is True:
                        # 演出完成凭据独立于成绩；不能为了重写报告重演已完成的歌曲。
                        break
                    if play_attempt <= play_failure_retry_count:
                        retry_reason = (
                            record.get("technical_reason")
                            or record.get("reason")
                            or "unknown"
                        )
                        try:
                            append_current_run_event(
                                PROJECT_ROOT,
                                "retry",
                                "scheduled",
                                details={
                                    "mode": "calibration",
                                    "stage": stage,
                                    "attempt": play_attempt + 1,
                                    "attempt_limit": play_failure_retry_count + 1,
                                    "reason": retry_reason,
                                },
                            )
                        except Exception as evidence_error:
                            print(
                                "RealtimeCalibration retry_evidence_failed="
                                f"{type(evidence_error).__name__}: {evidence_error}",
                                flush=True,
                            )
                        print(
                            "RealtimeCalibration round_retry=true "
                            f"stage={stage} attempt={play_attempt + 1}/"
                            f"{play_failure_retry_count + 1} reason="
                            f"{retry_reason}",
                            flush=True,
                        )
                assert record is not None
                suggested = offset
                if record.get("valid") is not False and record.get("completed") is True:
                    try:
                        result = result_from_mapping(record)
                        if not formal:
                            suggested = rehearsal_suggestion(record, result, offset)
                            print(
                                f"RealtimeCalibration source={record['calibration_offset_source']} "
                                f"initial_ms={offset} phase_ms={record['calibration_phase_ms']} "
                                f"candidate_ms={suggested}", flush=True,
                            )
                        elif (record.get("native") or {}).get("life_feedback", {}).get("enabled"):
                            raise ValueError("正式验证启用了局内微调，无法确认固定偏移")
                    except (KeyError, TypeError, ValueError) as exc:
                        record["valid"] = False
                        record["technical_reason"] = f"成绩报告字段不可用：{type(exc).__name__}: {exc}"
                try:
                    session = session_store.finish_round(
                        session,
                        stage,
                        record,
                        suggested_offset_ms=suggested,
                        termination_reason=(
                            record.get("technical_reason") or record.get("reason")
                        ),
                    )
                except Exception as exc:
                    if context.tasker.stopping:
                        return True
                    if not _persistence_failure(exc):
                        raise
                    # finish_round 已更新内存阶段；必要身份/死亡分支仍由下方状态判断。
                    print(f"RealtimeCalibration persistence_warning={type(exc).__name__}: {exc}; "
                          f"pending_stage={session.get('next_stage')}; continuing_in_memory=true", flush=True)
                if session["status"] == "paused":
                    reason = str(
                        session.get("terminal_reason")
                        or "校准单轮结算无效"
                    )
                    if (
                        record.get("valid") is False and record.get("completed") is True
                        and not record.get("life_failed")
                        and (not formal or record.get("survived", True))
                    ):
                        # 排练允许归零后打完。缺成绩只保留待续阶段，正式归零仍按失败处理。
                        print(
                            f"[任务][实时演奏校准][结算][WARNING] 成绩未确认，校准已暂停（{stage}）。"
                            "未启用新 Profile，下次可选择自动续跑。",
                            flush=True,
                        )
                        print(f"RealtimeCalibration result_warning={reason}; pending_stage={stage}; profile_not_accepted=true", flush=True)
                        return True
                    record_failure_reason(
                        f"实时演奏校准暂停于 {stage}：{reason}；"
                        "下次选择自动续跑会从本阶段继续"
                    )
                    print(
                        f"RealtimeCalibration paused stage={stage} "
                        f"reason={reason}",
                        flush=True,
                    )
                    return False
        except InterruptedError:
            OptionalDiagnostics().call("calibration-stop-save", lambda: session_store.stop(session), during_cleanup=True)
            raise

        accepted = session.get("status") == "accepted"
        print(
            f"RealtimeCalibration session={session['session_id']} "
            f"status={session['status']} profile={session['candidate_profile']} "
            f"offset={session['current_offset_ms']}ms",
            flush=True,
        )
        if not accepted:
            formal = next(
                (
                    item.get("result", {})
                    for item in reversed(session.get("attempts", []))
                    if item.get("stage") == FORMAL_STAGE
                ),
                {},
            )
            if formal.get("life_failed"):
                record_failure_reason(
                    "实时演奏校准正式验证未通过：演出中生命值归零"
                    "（打击整体偏慢），候选 Profile 已保留但未接受"
                )
            else:
                record_failure_reason(
                    "实时演奏校准正式验证未通过："
                    f"miss={formal.get('miss', '未知')}，要求 miss < 10；"
                    "候选 Profile 已保留但未接受"
                )
        else:
            if context.tasker.stopping:
                return True
            try:
                # 最终候选必须真实落盘并读回接受凭据；内存 accepted 不能直接驱动 pin。
                session_store._update_candidate(session)
                persisted = store.load(session["candidate_profile"])
                if persisted.get("accepted") is not True or persisted.get("calibration_session") != session.get("session_id"):
                    raise RuntimeError("候选 Profile 未读回本会话的正式验证接受凭据")
                activated_profile = _activate_accepted_profile(store, session, difficulty)
            except Exception as exc:
                if context.tasker.stopping:
                    return True
                if not _persistence_failure(exc):
                    raise
                print(f"RealtimeCalibration activation_warning={type(exc).__name__}: {exc}; "
                      "正式验证已完成，Profile 未确认写入或启用，请检查保存状态", flush=True)
                return True
            log_task(
                "实时演奏校准",
                "结束",
                "SUCCESS",
                "✅ 实时演奏校准成功：正式验证通过，Profile 已接受"
                f"并启用（{activated_profile}，"
                f"offset={session.get('current_offset_ms')}ms）",
            )
        return accepted
