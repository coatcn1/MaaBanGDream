from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from .chart_repository import REGIONAL_LEVEL_DRIFT_TRIAL_ENV, configure_regional_level_drift_trial
from .profile_store import RealtimeProfileStore


NATIVE_TIMING_TRIAL_ARG = "--native-timing-trial"
VISUAL_OBSERVE_ONLY_ARG = "--visual-observe-only"
VISUAL_JOINT_ARG = "--visual-joint-feedback"
VISUAL_SEVERE_ARG = "--visual-severe-recovery"
ADAPTIVE_RANDOM_GREAT_ARG = "--adaptive-random-great"
EARLY_FEEDBACK_ARG = "--early-feedback"
RECOVERY_GUARD_ARG = "--recovery-guard"
FEEDBACK_PRIORITY_ARG = "--feedback-priority"
CONTINUOUS_FAST_ARG = "--continuous-fast-feedback"
DISABLE_NATIVE_TIMING_COMPENSATION_ARG = "--disable-native-timing-compensation"
NATIVE_TIMING_TRIAL_ENV = "MAABANGDREAM_NATIVE_TIMING_TRIAL"
NATIVE_WAIT_JITTER_TRIAL_ENV = "MAABANGDREAM_NATIVE_WAIT_JITTER_TRIAL"
NATIVE_START_SHAPE_TRIAL_ENV = "MAABANGDREAM_NATIVE_START_SHAPE_TRIAL"
REGIONAL_LEVEL_DRIFT_TRIAL_ARG = "--regional-level-drift-trial"
DISABLE_REGIONAL_LEVEL_DRIFT_ARG = "--disable-regional-level-drift"
COOPERATIVE_MEMBER_LOADING_GUARD_TRIAL_ARG = "--cooperative-member-loading-guard-trial"
COOPERATIVE_MEMBER_LOADING_GUARD_TRIAL_ENV = "MAABANGDREAM_COOPERATIVE_MEMBER_LOADING_GUARD_TRIAL"
# 旧入口只为兼容启动脚本保留，保护状态以持久化运行选项为准。

_native_timing_trial_enabled = False
_visual_observe_only = False
_visual_joint = False
_visual_severe = False
_adaptive_random_great = False
_continuous_fast = False
_feedback_priority = False
_early_feedback = False
_recovery_guard = False


def configure_agent_runtime_flags(arguments: Sequence[str]) -> dict[str, bool]:
    """配置已验收的补偿和本次进程显式启用的开发候选。"""

    global _native_timing_trial_enabled, _visual_observe_only, _visual_joint, _visual_severe
    global _adaptive_random_great, _continuous_fast, _feedback_priority, _early_feedback, _recovery_guard
    # 只接受开发启动器显式传参，避免正式进程继承调试环境或上次配置。
    _visual_observe_only = VISUAL_OBSERVE_ONLY_ARG in arguments
    _visual_joint = not _visual_observe_only and VISUAL_JOINT_ARG in arguments
    _visual_severe = _visual_joint and VISUAL_SEVERE_ARG in arguments
    _adaptive_random_great = ADAPTIVE_RANDOM_GREAT_ARG in arguments
    _early_feedback = EARLY_FEEDBACK_ARG in arguments
    _recovery_guard = RECOVERY_GUARD_ARG in arguments
    _feedback_priority = FEEDBACK_PRIORITY_ARG in arguments
    _continuous_fast = CONTINUOUS_FAST_ARG in arguments
    _native_timing_trial_enabled = not (
        DISABLE_NATIVE_TIMING_COMPENSATION_ARG in arguments
        or os.environ.get(NATIVE_TIMING_TRIAL_ENV) == "0"
    )
    # 保留旧启用入口；关闭参数始终优先，普通启动默认使用已验收的身份规则。
    regional_level_drift_trial = (
        DISABLE_REGIONAL_LEVEL_DRIFT_ARG not in arguments
        and (
            REGIONAL_LEVEL_DRIFT_TRIAL_ARG in arguments
            or os.environ.get(REGIONAL_LEVEL_DRIFT_TRIAL_ENV) != "0"
        )
    )
    configure_regional_level_drift_trial(regional_level_drift_trial)
    return {
        "native_timing_compensation": _native_timing_trial_enabled,
        "visual_observe_only": _visual_observe_only,
        "visual_joint": _visual_joint,
        "visual_severe": _visual_severe,
        "adaptive_random_great": _adaptive_random_great,
        "early_feedback": _early_feedback,
        "recovery_guard": _recovery_guard,
        "feedback_priority": _feedback_priority,
        "continuous_fast": _continuous_fast,
        "regional_level_drift_trial": regional_level_drift_trial,
        "cooperative_member_loading_guard_enabled": cooperative_member_loading_guard_enabled(),
        "deprecated_cooperative_member_loading_guard_trial_requested": (
            COOPERATIVE_MEMBER_LOADING_GUARD_TRIAL_ARG in arguments
            or os.environ.get(COOPERATIVE_MEMBER_LOADING_GUARD_TRIAL_ENV) == "1"
        ),
    }


def adaptive_random_great_enabled() -> bool:
    return _adaptive_random_great


def recovery_guard_enabled() -> bool:
    return _recovery_guard


def early_feedback_enabled() -> bool:
    return _early_feedback


def feedback_priority_enabled() -> bool:
    return _feedback_priority


def continuous_fast_enabled() -> bool:
    return _continuous_fast


def visual_observe_only_enabled() -> bool:
    return _visual_observe_only


def visual_joint_enabled() -> bool:
    return _visual_joint


def visual_severe_enabled() -> bool:
    return _visual_joint and _visual_severe


def native_timing_compensation_enabled() -> bool:
    """返回当前 Agent 进程实际启用的 Native timing 补偿状态。"""

    return _native_timing_trial_enabled


def native_wait_jitter_trial_enabled() -> bool:
    """等待成本异常值候选未经过真机验收，仅由本次进程显式启用。"""
    return os.environ.get(NATIVE_WAIT_JITTER_TRIAL_ENV) == "1"


def native_start_shape_trial_enabled() -> bool:
    """首音二维转场候选默认关闭，仅允许本进程显式离线或真机验收。"""
    return os.environ.get(NATIVE_START_SHAPE_TRIAL_ENV) == "1"


def cooperative_member_loading_guard_enabled() -> bool:
    """启动诊断读取持久选项；旧 trial 参数和环境变量已废弃，不覆盖界面。"""
    return RealtimeProfileStore(
        Path(__file__).resolve().parents[2] / "profiles"
    ).runtime_options()["cooperative_member_loading_guard_enabled"]
