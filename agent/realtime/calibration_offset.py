"""从排练的冻结偏移和执行回执生成一次性正式验证候选。"""

import math

from .result_parser import LiveResult, adjusted_timing_offset


def _executed_phase_ms(record, initial):
    native = record.get("native", {})
    feedback = native.get("life_feedback", {})
    effect = feedback.get("last_applied_effect")
    status = feedback.get("phase_status") or {}
    if effect is None:
        if (status.get("cumulative_phase_ms", 0) != 0
                or status.get("state") == "applied"
                or feedback.get("summary", {}).get("applied_requests", 0)):
            raise ValueError("缺少局内微调应用回执")
        return None

    # 最新累计量已包含所有前序步幅。最后一个请求可能被撤销，不能用它的 delta 替代。
    phase = effect["owner_cumulative_phase_ms"]
    run_id = record.get("run_id")
    if not (record.get("mode") == "calibration-rehearsal"
            and record.get("engine_mode") == "native"
            and run_id and run_id == effect["run_id"] == status["run_id"]
            and native["frozen_timing_offset_ms"] == initial == record["initial_timing_offset_ms"]
            and feedback["enabled"] is True and feedback["ordinary_single_tap_enabled"] is True
            and effect["state"] == "applied" and effect["owner"] == "feedback"
            and effect["feedback_source"] == "ordinary-single-tap"
            and abs(phase) <= 200 and int(phase) == phase
            and math.isclose(phase, effect["cumulative_phase_ms"], abs_tol=1e-6)
            and math.isclose(phase, status["cumulative_phase_ms"], abs_tol=1e-6)):
        raise ValueError("局内微调与本次排练的身份、偏移或累计量不符")

    # 请求获准、等待安全间隔、发布切片均不足以证明按键已执行。
    timing = native["execution_timing"]
    columns = timing["sample_columns"]
    token, chunk, actual = (columns.index(key) for key in (
        "action_token", "chunk_sequence", "actual_engine_s"))
    if not any(row[token] == effect["first_affected_action_token"]
               and row[chunk] == effect["first_affected_chunk_sequence"]
               and math.isfinite(row[actual]) for row in timing["samples"]):
        raise ValueError("缺少局内微调首个受影响按键的执行回执")
    return int(phase)


def rehearsal_suggestion(record: dict, result: LiveResult, initial: int) -> int:
    """重复读报告时始终从冻结值重算，不把已有候选当作起点。"""
    try:
        phase = _executed_phase_ms(record, initial)
    except (AttributeError, IndexError, KeyError, TypeError, OverflowError, ValueError) as exc:
        raise ValueError(f"排练微调证据不完整，保留待续阶段：{exc}") from exc
    # 归零且未达到正式 MISS 门槛时，仅在整曲至少四分之一的判定带方向、
    # 一侧占至少四分之三且与净调整相反时，否决局部样本给出的反向候选。
    # 从冻结值独立估算，不把整曲修正叠加在已经移动过的时间轴上。
    directional = result.fast + result.slow
    conflict = (
        phase is not None and record.get("survived") is False and result.miss >= 10
        and directional * 4 >= result.total
        and abs(result.slow - result.fast) * 2 >= directional
        and phase * (result.slow - result.fast) > 0
    )
    if conflict:
        suggested = adjusted_timing_offset(initial, result)
        source = "result-phase-conflict"
    elif phase is None:
        effective = int(record.get("timing_offset_ms", initial))
        raw = adjusted_timing_offset(effective, result)
        suggested = max(initial - 60, min(initial + 60, raw))
        source = "result"
    else:
        # 时间轴负值提前，Profile 正值提前。即使净相位为零，整曲也混有调整前后的判定。
        suggested = max(-250, min(250, initial - phase))
        source = "executed-phase"
    record.update(calibration_offset_source=source, calibration_phase_ms=phase,
                  suggested_timing_offset_ms=suggested)
    return suggested
