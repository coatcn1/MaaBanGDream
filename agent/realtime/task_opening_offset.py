"""单次外层任务内的开场偏移候选；不修改 Profile，也不参与演奏热路径。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from uuid import UUID


OPENING_SECONDS = 5.0
FIRST_EXECUTION_SECONDS = 10.0
STABLE_SECONDS = 15.0
MAX_SHIFT_MS = 45
MIN_SHIFT_MS = 30


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def task_opening_binding(argv, settings, runtime_options, *, mode, difficulty, device_identity):
    """只消费预武装已核实的设备身份，缺字段时返回空值，不额外查询设备。"""
    task_id = getattr(getattr(argv, "task_detail", None), "task_id", None)
    if isinstance(task_id, bool) or not str(task_id).isdigit() or int(task_id) <= 0:
        return None
    if not isinstance(device_identity, dict) or settings is None or settings.environment is None:
        return None
    try:
        boot_id = str(UUID(device_identity["boot_id"]))
        fingerprint = device_identity["fingerprint"]
        if not isinstance(fingerprint, str) or not fingerprint.strip():
            return None
        settings.environment.validate()
        if settings.environment.engine != "native" or mode not in (
            "cooperative", "versus", "medley", "continuous", "formal", "single", "challenge",
        ) or difficulty not in ("Easy", "Normal", "Hard", "Expert", "Special"):
            return None
        # Profile 含大量几何样本；复用已解析设置和文件身份，避免在黑场消费后读取大文件。
        profile_stat = settings.profile_path.stat()
        profile_identity = (profile_stat.st_size, profile_stat.st_mtime_ns, profile_stat.st_ino)
        exact_settings = asdict(settings)
        exact_settings["profile_path"] = str(settings.profile_path.resolve())
        payload = dict(task_id=int(task_id), boot_id=boot_id, fingerprint=fingerprint,
                       mode=mode, difficulty=difficulty, settings=exact_settings,
                       profile_identity=profile_identity, runtime_options=runtime_options)
        return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                         allow_nan=False).encode("utf-8")).hexdigest()
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return None


def opening_trial_enabled(*, native, rehearsal, params, runtime_options):
    from .runtime_flags import (
        continuous_fast_enabled, early_feedback_enabled, feedback_priority_enabled,
        recovery_guard_enabled,
    )
    return bool(native and not rehearsal and params.get("require_profile", True)
                and not params.get("calibration_report") and not params.get("calibration_resolution")
                and runtime_options.get("native_life_feedback_enabled") is True
                and continuous_fast_enabled() and early_feedback_enabled()
                and feedback_priority_enabled() and recovery_guard_enabled())


def extract_opening_evidence(native_report, *, run_id):
    """离线和生产共用入口：返回首步执行凭据，拒绝曲终累计量和晚到首次作用。"""
    result = {"eligible": False, "reason": "missing-opening-evidence"}
    if not isinstance(native_report, dict) or native_report.get("run_id") != run_id:
        return {**result, "reason": "run-identity-mismatch"}
    anchor = native_report.get("first_action_anchor_s")
    feedback = native_report.get("life_feedback") or {}
    timing = native_report.get("execution_timing") or {}
    if not isinstance(feedback, dict) or not isinstance(timing, dict):
        return result
    events = feedback.get("phase_events") or []
    samples = timing.get("samples") or []
    if not _finite(anchor) or not isinstance(events, (list, tuple)) or not isinstance(samples, (list, tuple)):
        return result
    if feedback.get("enabled") is not True or feedback.get("disabled_reason"):
        return {**result, "reason": "feedback-disabled"}
    uncertainty = native_report.get("clock_uncertainty_ms")
    columns = timing.get("sample_columns")
    if (native_report.get("absolute_drift_valid") is not True
            or native_report.get("clock_mapping_failure")
            or not _finite(uncertainty) or not 0 <= uncertainty <= 1
            or not isinstance(columns, (list, tuple)) or list(columns)[:7] != [
                "action_token", "chunk_sequence", "elapsed_s", "planned_engine_s",
                "actual_engine_s", "signed_drift_ms", "received_engine_s"]):
        return {**result, "reason": "execution-clock-untrusted"}
    requests = [e for e in events if isinstance(e, dict) and e.get("event") == "requested"]
    effects = [e for e in events if isinstance(e, dict) and e.get("event") == "effect-published"]
    if not requests or not effects:
        return result
    first = requests[0]
    first_at, first_delta = first.get("observed_s"), first.get("delta_ms")
    if not _finite(first_at) or not 0 <= first_at - anchor <= OPENING_SECONDS:
        return {**result, "reason": "first-request-not-opening"}
    if not _finite(first_delta) or not MIN_SHIFT_MS <= abs(first_delta) <= MAX_SHIFT_MS:
        return {**result, "reason": "first-step-out-of-bounds"}
    effect = effects[0]
    matching = [e for e in requests if e.get("sequence") == effect.get("sequence")]
    if len(matching) != 1 or effect.get("owner") != "feedback":
        return {**result, "reason": "effect-request-mismatch"}
    request = matching[0]
    request_at = request.get("observed_s")
    if (not _finite(request_at) or not first_at <= request_at <= anchor + FIRST_EXECUTION_SECONDS
            or request.get("delta_ms") != first_delta or effect.get("delta_ms") != first_delta):
        return {**result, "reason": "retry-direction-or-time-mismatch"}
    seen_tokens, seen_frames = set(), set()
    for prior in requests:
        prior_at = prior.get("observed_s")
        if not _finite(prior_at):
            return {**result, "reason": "invalid-request-time"}
        if prior_at > request_at:
            continue
        tokens, frames = prior.get("rapid_action_tokens"), prior.get("rapid_frames")
        grades = prior.get("rapid_grades")
        if (prior.get("owner") != "feedback" or prior.get("delta_ms") != first_delta
                or not isinstance(tokens, (list, tuple)) or not isinstance(frames, (list, tuple))
                or not isinstance(grades, (list, tuple)) or len(tokens) not in (2, 3)
                or len(tokens) != len(frames) or len(tokens) != len(grades)
                or not all(type(v) is int and v > 0 for v in (*tokens, *frames))
                or len(set(tokens)) != len(tokens) or len(set(frames)) != len(frames)
                or seen_tokens.intersection(tokens) or seen_frames.intersection(frames)
                or any(g not in ("GREAT", "GOOD", "BAD", "direction-only") for g in grades)
                or all(g == "direction-only" for g in grades)
                or len(grades) == 2 and "direction-only" in grades):
            return {**result, "reason": "rapid-evidence-reused-or-invalid"}
        seen_tokens.update(tokens)
        seen_frames.update(frames)
        input_rows = []
        for input_token in tokens:
            token_rows = [row for row in samples if isinstance(row, (list, tuple)) and len(row) >= 7
                          and row[0] == input_token and _finite(row[3]) and _finite(row[4])
                          and _finite(row[6]) and anchor - .001 <= row[3]
                          and row[4] <= row[6] <= prior_at]
            if len(token_rows) != 1:
                return {**result, "reason": "rapid-input-execution-unproven"}
            input_rows.append(token_rows[0])
        if any(b[3] <= a[3] + .001 for a, b in zip(input_rows, input_rows[1:])):
            return {**result, "reason": "rapid-inputs-not-independent"}
        if prior is not request and not any(
            e.get("event") == "expired" and e.get("sequence") == prior.get("sequence")
            for e in events if isinstance(e, dict)
        ):
            return {**result, "reason": "opening-request-not-expired"}
    token, chunk, planned = (effect.get("first_affected_action_token"),
                             effect.get("first_affected_chunk_sequence"),
                             effect.get("first_adjusted_due_s"))
    matches = [row for row in samples if isinstance(row, (list, tuple)) and len(row) >= 7
               and row[0] == token and row[1] == chunk and _finite(row[3])
               and _finite(planned) and abs(row[3] - planned) <= .001]
    if len(matches) != 1 or not _finite(matches[0][4]):
        return {**result, "reason": "first-effect-execution-unproven"}
    actual = matches[0][4]
    if not request_at <= actual <= anchor + FIRST_EXECUTION_SECONDS:
        return {**result, "reason": "first-execution-too-late"}
    stable_until = actual + STABLE_SECONDS
    if any(e.get("sequence") != request.get("sequence") and _finite(e.get("observed_s"))
           and request_at < e["observed_s"] <= stable_until for e in requests):
        return {**result, "reason": "opening-not-stable"}
    if not any(isinstance(row, (list, tuple)) and len(row) >= 7 and _finite(row[4])
               and row[4] >= stable_until for row in samples):
        return {**result, "reason": "stable-window-not-observed"}
    return dict(eligible=True, reason="executed-opening-then-stable", delta_ms=float(first_delta),
                request_sequence=request["sequence"], request_elapsed_s=request_at - anchor,
                execution_elapsed_s=actual - anchor, first_request_elapsed_s=first_at - anchor,
                action_token=token, chunk_sequence=chunk, stable_seconds=STABLE_SECONDS)


@dataclass(frozen=True)
class OpeningStart:
    run_id: str
    generation: int
    original_offset_ms: int
    effective_offset_ms: int
    inherited_shift_ms: int
    binding: str | None
    reason: str


class TaskOpeningOffsetState:
    """由一个外层任务实例独占；不写盘，不通过任务句柄或进程全局查找。"""

    def __init__(self):
        self._generation = 0
        self._binding = None
        self._shift_ms = 0
        self._pending = None
        self._inflight = None
        self._last_run_id = None
        self._basis = []
        self.reason = "task-start"

    def reset(self, reason):
        self._binding = self._pending = self._inflight = None
        self._shift_ms = 0
        self._basis = []
        self.reason = str(reason)

    def begin(self, *, run_id, binding, original_offset_ms, enabled=True):
        self._generation += 1
        if self._inflight is not None:
            self.reset("previous-play-unobserved")
        if not enabled or not binding:
            self.reset("trial-disabled" if not enabled else "binding-unavailable")
        elif binding != self._binding:
            self.reset("binding-changed" if self._binding is not None else "task-start")
            self._binding = binding
        start = OpeningStart(str(run_id), self._generation, int(original_offset_ms),
                             int(original_offset_ms) - self._shift_ms, self._shift_ms,
                             self._binding if enabled else None, self.reason)
        self._inflight = start
        return start

    def observe(self, start, native_report, *, completed, stopped=False):
        if start is not self._inflight or start.run_id == self._last_run_id:
            return self.report(start, reason="duplicate-or-stale-report")
        self._inflight = None
        self._last_run_id = start.run_id
        if stopped or not completed:
            self.reset("stopped" if stopped else "play-failed")
            return self.report(start)
        if not start.binding or start.binding != self._binding:
            return self.report(start)
        if not isinstance(native_report, dict):
            self.reset("native-report-unavailable")
            return self.report(start)
        if native_report.get("frozen_timing_offset_ms") != start.effective_offset_ms:
            self.reset("frozen-offset-mismatch")
            return self.report(start)
        if native_report.get("run_id") != start.run_id:
            self.reset("run-identity-mismatch")
            return self.report(start)
        feedback = native_report.get("life_feedback") or {}
        if not isinstance(feedback, dict):
            self.reset("native-report-unavailable")
            return self.report(start)
        events = feedback.get("phase_events") or []
        if not isinstance(events, (list, tuple)):
            self.reset("native-report-unavailable")
            return self.report(start)
        anchor = native_report.get("first_action_anchor_s")
        if start.inherited_shift_ms and _finite(anchor) and any(
            isinstance(e, dict) and e.get("event") == "requested"
            and _finite(e.get("observed_s")) and 0 <= e["observed_s"] - anchor <= OPENING_SECONDS
            and _finite(e.get("delta_ms")) and e["delta_ms"] * start.inherited_shift_ms < 0
            for e in events
        ):
            self.reset("early-reversal")
            return self.report(start)
        evidence = extract_opening_evidence(native_report, run_id=start.run_id)
        if start.inherited_shift_ms:
            if evidence["reason"] in ("feedback-disabled", "execution-clock-untrusted"):
                self.reset(evidence["reason"])
                return self.report(start, evidence=evidence)
            # 继承后冻结相对原 Profile 的一次补偿，不能继续追学下一轮同向 45ms。
            self.reason = "inherited-start-held"
        elif evidence["eligible"]:
            target_shift = start.original_offset_ms - (start.effective_offset_ms - evidence["delta_ms"])
            target_shift = int(round(target_shift))
            if abs(target_shift) > MAX_SHIFT_MS or not -250 <= start.original_offset_ms - target_shift <= 250:
                self._pending = None
                self.reason = "candidate-out-of-bounds"
            elif self._pending is not None and self._pending[0] == target_shift:
                self._shift_ms = target_shift
                self._basis = [self._pending[1], start.run_id]
                self._pending = None
                self.reason = "two-consecutive-openings"
            else:
                self._pending = (target_shift, start.run_id)
                self.reason = "one-qualified-opening"
        else:
            self._pending = None
            self.reason = evidence["reason"]
        return self.report(start, evidence=evidence)

    def report(self, start, *, reason=None, evidence=None):
        return dict(original_offset_ms=start.original_offset_ms,
                    temporary_offset_ms=start.effective_offset_ms,
                    inherited_shift_ms=start.inherited_shift_ms,
                    next_shift_ms=self._shift_ms, next_offset_ms=start.original_offset_ms - self._shift_ms,
                    reason=reason or self.reason, basis_run_ids=list(self._basis),
                    binding=start.binding, evidence=evidence or {}, profile_written=False)
