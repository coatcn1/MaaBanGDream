"""已执行普通 TAP 组后的连续方向观测；每一步等待真实效果后重新取证。"""

from collections import Counter, deque
from dataclasses import asdict, replace
import math

import numpy as np

from .timing_feedback import TimingFeedback, TimingFeedbackDetector, probe_judgement_feedback
from .native_clocked_feedback import ClockedFeedbackEvidence
from .native_visual_refresh import NativeVisualRefreshEvidence
from .native_feedback_ticket import DEFAULT_FEEDBACK_INITIAL_STEP_MS, calibration_step_ms, validate_feedback_initial_step
from .native_visual_evidence import VisualEvidence
from .native_rapid_feedback import RapidFeedback, WINDOW_S
from .native_judgement_grade import prepare_rapid_grade, rapid_judgement_grade
from .runtime_flags import recovery_guard_enabled, early_feedback_enabled, visual_joint_enabled, visual_severe_enabled


class NativeLifeFeedback:
    SNIFF_CAPACITY = 256
    RENDER_WAIT_SECONDS = .025
    TICKET_TTL_SECONDS = .2
    SAMPLE_INTERVAL_SECONDS = .03
    SIMPLE_DIRECTION_LIFETIME_SECONDS = 1.0
    SIMPLE_DIRECTION_CLEAR_PIXELS = 400
    # 稀疏方向票有独立寿命，不延长截图图龄、目标寿命或已接受请求的有效期。
    VOTE_WINDOW_SECONDS = 10.0
    INITIAL_VOTE_GRACE_SECONDS = 12.0
    INITIAL_SECOND_VOTE_MAX_AGE_SECONDS = 4.0
    FAST_SECOND_DEADLINE_SECONDS = 12.
    FAST_THIRD_DEADLINE_SECONDS = 20.
    FAST_SECOND_MAX_AGE_SECONDS = 9.
    FAST_REFRESH_WINDOW_SECONDS = 5.
    DENSE_GROUP_MAX_INTERVAL_SECONDS = .5
    DENSE_VOTE_SEPARATION_SECONDS = 1.0
    DENSE_MIN_PIXEL_SPREAD = 300
    LOCAL_TARGET_REJECTIONS = frozenset({"new-judgement-overwrote-ticket",
        "published-judgement-may-cover-frame", "ticket-expired", "frame-before-target-render",
        "before-observation-epoch"})

    def __init__(self, backend, *, detector=None):
        self.backend = backend
        self._simple = bool(getattr(backend, '_simple_single_tap_feedback', False))
        self._initial_step_ms = validate_feedback_initial_step(
            getattr(backend, '_life_feedback_initial_step_ms', DEFAULT_FEEDBACK_INITIAL_STEP_MS))
        self._single_tap_burst = False
        self._single_tap_capture_after = float('-inf')
        self._single_tap_request_s = None
        self._single_tap_failed_prefetch = False
        self._target_capture_attempts = 0
        self._target_valid_frames = 0
        self._single_tap_first_effect = False
        self._calibration_feedback = self._simple and getattr(backend, "_calibration_feedback", False)
        self._continuous_fast = (self._simple and not self._calibration_feedback
            and bool(getattr(backend, "_continuous_fast_feedback", False)))
        self._feedback_priority = self._continuous_fast and bool(getattr(backend, "_feedback_priority", False))
        self._early_feedback = self._feedback_priority and early_feedback_enabled()
        self._followup_enabled = self._continuous_fast and recovery_guard_enabled()
        self._rapid = (RapidFeedback() if self._early_feedback and self._followup_enabled
            and getattr(getattr(backend, '_feedback_tickets', None), 'rapid_enabled', False) else None)
        self._rapid_grade = None
        if self._rapid is not None:
            try:
                prepare_rapid_grade()
                self.VOTE_WINDOW_SECONDS = WINDOW_S
            except Exception:
                self._rapid = None
        self._followup_votes = deque(maxlen=2)
        self._followup_window = self._followup_base = None
        self._fast_origin = None
        self._fast_refreshes = deque(maxlen=12)
        self._fast_second_confirmed = False
        self._calibration_vote_grade = None
        self._calibration_frame_grade = None
        self._ordinary_frame_grade = None
        # 显示寿命独立于票据、投票及相位槽；丢票或换阶段不能把旧字样变成新判定。
        self._simple_direction_upper = {}
        self._simple_direction_clear_upper = {}
        self._simple_direction_new = False
        self._target_direction_onset = None
        self._target_retrying = False
        self._deferred_simple = None
        self._deferred_dense_pixels = None
        self._visual_evidence = None
        self._visual_evidence_fence_s = float('-inf')
        self._joint_attempted = False
        self._joint_request_sequence = None
        self._joint_request_observed_s = None
        self._joint_source = 'joint-two-vote-visual'
        self._severe_attempts = 0
        self._severe_window = None
        self._severe_base = (0., None)
        self._severe_epoch = None
        self._severe_vote_fence_s = float('-inf')
        self._dense_frame_pixels = (0, 0)
        self._dense_group = deque(maxlen=3)
        self._dense_warmup_upper = None
        self._dense_warmup_context = None
        self._dense_counted_upper = float('-inf')
        self._dense_counted_token = -1
        self._dense_qualified_token = None
        self._dense_qualified_group = None
        self._counted_vote_records = deque(maxlen=64)
        self._grade_extractor = detector
        if self._simple and detector is None:
            from .native_judgement_grade import OrdinaryVisualExtractor
            self._grade_extractor = OrdinaryVisualExtractor()
        self.events = deque(maxlen=128)
        self.sniff_records = deque(maxlen=self.SNIFF_CAPACITY)
        self.sniff_dropped = 0
        self.summary = Counter()
        if self._simple:
            self.summary['burst_single_tap_sampling'] = 0
        self.ignored_reasons = Counter()
        self.scene_valid = False
        self.last_sequence = -1
        self.last_fresh_at = None
        self.frame_evidence = {}
        self.life_evidence = {}
        self.votes = deque(maxlen=3)
        self._initial_vote_grace_pair = None
        self._initial_vote_grace_deadline = None
        self._pending_frame_at = None
        self._frame_upper_s = None
        self.qualified_direction = None
        self.qualified_at = None
        self._expected_run_id = getattr(backend, "_run_id", None)
        self._phase_status = None
        self._pending_observed_s = None
        self._pending_sequence = None
        self._effect_status = None
        self._seen_effect_sequence = None
        self._blocked_direction = None
        self._terminal_phase_reason = None
        self._last_status_notice = None
        self._slot_epoch = None
        self._status_trusted = False
        self._owned_sequences = deque(maxlen=64)
        self._last_applied_sequence = None
        self._last_submit_s = float("-inf")
        self._target = None
        self._target_blank = False
        self._target_capture_due = None
        self._target_prefetched = False
        self._consumed_tokens = deque(maxlen=128)
        self._blank_baseline = None
        self._last_blank_at = None
        self._guard_active = False
        self._guard_epoch = 0
        self._phase_effect_epoch = None
        self._phase_effect_unresolved = False
        self._seen_cumulative_phase_ms = None
        self._minimum_target_actual_s = float("-inf")
        self.disabled_reason = None
        self.burst_started_at = None
        self.last_sniff = None
        self.roi_worthy = False
        self._clocked = ClockedFeedbackEvidence(backend) if getattr(backend, '_native_clock_trial', False) and not self._simple else None
        self._visual_refresh = (NativeVisualRefreshEvidence(backend)
            if (not self._simple and getattr(backend, '_native_clock_trial', False) and getattr(backend, 'life_feedback_enabled', False)
                and getattr(backend, '_native_visual_refresh_enabled', False)) else None)
        self._visual_refresh_context = None
        self._visual_refresh_capture_due = float('-inf')
        self._clocked_key = None
        self._clocked_capture_due = float('-inf')
        self._clocked_capture_token = None
        self._clocked_capture_attempts = {}
        self._clocked_selected_due = None
        self._clocked_provenance = None

    def active(self, now):
        return False

    def finish_due(self, now):
        return False

    def _state(self):
        reader = getattr(self.backend, "feedback_observation_snapshot", None)
        return reader() if callable(reader) else None

    def _forget_fast_origin(self):
        self._fast_origin = None
        self._fast_second_confirmed = False
        self._fast_refreshes.clear()

    def _clear_trend(self, reason, *, revoke=True):
        if self._rapid is not None:
            self._rapid.clear()
        self._followup_votes.clear()
        self._forget_fast_origin()
        self.set_visual_evidence(None, _revoke_joint=False)
        self._reset_dense_group(reason)
        self._dense_warmup_upper = self._dense_warmup_context = None
        self._drop_deferred_simple(reason)
        self.votes.clear()
        self._initial_vote_grace_pair = self._initial_vote_grace_deadline = None
        self._calibration_vote_grade = None
        self.qualified_direction = self.qualified_at = None
        if revoke:
            revoke_request = getattr(self.backend, "revoke_future_phase", None)
            if callable(revoke_request):
                revoke_request(reason)

    def _expire_votes(self, now):
        if self._rapid is not None:
            self._rapid.expire(now)
        expired = 0
        while self.votes and now - self.votes[0][2] > self.VOTE_WINDOW_SECONDS:
            if self._initial_grace_holds(now):
                break
            self.votes.popleft()
            self._forget_fast_origin()
            self._initial_vote_grace_pair = self._initial_vote_grace_deadline = None
            expired += 1
        if expired:
            self.qualified_direction = self.qualified_at = None
            self.summary["expired_direction_votes"] += expired
            self._event(dict(event="direction-votes-expired", timestamp=now, count=expired,
                             window_seconds=self.VOTE_WINDOW_SECONDS))

    def _fast_first_supported(self, end):
        # 未归属的 FAST 只能佐证趋势，不能投票。第二票或常规到期后不再补证第一段。
        start = self.votes[0][2]
        cutoff = min(start + self.VOTE_WINDOW_SECONDS, end)
        times = [t for t in self._fast_refreshes if t < cutoff]
        return (end <= start + self.FAST_SECOND_DEADLINE_SECONDS and len(times) >= 3
            and times[-1] - times[0] >= 2. and cutoff - times[-1] <= 3.)

    def _initial_grace_holds(self, now):
        if self._rapid is not None:
            return False
        if self._fast_origin and not self._single_tap_first_effect and self.votes[0][1] == self._fast_origin[0]:
            if len(self.votes) == 1:
                return self._fast_first_supported(now)
            if self._fast_second_confirmed:
                first, second = self.votes[0], self.votes[1]
                # 第二段也须独立清空重现。宽限从两张原票计时，不从最后一张截图滚动续期。
                deadline = min(first[2] + self.FAST_THIRD_DEADLINE_SECONDS,
                    second[2] + self.FAST_SECOND_MAX_AGE_SECONDS)
                if (now <= deadline and len(self._fast_refreshes) >= 2
                        and self._fast_refreshes[-1] - self._fast_refreshes[0] >= 1.
                        and self._fast_refreshes[-1] >= second[2] + 3.):
                    if self._initial_vote_grace_deadline != deadline:
                        self.summary['sustained_fast_grace_windows'] += 1
                        self._initial_vote_grace_pair = (first, second)
                        self._initial_vote_grace_deadline = deadline
                        self._event(dict(event='sustained-fast-grace', timestamp=now,
                            action_tokens=(first[1], second[1]), deadline_s=deadline))
                    return True
                if now <= min(first[2] + 16., second[2] + self.FAST_REFRESH_WINDOW_SECONDS):
                    return True
        if (not self._simple or self._calibration_feedback or self._single_tap_first_effect
                or len(self.votes) < 2):
            return False
        first, second = self.votes[0], self.votes[1]
        if (first[0] is not second[0] or first[1] == second[1]
                or now - second[2] > self.INITIAL_SECOND_VOTE_MAX_AGE_SECONDS):
            return False
        pair = (first, second)
        # 截止时刻绑定原两票；轮询、旧显示和延迟确认均不能从当前时间续期。
        deadline = min(first[2] + self.INITIAL_VOTE_GRACE_SECONDS,
            second[2] + self.INITIAL_SECOND_VOTE_MAX_AGE_SECONDS)
        if now > deadline:
            return False
        if self._initial_vote_grace_pair != pair:
            self._initial_vote_grace_pair, self._initial_vote_grace_deadline = pair, deadline
            self.summary['ordinary_initial_grace_windows'] += 1
            self._event(dict(event='ordinary-initial-vote-grace', timestamp=now,
                action_tokens=(first[1], second[1]), deadline_s=deadline))
        return now <= self._initial_vote_grace_deadline

    def _event(self, record):
        if len(self.events) == self.events.maxlen:
            self.summary["events_dropped"] += 1
        self.events.append(record)

    def _ignore(self, reason):
        self.ignored_reasons[reason] += 1
        self.summary["ignored_events"] += 1
        return reason



    def _consume_target(self):
        if self._target_retrying:
            self.summary['ordinary_retry_targets_finished'] += 1
        self._target_retrying = False
        self._target_direction_onset = None
        if self._target is not None:
            self._consumed_tokens.append(self._target.action_token)
        self._target = None
        self._target_capture_due = None
        self._target_blank = False
        self._target_prefetched = False
        self._target_capture_attempts = 0
        self._target_valid_frames = 0
        self._single_tap_request_s = None
        self._single_tap_failed_prefetch = False

    def close(self, now, reason):
        self._clear_trend(reason)
        self.scene_valid = False
        self._pending_frame_at = None
        self._blank_baseline = None
        self._consume_target()
        if self._clocked is not None:
            self._clocked.reset(now)
        if self._visual_refresh is not None:
            self._visual_refresh.reset()
        self._ignore(reason)
        self._event(dict(event=reason, timestamp=now, **self.frame_evidence))

    def disable(self, now, reason):
        self.disabled_reason = reason
        self.close(now, "observer-disabled")

    def observe_scene(self, now, *, visible):
        if not visible:
            self.close(now, "invalid-scene")
        else:
            self.scene_valid = True

    def capture_due(self, now):
        stop = getattr(self.backend, '_native_input_stop_requested', None)
        if self.disabled_reason or stop is not None and stop.is_set():
            self._reset_dense_group('stopped')
            if self._simple:
                if self._initial_vote_grace_pair is not None or self._fast_origin:
                    self._clear_trend('stopped', revoke=False)
                self.set_visual_evidence(None)
                self._drop_deferred_simple('stopped')
                self._consume_target()
            return None
        if self._visual_refresh is not None:
            self.refresh_phase_status(now)
            self._expire_votes(now)
            self._drain_visual_refresh(now)
            try:
                if (self.scene_valid and not self._visual_refresh.disabled_reason
                        and self._visual_refresh._state(now) is not None):
                    # 仍由唯一异步capture流按原30ms兴趣节拍合并请求，不另开截图流。
                    return max(now, self._visual_refresh_capture_due)
            except Exception as exc:
                self._visual_refresh.disable(exc)
            return None
        if self._clocked is not None:
            self.refresh_phase_status(now)
            self._expire_votes(now)
            self._drain_clocked(now)
            if self._guard_active or self._clocked_key is None:
                self._clocked_selected_due = None
                return None
            rows = self.backend.execution_commit_snapshot()
            tokens = {row.action_tokens[0] for row in rows if row.action_tokens}
            self._clocked_capture_attempts = {token: count for token, count in self._clocked_capture_attempts.items()
                                             if token in tokens}
            candidate = next((row for row in reversed(rows) if any(action.kind in {'tap','flick','down','up'}
                              for action in row.actions)), None)
            if (candidate is None or not self._clocked._single_tap(candidate)
                    or self._clocked_capture_attempts.get(candidate.action_tokens[0], 0) >= 2
                    or not self._clocked.minimum_host_s <= candidate.received_host_s <= now
                    or now - candidate.received_host_s > self.TICKET_TTL_SECONDS):
                self._clocked_selected_due = None
                return None
            self._clocked_capture_token = candidate.action_tokens[0]
            # RX只给“实际已执行”的H上界；先取图再等probe，绝不从RX差估计相位。
            self._clocked_selected_due = max(self._clocked_capture_due,
                candidate.received_host_s + self.RENDER_WAIT_SECONDS + .002)
            return self._clocked_selected_due
        self.refresh_phase_status(now)
        self._expire_votes(now)
        if self._guard_active:
            return None
        if self._terminal_phase_reason is not None:
            return None
        state = self._state()
        self._drain_deferred_simple(state, now)
        if self._rapid is not None and self._rapid.pending is not None:
            try:
                evidence = self._rapid.drain(state, self._phase_status, self._effect_status,
                    self._minimum_target_actual_s, now)
                if evidence is not None:
                    self._submit_rapid(evidence, now)
            except Exception as exc:
                self._rapid = None
                self._event(dict(event='rapid-disabled', reason=type(exc).__name__, timestamp=now))
        if self._target is not None:
            if (self._simple and self._target_prefetched and self._single_tap_failed_prefetch
                    and self._single_tap_request_s is not None and now - self._single_tap_request_s > .080):
                # 仅已确认复用/无效图且超过新图有效龄时退让；未消费图不证明在途请求失败。
                self._target_prefetched = False
                self.summary['ordinary_capture_timeouts'] += 1
            # 预取的图可能早已完成，须先消费其时间上下界，不能按迟到的处理时刻丢票。
            # 最多保留 TTL 加既有 80ms 图龄，截图卡住仍会有界释放目标。
            pending_frame = self._target_prefetched and now - self._target.actual_s <= self.TICKET_TTL_SECONDS + .080
            reason = None if pending_frame else self._target_reason(state, now)
            if reason == 'published-judgement-may-cover-frame' and self._can_defer_simple(state, now):
                reason = None
            if reason:
                self._event(dict(event="ticket-discarded", timestamp=now,
                                 action_token=self._target.action_token, reason=reason))
                # 新目标无法归属只丢其证据，不倒改先前三票已提交的合法请求。
                if reason not in self.LOCAL_TARGET_REJECTIONS:
                    self._clear_trend(reason)
                self._ignore(reason)
                self._consume_target()
        if (self._target is None and state is not None and state.ticket is not None
                and not getattr(state.ticket, 'passive_fast_pair', False)):
            ticket = state.ticket
            if ticket.action_token not in self._consumed_tokens:
                self._target = ticket
                self._target_capture_due = max(now, ticket.actual_s + ticket.clock_uncertainty_ms / 1000 + self.RENDER_WAIT_SECONDS)
                if self._simple:
                    self._target_capture_due = max(self._target_capture_due, self._single_tap_capture_after)
                    self.summary['ordinary_targets_selected'] += 1
                self._event(dict(event="ticket-selected", timestamp=now, **asdict(ticket)))
                reason = self._target_reason(state, now)
                if reason:
                    if reason not in self.LOCAL_TARGET_REJECTIONS:
                        self._clear_trend(reason)
                    self._ignore(reason)
                    self._consume_target()
        if self._simple and self._target_capture_attempts >= 2 and not self._target_prefetched:
            return None
        return self._target_capture_due

    def capture_request_due(self, now):
        if self._visual_refresh is not None:
            return self.capture_due(now) is not None and now >= self._visual_refresh_capture_due
        if self._clocked is not None:
            return (not self._guard_active and self._clocked_selected_due is not None
                    and now >= self._clocked_selected_due)
        return (self._target is not None and not self._target_prefetched and now >= self._target_capture_due
                and (not self._simple or self._target_capture_attempts < 2
                     and now >= self._single_tap_capture_after))

    def capture_requested(self, now):
        if self._visual_refresh is not None:
            self._visual_refresh_capture_due = now + self.SAMPLE_INTERVAL_SECONDS
            return
        if self._clocked is not None:
            self._clocked_capture_due = now + self.SAMPLE_INTERVAL_SECONDS
            token = self._clocked_capture_token
            if token is not None:
                self._clocked_capture_attempts[token] = self._clocked_capture_attempts.get(token, 0) + 1
            return
        if self._simple:
            self._target_capture_attempts += 1
            self._single_tap_request_s = now
            self._single_tap_failed_prefetch = False
            self._single_tap_capture_after = now + self.SAMPLE_INTERVAL_SECONDS
            self.summary['ordinary_capture_posts'] += 1
        self._target_prefetched = True
        self._target_capture_due = now + self.SAMPLE_INTERVAL_SECONDS

    def _target_reason(self, state, now):
        target = self._target
        if target is None:
            return "no-ticket"
        if target.run_id != self._expected_run_id:
            return "foreign-run-ticket"
        if target.actual_s - target.clock_uncertainty_ms / 1000 < self._minimum_target_actual_s:
            return "before-observation-epoch"
        if state is None:
            return "new-judgement-overwrote-ticket"
        if state.judgement_sequence != target.judgement_sequence:
            if self._simple and not self._calibration_feedback:
                # 正式单键只认紧邻后继的真实最早输入，RX和commit.end都不是输入下界。
                if (target.input_clock_context is None or state.input_clock_context != target.input_clock_context
                        or not self._successor_input_proven(state, target, now)):
                    return 'new-judgement-overwrote-ticket'
                if now - target.actual_s > self.TICKET_TTL_SECONDS:
                    return 'ticket-expired'
                return None
            # 回执线程可领先截图消费者多次判定；必须连续证明最早后继也晚于整次截图。
            following = [row for row in state.judgement_history if row[1] > target.judgement_sequence]
            cursor = target.judgement_sequence + 1
            for first, last, actual, uncertainty in following:
                if (first != cursor or uncertainty is None or not math.isfinite(uncertainty)
                        or not 0 <= uncertainty <= 1 or actual - uncertainty / 1000 <= now):
                    return "new-judgement-overwrote-ticket"
                cursor = last + 1
            if cursor != state.judgement_sequence + 1:
                return "new-judgement-overwrote-ticket"
        if now - target.actual_s > self.TICKET_TTL_SECONDS:
            return "ticket-expired"
        if state.next_judgement_lower_s is not None and state.next_judgement_lower_s <= now:
            return "published-judgement-may-cover-frame"
        return None

    def fresh(self, metadata, now):
        self._rapid_grade = None
        if self._visual_refresh is not None:
            # 复用图也推进post兴趣预算，不能在没有新帧时立即重试形成忙循环。
            self._visual_refresh_capture_due = now + self.SAMPLE_INTERVAL_SECONDS
        self._expire_votes(now)
        sequence, request_s = metadata.get("sequence", -1), metadata.get("request_s")
        self._pending_frame_at = None
        self.frame_evidence = dict(frame_sequence=sequence, request_s=request_s,
            reused=metadata.get("reused", True), observed_s=now,
            first_done_observed_s=metadata.get("first_done_observed_s"),
            request_age_ms=(now - request_s) * 1000 if type(request_s) in {int, float} else None)
        upper = metadata.get("first_done_observed_s")
        # first_done 是宿主首次确认截图完成的上界，不能当作设备精确渲染时刻。
        self._frame_upper_s = (upper if type(upper) in {int, float} and math.isfinite(upper)
            and type(request_s) in {int, float} and request_s <= upper <= now else now)
        self.frame_evidence["capture_upper_s"] = self._frame_upper_s
        valid = (type(sequence) is int and sequence > self.last_sequence and not metadata.get("reused", True)
                 and type(request_s) in {int, float} and math.isfinite(request_s) and 0 <= now - request_s <= .080)
        if type(sequence) is int:
            self.last_sequence = max(sequence, self.last_sequence)
        if not valid:
            if not metadata.get('reused', True):
                self._reset_dense_group('invalid-frame')
            if self._simple and self._target_prefetched:
                self._single_tap_failed_prefetch = True
            self.summary["invalid_frames"] += 1
            # 单次异步复用既不投票，也不否定此前真实方向或正在等待触点的请求。
            # 只有连续缺少新鲜画面超过既有上限，才撤销本来源的证据与请求。
            if self.last_fresh_at is not None and now - self.last_fresh_at > .5:
                self._clear_trend("sampling-gap")
                self._ignore("sampling-gap")
            self._blank_baseline = None
            self._ignore("slow-or-reused-frames")
            self._sniff(now, None, None, None, "slow-or-reused-frames", self._target)
            if not self._simple:
                self._target_capture_due = now + self.SAMPLE_INTERVAL_SECONDS if self._target else None
                self._target_prefetched = False
            elif (not metadata.get('reused', True) and type(request_s) in {int, float}
                    and self._single_tap_request_s is not None and request_s >= self._single_tap_request_s):
                # 只有本次请求的完成图才能解除在途保护；基础流复用图不能透支下一次post。
                self._target_prefetched = False
            return False
        if self.last_fresh_at is not None and now - self.last_fresh_at > .5:
            self._clear_trend("sampling-gap")
            self._blank_baseline = None
            self._ignore("sampling-gap")
        self.last_fresh_at = now
        self.summary["fresh_frames"] += 1
        self._pending_frame_at = now
        return True

    def observe_life(self, value, now, *, visible):
        self.life_evidence = dict(value=value, visible=bool(visible), observed_s=now)

    def _source_follows_effect(self, source):
        effect = self._effect_status
        if effect is None:
            return True
        if (source is None or source.run_id != effect.run_id or effect.first_adjusted_due_s is None
                or effect.first_affected_chunk_sequence is None or effect.first_affected_action_token is None):
            return False
        # 渲染等待使用 RX 宿主上界；效果先后只比较原 engine 执行域，禁止混域。
        executed = source.execution_engine_s if self._simple else source.actual_s
        uncertainty = source.execution_engine_uncertainty_ms if self._simple else source.clock_uncertainty_ms
        if (executed is None or not math.isfinite(executed) or uncertainty is None
                or not math.isfinite(uncertainty) or not 0 <= uncertainty <= 1):
            return False
        return (source.chunk_sequence >= effect.first_affected_chunk_sequence
                and (effect.first_affected_action_token is None or source.action_token >= effect.first_affected_action_token)
                and source.planned_s >= effect.first_adjusted_due_s
                and executed - uncertainty / 1000 >= effect.first_adjusted_due_s)

    def _sniff(self, now, kind, slow, fast, decision, source):
        record = dict(timestamp=now, **self.frame_evidence, scene_valid=self.scene_valid,
            slow_px=slow, fast_px=fast, kind=kind.value if kind else None, decision=decision,
            input=asdict(source) if source is not None else None,
            request_sequence=self._phase_status.request_sequence if self._phase_status else None,
            phase_state=self._phase_status.state if self._phase_status else None,
            phase_reason=self._phase_status.terminal_reason if self._phase_status else None,
            cumulative_phase_ms=self._phase_status.cumulative_phase_ms if self._phase_status else None)
        if self._calibration_feedback:
            record["calibration_grade"] = self._calibration_frame_grade
        elif self._continuous_fast and self._ordinary_frame_grade is not None:
            record['ordinary_grade'] = self._ordinary_frame_grade
        record.update(direction_vote_count=len(self.votes),
                      direction_vote_window_seconds=self.VOTE_WINDOW_SECONDS,
                      oldest_direction_vote_age_ms=(now - self.votes[0][2]) * 1000 if self.votes else None,
                      effect_sequence=self._effect_status.request_sequence if self._effect_status else None,
                      effect_first_adjusted_due_s=self._effect_status.first_adjusted_due_s if self._effect_status else None,
                      effect_chunk=self._effect_status.first_affected_chunk_sequence if self._effect_status else None,
                      effect_token=self._effect_status.first_affected_action_token if self._effect_status else None)
        if self._rapid_grade is not None:
            record['rapid_grade'] = self._rapid_grade
        if self._rapid is not None and not record.get('reused', True):
            # 保留独立显示及中间的清空帧。普通单键空白复查不再耗尽后半曲的截图预算。
            self.roi_worthy = (self._rapid.diagnostic_frame == record.get('frame_sequence')
                or decision in ('eligible-single-tap', 'requested', 'rapid-requested', 'rapid-rejected'))
            if self.roi_worthy:
                record['rapid_roi'] = True
        if len(self.sniff_records) == self.SNIFF_CAPACITY:
            self.sniff_dropped += 1
        self.sniff_records.append(record)
        self.last_sniff = record

    def sniff_report(self):
        return dict(rapid=self._rapid.report() if self._rapid is not None else None,
            counted_direction_votes=list(self._counted_vote_records),
            counted_direction_votes_capacity=64, ordinary_single_tap=dict(enabled=self._simple, burst=self._single_tap_burst,
            sampling_policy='independent-token' if self._simple else 'ticket',
            maximum_posts_per_target=2 if self._simple else None,
            minimum_post_interval_seconds=self.SAMPLE_INTERVAL_SECONDS if self._simple else None,
            direction_display_lifetime_seconds=self.SIMPLE_DIRECTION_LIFETIME_SECONDS if self._simple else None,
            direction_clear_pixels=self.SIMPLE_DIRECTION_CLEAR_PIXELS if self._simple else None,
            continuous_fast=self._continuous_fast, dense_successor_proof=self._feedback_priority,
            early_feedback=self._early_feedback, followup_enabled=self._followup_enabled,
            first_effect=self._single_tap_first_effect, initial_step_ms=self._initial_step_ms,
            initial_vote_grace_seconds=None if self._rapid is not None else self.INITIAL_VOTE_GRACE_SECONDS,
            initial_second_vote_max_age_seconds=self.INITIAL_SECOND_VOTE_MAX_AGE_SECONDS,
            dense_fallback=dict(maximum_group_size=3,
                maximum_interval_seconds=self.DENSE_GROUP_MAX_INTERVAL_SECONDS,
                minimum_vote_separation_seconds=self.DENSE_VOTE_SEPARATION_SECONDS,
                minimum_pixel_spread=self.DENSE_MIN_PIXEL_SPREAD,
                first_effect_only=True, random_great_allowed=False,
                clean_fast_in_random_plan=self._continuous_fast),
            subsequent_step_ms=None if self._calibration_feedback else 30,
            shrink_on_reversal=self._calibration_feedback), schema_version=3, capacity=self.SNIFF_CAPACITY, dropped=self.sniff_dropped,
                    raw_roi_included=False, ignored_reasons=dict(self.ignored_reasons),
                    continuation=dict(post_effect_blank_required=False, new_effect_source_required=True,
                                      direction_vote_window_seconds=self.VOTE_WINDOW_SECONDS,
                                      pending_sequence=self._pending_sequence),
                    disabled_reason=self.disabled_reason,
                    **({'visual_refresh': self._visual_refresh.report()} if self._visual_refresh is not None else {}),
                    clocked_evidence=(dict(pending=len(self._clocked.frames), capacity=self._clocked.CAPACITY,
                        dropped=self._clocked.dropped, contradicted_frames=self._clocked.contradicted_frames)
                        if self._clocked is not None else None), records=list(self.sniff_records))

    def observe_frame(self, image, now):
        self.roi_worthy = False
        stop = getattr(self.backend, '_native_input_stop_requested', None)
        if stop is not None and stop.is_set():
            self._reset_dense_group('stopped')
            self.set_visual_evidence(None)
        if stop is not None and stop.is_set() and (self._initial_vote_grace_pair is not None or self._fast_origin):
            self._clear_trend('stopped', revoke=False)
        if self._pending_frame_at != now or self.disabled_reason or stop is not None and stop.is_set():
            return
        self._pending_frame_at = None
        if not self.scene_valid or not isinstance(image, np.ndarray) or image.shape != (720, 1280, 3):
            self.close(now, "invalid-scene" if not self.scene_valid else "sampling-error")
            return
        self.summary["sampling_frames"] += 1
        target_at_entry = self._target
        self.roi_worthy = target_at_entry is not None
        self.refresh_phase_status(now)
        if self._terminal_phase_reason is not None:
            return
        kind, slow, fast = probe_judgement_feedback(image)
        self._dense_frame_pixels = (slow, fast)
        minimum = TimingFeedbackDetector.MIN_COLOURED_PIXELS
        signals = {direction for direction, pixels in ((TimingFeedback.FAST, fast), (TimingFeedback.SLOW, slow)) if pixels >= minimum}
        if self._deferred_dense_pixels is not None and (len(signals) != 1 or kind is not TimingFeedback.FAST):
            self._drop_deferred_simple('dense-display-ended')
        if self._dense_group and (len(signals) != 1 or kind is not self._dense_group[-1]['kind']):
            self._reset_dense_group('direction-or-colour-changed')
        if self._simple:
            if self._fast_origin and TimingFeedback.SLOW in signals:
                self._forget_fast_origin()
            self._observe_simple_direction(kind, signals, slow, fast, now)
        direction = self.qualified_direction or (self.votes[-1][0] if self.votes else None)
        status = self._phase_status
        if (direction is None and self._pending_observed_s is not None and status is not None
                and status.owner == "feedback" and status.original_observed_s == self._pending_observed_s
                and (self._pending_sequence is None or status.request_sequence == self._pending_sequence)
                and status.state in {"requested", "waiting-touch-boundary", "waiting-gap", "waiting-execution-receipts"}):
            # 局部丢票可能已清空趋势，真实反色仍须能否定本来源的 pending。
            direction = TimingFeedback.FAST if status.delta_ms > 0 else TimingFeedback.SLOW
        if direction is not None and signals and any(value != direction for value in signals):
            self._followup_votes.clear()
            if self._joint_source == 'followup-two-vote-visual' and self._pending_observed_s is not None:
                self.set_visual_evidence(None)
            if self._clocked is None and not getattr(self.backend, '_random_great_feedback_enabled', False):
                self._clear_trend("direction-reversed")
            elif visual_severe_enabled():
                # 随机 GREAT 场景无归属的反色不能推翻普通票，但该票不能再单独触发大步。
                self._severe_vote_fence_s = now
                if self._joint_source == 'severe-one-vote-visual' and self._pending_observed_s is not None:
                    self.set_visual_evidence(None)
        if signals:
            self.summary["raw_sightings"] += 1
            self.summary["sightings"] += 1
        if self._visual_refresh is not None:
            # ROI保存使用此刻的image和原metadata；异步旧事件不能篡改当前图的标签。
            self.roi_worthy = False
            try:
                self._visual_refresh.enqueue(image, self.frame_evidence, self._frame_upper_s,
                    now, kind, signals, slow, fast)
                self._drain_visual_refresh(now)
            except Exception as exc:
                self._visual_refresh.disable(exc)
                self._clear_trend('visual-refresh-error', revoke=False)
            self._sniff(now, kind, slow, fast, 'visual-refresh-sample', None)
            return
        if self._clocked is not None:
            self._observe_clocked_frame(kind, signals, slow, fast, now)
            return
        self._simple_frame = image
        self._calibration_frame_grade = None
        self._ordinary_frame_grade = None
        state, target = self._state(), self._target
        if self._rapid is not None:
            try:
                decision = self._observe_rapid(image, state, now, kind, signals, slow, fast)
            except Exception as exc:
                # 附加路径失效时保留原单键采样和相位回执处理，不影响输入。
                self._rapid = None
                self._event(dict(event='rapid-disabled', reason=type(exc).__name__, timestamp=now))
                decision = None
            if decision is not None:
                self._sniff(now, kind, slow, fast, decision, target_at_entry)
                return
        if (self._continuous_fast and target is None and kind is TimingFeedback.FAST
                and self._simple_direction_new and state is not None and state.ticket is not None
                and state.ticket.passive_fast_pair and self._pair_can_complete(state, now)):
            # 只复用当前已经送达的图，既不预取也不安排重试。最多对应一次方向显示。
            self._target = target = state.ticket
            self.summary['passive_fast_pair_frames'] += 1
            self.roi_worthy = True
            try:
                decision = self._observe_signal(kind, signals, state, now)
            finally:
                if self._target is target:
                    self._consume_target()
        else:
            decision = self._observe_signal(kind, signals, state, now)
        self._sniff(now, kind, slow, fast, decision, target_at_entry or target)
        # 视觉回执常晚于方向票。只在新图处理完、反向信号有机会否决后检查一次。
        if self._followup_enabled and self._visual_evidence is not None and len(self.votes) == 2:
            self._try_followup_phase(now, signals)
        if self._visual_evidence is not None and self.votes and visual_severe_enabled():
            self._try_severe_recovery(now, signals)

    def _observe_rapid(self, image, state, now, kind, signals, slow, fast):
        status = self._phase_status
        if (state is None or status is None or self._guard_active or self._phase_effect_unresolved
                or self._pending_observed_s is not None or self._terminal_phase_reason is not None
                or status.state in {'requested', 'waiting-touch-boundary', 'waiting-gap', 'waiting-execution-receipts'}
                or len(signals) > 1 or getattr(self.backend, '_random_great_feedback_disabled_reason', None)
                or getattr(self.backend, '_random_great_judgement_suppressed', False)):
            self._rapid.clear()
            return None
        if kind is not None and len(signals) == 1:
            self._rapid_grade = rapid_judgement_grade(image, kind, allow_direction_only=True)
            current = getattr(state, 'rapid_commit', None)
            if current is not None and current.start_s > self._frame_upper_s:
                # 只改变本帧的归属，不回退执行流，也不给同一幅方向字样添加新票。
                previous = self.backend._feedback_tickets.rapid_at_capture(state, self._frame_upper_s)
                if previous is not None:
                    state = replace(state, rapid_commit=previous)
                    self._rapid.summary['capture_before_new_input'] += 1
        evidence = self._rapid.observe(state=state, status=status, effect=self._effect_status,
            direction=kind.value if kind else None, grade=self._rapid_grade,
            blank=max(slow, fast) <= self.SIMPLE_DIRECTION_CLEAR_PIXELS, frame=self.last_sequence,
            request_s=self.frame_evidence['request_s'], upper_s=self._frame_upper_s, now=now,
            input_fence_s=self._minimum_target_actual_s)
        return self._submit_rapid(evidence, now) if evidence is not None else None

    def _submit_rapid(self, evidence, now):
        kind = TimingFeedback(evidence.direction)
        if (self._blocked_direction == kind or now - self._last_submit_s < .3
                or self._pending_observed_s is not None or self._phase_status is None
                or self._guard_active or self._phase_effect_unresolved or not self.scene_valid
                or self._terminal_phase_reason is not None or self._phase_status.state in {
                    'requested', 'waiting-touch-boundary', 'waiting-gap', 'waiting-execution-receipts'}):
            return None
        # 两路只竞争同一槽位。清空可能重叠的单键票、延迟确认和视觉趋势，禁止拼出第二次补偿。
        self._clear_trend('rapid-phase-attempted', revoke=False)
        self._consume_target()
        self._last_submit_s = now
        step = evidence.step_ms(self._effect_status, self._initial_step_ms,
            getattr(self.backend, '_task_opening_shift_ms', 0))
        delta = step if kind is TimingFeedback.FAST else -step
        self.summary['requests'] += 1
        self.summary['rapid_requests'] += 1
        accepted = self.backend.request_future_phase(delta, now, rapid_evidence=evidence)
        self.summary['accepted_requests' if accepted else 'rejected_requests'] += 1
        self.summary['rapid_accepted_requests' if accepted else 'rapid_rejected_requests'] += 1
        row = dict(event='rapid-phase-request', timestamp=now, direction=kind.value, delta_ms=delta,
            opening=evidence.opening,
            accelerated=self._effect_status is not None and step > 30,
            started_s=evidence.started_s, decision_ms=(now - evidence.started_s) * 1000,
            frames=tuple(d.frame for d in evidence.displays), grades=tuple(d.grade for d in evidence.displays),
            action_tokens=tuple(d.commit.token for d in evidence.displays), accepted=accepted,
            reason=None if accepted else getattr(self.backend, '_phase_request_rejection_reason', None))
        self._rapid.decisions.append(row)
        self._event(row)
        if accepted:
            self._pending_observed_s, self._pending_sequence = now, None
            self.refresh_phase_status(now)
            if getattr(self.backend, '_random_restore_rows', ()):
                self.backend.stop_random_great_on_vote(evidence.displays[-1].commit.token, kind.value, now)
        else:
            self._reset_observation_epoch(now, 'rapid-request-not-accepted')
        return 'rapid-requested' if accepted else 'rapid-rejected'

    def _fast_supplement_allowed(self, target):
        return (self._continuous_fast and not self._guard_active and self._terminal_phase_reason is None
            and not self._phase_effect_unresolved and self._pending_observed_s is None
            and not getattr(self.backend, '_random_great_feedback_disabled_reason', None)
            and not getattr(self.backend, '_random_great_judgement_suppressed', False)
            and (not getattr(self.backend, '_random_great_feedback_enabled', False)
                 or target.random_display_clear))

    def _pair_votes_ready(self, target):
        return (self._fast_supplement_allowed(target) and len(self.votes) == 2
            and all(vote[0] is TimingFeedback.FAST for vote in self.votes)
            and self.votes[0][1] < self.votes[1][1] < target.action_token
            and target.action_token > self._dense_counted_token)

    def _pair_can_complete(self, state, now):
        target = state.ticket
        self._expire_votes(now)
        if (not self._pair_votes_ready(target) or self._deferred_simple is not None
                or target.action_token in self._consumed_tokens or not self._source_follows_effect(target)
                or target.run_id != self._expected_run_id or target.judgement_sequence != state.judgement_sequence
                or target.input_clock_context is None or target.input_clock_context != state.input_clock_context
                or not state.input_start_history or not self._fast_after_clear
                or now - target.actual_s > self.TICKET_TTL_SECONDS):
            return False
        # 旧 FAST 必须真实消失，且消失图的曝光上界早于本组最早输入；不能靠换键猜刷新。
        cleared = self._simple_direction_clear_upper.get(TimingFeedback.FAST, float('-inf'))
        first, last, lower, context = state.input_start_history[-1]
        return (first + 1 == last == target.judgement_sequence and context == target.input_clock_context
            and lower is not None and math.isfinite(lower)
            and self._dense_counted_upper < cleared < lower <= target.actual_s
            and target.actual_s + self.RENDER_WAIT_SECONDS <= self.frame_evidence['request_s'])

    def _observe_simple_direction(self, kind, signals, slow, fast, now):
        self._simple_direction_new = False
        self._fast_after_clear = False
        request_s = self.frame_evidence['request_s']
        for direction, pixels, opposite_pixels in ((TimingFeedback.SLOW, slow, fast),
                (TimingFeedback.FAST, fast, slow)):
            previous = self._simple_direction_upper.get(direction)
            if pixels <= self.SIMPLE_DIRECTION_CLEAR_PIXELS and (
                    opposite_pixels < TimingFeedbackDetector.MIN_COLOURED_PIXELS
                    or kind is not None and kind is not direction and len(signals) == 1):
                if previous is not None and request_s >= previous:
                    del self._simple_direction_upper[direction]
                    self._simple_direction_clear_upper[direction] = self._frame_upper_s
                    if self._target_direction_onset is not None and self._target_direction_onset[0] is direction:
                        self._target_direction_onset = None
                    self.summary['ordinary_direction_display_cleared'] += 1
                    self._event(dict(event='ordinary-direction-display-cleared', timestamp=now,
                        direction=direction.value, pixels=pixels, opposite_pixels=opposite_pixels,
                        **self.frame_evidence))
                continue
            if pixels <= self.SIMPLE_DIRECTION_CLEAR_PIXELS:
                continue
            if previous is None and pixels < TimingFeedbackDetector.MIN_COLOURED_PIXELS:
                continue
            # 图像下界超过上次可见上界整整一秒，旧游戏字样才不可能仍属同次显示。
            expired = previous is not None and request_s > previous + self.SIMPLE_DIRECTION_LIFETIME_SECONDS
            # 空白和后续亮色的曝光区间须严格有序，重叠请求不能证明字样消失后重现。
            after_clear = request_s >= self._simple_direction_clear_upper.get(direction, float('-inf'))
            if kind is direction and len(signals) == 1 and (previous is None or expired) and after_clear:
                if self._deferred_simple is not None and self._deferred_simple[1] is not direction:
                    self._drop_deferred_simple('direction-reversed')
                self._simple_direction_new = True
                self._fast_after_clear = direction is TimingFeedback.FAST and previous is None
                if self._fast_after_clear and self._fast_origin and self.votes:
                    cleared = self._simple_direction_clear_upper.get(direction, float('-inf'))
                    previous_upper = self._fast_refreshes[-1] if self._fast_refreshes else self._fast_origin[1]
                    cutoff = self.votes[-1][2] + (self.FAST_REFRESH_WINDOW_SECONDS
                        if self._fast_second_confirmed else self.VOTE_WINDOW_SECONDS)
                    if previous_upper < cleared < request_s <= self._frame_upper_s <= cutoff:
                        self._fast_refreshes.append(self._frame_upper_s)
                self.summary['ordinary_direction_displays'] += 1
                self._event(dict(event='ordinary-direction-display', timestamp=now,
                    direction=direction.value, reason='display-lifetime-elapsed' if expired else 'new-display',
                    previous_capture_upper_s=previous, **self.frame_evidence))
            # 无票、早于渲染、等级不符及临界/混色画面同样保留可见性，不能稍后重复归属。
            self._simple_direction_upper[direction] = max(previous if previous is not None else float('-inf'),
                                                         self._frame_upper_s)

    def _observe_signal(self, kind, signals, state, now):
        request_s = self.frame_evidence["request_s"]
        if (self._simple and getattr(self.backend, '_random_great_feedback_enabled', False)
                and getattr(self.backend, '_random_great_feedback_disabled_reason', None)):
            return self._ignore('random-feedback-identity-untrusted')
        if self._guard_active:
            return self._ignore("visual-owner-active")
        if len(signals) > 1:
            self._clear_trend("mixed-feedback")
            self._blank_baseline = None
            self._consume_target()
            return self._ignore("mixed-feedback")
        if self._target is None:
            if not signals and state is not None and (state.last_actual_s is None or
                    request_s > state.last_actual_s + (state.last_uncertainty_ms or 0) / 1000) and (
                    state.next_judgement_lower_s is None or state.next_judgement_lower_s > now):
                self._blank_baseline = (state.judgement_sequence, request_s)
                self.summary["blank_baselines"] += 1
                self._last_blank_at = now
                return "blank-baseline"
            if signals:
                self._blank_baseline = None
            return "no-target-ticket"
        target = self._target
        reason = self._target_reason(state, self._frame_upper_s)
        deferred_boundary = (reason == 'published-judgement-may-cover-frame'
            and self._can_defer_simple(state, self._frame_upper_s))
        if deferred_boundary:
            reason = None
        if reason:
            self._reset_dense_group(reason)
            if reason not in self.LOCAL_TARGET_REJECTIONS:
                self._clear_trend(reason)
            self._consume_target()
            return self._ignore(reason)
        if request_s < target.actual_s + target.clock_uncertainty_ms / 1000 + self.RENDER_WAIT_SECONDS:
            if not self._simple:
                self._target_capture_due = now + self.SAMPLE_INTERVAL_SECONDS
                self._target_prefetched = False
            return self._ignore("frame-before-target-render")
        if (self._simple and not signals and self._target_prefetched
                and self._single_tap_request_s is not None and request_s < self._single_tap_request_s):
            # prefetch可能已接收上一张基础图；其空白不能取消较新的在途请求或消耗复查。
            return "target-blank-awaiting-prefetch"
        if self._simple:
            self._target_valid_frames += 1
            if self._target_valid_frames <= 2:
                self.summary[f'ordinary_targets_valid_frame_{self._target_valid_frames}'] += 1
        if not signals:
            # 无方向字样可能尚未渲染，不能当作 PERFECT 或反向证据撤销合法 pending。
            if not self._target_blank:
                self._target_blank = True
                self._target_capture_due = now + self.SAMPLE_INTERVAL_SECONDS
                if self._simple:
                    self._retry_simple_target(state, now, 'ordinary-blank-awaiting-render')
                self._target_prefetched = False
                return "target-blank-awaiting-render"
            self._consume_target()
            return self._ignore("neutral-target")
        self._blank_baseline = None
        if self._simple:
            if self._rapid_grade in ('GOOD', 'BAD'):
                self._ordinary_frame_grade = self._rapid_grade
                self._reset_dense_group('rapid-grade')
                self._consume_target()
                return 'rapid-grade-observed'
            grade = self._grade_extractor.scores(self._simple_frame).get('category')
            self._ordinary_frame_grade = grade
            if self._calibration_feedback:
                # 起始偏移较大时可能连续出现 GOOD。只补认完整字形，颜色条本身不够。
                if grade == 'unknown' and kind is not None:
                    from .native_judgement_grade import calibration_good_visible
                    if calibration_good_visible(self._simple_frame):
                        grade = 'GOOD'
                self._calibration_frame_grade = grade
            onset = self._target_direction_onset
            if onset is not None and (kind is not onset[0] or len(signals) != 1):
                self._target_direction_onset = onset = None
            if grade == 'unknown' and kind is not None and len(signals) == 1:
                self._reset_dense_group('incomplete-grade')
                # 同一键的有归属新显示可以等字形完整，不能借用其他键或渲染前的起点。
                if self._simple_direction_new:
                    self._target_direction_onset = (kind, self._frame_upper_s)
                self._retry_simple_target(state, now, 'ordinary-grade-awaiting-render')
                return self._ignore('ordinary-grade-not-great')
            if grade != 'GREAT' and not (self._calibration_feedback and grade == 'GOOD'):
                self._reset_dense_group('not-great')
                self._consume_target()
                return self._ignore('ordinary-grade-not-great')
            if onset is not None and request_s >= onset[1]:
                self._simple_direction_new = True
            if (self._calibration_feedback and not self._simple_direction_new
                    and self.votes and self.votes[-1][0] is kind
                    and self._calibration_vote_grade is not None):
                # 方向条可以连续同色。上一票采集结束后执行的另一键出现不同等级，
                # 才能证明判定已刷新；同一字形持续显示、同键复查均不能重复计票。
                previous_grade, previous_upper = self._calibration_vote_grade
                if (grade != previous_grade and target.action_token != self.votes[-1][1]
                        and target.actual_s - target.clock_uncertainty_ms / 1000 > previous_upper):
                    self._simple_direction_new = True
                    self.summary['calibration_grade_refreshes'] += 1
            if kind is not None and not self._simple_direction_new:
                if (deferred_boundary and self._feedback_priority and kind is TimingFeedback.FAST
                        and not target.passive_fast_pair and self._fast_supplement_allowed(target)
                        and not self._single_tap_first_effect and target.input_clock_context is not None
                        and self._deferred_simple is None):
                    # 同色完整帧可能已经靠近下一键。只暂存本键的像素计数和时界，后继实发前不进组。
                    self._deferred_dense_pixels = self._dense_frame_pixels
                    self._deferred_simple = (target, kind, self._frame_upper_s, now,
                        state.input_clock_context, dict(self.frame_evidence))
                    self.summary['ordinary_dense_deferred_candidates'] += 1
                    self._consume_target()
                    return self._ignore('ordinary-dense-awaiting-successor-proof')
                if self._dense_direction_candidate(kind, target, state, now, deferred_boundary):
                    self._simple_direction_new = True
                else:
                    self._retry_simple_target(state, now, 'ordinary-direction-awaiting-refresh')
                    self.summary['ordinary_repeated_direction_displays'] += 1
                    return self._ignore('ordinary-direction-display-not-refreshed')
        if deferred_boundary:
            # 只冻结完整的新GREAT和时间边界，不保留图像，也不占住下一键。
            if kind is not None and self._simple_direction_new and grade == 'GREAT':
                if self._deferred_simple is None:
                    self._deferred_simple = (target, kind, self._frame_upper_s, now,
                        state.input_clock_context, dict(self.frame_evidence))
                    self.summary['ordinary_deferred_candidates'] += 1
                    self._event(dict(event='ordinary-deferred-candidate', timestamp=now,
                        action_token=target.action_token, judgement_sequence=target.judgement_sequence,
                        direction=kind.value, grade=grade, input_clock_context=state.input_clock_context,
                        **self.frame_evidence))
                else:
                    self.summary['ordinary_deferred_capacity_rejections'] += 1
                self._consume_target()
                return self._ignore('ordinary-awaiting-successor-proof')
        retrying = self._target_retrying
        self._consume_target()
        if kind is None:
            self._clear_trend("ambiguous-colour")
            return self._ignore("ambiguous-colour")
        if self._phase_effect_unresolved:
            self._clear_trend("unresolved-phase-effect")
            return self._ignore("unresolved-phase-effect")
        if not self._source_follows_effect(target):
            self._clear_trend("waiting-effect-execution", revoke=False)
            return self._ignore("waiting-effect-execution")
        before = self.summary['direction_votes']
        decision = self._vote_direction(kind, target, now)
        if self._calibration_feedback and self.summary['direction_votes'] > before:
            self.summary[f'calibration_{grade.lower()}_votes'] += 1
            if self.votes:
                self._calibration_vote_grade = (grade, self._frame_upper_s)
        if retrying and self.summary['direction_votes'] > before:
            self.summary['ordinary_retry_direction_votes'] += 1
        return decision

    def _retry_simple_target(self, state, now, reason):
        self.summary[reason] += 1
        if not self._target_retrying:
            self._target_retrying = True
            self.summary['ordinary_retry_targets'] += 1
        # 基础流可能先送来旧图，不能取消较新的在途请求或提前消耗第二次 post。
        request_s = self.frame_evidence['request_s']
        if (self._target_prefetched and self._single_tap_request_s is not None
                and request_s < self._single_tap_request_s):
            return
        deadline = self._target.actual_s + self.TICKET_TTL_SECONDS
        if state.next_judgement_lower_s is not None:
            deadline = min(deadline, state.next_judgement_lower_s)
        due = now + self.SAMPLE_INTERVAL_SECONDS
        if due + (now - request_s) >= deadline:
            due = request_s + self.SAMPLE_INTERVAL_SECONDS
            if self._simple and not self._calibration_feedback and self._single_tap_request_s is not None:
                due = self._single_tap_request_s + self.SAMPLE_INTERVAL_SECONDS
        self._target_capture_due = max(now, due, self._single_tap_capture_after)
        self._target_prefetched = False
        # 两次 post 用尽后只复用自然到达的新图，归属窗和 TTL 仍由原门禁终止。

    def _reset_dense_group(self, reason):
        if self._deferred_dense_pixels is not None:
            self._drop_deferred_simple('dense-' + reason)
        if reason == 'stopped':
            self._dense_warmup_upper = self._dense_warmup_context = None
        if self._dense_group:
            self.summary['ordinary_dense_groups_cleared'] += 1
        self._dense_group.clear()
        self._dense_qualified_token = None
        self._dense_qualified_group = None

    def _dense_direction_candidate(self, kind, target, state, now, deferred):
        status = self._phase_status
        if (not self._simple or self._calibration_feedback or self._single_tap_first_effect
                or (getattr(self.backend, '_random_great_feedback_enabled', False)
                    and not (kind is TimingFeedback.FAST and self._fast_supplement_allowed(target)))
                or getattr(self.backend, '_random_great_feedback_disabled_reason', None)
                or deferred or self._deferred_simple is not None or self._pending_observed_s is not None
                or self._visual_refresh is not None or self._clocked is not None
                or self._guard_active or self._phase_effect_unresolved or status is None
                or status.state in {'requested', 'waiting-touch-boundary', 'waiting-gap', 'waiting-execution-receipts'}
                or self._terminal_phase_reason is not None or not self._source_follows_effect(target)):
            self._reset_dense_group('ineligible')
            return False
        facts = [row for row in state.input_start_history
            if row[0] == row[1] == target.judgement_sequence and row[3] == target.input_clock_context]
        if (target.input_clock_context is None or len(facts) != 1 or facts[0][2] is None
                or not math.isfinite(facts[0][2]) or target.action_token <= self._dense_counted_token):
            self._reset_dense_group('input-unproven')
            return False
        lower = facts[0][2]
        request, upper = self.frame_evidence['request_s'], self._frame_upper_s
        if lower > target.actual_s or lower >= request:
            self._reset_dense_group('input-clock-unordered')
            return False
        if self._dense_warmup_context != target.input_clock_context:
            self._reset_dense_group('input-clock-context-changed')
            self._dense_warmup_upper = None
            self._dense_warmup_context = target.input_clock_context
        pixels = self._dense_frame_pixels[1 if kind is TimingFeedback.FAST else 0]
        previous = self._dense_group[-1] if self._dense_group else None
        if previous is not None:
            same = target.action_token == previous['token']
            if (target.input_clock_context != previous['context'] or request <= previous['upper']
                    or target.action_token < previous['token']
                    or (not same and (lower <= previous['upper']
                        or lower - previous['lower'] > self.DENSE_GROUP_MAX_INTERVAL_SECONDS
                        or target.judgement_sequence != previous['sequence'] + 1))):
                self._reset_dense_group('unordered-or-gap')
                return False
            if same:
                previous['upper'] = upper
                previous['minimum'] = min(previous['minimum'], pixels)
                previous['maximum'] = max(previous['maximum'], pixels)
            else:
                self._dense_group.append(dict(token=target.action_token, kind=kind, lower=lower,
                    upper=upper, minimum=pixels, maximum=pixels, context=target.input_clock_context,
                    sequence=target.judgement_sequence))
        else:
            if self._dense_warmup_upper is None:
                self._dense_warmup_upper = upper
            self._dense_group.append(dict(token=target.action_token, kind=kind, lower=lower,
                upper=upper, minimum=pixels, maximum=pixels, context=target.input_clock_context,
                sequence=target.judgement_sequence))
        self.summary['ordinary_dense_samples'] += 1
        # 时间水位覆盖所有已计票画面；无旧票时也必须经过独立的一秒预热。
        fence = (self._dense_counted_upper if math.isfinite(self._dense_counted_upper)
            else self._dense_warmup_upper) + self.DENSE_VOTE_SEPARATION_SECONDS
        spread = max(row['maximum'] for row in self._dense_group) - min(row['minimum'] for row in self._dense_group)
        if lower <= fence or request <= fence or spread < self.DENSE_MIN_PIXEL_SPREAD:
            return False
        visual_finish = len(self._dense_group) == 2 and self._dense_visual_finish_ready(kind, target, now, fence)
        if len(self._dense_group) < 3 and not visual_finish:
            return False
        self.summary['ordinary_dense_groups_qualified'] += 1
        visual = {}
        if visual_finish:
            self.summary['ordinary_dense_visual_finish_groups'] += 1
            evidence = self._visual_evidence
            visual = dict(visual_finish=True, visual_end_s=evidence.end_s,
                visual_frame_sequences=evidence.frame_sequences, visual_bounds_ms=evidence.bounds_ms)
        self._event(dict(event='ordinary-dense-direction-qualified', timestamp=now,
            action_tokens=tuple(row['token'] for row in self._dense_group),
            direction=kind.value, grade='GREAT', pixel_spread=spread,
            last_counted_upper_s=self._dense_counted_upper if math.isfinite(self._dense_counted_upper) else None,
            warmup_upper_s=self._dense_warmup_upper,
            final_input_lower_s=lower, **visual, **self.frame_evidence))
        group = dict(action_tokens=tuple(row['token'] for row in self._dense_group),
            input_span_seconds=lower - self._dense_group[0]['lower'], pixel_spread=spread, **visual)
        self._reset_dense_group('qualified')
        self._dense_qualified_token = target.action_token
        self._dense_qualified_group = group
        return True

    def _dense_visual_finish_ready(self, kind, target, now, fence):
        if (kind is not TimingFeedback.FAST or not self._early_feedback or not recovery_guard_enabled()
                or self._joint_attempted or self._effect_status is not None or len(self.votes) != 2
                or not self._visual_ready(kind, now)
                or any(row['lower'] <= fence for row in self._dense_group)):
            return False
        first, second = self.votes
        records = (self._counted_vote_records[-2], self._counted_vote_records[-1]) if len(self._counted_vote_records) >= 2 else ()
        if (first[0] is not kind or second[0] is not kind
                or type(first[1]) is not int or type(second[1]) is not int
                or not 0 < first[1] < second[1] < self._dense_group[0]['token']
                or not 0 <= now - first[2] <= self.VOTE_WINDOW_SECONDS
                or not first[2] < second[2] <= now
                or now - second[2] > self.INITIAL_SECOND_VOTE_MAX_AGE_SECONDS
                or len(records) != 2):
            return False
        # 旧票和两枚实发键必须属于同一输入时钟；换时钟后不能借旧方向拼票。
        if any(record['action_token'] != vote[1] or record['observed_s'] != vote[2]
                or record['direction'] != kind.value or record['source'] == 'passive-fast-pair'
                or record.get('input_clock_context') != target.input_clock_context
                for record, vote in zip(records, self.votes)):
            return False
        try:
            return self._visual_evidence.supports_dense_finish(run_id=self._expected_run_id,
                now=now, first_vote_s=first[2], second_vote_s=second[2])
        except Exception:
            self.set_visual_evidence(None)
            return False

    def _can_defer_simple(self, state, upper):
        return (self._simple and not self._calibration_feedback and self._target is not None
            and state is not None and state.judgement_sequence == self._target.judgement_sequence
            and upper - self._target.actual_s <= self.TICKET_TTL_SECONDS)

    @staticmethod
    def _successor_input_proven(state, target, upper):
        cursor = target.judgement_sequence + 1
        for first, last, lower, context in state.input_start_history:
            if last <= target.judgement_sequence:
                continue
            if (first != cursor or lower is None or not math.isfinite(lower) or lower <= upper
                    or context != target.input_clock_context):
                return False
            cursor = last + 1
        return cursor == state.judgement_sequence + 1

    def _drop_deferred_simple(self, reason):
        if self._deferred_simple is not None:
            self._deferred_simple = None
            self._deferred_dense_pixels = None
            self.summary['ordinary_deferred_rejected'] += 1
            self._ignore('ordinary-deferred:' + reason)

    def _drain_deferred_simple(self, state, now):
        pending = self._deferred_simple
        if pending is None:
            return
        target, kind, upper, observed, context, evidence = pending
        # 只等后继回执，画面必须在原票有效期内完成，不能重置图龄或方向票窗口。
        allow_late_proof = (target.passive_fast_pair or (self._feedback_priority and kind is TimingFeedback.FAST
                            and self._fast_supplement_allowed(target)))
        if (now - target.actual_s > self.TICKET_TTL_SECONDS and not (
                allow_late_proof and upper - target.actual_s <= self.TICKET_TTL_SECONDS
                and 0 <= now - evidence['request_s'] <= .080)):
            self._drop_deferred_simple('expired')
            return
        if state is None or state.judgement_sequence <= target.judgement_sequence:
            return
        if (context is None or state.input_clock_context != context
                or not self._successor_input_proven(state, target, upper)):
            self._drop_deferred_simple('successor-not-proven')
            return
        if (not self.scene_valid or self._guard_active or self._terminal_phase_reason is not None
                or self._phase_effect_unresolved or not self._source_follows_effect(target)
                or getattr(self.backend, '_random_great_feedback_disabled_reason', None)):
            self._drop_deferred_simple('context-invalid')
            return
        self._deferred_simple = None
        pixels, self._deferred_dense_pixels = self._deferred_dense_pixels, None
        original_pixels = self._dense_frame_pixels
        original, original_upper, original_new = self.frame_evidence, self._frame_upper_s, self._simple_direction_new
        self.frame_evidence, self._frame_upper_s, self._simple_direction_new = evidence, upper, True
        before = self.summary['direction_votes']
        try:
            if pixels is not None:
                self._dense_frame_pixels = pixels
                self.summary['ordinary_dense_deferred_proven'] += 1
                if not self._dense_direction_candidate(kind, target, state, now, False):
                    return
            self._vote_direction(kind, target, now, observed_s=observed)
            if self.summary['direction_votes'] > before:
                self.summary['ordinary_deferred_votes'] += 1
                self._event(dict(event='ordinary-deferred-vote', timestamp=now,
                    action_token=target.action_token, direction=kind.value, grade='GREAT',
                    successor_sequence=state.judgement_sequence,
                    successor_input_bounds=state.input_start_history, **evidence))
        finally:
            self._dense_frame_pixels = original_pixels
            self.frame_evidence, self._frame_upper_s, self._simple_direction_new = original, original_upper, original_new

    def _vote_direction(self, kind, target, now, *, observed_s=None, refresh_id=None, refresh_context=None):
        # 以确认时刻检查寿命，延迟送达的旧observed_s不能复活已经过期的第一票。
        self._expire_votes(now)
        if self._continuous_fast and target is not None:
            if target.action_token <= self._dense_counted_token:
                return self._ignore('ordinary-token-already-counted')
            if target.passive_fast_pair and (kind is not TimingFeedback.FAST or not self._pair_votes_ready(target)):
                return self._ignore('passive-fast-pair-window-changed')
        if refresh_id is not None and refresh_context is None:
            return self._ignore('refresh-context-unavailable')
        if self._simple and not self._simple_direction_new:
            self.summary['ordinary_repeated_direction_displays'] += 1
            return self._ignore('ordinary-direction-display-not-refreshed')
        observation_s = now if observed_s is None else observed_s
        # 这里计量按键后的新图方向，不宣称同色字样已刷新成独立视觉判定。
        self.summary["visual_refresh_observations" if refresh_id is not None else "single_tap_observations"] += 1
        self.summary[kind.value + "_observations"] += 1
        self.summary["debounced_reports"] += 1
        status = self._phase_status
        if (self._clocked is not None and self._pending_observed_s is not None and status is not None
                and status.owner == 'feedback' and status.original_observed_s == self._pending_observed_s
                and (self._pending_sequence is None or status.request_sequence == self._pending_sequence)
                and (kind is TimingFeedback.FAST and status.delta_ms < 0
                     or kind is TimingFeedback.SLOW and status.delta_ms > 0)):
            # 仅已闭合归属的反色能否定本方旧三票；空白、未 seal 图及别来源槽位不在此入口。
            self._clear_trend('direction-reversed', revoke=False)
            self.backend.revoke_future_phase('direction-reversed', owner='feedback',
                                             expected_sequence=status.request_sequence)
            self.refresh_phase_status(now)
        if (self._pending_observed_s is not None or self._phase_status is None
                or self._phase_status.state in {"requested", "waiting-touch-boundary", "waiting-gap", "waiting-execution-receipts"}):
            self._clear_trend("waiting-phase-request", revoke=False)
            return self._ignore("waiting-phase-request")
        if self.votes and self.votes[-1][0] != kind:
            self._clear_trend("direction-reversed")
        if self._early_feedback:
            clean = (kind is TimingFeedback.FAST and not target.passive_fast_pair
                and not self._single_tap_first_effect and self._fast_supplement_allowed(target)
                and target.input_clock_context is not None and self._frame_upper_s is not None)
            if not clean or (self._fast_origin and target.input_clock_context != self._fast_origin[2]):
                self._forget_fast_origin()
                self._expire_votes(now)
                if target.passive_fast_pair and not self._pair_votes_ready(target):
                    return self._ignore('passive-fast-pair-window-changed')
            if self._fast_origin and len(self.votes) == 1:
                # 不能用第二票自己的显示补足之前所需的三次重现。
                self._fast_second_confirmed = self._fast_first_supported(self.frame_evidence['request_s'])
                self._fast_refreshes.clear()
                if self._fast_second_confirmed:
                    self._fast_origin = (self._fast_origin[0], self._frame_upper_s, target.input_clock_context)
                else:
                    self._forget_fast_origin()
            if not self.votes:
                self._forget_fast_origin()
                if clean:
                    self._fast_origin = (target.action_token, self._frame_upper_s, target.input_clock_context)
        used_initial_grace = bool((self._initial_vote_grace_pair is not None or self._fast_second_confirmed)
            and self.votes
            and now - self.votes[0][2] > self.VOTE_WINDOW_SECONDS)
        self.summary["eligible_events"] += 1
        self.summary[kind.value + "_votes"] += 1
        self.summary["direction_votes"] += 1
        if self._simple:
            dense = self._dense_qualified_token == target.action_token
            if dense:
                self.summary['ordinary_dense_direction_votes'] += 1
            pair = self._continuous_fast and target.passive_fast_pair
            if pair:
                self.summary['passive_fast_pair_votes'] += 1
            elif getattr(self.backend, "_random_restore_rows", ()):
                self.backend.stop_random_great_on_vote(target.action_token, kind.value, observation_s)
            if self._followup_enabled and self._single_tap_first_effect:
                if (not pair and not dense and target.input_clock_context is not None
                        and self._fast_supplement_allowed(target) and self._source_follows_effect(target)):
                    self._followup_votes.append((target.action_token, target.input_clock_context))
                else:
                    self._followup_votes.clear()
            self._counted_vote_records.append(dict(action_token=target.action_token,
                source='passive-fast-pair' if pair else
                    'dense' if dense else 'deferred' if observed_s is not None else 'ordinary',
                direction=kind.value, observed_s=observation_s, confirmed_s=now,
                input_clock_context=getattr(target, 'input_clock_context', None),
                frame_sequence=self.frame_evidence.get('frame_sequence'), capture_upper_s=self._frame_upper_s,
                **(self._dense_qualified_group if dense else
                   dict(action_tokens=target.action_tokens) if pair else {})))
            if self._frame_upper_s is not None:
                self._dense_counted_upper = max(self._dense_counted_upper, self._frame_upper_s)
            self._dense_counted_token = max(self._dense_counted_token, target.action_token)
            self._reset_dense_group('vote-counted')
        self.votes.append((kind, ('visual-refresh', refresh_id) if refresh_id is not None else target.action_token, observation_s))
        self.roi_worthy = True
        if (self._rapid is not None and len(self.votes) == 2 and self._effect_status is None
                and status.request_sequence == 0 and kind is TimingFeedback.FAST):
            opening = self._rapid.opening_pair(self.backend._feedback_tickets, self._counted_vote_records,
                                               now, self._minimum_target_actual_s)
            if opening is not None:
                result = self._submit_rapid(opening, now)
                if result is not None:
                    return result
        if len(self.votes) == 2 and self._try_joint_phase(kind, now):
            return 'joint-phase-attempted'
        if len(self.votes) < 3:
            return "eligible-single-tap"
        self.qualified_direction, self.qualified_at = kind, observation_s
        if (self._pending_observed_s is not None or self._phase_status is None
                or self._phase_status.state in {"requested", "waiting-touch-boundary", "waiting-gap", "waiting-execution-receipts"}
                or self._terminal_phase_reason is not None or self._blocked_direction == kind):
            return self._ignore("pending-or-blocked")
        if now - self._last_submit_s < .3:
            return self._ignore("request-cooldown")
        step = self._direction_step_ms(kind)
        delta = step if kind is TimingFeedback.FAST else -step
        # 每次提交消耗当前三票，拒绝也必须从全新目标重新收集，不能定时重放。
        self._last_submit_s = now
        self.summary["requests"] += 1
        action_tokens = tuple(vote[1] for vote in self.votes)
        vote_span_seconds = now - self.votes[0][2]
        self.votes.clear()
        self._forget_fast_origin()
        self._initial_vote_grace_pair = self._initial_vote_grace_deadline = None
        if used_initial_grace:
            self.summary['ordinary_initial_grace_requests'] += 1
        accepted = self.backend.request_future_phase(delta, observation_s,
            **({'expected_observation_context': refresh_context} if refresh_id is not None else
               {'ordinary_action_tokens': action_tokens} if self._simple else {}))
        self.summary["accepted_requests" if accepted else "rejected_requests"] += 1
        if used_initial_grace and accepted:
            self.summary['ordinary_initial_grace_accepted_requests'] += 1
        reason = getattr(self.backend, "_phase_request_rejection_reason", None) if not accepted else None
        if reason:
            self.ignored_reasons["request-rejected:" + reason] += 1
        self._event(dict(event="phase-request", timestamp=now, delta_ms=delta, accepted=accepted,
                         initial_vote_grace_used=bool(used_initial_grace), vote_span_seconds=vote_span_seconds,
                         reason=reason, action_token=target.action_token if target is not None else None,
                         **({'visual_refresh_id': refresh_id} if refresh_id is not None else {}), **self.frame_evidence))
        if accepted:
            self._pending_observed_s = observation_s
            self._pending_sequence = None
            self.refresh_phase_status(now)
        else:
            self._reset_observation_epoch(now, "request-not-accepted")
        return "requested" if accepted else "request-rejected"

    def set_visual_evidence(self, evidence, *, _revoke_joint=True):
        """趋势清理后只接受更晚的新证据，禁止反复投递旧对象使其复活。"""
        previous = self._visual_evidence
        status = self._phase_status
        pending = (self._pending_observed_s is not None and self._joint_request_sequence is not None
            and status is not None and status.run_id == self._expected_run_id and status.owner == 'feedback'
            and status.request_sequence == self._joint_request_sequence
            and status.original_observed_s == self._joint_request_observed_s
            and status.feedback_source == self._joint_source
            and status.state in {'requested', 'waiting-touch-boundary', 'waiting-gap', 'waiting-execution-receipts'})
        if _revoke_joint and pending:
            try:
                direction = 'fast' if getattr(self._phase_status, 'delta_ms', 0) > 0 else 'slow'
                if self._joint_source == 'followup-two-vote-visual':
                    base, effect_s, second_s, epoch = self._followup_base
                    supported = (isinstance(evidence, VisualEvidence) and evidence.epoch == epoch
                        and evidence.supports_followup(run_id=self._expected_run_id, direction=direction,
                            now=evidence.end_s, first_vote_s=self._joint_first_vote_s, second_vote_s=second_s,
                            cumulative_ms=base, effect_s=effect_s))
                elif self._joint_source == 'severe-one-vote-visual':
                    supported = (isinstance(evidence, VisualEvidence) and evidence.epoch == self._severe_epoch
                        and evidence.supports_severe(run_id=self._expected_run_id, direction=direction,
                            now=evidence.end_s, first_vote_s=self._joint_first_vote_s,
                            cumulative_ms=self._severe_base[0], effect_s=self._severe_base[1]))
                else:
                    supported = isinstance(evidence, VisualEvidence) and evidence.supports(
                        run_id=self._expected_run_id, direction=direction, now=evidence.end_s,
                        first_vote_s=self._joint_first_vote_s)
            except Exception:
                supported = False
            if not supported:
                try:
                    self.backend.revoke_future_phase('joint-visual-invalidated', owner='feedback',
                        expected_sequence=self._joint_request_sequence)
                except Exception:
                    pass
        if evidence is None or not isinstance(evidence, VisualEvidence):
            if previous is not None:
                self._visual_evidence_fence_s = max(self._visual_evidence_fence_s, previous.end_s)
            self._visual_evidence = None
            return
        try:
            if (evidence.run_id != self._expected_run_id or not math.isfinite(evidence.end_s)
                    or evidence.end_s <= self._visual_evidence_fence_s):
                self.set_visual_evidence(None, _revoke_joint=False)
                return
            self._visual_evidence = evidence
        except Exception:
            self.set_visual_evidence(None, _revoke_joint=False)

    def _visual_ready(self, kind, now):
        evidence, status = self._visual_evidence, self._phase_status
        if (not visual_joint_enabled() or not self._simple
                or self._calibration_feedback or not self.scene_valid or self.disabled_reason
                or getattr(self.backend, '_random_great_feedback_disabled_reason', None)
                or getattr(self.backend, '_random_great_judgement_suppressed', False)
                or self._clocked is not None or self._visual_refresh is not None or self._guard_active
                or self._phase_effect_unresolved or self._pending_observed_s is not None
                or self._deferred_simple is not None or status is None
                or status.state in {'requested', 'waiting-touch-boundary', 'waiting-gap', 'waiting-execution-receipts'}
                or self._terminal_phase_reason is not None or self._blocked_direction == kind
                or now - self._last_submit_s < .3 or not isinstance(evidence, VisualEvidence)):
            return False
        stop = getattr(self.backend, '_native_input_stop_requested', None)
        if stop is not None and stop.is_set():
            self.set_visual_evidence(None)
            return False
        return True

    def _try_followup_phase(self, now, signals):
        evidence, effect = self._visual_evidence, self._effect_status
        if (not self._followup_enabled or not self._single_tap_first_effect or self._joint_attempted
                or effect is None or effect.owner != 'feedback' or effect.request_sequence != 1
                or effect.feedback_source != 'ordinary-single-tap' or effect.state != 'applied'
                or self._last_applied_sequence != effect.request_sequence
                or not isinstance(evidence, VisualEvidence) or self._followup_window is evidence
                or len(self.votes) != 2 or len(self._followup_votes) != 2):
            return False
        first, second = self.votes
        left, right = self._followup_votes
        kind = first[0]
        if (kind is not second[0] or any(value is not kind for value in signals)
                or not left[0] == first[1] < second[1] == right[0] or left[1] != right[1]
                or not self._visual_ready(kind, now)):
            return False
        # 后台返回的新窗口可能晚于第二票；每个窗口至多核一次，不增加截图或扩大票池。
        self._followup_window = evidence
        try:
            if not evidence.supports_followup(run_id=self._expected_run_id, direction=kind.value,
                    now=now, first_vote_s=first[2], second_vote_s=second[2],
                    cumulative_ms=effect.cumulative_phase_ms, effect_s=effect.first_adjusted_due_s):
                return False
        except Exception:
            self.set_visual_evidence(None)
            return False
        self._followup_base = (effect.cumulative_phase_ms, effect.first_adjusted_due_s, second[2], evidence.epoch)
        delta = 30. if kind is TimingFeedback.FAST else -30.
        return self._submit_visual_phase(now, evidence, delta, followup_sequence=effect.request_sequence)

    def _try_severe_recovery(self, now, signals):
        evidence = self._visual_evidence
        if (not visual_severe_enabled() or len(self.votes) != 1 or self._severe_attempts >= 2
                or not isinstance(evidence, VisualEvidence) or self._severe_window is evidence):
            return False
        kind, token, vote_s = self.votes[0]
        if (vote_s <= self._severe_vote_fence_s or not self._visual_ready(kind, now)
                or type(token) is not int or token <= 0
                or any(signal is not kind for signal in signals)):
            return False
        # 同一不可变三帧窗口只判一次，不能每次轮询都扫描票据或重发。
        self._severe_window = evidence
        effect = self._effect_status
        sign = 1 if kind is TimingFeedback.FAST else -1
        if not self._severe_attempts:
            if self._joint_attempted or self._single_tap_first_effect or effect is not None:
                return False
            base, boundary, step = 0., None, 45.
        else:
            if (not self._single_tap_first_effect or effect is None
                    or effect.owner != 'feedback' or effect.feedback_source != 'severe-one-vote-visual'
                    or effect.request_sequence != self._joint_request_sequence
                    or effect.cumulative_phase_ms != sign * 45. or evidence.epoch != self._severe_epoch
                    or effect.first_adjusted_due_s is None or effect.first_affected_action_token is None
                    or token < effect.first_affected_action_token):
                return False
            base, boundary, step = effect.cumulative_phase_ms, effect.first_adjusted_due_s, 30.
        try:
            if not evidence.supports_severe(run_id=self._expected_run_id, direction=kind.value, now=now,
                    first_vote_s=vote_s, cumulative_ms=base, effect_s=boundary):
                return False
        except Exception:
            self.set_visual_evidence(None)
            return False
        self._severe_base = (base, boundary)
        self._severe_epoch = evidence.epoch
        self._severe_attempts += 1
        return self._submit_visual_phase(now, evidence, sign * step, severe=True)

    def _try_joint_phase(self, kind, now):
        if (self._joint_attempted or self._single_tap_first_effect or self._effect_status is not None
                or not self._visual_ready(kind, now)):
            return False
        evidence = self._visual_evidence
        first, second = self.votes
        if (first[0] is not kind or second[0] is not kind or first[1] == second[1]
                or not 0 <= now - first[2] <= self.VOTE_WINDOW_SECONDS
                or not first[2] < second[2] <= now):
            return False
        try:
            if evidence.end_s > second[2] or not evidence.supports(run_id=self._expected_run_id, direction=kind.value,
                    now=now, first_vote_s=first[2]):
                return False
        except Exception:
            self.set_visual_evidence(None)
            return False
        delta = 15. if kind is TimingFeedback.FAST else -15.
        return self._submit_visual_phase(now, evidence, delta)

    def _submit_visual_phase(self, now, evidence, delta, *, severe=False, followup_sequence=None):
        followup = followup_sequence is not None
        tokens, times = tuple(row[1] for row in self.votes), tuple(row[2] for row in self.votes)
        self._joint_attempted = True
        self._joint_first_vote_s = times[0]
        self._joint_source = ('followup-two-vote-visual' if followup else
            'severe-one-vote-visual' if severe else 'joint-two-vote-visual')
        self._joint_request_sequence = self._joint_request_observed_s = None
        self._last_submit_s = now
        # 尝试即消耗本轮票据及视觉趋势，拒绝或过期也不允许靠旧票追发。
        self._clear_trend('joint-phase-attempted', revoke=False)
        prefix = 'followup' if followup else 'severe' if severe else 'joint'
        self.summary[prefix + '_requests'] += 1
        self.summary['requests'] += 1
        try:
            accepted = self.backend.request_future_phase(delta, now, ordinary_action_tokens=tokens,
                joint_visual_evidence=evidence, joint_vote_times=times,
                **({'followup_sequence': followup_sequence} if followup else
                   {'severe_recovery': True} if severe else {}))
        except Exception:
            accepted = False
        self.summary[prefix + ('_accepted_requests' if accepted else '_rejected_requests')] += 1
        self.summary['accepted_requests' if accepted else 'rejected_requests'] += 1
        self._event(dict(event=prefix + '-phase-request', timestamp=now, delta_ms=delta, accepted=accepted,
            visual_residual_ms=evidence.lag_ms - (self._followup_base[0] if followup else
                self._severe_base[0] if severe else 0.),
            action_tokens=tokens, vote_times_s=times, visual_end_s=evidence.end_s,
            visual_lag_ms=evidence.lag_ms, visual_bounds_ms=evidence.bounds_ms,
            visual_frame_sequences=evidence.frame_sequences, visual_epoch=evidence.epoch,
            reason=getattr(self.backend, '_phase_request_rejection_reason', None) if not accepted else None))
        if accepted:
            self._pending_observed_s, self._pending_sequence = now, None
            self.refresh_phase_status(now)
            status = self._phase_status
            if (status is not None and status.owner == 'feedback' and status.original_observed_s == now
                    and status.feedback_source == self._joint_source and status.request_sequence > 0):
                self._joint_request_sequence, self._joint_request_observed_s = status.request_sequence, now
        else:
            self._reset_observation_epoch(now, 'joint-request-not-accepted')
        return True

    def _direction_step_ms(self, kind):
        if self._calibration_feedback:
            return calibration_step_ms(self._initial_step_ms, self._effect_status, kind is TimingFeedback.FAST)
        if self._simple:
            shift = getattr(self.backend, '_task_opening_shift_ms', 0)
            if shift and self._effect_status is None and kind is not None:
                return 30. if (kind is TimingFeedback.FAST) == (shift > 0) else abs(shift)
            return 30. if self._single_tap_first_effect else float(self._initial_step_ms)
        return 15.

    def _drain_visual_refresh(self, now):
        try:
            pulses = self._visual_refresh.drain(now)
            context = self._visual_refresh.context
            if self._visual_refresh_context is not None and context != self._visual_refresh_context:
                self._clear_trend('visual-refresh-context-changed', revoke=False)
            self._visual_refresh_context = context
            original, upper, worthy = self.frame_evidence, self._frame_upper_s, self.roi_worthy
            try:
                for window in pulses:
                    current = window['current']
                    self.frame_evidence = dict(frame_sequence=current['frame_sequence'],
                        request_s=current['request_s'], capture_upper_s=current['capture_upper_s'],
                        observed_s=current['observed_s'], reused=False)
                    self._frame_upper_s = current['capture_upper_s']
                    self._submit_direction_window(window, now)
            finally:
                self.frame_evidence, self._frame_upper_s, self.roi_worthy = original, upper, worthy
        except Exception as exc:
            self._visual_refresh.disable(exc)
            self._clear_trend('visual-refresh-error', revoke=False)

    def _submit_direction_window(self, window, now):
        frames=window['frames']
        if (len(frames)!=3 or len({frame['frame_sequence'] for frame in frames})!=3
                or self._phase_status is None or self._phase_effect_unresolved
                or self._pending_observed_s is not None or self._phase_status.state in {
                    'requested','waiting-touch-boundary','waiting-gap','waiting-execution-receipts'}):
            return self._discard_direction_window(window,now,'direction-window-pending-or-unresolved')
        kind=TimingFeedback(frames[-1]['kind'])
        if self._terminal_phase_reason is not None or self._blocked_direction==kind:
            return self._discard_direction_window(window,now,'pending-or-blocked')
        if now-self._last_submit_s<.3:
            return self._discard_direction_window(window,now,'request-cooldown')
        # 三项是真实原图sequence，不是把一次刷新伪造成三个独立GR。
        self.summary['fresh_direction_frames']+=3
        self.summary['qualified_direction_windows']+=1
        self.summary['debounced_reports']+=1
        self.summary[kind.value+'_observations']+=3
        self.summary[kind.value+'_votes']+=3
        self.summary['direction_votes']+=3
        self.summary['eligible_events']+=1
        self.qualified_direction,self.qualified_at=kind,frames[-1]['observed_s']
        self._last_submit_s=now
        self.summary['requests']+=1
        delta=15. if kind is TimingFeedback.FAST else -15.
        observed=frames[-1]['observed_s']
        accepted=self.backend.request_future_phase(delta,observed,
            expected_observation_context=window['sealed_context'])
        self.summary['accepted_requests' if accepted else 'rejected_requests']+=1
        reason=getattr(self.backend,'_phase_request_rejection_reason',None) if not accepted else None
        if reason:self.ignored_reasons['request-rejected:'+reason]+=1
        self._event(dict(event='phase-request',timestamp=now,delta_ms=delta,accepted=accepted,reason=reason,
            action_token=None,direction_window_id=window['window_id'],unit='qualified-direction-window',
            frame_sequences=[frame['frame_sequence'] for frame in frames],**self.frame_evidence))
        self.votes.clear()
        if accepted:
            self._pending_observed_s=observed
            self._pending_sequence=None
            self.refresh_phase_status(now)
        else:
            self._reset_observation_epoch(now,'request-not-accepted')
        return 'requested' if accepted else 'request-rejected'

    def _discard_direction_window(self,window,now,reason):
        # 早拒只消费当前窗；解除等context变化的锁存，但后续必须重建全新峰谷及三帧。
        # 不修改_last_submit_s，不重放旧窗，也不清全局sequence高水位。
        self._visual_refresh.detector.reset()
        self.summary['discarded_direction_windows']+=1
        self._event(dict(event='direction-window-discarded',timestamp=now,reason=reason,
            direction_window_id=window['window_id'],
            frame_sequences=[frame['frame_sequence'] for frame in window['frames']]))
        return self._ignore(reason)

    def take_roi_evidence(self):
        return self._visual_refresh.take_roi_evidence() if self._visual_refresh is not None else ()

    def acknowledge_roi_evidence(self,sequence,accepted):
        if self._visual_refresh is not None:
            self._visual_refresh.acknowledge_roi_evidence(sequence,accepted)

    @property
    def direction_window_mode(self):
        return self._visual_refresh is not None

    def _observe_clocked_frame(self, kind, signals, slow, fast, now):
        if self._guard_active:
            self._sniff(now, kind, slow, fast, self._ignore('visual-owner-active'), None)
            return
        reason = self._clocked.enqueue(self.frame_evidence, self._frame_upper_s, now, kind, signals, slow, fast)
        self._sniff(now, kind, slow, fast, reason, None)
        self._drain_clocked(now)

    def _drain_clocked(self, now):
        key = self._clocked.current_key(now)
        provenance = self.backend.observation_provenance()
        if self._clocked_provenance is not None and provenance != self._clocked_provenance:
            self._clear_trend('clock-hard-fence-changed')
        self._clocked_provenance = provenance
        self._clocked_key = key
        decisions = self._clocked.drain(now)
        original_evidence, original_upper = self.frame_evidence, self._frame_upper_s
        for decision in decisions:
            frame, target = decision.frame, decision.target
            self.frame_evidence = dict(frame_sequence=frame.sequence, request_s=frame.request_s,
                capture_upper_s=frame.upper_s, observed_s=frame.observed_s, reused=False,
                request_age_ms=(frame.observed_s - frame.request_s) * 1000,
                attribution_delay_ms=(now - frame.observed_s) * 1000)
            self._frame_upper_s = frame.upper_s
            reason = decision.reason
            if reason == 'qualified':
                self.roi_worthy = True
                if self._guard_active:
                    reason = self._ignore('visual-owner-active')
                elif len(frame.signals) > 1:
                    self._clear_trend('mixed-feedback')
                    reason = self._ignore('mixed-feedback')
                elif not frame.signals:
                    reason = self._ignore('neutral-target')
                elif frame.kind is None:
                    self._clear_trend('ambiguous-colour')
                    reason = self._ignore('ambiguous-colour')
                elif self._phase_effect_unresolved:
                    reason = self._ignore('unresolved-phase-effect')
                elif not self._source_follows_effect(target):
                    reason = self._ignore('waiting-effect-execution')
                else:
                    reason = self._vote_direction(frame.kind, target, now, observed_s=frame.observed_s)
            else:
                self._ignore(reason)
                if (reason.startswith('clock-') and reason not in {
                        'clock-unavailable', 'clock-epoch-changed', 'clock-frame-uncovered'}
                        or reason == 'untrusted-input-execution'):
                    self._clear_trend(reason, revoke=False)
            self._sniff(now, frame.kind, frame.slow_pixels, frame.fast_pixels, reason, target)
        self.frame_evidence, self._frame_upper_s = original_evidence, original_upper

    def _reset_observation_epoch(self, now, reason):
        # 新相位或视觉声明只让旧观测失效，不撤销已由仲裁槽接受的请求。
        self._clear_trend(reason, revoke=False)
        self._blank_baseline = None
        self._last_blank_at = None
        self._minimum_target_actual_s = now
        if self._clocked is not None:
            self._clocked.reset(now)
        if self._visual_refresh is not None:
            self._visual_refresh.reset()
        self._consume_target()
        self._event(dict(event=reason, timestamp=now))

    def refresh_phase_status(self, now):
        guard = bool(getattr(self.backend, "_visual_phase_guard_requested",
                             getattr(self.backend, "_visual_phase_guard", False)))
        guard_epoch = getattr(self.backend, "_visual_phase_guard_epoch", 0)
        if guard != self._guard_active or guard_epoch != self._guard_epoch:
            self._guard_active = guard
            self._guard_epoch = guard_epoch
            self._reset_observation_epoch(now, "visual-guard-enabled" if guard else "visual-guard-released")
        reader = getattr(self.backend, "phase_status_snapshot", None)
        status = reader() if callable(reader) else None
        if status is None or (self._expected_run_id is not None and status.run_id != self._expected_run_id):
            self._phase_status = None
            self._status_trusted = False
            self._reset_observation_epoch(now, "untrusted-phase-status")
            return False
        if not self._status_trusted and self._slot_epoch is not None:
            self._reset_observation_epoch(now, "phase-status-restored")
        self._status_trusted = True
        slot_epoch = (status.owner, status.request_sequence, status.state, status.original_observed_s)
        if self._slot_epoch is not None and slot_epoch != self._slot_epoch:
            self._reset_observation_epoch(now, "phase-slot-epoch-changed")
        self._slot_epoch = slot_epoch
        self._phase_status = status
        if status.state == "stopped" or status.terminal_reason in {
            "no-future-actions", "not-running", "stopped", "invalid-clock", "invalid-request"
        }:
            self._terminal_phase_reason = status.terminal_reason or "stopped"
        effect_reader = getattr(self.backend, "phase_effect_snapshot", None)
        effect = effect_reader() if callable(effect_reader) else None
        if status.state == "applied" and (effect is None or status.event_cursor > effect.event_cursor):
            effect = status
        if effect is not None and effect.run_id != self._expected_run_id:
            effect = None
        unresolved = (effect is None and status.cumulative_phase_ms != 0 or effect is not None
            and status.event_cursor > effect.event_cursor and status.cumulative_phase_ms != effect.cumulative_phase_ms)
        if unresolved and (not self._phase_effect_unresolved or self._seen_cumulative_phase_ms != status.cumulative_phase_ms):
            self._reset_observation_epoch(now, "unresolved-phase-effect")
        self._phase_effect_unresolved = unresolved
        self._seen_cumulative_phase_ms = status.cumulative_phase_ms
        if effect is not None:
            epoch = (effect.run_id, effect.request_sequence, effect.cumulative_phase_ms,
                     effect.first_adjusted_due_s, effect.first_affected_chunk_sequence,
                     effect.first_affected_action_token)
            if epoch != self._phase_effect_epoch:
                self._phase_effect_epoch = epoch
                self._reset_observation_epoch(now, "phase-effect-epoch-changed")
            # 任意来源的真实应用都会改变后续画面归属；只把本来源计入应用次数。
            self._effect_status = effect
            # 只有真实反向应用释放了完整一步余量，才解除对应方向的上限阻塞。
            cumulative = effect.cumulative_phase_ms
            release_room = 200 - self._direction_step_ms(self._blocked_direction)
            if (self._blocked_direction is TimingFeedback.FAST and cumulative <= release_room
                    or self._blocked_direction is TimingFeedback.SLOW and cumulative >= -release_room):
                self._blocked_direction = None
            if effect.request_sequence in self._owned_sequences:
                # revoke 与 owner 应用交错时仍保留真实已应用相位，不能遗失效果边界。
                if self._last_applied_sequence != effect.request_sequence:
                    self._last_applied_sequence = effect.request_sequence
                    self.summary["applied_requests"] += 1
                    if self._simple:
                        self._single_tap_first_effect = True
            if (effect.owner == "feedback" and self._pending_observed_s is not None
                    and effect.original_observed_s == self._pending_observed_s
                    and (self._pending_sequence is None or effect.request_sequence == self._pending_sequence)):
                # owner 可能在截图线程首次读到 requested 前已完成应用。
                # 先登记本方回执再清 pending，避免 accepted=1/applied=0 的假诊断。
                if effect.request_sequence not in self._owned_sequences:
                    self._owned_sequences.append(effect.request_sequence)
                if self._last_applied_sequence != effect.request_sequence:
                    self._last_applied_sequence = effect.request_sequence
                    self.summary["applied_requests"] += 1
                    if self._simple:
                        self._single_tap_first_effect = True
                self._pending_observed_s = self._pending_sequence = None
        if self._pending_observed_s is not None:
            same = (status.original_observed_s == self._pending_observed_s
                    and (self._pending_sequence is None or status.request_sequence == self._pending_sequence))
            if not same:
                return False
            self._pending_sequence = status.request_sequence
            if status.request_sequence not in self._owned_sequences:
                self._owned_sequences.append(status.request_sequence)
            if status.state == "applied":
                self._effect_status = status
                self._pending_observed_s = None
                self._pending_sequence = None
            elif status.state in {"expired", "rejected", "revoked", "stopped"}:
                self._pending_observed_s = None
                self._pending_sequence = None
                if status.terminal_reason == "phase-limit":
                    self._blocked_direction = TimingFeedback.FAST if status.delta_ms > 0 else TimingFeedback.SLOW
                elif status.terminal_reason in {"no-future-actions", "not-running", "stopped", "invalid-clock", "invalid-request"}:
                    self._terminal_phase_reason = status.terminal_reason
        elif self._effect_status is not None and status.state == "applied" and (
            status.request_sequence == self._effect_status.request_sequence
        ):
            # effect-published 的新 revision 会补齐先前 applied 尚未知的效果边界。
            self._effect_status = status
        notice = (status.run_id, status.request_sequence, status.event_cursor, status.state)
        if notice != self._last_status_notice:
            self._last_status_notice = notice
            self._event({"event": "phase-status", "timestamp": now,
                                "request_sequence": status.request_sequence, "state": status.state,
                                "event_cursor": status.event_cursor, "reason": status.terminal_reason,
                                "first_adjusted_due_s": status.first_adjusted_due_s})
        if self._effect_status is not None and self._seen_effect_sequence != self._effect_status.request_sequence:
            self._seen_effect_sequence = self._effect_status.request_sequence
            self.votes.clear()
            self._forget_fast_origin()
            self._blank_baseline = None
            self._consume_target()
        return True
