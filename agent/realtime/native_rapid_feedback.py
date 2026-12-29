"""在已有新帧中核对连续判定。显示变化不冒充普通单键票，所有请求共用相位槽。"""

from collections import Counter, deque
from dataclasses import dataclass, replace
import math

from .native_feedback_ticket import RapidCommit


WINDOW_S = 5.
DISPLAY_S = 1.


@dataclass(frozen=True, slots=True)
class RapidDisplay:
    commit: RapidCommit
    frame: int
    request_s: float
    upper_s: float
    grade: str
    cleared_s: float | None

    def follows(self, previous):
        # 必须有在上一次曝光后才开始的另一组实发输入。换键、动画缩放或像素量变化均不够。
        if (self.frame <= previous.frame or self.commit.sequence <= previous.commit.sequence
                or self.commit.token <= previous.commit.token or self.commit.start_s <= previous.upper_s
                or self.commit.context != previous.commit.context
                or self.commit.generation != previous.commit.generation):
            return False
        return (self.grade != previous.grade and 'direction-only' not in (self.grade, previous.grade)
                or self.request_s > previous.upper_s + DISPLAY_S
                or self.cleared_s is not None and previous.upper_s < self.cleared_s < self.commit.start_s)

    def valid(self, effect, now):
        c = self.commit
        if (not isinstance(c, RapidCommit) or self.grade not in ('GREAT', 'GOOD', 'BAD', 'direction-only')
                or type(self.frame) is not int or self.frame < 0
                or not 0 <= self.request_s <= self.upper_s <= now
                or not math.isfinite(c.planned_s) or not 0.025 <= self.request_s - c.received_s <= .65):
            return False
        # 上次请求真正改到按键后还要等旧字样消失，不能按批准时间重开一轮。
        return effect is None or (
            effect.first_adjusted_due_s is not None and effect.first_affected_action_token is not None
            and effect.first_affected_chunk_sequence is not None
            and c.chunk >= effect.first_affected_chunk_sequence and c.token >= effect.first_affected_action_token
            and c.planned_s >= effect.first_adjusted_due_s
            and c.start_s >= effect.first_adjusted_due_s
            and self.request_s > effect.first_adjusted_due_s + DISPLAY_S)


@dataclass(frozen=True, slots=True)
class RapidEvidence:
    run_id: str
    direction: str
    displays: tuple[RapidDisplay, ...]
    started_s: float
    phase_sequence: int
    effect_sequence: int | None
    input_fence_s: float
    opening: bool = False

    def sparse_opening(self, stream, now):
        start = stream.rapid_start_s
        return (self.effect_sequence is None and self.phase_sequence == 0 and start is not None
                and start <= self.started_s <= now <= start + WINDOW_S)

    def step_ms(self, effect, initial_step, opening_shift_ms=0):
        """采样和执行两端按同一组已验证输入独立计算。正的开场借入量已经延后了首音。"""
        sign = 1 if self.direction == 'fast' else -1
        if effect is None:
            # 同任务已借用一步时，普通同向偏差从小步起算。反向可一次退回原起点。
            if sign * opening_shift_ms < 0:
                return abs(opening_shift_ms)
            if not opening_shift_ms:
                return initial_step
        # 只在上一步生效一段时间后，第二张完整同向判定恶化到 GOOD/BAD 时恢复大步。
        # 旧字样、残缺方向条、换向和刚调完仍在确认的阶段均不能叠大步。
        if (len(self.displays) != 2 or self.displays[0].grade == 'direction-only'
                or self.displays[-1].grade not in ('BAD', 'GOOD')
                or self.displays[-1].upper_s - self.displays[0].request_s > 2.):
            return 30.
        if effect is None:
            return initial_step
        if (effect.owner == 'feedback' and sign * effect.delta_ms > 0
                and effect.first_adjusted_due_s is not None
                and self.displays[0].request_s >= effect.first_adjusted_due_s + WINDOW_S
                and abs(effect.cumulative_phase_ms + sign * initial_step) <= 200):
            return initial_step
        return 30.

    @staticmethod
    def ready(rows):
        # 被音符遮住等级时，方向条只能佐证清空重现或超过显示寿命，不能冒充等级变化。
        if len(rows) == 3:
            return any(d.grade != 'direction-only' for d in rows)
        return (len(rows) == 2 and all(d.grade != 'direction-only' for d in rows)
                and any(d.grade in ('GOOD', 'BAD') for d in rows))

    def qualified(self, stream, status, effect, now):
        rows = self.displays
        if (self.run_id != stream.run_id or self.run_id != status.run_id
                or self.direction not in ('fast', 'slow') or status.request_sequence != self.phase_sequence
                or self.effect_sequence != (None if effect is None else effect.request_sequence)
                or (effect is not None and (effect.run_id != self.run_id or effect.state != 'applied'
                    or effect.cumulative_phase_ms != status.cumulative_phase_ms))
                or (effect is None and status.cumulative_phase_ms != 0)
                or type(rows) is not tuple or len(rows) not in (2, 3)
                or not all(isinstance(row, RapidDisplay) and row.valid(effect, now)
                    and row.commit.start_s >= self.input_fence_s and stream.rapid_issued(row.commit) for row in rows)
                or not 0 <= self.started_s <= rows[0].request_s <= now <= self.started_s + WINDOW_S
                or not 0 <= now - rows[-1].request_s <= .080
                or not all(b.follows(a) for a, b in zip(rows, rows[1:]))):
            return False
        if self.opening:
            # 只有谱面开头的两次独立普通单键可以提前，不向曲中稀疏的 GREAT 放宽。
            if (self.direction != 'fast' or effect is not None or self.phase_sequence != 0
                    or len(rows) != 2 or stream.rapid_start_s is None
                    or not 0 <= now - stream.rapid_start_s <= WINDOW_S
                    or rows[1].commit.start_s <= rows[0].upper_s + DISPLAY_S):
                return False
            return all(row.grade == 'GREAT' and row.commit.ordinary
                       and row.upper_s - row.commit.received_s <= .2 for row in rows)
        # GOOD/BAD 说明已超出 GREAT 的范围，另一组同方向的独立画面即可确认。
        return self.ready(rows)


class RapidFeedback:
    def __init__(self):
        self.displays = deque(maxlen=3)
        self.summary = Counter()
        self.decisions = deque(maxlen=32)
        self.diagnostic_frame = None
        self.clear()

    def clear(self):
        self.displays.clear()
        self.direction = self.started_s = self.cleared_s = None
        self.pending = None

    def expire(self, now):
        if self.started_s is not None and now > self.started_s + WINDOW_S:
            self.summary['insufficient'] += 1
            self.decisions.append(dict(reason='insufficient', started_s=self.started_s,
                deadline_s=self.started_s + WINDOW_S, direction=self.direction, displays=len(self.displays)))
            self.clear()

    def observe(self, *, state, status, effect, direction, grade, blank, frame, request_s, upper_s, now,
                input_fence_s):
        self.expire(now)
        commit = getattr(state, 'rapid_commit', None)
        if (commit is None or (self.displays and
                (self.displays[-1].commit.generation != commit.generation
                 or self.displays[-1].commit.context != commit.context))):
            self.clear()
        if blank:
            if self.displays and self.displays[-1].upper_s < request_s and self.cleared_s is None:
                self.cleared_s = upper_s
                self.diagnostic_frame = frame
            return None
        if direction is not None and self.direction != direction:
            self.clear()
        if commit is None or direction is None or commit.start_s < input_fence_s:
            return None
        if self.started_s is None:
            self.direction, self.started_s = direction, request_s
            self.diagnostic_frame = frame
        if grade is None:
            return None
        self.summary[grade] += 1
        display = RapidDisplay(commit, frame, request_s, upper_s, grade, self.cleared_s)
        if not display.valid(effect, now):
            self.summary['uncertain_input'] += 1
            return None
        if state.next_judgement_lower_s is not None and state.next_judgement_lower_s <= upper_s:
            # 下一判定的保守下界已覆盖画面。只保留本帧的少量元数据，等实际事务证明先后。
            if self.pending is None:
                self.pending = display
                self.summary['deferred'] += 1
                if not self.displays or display.follows(self.displays[-1]):
                    self.diagnostic_frame = frame
            return None
        return self._accept(display, status, effect, input_fence_s)

    def drain(self, state, status, effect, input_fence_s, now):
        display = self.pending
        if display is None:
            return None
        c = display.commit
        if (state is None or state.rapid_commit is None or c.start_s < input_fence_s
                or not 0 <= now - display.request_s <= .080 or not display.valid(effect, now)
                or state.rapid_commit.generation != c.generation or state.input_clock_context != c.context):
            self.pending = None
            self.summary['deferred_rejected'] += 1
            return None
        if state.judgement_sequence <= c.sequence:
            return None
        self.pending = None
        # 只信连续事务的最早输入下界。接收时间或 commit 结束时刻无法证明画面未被覆盖。
        cursor = state.judgement_sequence
        for first, last, lower, context in reversed(state.input_start_history):
            if last <= c.sequence:
                break
            if (last != cursor or lower is None or not math.isfinite(lower)
                    or lower <= display.upper_s or context != c.context):
                self.summary['deferred_rejected'] += 1
                return None
            cursor = first - 1
            if cursor == c.sequence:
                self.summary['deferred_confirmed'] += 1
                return self._accept(display, status, effect, input_fence_s)
        self.summary['deferred_rejected'] += 1
        return None

    def _accept(self, display, status, effect, input_fence_s):
        if self.displays and not display.follows(self.displays[-1]):
            self.summary['same_display_or_input'] += 1
            # 同一判定弹出时文字可能被音符遮住。只用后来的完整帧替换，不能凭遮挡多算一张。
            previous = self.displays[-1]
            if display.cleared_s is None and previous.cleared_s is not None:
                display = replace(display, cleared_s=previous.cleared_s)
            if (previous.grade != 'direction-only' or display.grade == 'direction-only'
                    or display.frame <= previous.frame or display.request_s < previous.upper_s
                    or display.commit.sequence < previous.commit.sequence
                    or (len(self.displays) > 1 and not display.follows(self.displays[-2]))):
                return None
            self.displays[-1] = display
            self.summary['grade_confirmed'] += 1
        else:
            self.displays.append(display)
            self.summary['displays'] += 1
        self.diagnostic_frame = display.frame
        self.cleared_s = None
        if not RapidEvidence.ready(self.displays):
            return None
        evidence = RapidEvidence(status.run_id, self.direction, tuple(self.displays), self.started_s,
            status.request_sequence, None if effect is None else effect.request_sequence, input_fence_s)
        self.clear()
        return evidence

    def report(self):
        return dict(window_s=WINDOW_S, summary=dict(self.summary), decisions=list(self.decisions))

    def opening_pair(self, stream, records, now, input_fence_s):
        if (self.direction != 'fast' or len(self.displays) != 2 or len(records) < 2 or stream.rapid_start_s is None
                or not 0 <= now - stream.rapid_start_s <= WINDOW_S
                or self.displays[1].commit.start_s <= self.displays[0].upper_s + DISPLAY_S):
            return None
        # 原普通单键已经确认完整 GREAT 时可补全同帧等级。两次确认仍只使用原来的两票。
        for display, vote in zip(self.displays, (records[-2], records[-1])):
            if (vote['source'] != 'ordinary' or vote['direction'] != 'fast'
                    or vote['frame_sequence'] != display.frame or vote['action_token'] != display.commit.token
                    or display.grade not in ('direction-only', 'GREAT')):
                return None
        return RapidEvidence(stream.run_id, 'fast', tuple(replace(d, grade='GREAT') for d in self.displays),
            self.started_s, 0, None, input_fence_s, opening=True)
