"""实际执行普通 TAP 组的只读观测票据；owner 不进行截图或等待。"""

from bisect import bisect_left, bisect_right
from collections import Counter, deque
from dataclasses import asdict, dataclass, replace
import math

from .native_observation_clock import JLOG_DEVICE_UNCERTAINTY_S, ObservationClockView


JUDGEMENT_KINDS = frozenset({"tap", "flick", "down", "up"})
DEFAULT_FEEDBACK_INITIAL_STEP_MS = 45


def calibration_step_ms(initial_step, last_effect, fast):
    """排练只按上次真实应用调档，重复读取、拒绝或过期都不改变步幅。"""
    if last_effect is None:
        return initial_step
    previous = last_effect.delta_ms
    if (previous > 0) != fast:
        # 换向时收窄一档，持续换向仍保留足以纠偏的最小步幅。
        return 15 if abs(previous) >= 30 else 8
    # 新一组同向证据说明仍有偏差，逐档恢复，但不重用首次大步。
    return 15 if abs(previous) == 8 else 30


def validate_feedback_initial_step(value):
    if type(value) is not int or not 30 <= value <= 45:
        raise ValueError("native_life_feedback_initial_step_ms 必须是 30..45 的整数")
    return value


@dataclass(frozen=True, slots=True)
class FeedbackVisualInputSnapshot:
    registered_ordinals: bytes
    registered_host_times_s: tuple
    executed_ordinals: bytes
    recent_executions: tuple


@dataclass(frozen=True, slots=True)
class FeedbackExecutionInterval:
    ordinal: int
    input_start_s: float | None
    commit_end_s: float
    uncertainty_s: float
    clock_key: tuple | None
    provenance: tuple | None


@dataclass(frozen=True, slots=True)
class FrozenFeedbackVisualChart:
    start_time_s: float
    judgements: tuple


class FeedbackReceiptIdentityChain:
    """只读来源身份贯穿重排与跨块事件；任何歧义只让附加反馈失去资格。"""

    def __init__(self, plan, final_actions):
        self.plan = plan
        self._allowed = frozenset(plan.identity_for(action).ordinal for action in final_actions)
        if len(self._allowed) != len(final_actions):
            raise ValueError("随机反馈最终动作身份重复")
        retained_random = {plan.identity_for(action).note_index for action in final_actions
                           if plan.identity_for(action).intentional}
        if retained_random != plan.random_note_indices:
            raise ValueError("随机反馈最终动作丢失有意判定")
        self._registered = set()
        self._pending = {}
        self._tokens = set()
        self._last_chunk = -1
        self.bound_count = 0
        self._registered_bits = bytearray((len(plan.actions) + 7) // 8)
        self._registered_hosts = [None] * len(plan.actions)
        self._registered_host_snapshot = tuple(self._registered_hosts)
        self._executed_bits = bytearray(len(self._registered_bits))
        self._recent_executions = deque(maxlen=128)
        self._by_note = {}
        self._restore_candidates = {}
        self._restored = {}
        for identity in plan.actions:
            self._by_note.setdefault(identity.note_index, []).append(identity)
        self._publish_input_snapshot()

    def prepare_random_restores(self, original, eligibility):
        # 还原资格只从未移位的原谱建立，不能把移位后避开长条的键当成可采单键。
        natural = SingleTapEligibility(original)
        rows = []
        for identity in self.plan.actions:
            if not identity.intentional:
                continue
            action = original[identity.ordinal]
            if self.plan.identity_for(dict(action, due_s=identity.planned_due_s)) != identity or (
                    float(action['due_s']) != identity.original_due_s):
                raise ValueError("随机反馈还原来源与原谱不一致")
            key = identity.planned_key
            self._restore_candidates[identity.note_index] = replace(identity, intentional=False,
                planned_due_s=identity.original_due_s, planned_key=(key[0], identity.original_due_s, *key[2:]))
            if natural.eligible(action):
                eligibility.include_original(action)
            rows.append((identity.note_index, identity.planned_due_s, identity.original_due_s))
        return tuple(rows)

    def accept_random_restores(self, notes):
        # 仅认 Native 确认的未发布集合。旧块的回执始终沿用注册时的身份。
        changes = {note: self._restore_candidates[note] for note in notes if type(note) is int}
        if (len(changes) != len(notes) or self._restored
                or any(row.ordinal in self._registered for row in changes.values())):
            raise ValueError("随机反馈还原回执重复或已发布")
        self._restored = changes

    def identity_for(self, action):
        restored = self._restored.get(action.get("note_index"))
        if restored is None:
            return self.plan.identity_for(action)
        # 用原有完整签名校验其余字段，不为同一编号同时接受原时间和旧移位时间。
        planned = self.plan.actions[restored.ordinal]
        if (action["due_s"] != restored.original_due_s
                or self.plan.identity_for(dict(action, due_s=planned.planned_due_s)) != planned):
            raise ValueError("随机反馈还原动作不匹配")
        return restored

    def _publish_input_snapshot(self):
        self._input_snapshot = FeedbackVisualInputSnapshot(bytes(self._registered_bits),
            self._registered_host_snapshot, bytes(self._executed_bits), tuple(self._recent_executions))

    def input_snapshot(self):
        return self._input_snapshot

    @staticmethod
    def _has(bits, ordinal):
        return bool(bits[ordinal // 8] & (1 << (ordinal % 8)))

    @staticmethod
    def source_key(note, kind, due):
        if type(note) is not int or note < 0 or isinstance(due, bool):
            raise ValueError("随机反馈回执来源无效")
        seconds = float(due)
        if not math.isfinite(seconds):
            raise ValueError("随机反馈回执来源无效")
        # 回执已由C++ canonical_time生成；保留原double，禁止再次取整隐藏错误来源。
        return note, str(kind), seconds

    @staticmethod
    def _canonical_source_due(due):
        if isinstance(due, bool):
            raise ValueError("随机反馈注册来源无效")
        scaled = float(due) * 1e9
        if not math.isfinite(scaled):
            raise ValueError("随机反馈注册来源无效")
        # 复现C++ llround的半数远离零；先拆整数/小数，避免大数加0.5再次丢精度。
        nanos = math.trunc(scaled)
        fraction = scaled - nanos
        if fraction >= .5:
            nanos += 1
        elif fraction <= -.5:
            nanos -= 1
        if not -(1 << 63) <= nanos < (1 << 63):
            raise ValueError("随机反馈注册来源超出纳秒范围")
        return float(nanos) / 1e9

    def register_chunk(self, sequence, items, *, registered_host_s=None):
        if type(sequence) is not int or sequence <= self._last_chunk:
            raise ValueError("随机反馈切片乱序或重复")
        additions = {}
        ordinals = set()
        for item in items:
            identity = self.identity_for(item["action"])
            key = self.source_key(identity.note_index, identity.kind,
                                  self._canonical_source_due(item["engine_due_s"]))
            if (identity.ordinal not in self._allowed or identity.ordinal in self._registered
                    or identity.ordinal in ordinals or key in self._pending or key in additions):
                raise ValueError("随机反馈动作来源重复或不唯一")
            additions[key] = identity
            ordinals.add(identity.ordinal)
        self._pending.update(additions)
        self._registered.update(ordinals)
        self._last_chunk = sequence
        for ordinal in ordinals:
            self._registered_bits[ordinal // 8] |= 1 << (ordinal % 8)
            self._registered_hosts[ordinal] = registered_host_s
        if ordinals:
            # 注册事实先于任何socket发送，失败也不回滚成“未发送”。
            self._registered_host_snapshot = tuple(self._registered_hosts)
            self._publish_input_snapshot()

    def bind_receipt(self, receipt):
        token = receipt["action_token"]
        if type(token) is not int or token <= 0 or token in self._tokens:
            raise ValueError("随机反馈回执 token 重复或无效")
        key = self.source_key(receipt["source_note_index"], receipt["action_kind"], receipt["source_due_s"])
        identity = self._pending.pop(key)
        self._tokens.add(token)
        self.bound_count += 1
        return dict(note_index=identity.note_index, original_due_s=identity.original_due_s,
                    identity_ordinal=identity.ordinal, intentional_random_great=identity.intentional,
                    feedback_identity_trusted=True)

    def record_execution(self, receipts, actual_s, uncertainty_s, *, start_s=None, clock_key=None, provenance=None):
        if (not math.isfinite(actual_s) or not math.isfinite(uncertainty_s) or uncertainty_s < 0
                or any(not row.get('feedback_identity_trusted') or type(row.get('identity_ordinal')) is not int
                       or row['identity_ordinal'] not in self._registered
                       or self._has(self._executed_bits, row['identity_ordinal']) for row in receipts)):
            raise ValueError('随机反馈执行身份缺失或重复')
        if start_s is not None and (not math.isfinite(start_s) or start_s > actual_s):
            start_s = None
        for row in receipts:
            ordinal = row['identity_ordinal']
            self._executed_bits[ordinal // 8] |= 1 << (ordinal % 8)
            self._recent_executions.append(FeedbackExecutionInterval(ordinal, start_s, actual_s, uncertainty_s,
                                                                   clock_key, provenance))
        self._publish_input_snapshot()

    def visual_pair_reason(self, pairs, request_s, upper_s, clock_view, *, provenance=None):
        if not isinstance(clock_view, ObservationClockView):
            return 'visual-pair-clock-unavailable'
        exposure = clock_view.host_to_execution(request_s, upper_s)
        if exposure is None or not pairs:
            return 'visual-pair-clock-or-identity-unavailable'
        snapshot = self.input_snapshot()
        seen = set()
        for pair in pairs:
            note = pair.get('note_index')
            identities = self._by_note.get(note, ())
            if type(note) is not int or note in seen or len(identities) != 1:
                return 'visual-pair-identity-unavailable'
            seen.add(note)
            identity = identities[0]
            if identity.ordinal not in self._allowed:
                return 'visual-pair-omitted-input'
            if (identity.kind != 'tap' or identity.planned_key[4] != -1 or identity.planned_key[6] is not None
                    or pair.get('lane') != identity.planned_key[2]
                    or type(pair.get('due_s')) not in {int, float}
                    or not math.isfinite(pair['due_s'])
                    or round(pair['due_s'] * 1e9) != round(identity.original_due_s * 1e9)):
                return 'visual-pair-not-original-normal-tap'
            ordinal = identity.ordinal
            if self._has(snapshot.executed_ordinals, ordinal):
                fact = next((row for row in reversed(snapshot.recent_executions) if row.ordinal == ordinal), None)
                if fact is None:
                    return 'visual-pair-execution-proof-unavailable'
                if fact.input_start_s is None:
                    return 'visual-pair-execution-start-unavailable'
                if (fact.clock_key != (clock_view.identity, clock_view.epoch, clock_view.trust_revision)
                        or fact.provenance is None or provenance is None or fact.provenance != provenance):
                    return 'visual-pair-execution-context-untrusted'
                if math.nextafter(fact.input_start_s - fact.uncertainty_s, float('-inf')) <= exposure[1]:
                    return 'visual-pair-input-may-cover-exposure'
            elif self._has(snapshot.registered_ordinals, ordinal):
                registered = snapshot.registered_host_times_s[ordinal]
                if registered is None or not math.isfinite(registered) or registered <= upper_s:
                    return 'visual-pair-input-pending'
        return None


def action_key(action):
    return tuple(action.get(key) for key in ("kind", "due_s", "lane", "contact", "note_index"))


class SingleTapEligibility:
    def __init__(self, actions, *, allow_groups=False, collect_fast_pairs=False):
        ordered = sorted(actions, key=lambda row: float(row["due_s"]))
        counts = Counter(float(row["due_s"]) for row in ordered if row["kind"] in JUDGEMENT_KINDS)
        tap_counts = Counter(float(row["due_s"]) for row in ordered if row["kind"] == "tap")
        interference = sorted(float(row["due_s"]) for row in ordered if row["kind"] in {"flick", "up"})
        active = set()
        self._eligible = set()
        pairs = {}
        for row in ordered:
            due, kind = float(row["due_s"]), row["kind"]
            homogeneous = counts[due] == tap_counts[due] if allow_groups else counts[due] == 1
            pair = collect_fast_pairs and counts[due] == tap_counts[due] == 2
            if kind == "tap" and not active and (homogeneous or pair):
                lo, hi = bisect_left(interference, due - .2), bisect_right(interference, due + .2)
                if lo == hi:
                    if homogeneous:
                        self._eligible.add(action_key(row))
                    if pair:
                        pairs.setdefault(due, []).append((row.get("note_index"), row.get("lane")))
            if kind == "down":
                active.add(row.get("contact"))
            elif kind == "up":
                active.discard(row.get("contact"))
            elif kind == "flick" and row.get("contact", -1) >= 0:
                active.discard(row.get("contact"))
            # move 不结束 HOLD/Slide；未闭合 contact 会保守阻断其后的单键资格。
        # 在预武装时固定双押身份，执行时按完整原谱编号配对，拆成两个 commit 不认。
        self.fast_pairs = frozenset(tuple(sorted((left, right)))
            for group in pairs.values() if len(group) == 2
            for (left, a), (right, b) in (group,)
            if type(left) is int and type(right) is int and left != right and a != b)

    def include_original(self, action):
        # 仅身份链接受还原回执后，原谱时间的别名才有机会被命中。
        self._eligible.add(action_key(action))

    def eligible(self, action):
        return action_key(action) in self._eligible


@dataclass(frozen=True, slots=True)
class FeedbackObservationTicket:
    run_id: str
    action_token: int
    chunk_sequence: int
    planned_s: float
    actual_s: float
    clock_uncertainty_ms: float
    judgement_sequence: int
    action_tokens: tuple[int, ...] = ()
    device_actual_s: float | None = None
    device_uncertainty_s: float = JLOG_DEVICE_UNCERTAINTY_S
    execution_engine_s: float | None = None
    execution_engine_uncertainty_ms: float | None = None
    input_clock_context: tuple | None = None
    passive_fast_pair: bool = False
    random_display_clear: bool = False


@dataclass(frozen=True, slots=True)
class RapidCommit:
    """同一实际提交中的判定动作只提供一个时间边界，双押不能算两次。"""
    sequence: int
    token: int
    chunk: int
    planned_s: float
    start_s: float
    received_s: float
    context: tuple
    generation: int
    ordinary: bool = False


@dataclass(frozen=True, slots=True)
class FeedbackObservationState:
    ticket: FeedbackObservationTicket | None = None
    judgement_sequence: int = 0
    last_actual_s: float | None = None
    last_uncertainty_ms: float | None = None
    next_judgement_lower_s: float | None = None
    judgement_history: tuple = ()
    input_start_history: tuple = ()
    input_clock_context: tuple | None = None
    rapid_commit: RapidCommit | None = None


class FeedbackTicketStream:
    STRIDE = 1
    CAPACITY = 256

    def __init__(self, run_id, *, random_great_feedback_guard_enabled=False, fast_pairs=(), rapid_enabled=False):
        if type(random_great_feedback_guard_enabled) is not bool:
            raise ValueError("random_great_feedback_guard_enabled 必须是布尔值")
        self.run_id = run_id
        self.rapid_enabled = rapid_enabled
        self.rapid_start_s = None
        self._rapid_commit = None
        self._rapid_generation = 0
        self._rapid_recent = [None] * 128 if rapid_enabled else ()
        self._random_great_guard_enabled = random_great_feedback_guard_enabled
        self._fast_pairs = frozenset(fast_pairs)
        self._last_intentional_device_us = None
        self._last_device_us = None
        self._guard_clock_error = None
        self._snapshot = FeedbackObservationState()
        self._scheduled = {}
        self._residuals = deque(maxlen=64)
        self._judgement_history = deque(maxlen=64)
        self._input_start_history = deque(maxlen=64)
        self._input_clock_context = None
        self._eligible_count = 0
        self._published_until_s = None
        self._final_published = False
        self.summary = Counter()
        self.events = deque(maxlen=self.CAPACITY)
        self.events_dropped = 0

    def snapshot(self):
        return self._snapshot

    def _record(self, event, **details):
        self.summary[event] += 1
        if len(self.events) == self.CAPACITY:
            self.events_dropped += 1
        self.events.append(dict(event=event, **details))

    def _publish(self, ticket, sequence, actual, uncertainty):
        # 将已发布下一判定的计划时刻向前扩至既有 40ms 残差门限之外，
        # owner 回执尚未到达也不能把后续输入覆盖的截图归给旧票。
        margin = max(.040, max(self._residuals, default=0) + .010)
        margin += uncertainty / 1000 if uncertainty is not None and math.isfinite(uncertainty) else .001
        horizon = float("inf") if self._final_published else self._published_until_s
        next_lower = min(min(self._scheduled.values(), default=float("inf")),
                         horizon if horizon is not None else float("inf")) - margin
        self._snapshot = FeedbackObservationState(ticket, sequence, actual, uncertainty,
            next_lower if math.isfinite(next_lower) else None, tuple(self._judgement_history),
            tuple(self._input_start_history), self._input_clock_context, self._rapid_commit)

    def rapid_issued(self, commit):
        # 比较原对象，禁止重建一个相同编号的旧时钟或随机键回执。
        return (self.rapid_enabled and isinstance(commit, RapidCommit)
                and self._rapid_commit is not None and commit.generation == self._rapid_generation
                and self._rapid_recent[commit.sequence % len(self._rapid_recent)] is commit)

    def rapid_at_capture(self, state, upper_s):
        """截图完成到读图之间可能已有新输入。仅沿同代连续事务回溯，不按回执到达顺序猜测。"""
        current = state.rapid_commit
        if not self.rapid_issued(current) or current.context != state.input_clock_context:
            return None
        cursor = state.judgement_sequence
        for first, last, lower, context in reversed(state.input_start_history):
            if (last != cursor or context != current.context or lower is None
                    or not math.isfinite(lower) or not 0 < first <= last):
                return None
            prior = self._rapid_recent[last % len(self._rapid_recent)]
            if (not self.rapid_issued(prior) or prior.sequence != last
                    or prior.start_s != lower or prior.context != context):
                return None
            if lower <= upper_s:
                return prior
            cursor = first - 1
        return None

    def _publish_rapid(self, rows, sequence, chunk, start, received, executed, uncertainty, context, ticket):
        # 此处只证明有新输入，绝不把长条、双押或密集段冒充孤立单键。
        previous = self._rapid_commit
        self._rapid_commit = None
        if (not isinstance(context, tuple) or not context or context[0] != self.run_id
                or any(type(x) not in (int, float) or not math.isfinite(x)
                       for x in (start, received, executed, uncertainty))
                or not 0 <= uncertainty <= 1 or not 0 <= start <= received
                or start > executed + uncertainty / 1000
                or (self._random_great_guard_enabled and (
                    self._guard_clock_error or not self._random_display_clear(rows)))
                or any(row.get('intentional_random_great') or type(row.get('action_token')) is not int
                       or row['action_token'] <= 0 for row in rows)):
            self._rapid_generation += 1
            return
        if previous is not None and previous.context != context:
            self._rapid_generation += 1
        commit = RapidCommit(sequence, min(row['action_token'] for row in rows), chunk,
            min(float(row['planned_engine_s']) for row in rows), start, received, context, self._rapid_generation,
            ticket is not None and not ticket.passive_fast_pair and len(rows) == 1)
        self._rapid_recent[sequence % len(self._rapid_recent)] = commit
        self._rapid_commit = commit

    def publish_receipts(self, receipts, *, published_until_s=None, final_chunk=False):
        if published_until_s is not None:
            self._published_until_s = published_until_s
            self._final_published = bool(final_chunk)
        for receipt in receipts:
            if receipt.get("action_kind") in JUDGEMENT_KINDS:
                self._scheduled[int(receipt["action_token"])] = float(receipt["planned_engine_s"])
        state = self._snapshot
        self._publish(state.ticket, state.judgement_sequence, state.last_actual_s, state.last_uncertainty_ms)

    def observe_commit(self, receipts, actual_s, chunk_sequence, uncertainty, *, device_actual_s=None, execution_engine_s=None, execution_engine_uncertainty_ms=None, input_start_lower_s=None, input_clock_context=None):
        judgements = [row for row in receipts if row.get("action_kind") in JUDGEMENT_KINDS]
        if not judgements:
            return
        for row in judgements:
            self._scheduled.pop(int(row["action_token"]), None)
            self._residuals.append(abs(actual_s - float(row["planned_engine_s"])))
        state = self._snapshot
        sequence = state.judgement_sequence + len(judgements)
        self._judgement_history.append((state.judgement_sequence + 1, sequence, actual_s, uncertainty))
        # 下界只能由连续事务最早输入及可信映射提供；RX和commit.end均不能替代。
        self._input_start_history.append((state.judgement_sequence + 1, sequence, input_start_lower_s, input_clock_context))
        self._input_clock_context = input_clock_context
        ticket = None
        reason = "non-single-tap"
        guard_reason = self._random_great_guard_reason(judgements, device_actual_s)
        passive_pair = (bool(self._fast_pairs) and len(judgements) == len(receipts) == 2
                        and self._is_fast_pair(judgements))
        if (len(judgements) == len(receipts) and all((passive_pair or row.get("feedback_single_tap"))
                and row.get("action_kind") == "tap" and row.get("command") == "d" for row in judgements)
                and len({float(row["planned_engine_s"]) for row in judgements}) == 1):
            row = judgements[0]
            if guard_reason is not None:
                reason = guard_reason
            elif uncertainty is None or not math.isfinite(uncertainty) or not 0 <= uncertainty <= 1:
                reason = "untrusted-clock"
            else:
                self._eligible_count += 1
                if (self._eligible_count - 1) % self.STRIDE == 0:
                    ticket = FeedbackObservationTicket(self.run_id, int(row["action_token"]), chunk_sequence,
                        float(row["planned_engine_s"]), actual_s, uncertainty, sequence,
                        tuple(int(item["action_token"]) for item in judgements), device_actual_s,
                        execution_engine_s=execution_engine_s,
                        execution_engine_uncertainty_ms=execution_engine_uncertainty_ms,
                        input_clock_context=input_clock_context, passive_fast_pair=passive_pair,
                        random_display_clear=self._random_display_clear(judgements))
                    reason = "passive-pair-created" if passive_pair else "ticket-created"
                else:
                    reason = "stride-skipped"
        if self.rapid_enabled:
            if not state.judgement_sequence:
                self.rapid_start_s = actual_s
            self._publish_rapid(judgements, sequence, chunk_sequence, input_start_lower_s, actual_s,
                                execution_engine_s, execution_engine_uncertainty_ms, input_clock_context, ticket)
        self._record(reason, action_tokens=[int(row["action_token"]) for row in judgements],
                     actual_s=actual_s, judgement_sequence=sequence)
        self._publish(ticket, sequence, actual_s, uncertainty)

    def _is_fast_pair(self, rows):
        left, right = rows
        a, b = left.get("source_note_index"), right.get("source_note_index")
        return (type(a) is int and type(b) is int and (min(a, b), max(a, b)) in self._fast_pairs
                and 0 < left["action_token"] < right["action_token"]
                and not any(row.get("intentional_random_great") for row in rows))

    def _random_display_clear(self, rows):
        # 同色字样可能残留一秒。连续 FAST 补票比普通单键的 300ms 保护更严格。
        return (self._random_great_guard_enabled and self._last_device_us is not None
                and (self._last_intentional_device_us is None
                     or self._last_device_us - self._last_intentional_device_us > 1_000_000)
                and all(row.get("feedback_identity_trusted") is True
                        and row.get("intentional_random_great") is False
                        and type(row.get("source_note_index")) is int
                        and row.get("note_index") == row.get("source_note_index") for row in rows))

    def _random_great_guard_reason(self, judgements, device_actual_s):
        if not self._random_great_guard_enabled:
            return None
        # 只接受连续执行回执的设备时钟。缺失或倒退后停发本流票据，防止跨代拼接。
        if (type(device_actual_s) not in {int, float} or not math.isfinite(device_actual_s)
                or not math.isfinite(device_actual_s * 1e6)):
            self._guard_clock_error = "random-great-feedback-clock-missing"
        elif self._guard_clock_error is None:
            now_us = round(device_actual_s * 1e6)
            if self._last_device_us is not None and now_us < self._last_device_us:
                self._guard_clock_error = "random-great-feedback-clock-backward"
            else:
                self._last_device_us = now_us
                if any(row.get("feedback_identity_trusted") is True
                       and row.get("intentional_random_great") is True
                       and row.get("action_kind") == "tap" and row.get("command") == "d"
                       for row in judgements):
                    self._last_intentional_device_us = now_us
        if self._guard_clock_error is not None:
            return self._guard_clock_error
        # jlog 毫秒字段保留三位小数；按其微秒精度比较，避免大纪元时间的浮点相减误差。
        if (self._last_intentional_device_us is not None
                and self._last_device_us - self._last_intentional_device_us < 300_000):
            return "random-great-feedback-guard"
        return None

    def report(self):
        return dict(stride=self.STRIDE, capacity=self.CAPACITY, summary=dict(self.summary),
                    random_great_feedback_guard=dict(enabled=self._random_great_guard_enabled,
                        window_ms=300, last_intentional_device_us=self._last_intentional_device_us,
                        clock_error=self._guard_clock_error),
                    dropped=self.events_dropped, events=list(self.events), snapshot=asdict(self._snapshot))
