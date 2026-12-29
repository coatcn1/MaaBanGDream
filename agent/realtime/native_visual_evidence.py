"""只传递同一开场基准下的三帧测量值，不产生输入或独立相位请求。"""

from dataclasses import dataclass
from math import isfinite
from statistics import median


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


@dataclass(frozen=True, slots=True)
class VisualEvidence:
    run_id: str
    epoch: int
    frame_sequences: tuple[int, int, int]
    times_s: tuple[float, float, float]
    lags_ms: tuple[float, float, float]
    intervals_ms: tuple[tuple[float, float], ...]

    @property
    def end_s(self):
        return self.times_s[-1]

    @property
    def lag_ms(self):
        return median(self.lags_ms)

    @property
    def bounds_ms(self):
        # 中位数对各坐标单调，逐端点取中位保留共同基准的不确定性。
        return tuple(median(values) for values in zip(*self.intervals_ms))

    def supports(self, *, run_id, direction, now, first_vote_s):
        return self._supports_window(run_id, direction, now, first_vote_s, 20.)

    def supports_dense_finish(self, *, run_id, now, first_vote_s, second_vote_s):
        """视觉只补强两键组的第三票资格，不替代判定票或产生相位请求。"""
        if (not _finite(second_vote_s) or not _finite(first_vote_s) or not _finite(now)
                or not self._supports_window(run_id, 'fast', now, first_vote_s, 25., dense_finish=True)):
            return False
        return (first_vote_s < second_vote_s <= self.end_s
            and now - first_vote_s <= 10. and now - second_vote_s <= 4.)

    def _supports_window(self, run_id, direction, now, first_vote_s, spread_ms, *, dense_finish=False):
        if (not isinstance(self.run_id, str) or not self.run_id or self.run_id != run_id
                or type(self.epoch) is not int or self.epoch < 0
                or direction not in ('fast', 'slow') or not _finite(now) or not _finite(first_vote_s)):
            return False
        if not all(type(v) is tuple and len(v) == 3 for v in (
                self.frame_sequences, self.times_s, self.lags_ms, self.intervals_ms)):
            return False
        if (not all(type(v) is int and v >= 0 for v in self.frame_sequences)
                or not self.frame_sequences[0] < self.frame_sequences[1] < self.frame_sequences[2]
                or not all(map(_finite, self.times_s + self.lags_ms))):
            return False
        if (not 0 <= first_vote_s <= self.end_s <= now <= self.end_s + 1.5
                or not 1 <= self.end_s - self.times_s[0] <= 5
                or any(not .2 <= b - a <= 2.5 for a, b in zip(self.times_s, self.times_s[1:]))):
            return False
        sign = 1 if direction == 'fast' else -1
        for lag, interval in zip(self.lags_ms, self.intervals_ms):
            if (type(interval) is not tuple or len(interval) != 2 or not all(map(_finite, interval))
                    or not interval[0] <= lag <= interval[1] or sign * lag < 12):
                return False
        if max(self.lags_ms) - min(self.lags_ms) > spread_ms or sign * self.lag_ms < 20:
            return False
        low, high = self.bounds_ms
        if dense_finish:
            if self.intervals_ms[-1][0] <= 0:
                return False
            # 原强证据照常通过；只有此补票入口接受仍在稳定增大的跨零早期窗口。
            return ((low > 0 and max(self.lags_ms) - min(self.lags_ms) <= 20.)
                or (self.times_s[0] > first_vote_s
                    and self.lags_ms[0] <= self.lags_ms[1] <= self.lags_ms[2]
                    and self.lags_ms[-1] >= 30.))
        return low > 0 if sign > 0 else high < 0

    def supports_followup(self, *, run_id, direction, now, first_vote_s, second_vote_s,
                          cumulative_ms, effect_s):
        """两个生效后的新判定共同佐证，开场相对量只扣一次已生效相位。"""
        if (not self._supports_window(run_id, direction, now, first_vote_s, 30.)
                or not all(map(_finite, (cumulative_ms, effect_s, second_vote_s)))
                or not effect_s + .080 < first_vote_s < second_vote_s <= self.end_s
                or self.times_s[0] < first_vote_s or now - first_vote_s > 10.
                or now - second_vote_s > 4.):
            return False
        sign = 1 if direction == 'fast' else -1
        applied = sign * cumulative_ms
        residuals = tuple(sign * lag - applied for lag in self.lags_ms)
        # 仅持续同向增大的偏移可扩展散布范围。回落或区间仍跨过已补偿位置时继续等普通票。
        if max(residuals) - min(residuals) > 20 and not residuals[0] <= residuals[1] <= residuals[2]:
            return False
        return (30. <= applied <= 45. and min(residuals) >= 20. and median(residuals) >= 40.
            and min(sign * v for v in self.bounds_ms) - applied >= 10.)

    def supports_severe(self, *, run_id, direction, now, first_vote_s, cumulative_ms=0., effect_s=None):
        """视觉始终相对开场，后续只能对已生效调整之外的剩余偏移作判断。"""
        if (not self.supports(run_id=run_id, direction=direction, now=now, first_vote_s=first_vote_s)
                or now - first_vote_s > 10. or not _finite(cumulative_ms)):
            return False
        sign = 1 if direction == 'fast' else -1
        applied = sign * cumulative_ms
        if applied == 0:
            if effect_s is not None:
                return False
            threshold, floor = 60., 40.
        elif applied == 45.:
            # 截图在接收前最多有 80ms 图龄，整个窗口必须来自生效后的新帧。
            if (not _finite(effect_s) or first_vote_s <= effect_s
                    or self.times_s[0] <= effect_s + .080):
                return False
            threshold, floor = 40., 20.
        else:
            return False
        # 任意一帧的置信区间靠近零点都不允许单票恢复。
        return all(sign * lag - applied > threshold
                   and min(sign * lo, sign * hi) - applied >= floor
                   for lag, (lo, hi) in zip(self.lags_ms, self.intervals_ms))
