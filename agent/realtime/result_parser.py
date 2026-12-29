from __future__ import annotations

from dataclasses import asdict, dataclass
import base64
from itertools import product
import math
import zlib

import cv2
import numpy as np

from .digit_templates import DIGIT_SAMPLES_ZLIB_BASE64
from .result_samples_v2 import (
    RESULT_CROPS_V2_LABELS,
    RESULT_CROPS_V2_ZLIB_BASE64,
)
from .result_samples_v3 import (
    PERFECT_377_CROP_ZLIB_BASE64,
    PERFECT_377_LABELS,
)
from .result_samples_v4 import (
    RESULT_CROPS_V4_LABELS,
    RESULT_CROPS_V4_ZLIB_BASE64,
)
from .result_samples_v5 import (
    RESULT_CROPS_V5_LABELS,
    RESULT_CROPS_V5_ZLIB_BASE64,
)
from .result_samples_v6 import (
    COOPERATIVE_SLOW_67_GLYPH_ZLIB_BASE64,
    PERFECT_877_CROP_ZLIB_BASE64,
    RESULT_CROPS_V6_ZLIB_BASE64,
    RESULT_CROPS_V7_ZLIB_BASE64,
)


@dataclass(frozen=True)
class LiveResult:
    perfect: int
    great: int
    good: int
    bad: int
    miss: int
    fast: int
    slow: int
    confidence: float = 1.0

    @property
    def total(self) -> int:
        return self.perfect + self.great + self.good + self.bad + self.miss

    @property
    def hit_rate(self) -> float:
        return (self.total - self.miss) / self.total if self.total else 0.0

    def to_dict(self) -> dict:
        data = asdict(self)
        data["hit_rate"] = self.hit_rate
        return data


SEGMENTS = {
    0: (1, 1, 1, 0, 1, 1, 1),
    1: (0, 0, 1, 0, 0, 1, 0),
    2: (1, 0, 1, 1, 1, 0, 1),
    3: (1, 0, 1, 1, 0, 1, 1),
    4: (0, 1, 1, 1, 0, 1, 0),
    5: (1, 1, 0, 1, 0, 1, 1),
    6: (1, 1, 0, 1, 1, 1, 1),
    7: (1, 0, 1, 0, 0, 1, 0),
    8: (1, 1, 1, 1, 1, 1, 1),
    9: (1, 1, 1, 1, 0, 1, 1),
}


class ResultParser:
    """Parse the fixed 1280x720 result panel without an external OCR runtime."""

    # A field is the mean of four independently classified digits.  Values below
    # this are genuinely ambiguous in captured samples; 0.30-0.55 is common for
    # correctly read 8/5 glyphs because their antialiasing changes with the card.
    MIN_FIELD_CONFIDENCE = .30
    MAX_EXPECTED_TOTAL_REPAIR_DIGITS = 2
    JUDGEMENT_FIELDS = ("perfect", "great", "good", "bad", "miss")

    # x1, y1, x2, y2. Each field contains four monospaced digital glyphs.
    FIELDS = {
        "perfect": (860, 279, 916, 311),
        "great": (860, 320, 916, 352),
        "good": (860, 362, 916, 394),
        "bad": (860, 402, 916, 434),
        "miss": (860, 439, 916, 471),
        "fast": (1105, 279, 1165, 311),
        "slow": (1105, 320, 1165, 352),
    }
    _raw_samples = np.frombuffer(
        zlib.decompress(base64.b64decode(DIGIT_SAMPLES_ZLIB_BASE64)), dtype=np.uint8
    ).reshape(-1, 641)
    _labels = _raw_samples[:, 0]
    _samples = _raw_samples[:, 1:].reshape(-1, 32, 20)

    def __init__(self, *, high_resolution: bool = False) -> None:
        self.high_resolution = high_resolution

    def parse(self, image: np.ndarray) -> LiveResult:
        if image.shape[:2] != (720, 1280):
            raise ValueError(f"结算截图尺寸必须为1280x720，实际为{image.shape[:2]}")
        values: dict[str, int] = {}
        confidences: list[float] = []
        for name, (x1, y1, x2, y2) in self.FIELDS.items():
            value, confidence = self._read_digits(image[y1:y2, x1:x2], high_resolution=self.high_resolution)
            values[name] = value
            confidences.append(confidence)
        result = LiveResult(**values, confidence=min(confidences))
        self._validate_result(result)
        return result

    def resolve_expected_total(
        self,
        image: np.ndarray,
        *,
        expected_notes: int,
        fallback: LiveResult | None = None,
    ) -> LiveResult:
        """Re-rank ambiguous judgement glyphs against an exact chart total.

        The ordinary classifier remains authoritative when no exact local
        chart exists.  With one, consider only the nearest per-glyph labels,
        change at most two digits, and choose the lowest-distance combination
        whose five judgement fields sum to ``expected_notes``.
        """
        if image.shape[:2] != (720, 1280):
            raise ValueError(f"结算截图尺寸必须为1280x720，实际为{image.shape[:2]}")
        fallback = fallback or self.parse(image)
        expected_notes = int(expected_notes)
        if fallback.total == expected_notes or expected_notes <= 0:
            return fallback

        field_candidates: dict[str, list[tuple[int, float, int]]] = {}
        for name in self.JUDGEMENT_FIELDS:
            x1, y1, x2, y2 = self.FIELDS[name]
            field_candidates[name] = self._field_candidates(
                image[y1:y2, x1:x2],
                expected_notes=expected_notes,
                high_resolution=self.high_resolution,
            )

        # total -> (distance penalty, changed digits, chosen field values)
        states: dict[int, tuple[float, int, dict[str, int]]] = {
            0: (0.0, 0, {}),
        }
        for name in self.JUDGEMENT_FIELDS:
            next_states: dict[int, tuple[float, int, dict[str, int]]] = {}
            for subtotal, (cost, changes, values) in states.items():
                for value, field_cost, field_changes in field_candidates[name]:
                    total = subtotal + value
                    changed = changes + field_changes
                    if (
                        total > expected_notes
                        or changed > self.MAX_EXPECTED_TOTAL_REPAIR_DIGITS
                    ):
                        continue
                    candidate = (
                        cost + field_cost,
                        changed,
                        {**values, name: value},
                    )
                    known = next_states.get(total)
                    if known is None or candidate[:2] < known[:2]:
                        next_states[total] = candidate
            states = next_states
            if not states:
                return fallback

        resolved = states.get(expected_notes)
        if resolved is None:
            return fallback
        values = resolved[2]
        result = LiveResult(
            **values,
            fast=fallback.fast,
            slow=fallback.slow,
            confidence=fallback.confidence,
        )
        self._validate_result(result)
        return result

    @classmethod
    def _field_candidates(
        cls,
        crop: np.ndarray,
        *,
        expected_notes: int,
        high_resolution: bool = False,
    ) -> list[tuple[int, float, int]]:
        cell_options: list[list[tuple[int, float, bool]]] = []
        for normalised in cls._field_glyphs(crop, high_resolution=high_resolution):
            selected, _confidence = cls._classify_glyph(normalised)
            distances = np.mean(
                (
                    cls._samples.astype(np.float32)
                    - normalised.astype(np.float32)
                ) ** 2,
                axis=(1, 2),
            )
            by_label = {
                label: float(np.min(distances[cls._labels == label]))
                for label in range(10)
            }
            ordered = sorted(by_label, key=by_label.get)
            best_distance = by_label[ordered[0]]
            # 候选标签 = 分类结果 + 最近两个 + 距离在最近距离 3.5 倍以内的
            # 所有标签。不同卡面渲染差异很大：实测真值 8 曾排第 6 近
            # （2.94 倍），真值 6 曾排第 5 近（3.03 倍）。阈值过窄会让
            # 按谱面总数修复的路径找不到正确组合，结算读数卡到超时
            # （2026-09-06 611 被读成 311，total 413 对不上 713）。
            labels = [
                label
                for label in ordered
                if (
                    label in {selected, ordered[0], ordered[1]}
                    or by_label[label] <= best_distance * 3.5
                )
            ]
            minimum_cost = min(math.log1p(value) for value in by_label.values())
            cell_options.append([
                (
                    label,
                    math.log1p(by_label[label]) - minimum_cost,
                    label != selected,
                )
                for label in labels
            ])

        candidates: dict[int, tuple[float, int]] = {}
        for cells in product(*cell_options):
            digits = [cell[0] for cell in cells]
            value = int("".join(str(digit) for digit in digits))
            if value > expected_notes:
                continue
            cost = sum(cell[1] for cell in cells)
            changes = sum(cell[2] for cell in cells)
            known = candidates.get(value)
            if known is None or (cost, changes) < known:
                candidates[value] = (cost, changes)
        return [
            (value, cost, changes)
            for value, (cost, changes) in candidates.items()
        ]

    @staticmethod
    def _validate_result(result: LiveResult) -> None:
        if result.total <= 0 or result.confidence < ResultParser.MIN_FIELD_CONFIDENCE:
            raise ValueError(f"结算数字识别置信度不足: {result.confidence:.2f}")
        if result.fast + result.slow > result.total:
            raise ValueError(
                f"结算统计不一致: FAST+SLOW={result.fast + result.slow}, 总音符={result.total}"
            )

    @staticmethod
    def _read_digits(crop: np.ndarray, *, high_resolution: bool = False) -> tuple[int, float]:
        digits: list[str] = []
        confidences: list[float] = []
        for normalised in ResultParser._field_glyphs(crop, high_resolution=high_resolution):
            digit, confidence = ResultParser._classify_glyph(normalised)
            digits.append(str(digit))
            confidences.append(confidence)
        return int("".join(digits)), float(np.mean(confidences))

    @classmethod
    def _field_glyphs(cls, crop: np.ndarray, *, high_resolution: bool = False) -> list[np.ndarray]:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        height, width = gray.shape
        cell_width = width / 4
        # 高清归一后的边缘灰度会连接相邻字或横向分隔线；优先寻找首次完整
        # 分离的四个字形，不让继续加粗后的轮廓把 6 闭合成 8。
        # 既有二值样本没有重采样灰度，继续保留原来的固定分格路径。
        if high_resolution and np.count_nonzero((gray > 0) & (gray < 255)) > gray.size * .1:
            for threshold in range(190, 239):
                binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY_INV)[1]
                _count, labels, stats, _centres = cv2.connectedComponentsWithStats(binary)
                components = sorted(
                    ((label, item) for label, item in enumerate(stats[1:], 1) if item[3] >= height * .375
                     and item[2] >= 4 and item[4] >= 25),
                    key=lambda pair: pair[1][0],
                )
                if len(components) != 4:
                    continue
                boxes = [item for _label, item in components]
                if (max(item[1] for item in boxes) - min(item[1] for item in boxes) > 4
                        or max(item[3] for item in boxes) - min(item[3] for item in boxes) > 4
                        or any(w > cell_width + 2 or h > height - 4
                               or not index * cell_width <= x + w / 2 < (index + 1) * cell_width
                               for index, (x, y, w, h, area) in enumerate(boxes))):
                    continue
                glyphs = []
                for component, (x, y, w, h, area) in components:
                    # 只保留该连通域，区域内其他小碎片不能拉伸归一字形。
                    glyphs.append(cls._normalise_glyph(
                        (labels[y:y + h, x:x + w] == component).astype(np.uint8) * 255))
                if all(cls._classify_glyph(glyph)[1] >= .55 for glyph in glyphs):
                    return glyphs
                # 第一组完整轮廓仍有歧义时，不通过不断加粗来挑选有利答案。
                break
        binary = cv2.threshold(gray, 238, 255, cv2.THRESH_BINARY_INV)[1]
        return [cls._normalise_glyph(binary[:, round(index * cell_width):round((index + 1) * cell_width)])
                for index in range(4)]

    @staticmethod
    def _classify_glyph(normalised: np.ndarray) -> tuple[int, float]:
        distances = np.mean(
            (ResultParser._samples.astype(np.float32) - normalised.astype(np.float32)) ** 2,
            axis=(1, 2),
        )
        best_index = int(np.argmin(distances))
        if float(distances[best_index]) < 1.0:
            return int(ResultParser._labels[best_index]), 1.0

        # One antialiased segment can make a soft ``8`` fractionally nearer
        # to a single ``6`` sample.  A small inverse-distance neighbourhood
        # preserves the consensus of the other real renderings while exact
        # captured samples still take the fast path above.
        nearest = np.argsort(distances)[:5]
        votes: dict[int, float] = {}
        for index in nearest:
            label = int(ResultParser._labels[index])
            votes[label] = votes.get(label, 0.0) + 1.0 / max(
                float(distances[index]), 1.0
            )
        digit = max(votes, key=votes.get)
        if digit == 8 and int(ResultParser._labels[best_index]) == 6:
            # 抗锯齿会把 6 的上方开口挤窄，多个较远的 8 样本可能压过最近的 6。
            # 仅在多个灰度阈值都证明只有下半部闭环时采用 6；真实 8 的上闭环
            # 或不稳定的开口仍交给原投票，避免把柔和的 8 改成 6。
            for threshold in (64, 127, 180):
                _count, _components, stats, centres = cv2.connectedComponentsWithStats(
                    (normalised < threshold).astype(np.uint8),
                )
                holes = [
                    index for index, (x, y, w, h, area) in enumerate(stats[1:], 1)
                    if x > 0 and y > 0 and x + w < normalised.shape[1]
                    and y + h < normalised.shape[0] and area >= 4
                ]
                if len(holes) != 1 or centres[holes[0], 1] < normalised.shape[0] / 2:
                    break
            else:
                digit = 6
        confidence = votes[digit] / sum(votes.values())
        return digit, float(confidence)

    @staticmethod
    def _normalise_glyph(glyph: np.ndarray) -> np.ndarray:
        ys, xs = np.nonzero(glyph)
        if len(xs):
            glyph = glyph[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        output = np.zeros((32, 20), dtype=np.uint8)
        scale = min(18 / glyph.shape[1], 30 / glyph.shape[0])
        resized = cv2.resize(
            glyph,
            (max(1, round(glyph.shape[1] * scale)), max(1, round(glyph.shape[0] * scale))),
        )
        y = (32 - resized.shape[0]) // 2
        x = (20 - resized.shape[1]) // 2
        output[y:y + resized.shape[0], x:x + resized.shape[1]] = resized
        return output.astype(np.float32)

    @staticmethod
    def _segment_scores(glyph: np.ndarray) -> np.ndarray:
        regions = (
            glyph[1:5, 5:15],    # top
            glyph[6:14, 1:5],    # upper left
            glyph[6:14, 15:19],  # upper right
            glyph[14:18, 5:15],  # middle
            glyph[19:27, 1:5],   # lower left
            glyph[19:27, 15:19], # lower right
            glyph[27:31, 5:15],  # bottom
        )
        return np.asarray([np.count_nonzero(region) / region.size for region in regions])


# 协力结算面板复用同一数字分类器，位置使用 PR #68 提供的布局偏移。
COOPERATIVE_PANEL_DX = -18
COOPERATIVE_PANEL_DY = 29


class CooperativeResultParser(ResultParser):
    """读取协力结算页偏移后的判定数字区域。"""

    FIELDS = {
        name: (
            x1 + COOPERATIVE_PANEL_DX, y1 + COOPERATIVE_PANEL_DY,
            x2 + COOPERATIVE_PANEL_DX, y2 + COOPERATIVE_PANEL_DY,
        )
        for name, (x1, y1, x2, y2) in ResultParser.FIELDS.items()
    }


def _install_result_samples_v2() -> None:
    """Add the current game's thin-digit rendering to the nearest-neighbour set."""
    crops = np.frombuffer(
        zlib.decompress(base64.b64decode(RESULT_CROPS_V2_ZLIB_BASE64)), dtype=np.uint8
    ).reshape(7, 32, 60)
    samples: list[np.ndarray] = []
    labels: list[int] = []
    for crop, field, field_labels in zip(
        crops, ResultParser.FIELDS.values(), RESULT_CROPS_V2_LABELS
    ):
        width = field[2] - field[0]
        binary = crop[:, :width]
        for index, label in enumerate(field_labels):
            left = round(index * width / 4)
            right = round((index + 1) * width / 4)
            samples.append(ResultParser._normalise_glyph(binary[:, left:right]))
            labels.append(label)
    ResultParser._samples = np.concatenate(
        (ResultParser._samples, np.asarray(samples, dtype=np.float32)), axis=0
    )
    ResultParser._labels = np.concatenate(
        (ResultParser._labels, np.asarray(labels, dtype=np.uint8)), axis=0
    )


_install_result_samples_v2()


def _install_result_samples_v3() -> None:
    crop = np.frombuffer(
        zlib.decompress(base64.b64decode(PERFECT_377_CROP_ZLIB_BASE64)),
        dtype=np.uint8,
    ).reshape(32, 56)
    samples: list[np.ndarray] = []
    for index in range(4):
        left = round(index * crop.shape[1] / 4)
        right = round((index + 1) * crop.shape[1] / 4)
        samples.append(ResultParser._normalise_glyph(crop[:, left:right]))
    ResultParser._samples = np.concatenate(
        (ResultParser._samples, np.asarray(samples, dtype=np.float32)), axis=0
    )
    ResultParser._labels = np.concatenate(
        (ResultParser._labels, np.asarray(PERFECT_377_LABELS, dtype=np.uint8)),
        axis=0,
    )


_install_result_samples_v3()


def _install_result_samples_v4() -> None:
    crops = np.frombuffer(
        zlib.decompress(base64.b64decode(RESULT_CROPS_V4_ZLIB_BASE64)),
        dtype=np.uint8,
    ).reshape(7, 32, 60)
    samples: list[np.ndarray] = []
    labels: list[int] = []
    for crop, field, field_labels in zip(
        crops, ResultParser.FIELDS.values(), RESULT_CROPS_V4_LABELS
    ):
        width = field[2] - field[0]
        for index, label in enumerate(field_labels):
            left = round(index * width / 4)
            right = round((index + 1) * width / 4)
            samples.append(ResultParser._normalise_glyph(crop[:, left:right]))
            labels.append(label)
    ResultParser._samples = np.concatenate(
        (ResultParser._samples, np.asarray(samples, dtype=np.float32)), axis=0
    )
    ResultParser._labels = np.concatenate(
        (ResultParser._labels, np.asarray(labels, dtype=np.uint8)), axis=0
    )


_install_result_samples_v4()


def _install_result_samples_v5() -> None:
    crops = np.frombuffer(
        zlib.decompress(base64.b64decode(RESULT_CROPS_V5_ZLIB_BASE64)),
        dtype=np.uint8,
    ).reshape(7, 32, 60)
    samples: list[np.ndarray] = []
    labels: list[int] = []
    for crop, field, field_labels in zip(
        crops, ResultParser.FIELDS.values(), RESULT_CROPS_V5_LABELS
    ):
        width = field[2] - field[0]
        for index, label in enumerate(field_labels):
            left = round(index * width / 4)
            right = round((index + 1) * width / 4)
            samples.append(ResultParser._normalise_glyph(crop[:, left:right]))
            labels.append(label)
    ResultParser._samples = np.concatenate(
        (ResultParser._samples, np.asarray(samples, dtype=np.float32)), axis=0
    )
    ResultParser._labels = np.concatenate(
        (ResultParser._labels, np.asarray(labels, dtype=np.uint8)), axis=0
    )


_install_result_samples_v5()


def _install_result_samples_v6() -> None:
    # Only add glyphs that the preceding sample set actually misclassified.
    # Installing every zero and already-correct digit from each screenshot
    # gives nearest-neighbour classification too many near-duplicates and can
    # make an older soft ``8`` look more like a newly captured ``6``.
    for payload, sample_cells in (
        (RESULT_CROPS_V6_ZLIB_BASE64, ((0, 1, 5), (4, 2, 4), (5, 2, 6))),
        (RESULT_CROPS_V7_ZLIB_BASE64, ((0, 1, 5), (0, 2, 6))),
    ):
        crops = np.frombuffer(
            zlib.decompress(base64.b64decode(payload)), dtype=np.uint8,
        ).reshape(7, 32, 60)
        samples: list[np.ndarray] = []
        labels: list[int] = []
        fields = tuple(ResultParser.FIELDS.values())
        for field_index, digit_index, label in sample_cells:
            crop = crops[field_index]
            field = fields[field_index]
            width = field[2] - field[0]
            left = round(digit_index * width / 4)
            right = round((digit_index + 1) * width / 4)
            samples.append(ResultParser._normalise_glyph(crop[:, left:right]))
            labels.append(label)
        ResultParser._samples = np.concatenate(
            (ResultParser._samples, np.asarray(samples, dtype=np.float32)), axis=0
        )
        ResultParser._labels = np.concatenate(
            (ResultParser._labels, np.asarray(labels, dtype=np.uint8)), axis=0
        )
    # 只追加现场误读的 8；其余已正确识别的前导零和 7 不重复加入邻域投票。
    crop = np.frombuffer(zlib.decompress(base64.b64decode(PERFECT_877_CROP_ZLIB_BASE64)),
                         dtype=np.uint8).reshape(32, 56)
    sample = ResultParser._normalise_glyph(crop[:, 14:28])
    ResultParser._samples = np.concatenate((ResultParser._samples, sample[None]), axis=0)
    ResultParser._labels = np.concatenate((ResultParser._labels, np.asarray([8], dtype=np.uint8)), axis=0)

    # 现场 6 的闭合边缘接近 8，使用已确认字形避免总数约束漏掉 SLOW。
    sample = np.frombuffer(
        zlib.decompress(base64.b64decode(COOPERATIVE_SLOW_67_GLYPH_ZLIB_BASE64)),
        dtype=np.uint8,
    ).reshape(32, 20).astype(np.float32)
    ResultParser._samples = np.concatenate((ResultParser._samples, sample[None]), axis=0)
    ResultParser._labels = np.concatenate((ResultParser._labels, np.asarray([6], dtype=np.uint8)), axis=0)


_install_result_samples_v6()


def adjusted_timing_offset(current: int, result: LiveResult) -> int:
    feedback = result.fast + result.slow
    error = result.slow - result.fast
    threshold = max(2, round(feedback * .10))
    if feedback == 0 or abs(error) <= threshold:
        return int(current)
    # 写回步长随反馈占比自适应：反馈只占全曲极小比例时，偏差通常在
    # 判定窗边缘的一帧以内，小步长即可。几乎整局都落在同一侧时（例如
    # 2026-09-04 校准排练 slow=506/fast=51），必须用大步长在正式验证前
    # 一次追平 30~50ms 的会话延迟，否则正式验证会带着旧偏移直接死亡。
    # 逐步回落到小步长，避免在判定窗两侧来回过冲。
    total = max(
        1,
        result.perfect
        + result.great
        + result.good
        + result.bad
        + result.miss,
    )
    ratio = feedback / total
    if ratio >= 0.6:
        step = 48
    elif ratio >= 0.35:
        step = 24
    elif ratio >= 0.02:
        step = 12
    else:
        step = 3
    delta = round(step * error / feedback)
    delta = max(-step, min(step, delta or (1 if error > 0 else -1)))
    return max(-250, min(250, int(current) + delta))
