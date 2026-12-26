from pathlib import Path

import cv2
import numpy as np
import pytest

from agent.realtime.result_parser import CooperativeResultParser, ResultParser
from agent.realtime.vision_io import imread_unicode


def _gray_digits(*, misplaced=False):
    crop = np.full((32, 56), 255, np.uint8)
    for index, digit in enumerate((0, 1, 6, 2)):
        sample = ResultParser._samples[ResultParser._labels == digit][1]
        ys, xs = np.nonzero(sample)
        glyph = sample[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        width = 7 if digit == 1 else 11
        glyph = cv2.resize(glyph, (width, 20))
        top = 10 if misplaced and index == 1 else 3
        crop[top:top + 20, 2 + index * 14:2 + index * 14 + width] = (255 - glyph * .65).astype(np.uint8)
    # 模拟下方另一行分隔线进入固定 ROI，不应拉伸前两个数字的归一高度。
    crop[29:31, :28] = 180
    return np.repeat(crop[:, :, None], 3, axis=2)


def test_hd_gray_glyphs_ignore_horizontal_separator_and_preserve_one():
    crop = _gray_digits()
    assert ResultParser._read_digits(crop)[0] != 162
    assert ResultParser._read_digits(crop, high_resolution=True)[0] == 162
    candidates = ResultParser._field_candidates(crop, expected_notes=772, high_resolution=True)
    assert any(value == 162 and changes == 0 for value, _cost, changes in candidates)


@pytest.mark.parametrize("crop", [np.full((32, 56, 3), 255, np.uint8), _gray_digits(misplaced=True)])
def test_hd_segmentation_without_four_aligned_glyphs_preserves_legacy_fallback(crop):
    legacy = ResultParser._field_glyphs(crop)
    guarded = ResultParser._field_glyphs(crop, high_resolution=True)
    assert all(np.array_equal(a, b) for a, b in zip(legacy, guarded))


def test_hd_mode_is_explicit_and_inherited_by_cooperative_parser():
    assert ResultParser().high_resolution is False
    assert CooperativeResultParser().high_resolution is False
    assert CooperativeResultParser(high_resolution=True).high_resolution is True
    with pytest.raises(ValueError):
        ResultParser(high_resolution=True).parse(np.full((720, 1280, 3), 255, np.uint8))


@pytest.mark.parametrize("name,expected", [
    ("realtime-result-timeout-20261216-212651-f2bf8515.png", (106, 98, 308, 162, 98, 44, 524)),
    ("realtime-result-20261216-212236-36cff383.png", (137, 69, 167, 269, 130, 26, 479)),
])
def test_hd_saved_normalized_results_when_available(name, expected):
    path = Path(__file__).resolve().parents[1] / "screencap" / name
    if not path.is_file():
        pytest.skip("本地实拍不入库；可移植字形回归另行覆盖")
    image = imread_unicode(path)
    parser = ResultParser(high_resolution=True)
    result = parser.parse(image)
    assert tuple(getattr(result, field) for field in ResultParser.FIELDS) == expected
    assert result.total == 772
    assert parser.resolve_expected_total(image, expected_notes=772, fallback=result) == result
