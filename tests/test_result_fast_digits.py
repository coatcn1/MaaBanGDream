import os
from pathlib import Path

import numpy as np
import pytest

from agent.realtime.result_parser import CooperativeResultParser, ResultParser
from agent.realtime.vision_io import imread_unicode


def _loop_glyph(*, upper_loop: bool) -> np.ndarray:
    glyph = np.zeros((32, 20), dtype=np.float32)
    glyph[2:5, 4:16] = 255
    glyph[3:29, 2:5] = 255
    glyph[14:17, 4:16] = 255
    glyph[27:30, 4:16] = 255
    glyph[15:29, 15:18] = 255
    if upper_loop:
        glyph[3:16, 15:18] = 255
    return glyph


@pytest.mark.parametrize("upper_loop,expected", [(False, 6), (True, 8)])
def test_six_eight_neighbour_vote_requires_stable_lower_loop(monkeypatch, upper_loop, expected):
    glyph = _loop_glyph(upper_loop=upper_loop)
    # 最近的 6 仍会被四个稍远的 8 压过；回归应依据开口区分，而非直接选最近样本。
    monkeypatch.setattr(ResultParser, "_samples", np.stack([
        glyph * scale for scale in (.96, .94, .93, .92, .91)
    ]))
    monkeypatch.setattr(ResultParser, "_labels", np.asarray([6, 8, 8, 8, 8]))

    digit, confidence = ResultParser._classify_glyph(glyph)

    assert digit == expected
    if expected == 6:
        assert 0 < confidence < .5


def test_unstable_upper_opening_preserves_eight_vote(monkeypatch):
    glyph = _loop_glyph(upper_loop=True)
    glyph[8:11, 15:18] = 100
    monkeypatch.setattr(ResultParser, "_samples", np.stack([
        glyph * scale for scale in (.96, .94, .93, .92, .91)
    ]))
    monkeypatch.setattr(ResultParser, "_labels", np.asarray([6, 8, 8, 8, 8]))

    assert ResultParser._classify_glyph(glyph)[0] == 8


_CAPTURE_RESULTS = (
    ("sample-01", "006", (626, 87, 0, 0, 0, 87, 0)),
    ("sample-02", "005", (554, 6, 0, 0, 0, 4, 2)),
    ("sample-03", "005", (493, 68, 0, 0, 0, 68, 0)),
    ("sample-04", "005", (548, 12, 0, 0, 0, 12, 0)),
    ("sample-05", "005", (441, 42, 0, 0, 0, 42, 0)),
    ("sample-06", "005", (542, 18, 0, 0, 0, 18, 0)),
    ("sample-07", "005", (762, 10, 0, 0, 0, 9, 1)),
    ("sample-08", "005", (539, 22, 0, 0, 0, 22, 0)),
)


def _capture(run_suffix: str, checkpoint: str) -> np.ndarray:
    directory = os.environ.get("MAABANGDREAM_RESULT_SAMPLES")
    if not directory:
        pytest.skip("未指定实拍结算样本目录，字形测试另行覆盖")
    path = Path(directory) / f"{run_suffix}-{checkpoint}.png"
    assert path.is_file(), path
    return imread_unicode(path)


@pytest.mark.parametrize("run_suffix,checkpoint,expected", _CAPTURE_RESULTS)
def test_saved_cooperative_results_preserve_all_fields(run_suffix, checkpoint, expected):
    image = _capture(run_suffix, checkpoint)
    parser = CooperativeResultParser()

    raw = parser.parse(image)
    result = parser.resolve_expected_total(image, expected_notes=sum(expected[:5]), fallback=raw)

    assert tuple(getattr(result, field) for field in parser.FIELDS) == expected
    if run_suffix == "sample-03":
        assert raw.fast == 68


@pytest.mark.parametrize("high_resolution", [False, True])
def test_real_eight_glyphs_still_read_eighty_eight(high_resolution):
    image = _capture("sample-03", "005")
    x1, y1, x2, y2 = CooperativeResultParser.FIELDS["fast"]
    crop = image[y1:y2, x1:x2].copy()
    # 复用同一实拍中的真实 8，验证修正不依赖 GREAT 或总音符数。
    crop[:, 30:45] = crop[:, 45:60]

    assert ResultParser._read_digits(crop, high_resolution=high_resolution)[0] == 88
