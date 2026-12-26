from pathlib import Path

import cv2
import numpy as np
import pytest

from agent.realtime.native_judgement_grade import calibration_good_visible
from agent.realtime.vision_io import imread_unicode


def _good_frame():
    image = np.zeros((720, 1280, 3), np.uint8)
    for index, centre in enumerate((36, 73, 114, 153)):
        glyph = np.zeros((37, 37), np.uint8)
        cv2.ellipse(glyph, (18, 18), (15, 15), 0, 0, 360, 255, 6)
        if index == 0:
            glyph[8:18, 23:] = 0
            cv2.rectangle(glyph, (18, 18), (32, 23), 255, -1)
            cv2.rectangle(glyph, (27, 19), (32, 29), 255, -1)
        elif index == 3:
            glyph[:, :12] = 0
            cv2.rectangle(glyph, (5, 0), (12, 36), 255, -1)
            cv2.rectangle(glyph, (8, 3), (20, 8), 255, -1)
            cv2.rectangle(glyph, (8, 28), (20, 33), 255, -1)
        if index < 3:
            glyph = cv2.resize(glyph, (33 if index == 0 else 35, 37), interpolation=cv2.INTER_NEAREST)
        left = 546 + centre - glyph.shape[1] // 2
        image[495:532, left:left + glyph.shape[1]][glyph != 0] = (0, 255, 100)
    return image


def test_complete_good_geometry_and_three_holes_are_accepted_without_mutation():
    image = _good_frame()
    before = image.copy()
    assert calibration_good_visible(image) is True
    assert np.array_equal(image, before)


@pytest.mark.parametrize("case", ["green", "blocks", "rings", "notes", "occluded",
    "missing", "filled-hole", "extra-glyph", "mixed", "wrong-last", "off-centre", "dim", "blur"])
def test_green_colour_or_partial_letter_shapes_are_not_good(case):
    image = _good_frame()
    if case == "green":
        image[482:534, 546:734] = (0, 255, 100)
    elif case in ("blocks", "rings", "notes"):
        image[:] = 0
        for centre in (582, 619, 660, 699):
            if case == "blocks":
                cv2.rectangle(image, (centre - 14, 495), (centre + 14, 531), (0, 255, 100), -1)
            else:
                axes = (15, 16) if case == "rings" else (19, 5)
                cv2.ellipse(image, (centre, 513), axes, 0, 0, 360, (0, 255, 100), 6)
    elif case == "occluded":
        image[482:520, 603:636] = 0
    elif case == "missing":
        image[:, 603:636] = 0
    elif case == "filled-hole":
        cv2.rectangle(image, (610, 503), (628, 524), (0, 255, 100), -1)
    elif case == "extra-glyph":
        cv2.rectangle(image, (548, 485), (555, 493), (0, 255, 100), -1)
    elif case == "mixed":
        image[495:532, 603:637] = (255, 0, 255)
    elif case == "wrong-last":
        image[495:532, 681:716] = image[495:532, 602:637]
    elif case == "off-centre":
        image = np.roll(image, 30, axis=1)
    elif case == "dim":
        image = (image * .35).astype(np.uint8)
    else:
        image = cv2.GaussianBlur(image, (21, 21), 5)
    assert calibration_good_visible(image) is False


@pytest.mark.parametrize("image", [None, np.zeros((720, 1280), np.uint8),
    np.zeros((1080, 1920, 3), np.uint8), np.zeros((720, 1280, 4), np.uint8),
    np.zeros((720, 1280, 3), np.float32)])
def test_wrong_resolution_or_frame_type_cannot_prove_good(image):
    assert calibration_good_visible(image) is False


@pytest.mark.parametrize("number,expected", [
    *[(number, True) for number in (30, 31, 32, 33, 34, 36, 38, 41, 48, 52, 53, 77)],
    *[(number, False) for number in (35, 37, 45, 47)],
])
def test_recorded_calibration_grades_when_available(number, expected):
    root = Path(__file__).resolve().parents[1]
    path = root / "debug/recordings/calibration-rehearsal-20261216-223717-772729/opening" / f"frame-{number:03}.png"
    if not path.is_file():
        pytest.skip("现场截图不入库；可移植几何及负例测试另行覆盖")
    assert calibration_good_visible(imread_unicode(path)) is expected
