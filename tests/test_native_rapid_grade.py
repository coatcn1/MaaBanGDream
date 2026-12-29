import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from agent.realtime.native_judgement_grade import (
    ASSETS,
    rapid_judgement_grade,
    rapid_timing_direction_visible,
)
from agent.realtime.timing_feedback import TimingFeedback
from agent.realtime.vision_io import imread_unicode


def _direction(image, kind=TimingFeedback.FAST, word=None):
    colour = (255, 160, 25) if kind is TimingFeedback.FAST else (10, 140, 255)
    cv2.rectangle(image, (588, 533), (696, 552), colour, -1)
    cv2.circle(image, (588, 542), 10, colour, -1)
    cv2.circle(image, (696, 542), 10, colour, -1)
    word = word or kind.value.upper()
    scale = .70 if kind is TimingFeedback.FAST else .65
    (width, height), _ = cv2.getTextSize(word, cv2.FONT_HERSHEY_DUPLEX, scale, 2)
    cv2.putText(image, word, (642 - width // 2, 542 + height // 2),
                cv2.FONT_HERSHEY_DUPLEX, scale, (255, 255, 255), 2)
    return image


def _good_frame(kind=TimingFeedback.FAST):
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
    return _direction(image, kind)


def _bad_frame(kind=TimingFeedback.FAST):
    image = np.zeros((720, 1280, 3), np.uint8)
    for index, centre in enumerate((601, 640, 680)):
        glyph = np.zeros((39, 37), np.uint8)
        if index == 0:
            cv2.ellipse(glyph, (17, 10), (13, 8), 0, 0, 360, 255, 6)
            cv2.ellipse(glyph, (17, 28), (13, 8), 0, 0, 360, 255, 6)
            cv2.rectangle(glyph, (3, 0), (10, 38), 255, -1)
        elif index == 1:
            cv2.polylines(glyph, [np.array([[3, 36], [18, 3], [33, 36]])], False, 255, 6)
            cv2.line(glyph, (9, 25), (27, 25), 255, 6)
        else:
            cv2.ellipse(glyph, (17, 19), (14, 16), 0, 0, 360, 255, 6)
            glyph[:, :10] = 0
            cv2.rectangle(glyph, (3, 0), (10, 38), 255, -1)
            cv2.rectangle(glyph, (7, 0), (18, 6), 255, -1)
            cv2.rectangle(glyph, (7, 32), (18, 38), 255, -1)
        image[491:530, centre - 18:centre + 19][glyph != 0] = (255, 80, 0)
    return _direction(image, kind)


@pytest.mark.parametrize('kind', list(TimingFeedback))
@pytest.mark.parametrize('factory, expected', [(_good_frame, 'GOOD'), (_bad_frame, 'BAD')])
def test_complete_shapes_and_direction_without_mutation(factory, expected, kind):
    image = factory(kind)
    original = image.copy()
    assert rapid_timing_direction_visible(image, kind)
    assert rapid_judgement_grade(image, kind) == expected
    other = TimingFeedback.SLOW if kind is TimingFeedback.FAST else TimingFeedback.FAST
    assert rapid_judgement_grade(image, other) is None
    assert np.array_equal(image, original)


@pytest.mark.parametrize('case', ['blank', 'block', 'pill', 'wrong-word', 'missing-letter',
    'off-centre', 'notes', 'missing-grade', 'rings', 'wrong-bad', 'occluded'])
def test_colours_and_incomplete_shapes_cannot_authorize_grade(case):
    image = _good_frame()
    if case == 'blank':
        image[532:] = 0
    elif case == 'block':
        image[532:557, 575:710] = (255, 160, 25)
    elif case == 'pill':
        image[532:] = 0
        _direction(image, word='    ')
    elif case == 'wrong-word':
        image[532:] = 0
        _direction(image, word='FFFF')
    elif case == 'missing-letter':
        image[533:554, 653:666] = (255, 160, 25)
    elif case == 'off-centre':
        image[532:] = np.roll(image[532:], 25, axis=1)
    elif case == 'notes':
        image[532:] = 0
        cv2.ellipse(image, (640, 544), (65, 9), 0, 0, 360, (255, 160, 25), 4)
    elif case == 'missing-grade':
        image[482:533] = 0
    elif case == 'rings':
        image[482:533] = 0
        for x in (582, 619, 660, 699):
            cv2.ellipse(image, (x, 513), (15, 16), 0, 0, 360, (0, 255, 100), 6)
    elif case == 'wrong-bad':
        image = _bad_frame()
        image[491:530, 583:620] = image[491:530, 662:699]
    else:
        image[482:517, 601:636] = 0
    assert rapid_judgement_grade(image, TimingFeedback.FAST) is None


@pytest.mark.parametrize('image', [None, np.zeros((720, 1280), np.uint8),
    np.zeros((42, 140, 3), np.uint8), np.zeros((1080, 1920, 3), np.uint8),
    np.zeros((720, 1280, 4), np.uint8), np.zeros((720, 1280, 3), np.float32)])
def test_partial_or_wrong_format_is_not_a_full_judgement(image):
    assert rapid_judgement_grade(image, TimingFeedback.FAST) is None


def test_unknown_direction_is_not_evidence():
    assert rapid_judgement_grade(_good_frame(), None) is None
    assert rapid_judgement_grade(_good_frame(), 'fast') is None


@pytest.mark.parametrize('case', ['edge-connected', 'bottom-cropped'])
def test_complete_fast_letters_survive_damage_outside_letters(case):
    image = _good_frame()
    if case == 'edge-connected':
        cv2.rectangle(image, (689, 532), (720, 558), (255, 160, 25), -1)
    else:
        image[554:] = 0
    assert rapid_timing_direction_visible(image, TimingFeedback.FAST)
    assert rapid_judgement_grade(image, TimingFeedback.FAST) == 'GOOD'
    image[533:554, 650:666] = (255, 160, 25)
    assert not rapid_timing_direction_visible(image, TimingFeedback.FAST)


@pytest.mark.parametrize('kind', list(TimingFeedback))
@pytest.mark.parametrize('scale', [.60, .725])
@pytest.mark.parametrize('grade,expected', [('GREAT', 'GREAT'), ('PERFECT', None)])
def test_existing_sprites_need_complete_great_with_direction(kind, scale, grade, expected):
    sprite = imread_unicode(ASSETS / f'judge_{grade.lower()}.png', cv2.IMREAD_UNCHANGED)
    sprite = cv2.resize(sprite, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    height, width = sprite.shape[:2]
    image = np.zeros((720, 1280, 3), np.uint8)
    x, y = round(640 - width / 2), round(514 - height / 2)
    alpha = sprite[:, :, 3:4].astype(np.float32) / 255
    image[y:y + height, x:x + width] = (sprite[:, :, :3] * alpha).astype(np.uint8)
    _direction(image, kind)
    assert rapid_judgement_grade(image, kind) == expected
    if grade == 'GREAT':
        image[482:533, x:x + width // 3] = 0
        assert rapid_judgement_grade(image, kind) is None


@pytest.fixture(scope='module')
def recorded_grade_events():
    # 实拍帧不随源码分发。指定本机样本后，缺帧或重复帧都应让验证失败。
    directory = os.environ.get('MAABANGDREAM_RAPID_GRADE_EVENTS')
    if not directory:
        pytest.skip('未指定快速判定的实拍样本目录，合成形状及负例另行覆盖')
    return Path(directory)


def _recorded_frame(directory, number):
    matches = list(directory.glob(f'event-{number:04}-*.png'))
    assert len(matches) == 1, f'判定样本 {number} 须有且只有一帧'
    return imread_unicode(matches[0])


@pytest.mark.parametrize('number, expected', [
    (41, None), (42, 'GOOD'), (43, 'GOOD'), (44, 'GOOD'), (45, 'GOOD'),
    (46, None), (47, None), (48, 'GOOD'), (49, 'GREAT'), (50, 'GOOD'),
    (51, 'GREAT'), (52, 'GREAT'), (53, None), (54, 'GOOD'), (55, 'GREAT'), (56, 'GREAT'),
    *[(i, None) for i in range(57, 64)],
])
def test_recorded_full_and_partial_frames_when_available(recorded_grade_events, number, expected):
    image = _recorded_frame(recorded_grade_events, number)
    assert rapid_judgement_grade(image, TimingFeedback.FAST) == expected
    assert rapid_judgement_grade(image, TimingFeedback.SLOW) is None


@pytest.mark.parametrize('number', range(57, 64))
def test_recorded_partial_good_bad_proves_only_direction_when_available(recorded_grade_events, number):
    crop = _recorded_frame(recorded_grade_events, number)
    assert crop.shape == (42, 140, 3)
    image = np.zeros((720, 1280, 3), np.uint8)
    # 原截图记录的是检测 ROI；只复原它的位置，不补造缺失的上半字形。
    image[514:556, 570:710] = crop
    assert rapid_timing_direction_visible(image, TimingFeedback.FAST)
    assert not rapid_timing_direction_visible(image, TimingFeedback.SLOW)
    assert rapid_judgement_grade(image, TimingFeedback.FAST) is None
