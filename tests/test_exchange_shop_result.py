"""十连结果页的标签、滚动位置和报价必须能共同证明可以继续。"""
from types import SimpleNamespace

import numpy as np
import pytest

from agent.realtime.exchange_shop import REGIONS, ExchangeReader
from agent.realtime.exchange_shop_result import can_continue_result, result_balance


@pytest.fixture
def result():
    frame = np.full((720, 1280, 3), (244, 250, 255), dtype=np.uint8)
    for y, start, count in ((193, 731, 3), (318, 671, 4), (443, 731, 3)):
        for i in range(count):
            x = start + 119*i
            frame[y:min(y+102, 490), x:x+102] = (60, 190, 145)
    frame[192:450, 1149:1157] = 80
    frame[450:505, 1149:1157] = 210
    frame[593:634, 660:880] = 241
    frame[634:664, 673:872] = 80
    fields = {(736, 598, 114, 32): "10个交换", (796, 635, 81, 31): "100枚",
              (1017, 539, 111, 31): "6070枚"}

    def ocr(image, *, roi):
        return SimpleNamespace(text=fields[roi], confidence=.99)

    reader = ExchangeReader(ocr=ocr)
    for name in ("draw_result_title", "draw_result_close"):
        x, y, w, h = REGIONS[name]
        frame[y:y+h, x:x+w] = reader.templates[name]
    reader.read_currency = False
    return reader, frame, fields


def test_clear_ten_results_allow_offer_and_recheck_balance(result):
    reader, frame, fields = result
    assert can_continue_result(reader, frame)
    assert result_balance(reader, frame) == 6070
    fields[1017, 539, 111, 31] = "5970枚"
    assert result_balance(reader, frame) == 5970
    fields[1017, 539, 111, 31] = "5970"
    with pytest.raises(ValueError):
        result_balance(reader, frame)


@pytest.mark.parametrize("x,y", [(731, 193), (850, 193), (969, 193), (671, 318), (790, 318),
                                  (909, 318), (1028, 318), (731, 443), (850, 443), (969, 443)])
def test_every_special_banner_forces_pool_read(result, x, y):
    reader, frame, _ = result
    frame[y-12:y+12, x-12:x+54] = (121, 66, 255)
    assert not can_continue_result(reader, frame)


@pytest.mark.parametrize("x,y,w,h", [(970, 445, 95, 30), (800, 310, 35, 5), (1149, 192, 8, 35),
                                     (1149, 450, 8, 55), (724, 638, 67, 22), (960, 623, 218, 45)])
def test_incomplete_scrolled_or_obscured_result_falls_back(result, x, y, w, h):
    reader, frame, _ = result
    frame[y:y+h, x:x+w] = 130
    assert not can_continue_result(reader, frame)


@pytest.mark.parametrize("amount,cost", [("1个交换", "100枚"), ("10个交换", "10枚"),
                                         ("10个交换", "1000枚"), ("10个交换", "100")])
def test_changed_result_offer_does_not_authorize_next_draw(result, amount, cost):
    reader, frame, fields = result
    fields[736, 598, 114, 32] = amount
    fields[796, 635, 81, 31] = cost
    assert not can_continue_result(reader, frame)


def test_low_confidence_offer_falls_back(result):
    reader, frame, _ = result
    reader.ocr = lambda image, roi: SimpleNamespace(text="10个交换", confidence=.83)
    assert not can_continue_result(reader, frame)
