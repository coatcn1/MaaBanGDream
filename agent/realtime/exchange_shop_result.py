"""只在十个奖品的特别标签位置都清晰可见时允许结果页连抽。"""
import re

import numpy as np


# 十连按 3、4、3 排列。第三行图标只露出上半部，标签在图标左上方。
_ROWS = ((193, (731, 850, 969)), (318, (671, 790, 909, 1028)), (443, (731, 850, 969)))


def _near(pixels, color, tolerance):
    return np.mean(np.max(np.abs(pixels.astype(np.int16) - color), axis=2) <= tolerance) >= .97


def _clear_grid(image):
    # 滑块必须在十连列表的顶端。滑动后即使仍看得到十个图标，也可能已遮住第一行标签。
    if not (_near(image[196:447, 1151:1155], 80, 12)
            and _near(image[454:502, 1151:1155], 210, 12)):
        return False
    for y, columns in _ROWS:
        for x in columns:
            # 逐格同时确认彩色奖品上沿和标签处的原始浅色底。未知遮挡与红色标签一样退回主页面。
            if np.mean(np.ptp(image[y+4:y+10, x+5:x+95], axis=2) > 35) < .90:
                return False
            if not _near(image[y-9:y-2, x-6:x+47], (244, 250, 255), 15):
                return False
    return True


def can_continue_result(reader, image):
    reader.stopped()
    if (not isinstance(image, np.ndarray) or image.shape != (720, 1280, 3)
            or image.dtype != np.uint8 or not reader.page(image, "draw_result")
            or not _clear_grid(image)):
        return False
    # 灰色报价条和按钮底色共同排除弹窗遮罩、按钮按压态和未加载完成的页面。
    if not (_near(image[601:625, 668:693], 241, 12)
            and _near(image[638:660, 724:791], 80, 12)):
        return False
    try:
        return (reader.text(image, "continue_amount", (736, 598, 114, 32)) == "10个交换"
                and reader.text(image, "continue_cost", (796, 635, 81, 31)) == "100枚")
    except ValueError:
        return False
    finally:
        reader.stopped()


def result_balance(reader, image):
    # 即使普通执行按用户预算跳过余额，连抽也要从每张结果图实读，不能复用上次金额。
    if not reader.page(image, "draw_result"):
        raise ValueError("连抽余额需要已确认的结果页")
    text = reader.text(image, "result_currency", (1017, 539, 111, 31))
    match = re.fullmatch(r"([0-9]{1,9})枚", text)
    if not match:
        raise ValueError("连抽结果余额不完整")
    return int(match[1])
