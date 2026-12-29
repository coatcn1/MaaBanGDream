"""普通登录恢复的局部证据，不改变结算标题页的强证据门禁。"""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

try:
    from .realtime.vision_io import imread_unicode
except ImportError:
    from realtime.vision_io import imread_unicode


@lru_cache(maxsize=4)
def _template(name):
    root = Path(__file__).resolve().parents[1] / "resource"
    for directory in (root / "image", root / "resource" / "image"):
        path = directory / (name + ".png")
        if path.is_file():
            try:
                marker = imread_unicode(path)
            except (OSError, cv2.error):
                continue
            if marker is not None:
                return marker
    return None


def _valid(image):
    return isinstance(image, np.ndarray) and image.dtype == np.uint8 and image.shape == (720, 1280, 3)


def _match(image, name, region):
    marker = _template(name)
    x, y, w, h = region
    crop = image[y:y+h, x:x+w]
    if marker is None or any(a < b for a, b in zip(crop.shape[:2], marker.shape[:2])):
        return 0., None
    _, score, _, (dx, dy) = cv2.minMaxLoc(cv2.matchTemplate(crop, marker, cv2.TM_CCOEFF_NORMED))
    return score, image[y+dy:y+dy+marker.shape[0], x+dx:x+dx+marker.shape[1]]


def login_title_visible(image):
    if not _valid(image):
        return False
    # 菜单只作独立旁证，不能单独触发登录。文字和菜单均限制在标题实际位置。
    text, _ = _match(image, "login_tap_to_start", (430, 595, 450, 70))
    menu, _ = _match(image, "login_menu_marker", (1170, 610, 105, 105))
    return text >= .90 and menu >= .84


def lobby_entry_usable(image):
    if not _valid(image):
        return False
    score, crop = _match(image, "home_live", (1080, 570, 195, 150))
    if score < .82 or crop is None:
        return False
    marker = _template("home_live")
    # 相关系数对变暗不敏感：另核按钮白色边缘的绝对亮度和粉色区域，排除蒙层与载入淡入。
    white = np.min(marker, axis=2) >= 235
    pink = (marker[:, :, 2].astype(int) - marker[:, :, 1].astype(int) > 80) & (marker[:, :, 2] > 220)
    return bool(np.median(np.min(crop, axis=2)[white]) >= 235
                and np.mean(np.min(crop, axis=2)[white] >= 220) >= .85
                and np.mean(crop[:, :, 2][pink] >= 220) >= .85)
