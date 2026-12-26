"""结算中只读识别标题页，独立装饰与退出正文共同限定页面身份。"""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .vision_io import imread_unicode


@lru_cache(maxsize=1)
def _markers():
    root = Path(__file__).resolve().parents[2] / 'resource' / 'image' / 'result_navigation'
    # 固定窄区域可同时兼容退出弹窗的背景变暗，避免对角色立绘做整屏匹配。
    return tuple((imread_unicode(root / (name + '.png'), cv2.IMREAD_GRAYSCALE), region)
                 for name, region in (
                     ('title_live2d', (1060, 10, 145, 60)),
                     ('title_criware', (1200, 8, 70, 65)),
                     ('title_quit_body', (535, 330, 210, 60))))


def identify_result_title_screen(image):
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.shape != (720, 1280, 3)):
        return None
    scores = []
    for marker, (x, y, w, h) in _markers():
        if marker is None:
            return None
        gray = cv2.cvtColor(image[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
        score = float(cv2.minMaxLoc(cv2.matchTemplate(gray, marker, cv2.TM_CCOEFF_NORMED))[1])
        scores.append(score)
    # 单独的菜单、通用退出按钮和正文不能证明已经离开结算。
    if min(scores[:2]) < .92:
        return None
    return 'title-exit-confirm' if scores[2] >= .93 else 'title-screen'
