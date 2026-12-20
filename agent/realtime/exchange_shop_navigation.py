"""交换所非消费导航；仅在已核实页面内纠正设置或加速本笔动画。"""
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .vision_io import imread_unicode

try:
    from ..foreground_guard import require_game_foreground
except ImportError:
    from foreground_guard import require_game_foreground


_ANIMATION_REGIONS = {
    "animation_shop_title": (128, 20, 88, 24),
    "animation_back_disabled": (18, 20, 68, 66),
    "animation_menu_disabled": (1197, 63, 37, 22),
}


def _radio_states(ui):
    ui.stopped()
    image = ui.last_frame
    if (not isinstance(image, np.ndarray) or image.shape != (720, 1280, 3)
            or image.dtype != np.uint8 or not ui.reader.page(image, "settings")):
        raise ValueError("礼物箱设置页布局未确认")
    states = []
    for y in (222, 408):
        selected, empty = [], []
        for x in (205, 327):
            pixels = image[y-6:y+6, x-6:x+6].astype(np.int16)
            b, g, r = (pixels[:, :, channel] for channel in range(3))
            selected.append(float(((r > 220) & (r-g > 100) & (r-b > 70)).mean()) > .8)
            empty.append(float(((pixels.min(axis=2) > 230) & (pixels.max(axis=2)-pixels.min(axis=2) < 15)).mean()) > .8)
        if selected == [False, True] and empty == [True, False]:
            states.append(True)
        elif selected == [True, False] and empty == [False, True]:
            states.append(False)
        else:
            raise ValueError("礼物箱设置单选状态不明确，禁止猜测点击")
    return tuple(states)


def _post_guarded(ui, point, verify, *, input_failure=None):
    ui.stopped()
    require_game_foreground(ui.context.tasker.controller)
    ui.stopped()
    ui.capture_new()
    if not verify():
        return False
    ui.stopped()
    # 前台保护后使用新截图和新控制器代理，避免重连期间换页后盲点。
    try:
        job = ui.context.tasker.controller.post_click(*point)
        job.wait()
        succeeded = bool(job.succeeded)
    except Exception as exc:
        ui.stopped()
        if input_failure is None:
            raise
        input_failure(str(exc))
        return False
    ui.stopped()
    if not succeeded:
        if input_failure is not None:
            input_failure("点击作业失败")
            return False
        raise RuntimeError("交换所非消费导航输入失败")
    return True


def _stable_radio_states(ui, confirmed=(), *, wanted=None, fully_off=False):
    previous = None
    stable = None
    error = "礼物箱设置尚未稳定"
    # 点击星星可能遮住文字或单选框；只等待新帧，不用遮挡帧授权补点。
    for _ in range(16):
        ui.stopped()
        ui.capture_new()
        try:
            states = _radio_states(ui)
            if any(not states[index] for index in confirmed):
                raise ValueError("已确认关闭的设置尚未稳定送达")
            if fully_off and ui.reader.settings(ui.last_frame) != (True, True):
                raise ValueError("已关闭设置的完整模板仍被特效遮挡")
            stable = states if states == previous else None
            previous = states
            if stable is not None and (wanted is None or stable[wanted]):
                return stable
        except ValueError as exc:
            error, previous, stable = str(exc), None, None
        ui.stopped()
        ui.sleep(.1)
    ui.stopped()
    # 只有窗口结束时仍连续明确为原状态才可授权下一次纠正；未知页始终失败关闭。
    if stable is not None:
        return stable
    raise ValueError(f"礼物箱设置稳定读取耗尽：{error}")


def check_settings(ui):
    ui.stopped()
    ui.stage = "settings"
    before = ui.main_ready()
    settings = ui.open_from_main("settings", ui.reader.settings, before, (1068, 127))
    if settings != (True, True):
        states = _stable_radio_states(ui)
        confirmed = {index for index, closed in enumerate(states) if closed}
        for index, y in enumerate((222, 408)):
            if states[index]:
                continue
            # 已关闭行只等待，不重复点；短暂旧帧或特效遮挡均不能授权补点。
            for attempt in range(3):
                def verify():
                    nonlocal states
                    states = _stable_radio_states(ui, confirmed)
                    return not states[index]
                if not _post_guarded(ui, (327, y), verify):
                    if states[index]:
                        confirmed.add(index)
                        break
                    raise RuntimeError("纠正设置前页面或单选状态变化")
                states = _stable_radio_states(ui, confirmed, wanted=index)
                if states[index]:
                    confirmed.add(index)
                    break
            else:
                raise RuntimeError("礼物箱设置未成功关闭，禁止消费")
        settings = _stable_radio_states(ui, confirmed, wanted=1, fully_off=True)
        if settings != (True, True):
            raise RuntimeError("礼物箱设置关闭后复核失败")
        ui.navigation["settings_corrected"] = True
    ui.close_verified("settings", ui.reader.settings, settings, (640, 603), (181, 76, 920, 475))
    if ui.stable("main", ui.reader.main) != before:
        raise RuntimeError("礼物箱设置关闭后主页面发生变化")


@lru_cache(maxsize=1)
def _animation_templates():
    root = Path(__file__).resolve().parents[2]
    templates = {}
    for name in _ANIMATION_REGIONS:
        for base in (root / "resource/image", root / "resource/resource/image"):
            template = imread_unicode(base / "exchange_shop" / f"{name}.png")
            if template is not None:
                templates[name] = template
                break
    return templates


def _animation_frame(ui):
    ui.stopped()
    frame = ui.last_frame
    if not isinstance(frame, np.ndarray) or frame.shape != (720, 1280, 3) or frame.dtype != np.uint8:
        return False
    templates = _animation_templates()
    if len(templates) != len(_ANIMATION_REGIONS):
        return False
    for name, (x, y, w, h) in _ANIMATION_REGIONS.items():
        pixels, template = frame[y:y+h, x:x+w], templates[name]
        if (pixels.shape != template.shape
                or float(np.abs(pixels.astype(np.int16)-template.astype(np.int16)).mean()) > 12
                or float(cv2.matchTemplate(pixels, template, cv2.TM_CCOEFF_NORMED).max()) < .97):
            return False
    # 完整白色弹窗和主页面均不构成动画授权；灰色导航控件只是多个条件之一。
    return not any(ui.reader.page(frame, page) for page in
                   ("main", "settings", "contents", "draw_confirm", "draw_result", "reset_confirm", "reset_done"))


def try_skip_animation(ui):
    ui.stopped()
    operation = getattr(ui, "operation", None)
    if (not operation or operation.get("action") != "draw" or operation.get("phase") != "submitted"
            or operation.get("submit_gesture", {}).get("succeeded") is not True):
        return False
    diagnostic = operation.setdefault("animation_skip", {"attempts": 0})
    now = ui.monotonic()
    if diagnostic.get("degraded") or diagnostic["attempts"] >= 4 or now-diagnostic.get("last_at", float("-inf")) < .45:
        return False
    if not _animation_frame(ui):
        return False
    # 左侧对话框内空白远离礼物、交换、确认、返回和菜单；每次补点重新核图。
    def input_failure(error):
        # 动画加速失败只关闭附加功能，不撤销本笔提交或打断结果等待。
        diagnostic.update(degraded=True, error=error, attempts=diagnostic["attempts"]+1)

    if not _post_guarded(ui, (110, 630), lambda: _animation_frame(ui), input_failure=input_failure):
        return False
    diagnostic.update(attempts=diagnostic["attempts"]+1, last_at=ui.monotonic(), point=[110, 630])
    return True
