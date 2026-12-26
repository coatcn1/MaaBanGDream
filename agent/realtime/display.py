"""区分 Maa 的识别坐标、Android 显示尺寸与 Native 触摸面。"""

from __future__ import annotations

import re
from dataclasses import dataclass


LOGICAL_SIZE = (1280, 720)


def device_resolution(controller, options: dict) -> tuple[int, int]:
    # 离线帧源没有控制器元数据。真实 Maa 控制器读不到尺寸时会返回 (0, 0)。
    fallback = None if options.get("high_resolution_enabled") else LOGICAL_SIZE
    raw = getattr(controller, "resolution", fallback)
    if not isinstance(raw, (tuple, list)) or len(raw) != 2 or any(type(n) is not int for n in raw):
        raise ValueError("无法确认模拟器原始分辨率")
    width, height = raw
    if height < 720 or width * 9 != height * 16:
        raise ValueError(f"需要至少 1280×720 的 16:9 横屏，当前为 {width}×{height}")
    if height > 720 and options.get("high_resolution_enabled") is not True:
        raise ValueError(f"检测到 {width}×{height}，请开启「演出设置 → 高分辨率演奏」并重新校准")
    return width, height


def display_metrics(
    controller, frame_size: tuple[int, int], options: dict, default_dpi: int = 240,
) -> tuple[tuple[int, int], int]:
    if frame_size != LOGICAL_SIZE:
        raise ValueError(f"识别画面必须归一到 1280×720，实际为 {frame_size}")
    raw = device_resolution(controller, options)
    if not options.get("high_resolution_enabled"):
        return raw, default_dpi
    # 只在选取或生成 Profile 时查询，不在实时采集、触控循环中执行。
    from maa.controller import Controller

    if isinstance(controller, Controller):
        try:
            from ..maa_shell import configure_shell_api
        except ImportError:
            from maa_shell import configure_shell_api
        configure_shell_api()
    job = controller.post_shell("wm density", 3000).wait()
    # SDK 的 get() 读取最近一次 shell 输出，失败时不能沿用上一条命令的结果。
    if not job.succeeded:
        raise ValueError("读取模拟器 DPI 失败，请检查 ADB 连接后重试")
    output = job.get()
    if not isinstance(output, str):
        raise ValueError("模拟器未返回有效 DPI")
    for label in ("Override", "Physical"):
        match = re.search(rf"(?m)^{label} density:[ \t]*(\d+)[ \t\r]*$", output)
        if match and 80 <= int(match[1]) <= 1000:
            return raw, int(match[1])
        if f"{label} density:" in output:
            break
    raise ValueError("无法确认模拟器 DPI，请检查 ADB 连接后重试")


@dataclass(frozen=True)
class TouchSurface:
    width: int
    height: int
    rotation: int

    @classmethod
    def from_device(cls, device, resolution):
        x = int(getattr(device, "max_x", 0) or 0)
        y = int(getattr(device, "max_y", 0) or 0)
        rotation = int(getattr(device, "surface_rotation", 0) or 0)
        if rotation == 0 and y > x:
            # 部分模拟器只报告竖向触摸面，沿用已有的顺时针映射。
            rotation = 1
        if rotation not in (0, 1, 2, 3):
            raise ValueError(f"无效的触摸面旋转值 {rotation}")
        size = (y, x) if rotation in (1, 3) else (x, y)
        # 兼容分别上报像素数和最大下标的触摸驱动，其他尺寸不能猜测。
        if size != resolution and (size[0] + 1, size[1] + 1) != resolution:
            raise ValueError(f"Native 触摸面 {x}×{y} 旋转 {rotation} 与显示分辨率 {resolution} 不匹配")
        return cls(*resolution, rotation)

    def map_point(self, x: int, y: int) -> tuple[int, int]:
        if not (0 <= x < 1280 and 0 <= y < 720):
            raise ValueError(f"Native 逻辑触点超出画面 ({x}, {y})")
        # 和 Maa 一样按原始宽高等比放大并四舍五入，随后再旋转。
        x = (x * self.width + 640) // 1280
        y = (y * self.height + 360) // 720
        if self.rotation == 1:
            return self.height - 1 - y, x
        if self.rotation == 3:
            return y, self.width - 1 - x
        if self.rotation == 2:
            return self.width - 1 - x, self.height - 1 - y
        return x, y
