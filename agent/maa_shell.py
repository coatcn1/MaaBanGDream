"""MaaFramework 固定版本的 Android shell 接口兼容处理。"""

import ctypes


def configure_shell_api(framework=None) -> None:
    """固定的 5.10.2 Python wheel 缺少这两个 64 位 C 函数签名。

    在各客户端和 Agent 进程内按 v5.10.2 的
    include/MaaFramework/Instance/MaaController.h 补齐，不修改已安装依赖。
    """
    if framework is None:
        from maa.library import Library
        framework = Library.framework()
    framework.MaaControllerPostShell.restype = ctypes.c_int64
    framework.MaaControllerPostShell.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int64]
    framework.MaaControllerGetShellOutput.restype = ctypes.c_uint8
    framework.MaaControllerGetShellOutput.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
