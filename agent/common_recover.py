from __future__ import annotations

import json
import subprocess
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from maa.agent.agent_server import AgentServer
from maa.context import Context
from maa.custom_action import CustomAction

try:
    from .foreground_guard import ForegroundAppMismatch, foreground_package, require_game_foreground
    from .screen_refresh import ScreenRefreshCancelled, capture_image
    from .task_reporting import log_task
    from .realtime.vision_io import imwrite_unicode
    from .realtime.result_title_screen import identify_result_title_screen
    from .login_screen import login_title_visible, lobby_entry_usable
except ImportError:  # AgentServer loads this module from the agent directory.
    from foreground_guard import ForegroundAppMismatch, foreground_package, require_game_foreground
    from screen_refresh import ScreenRefreshCancelled, capture_image
    from task_reporting import log_task
    from realtime.vision_io import imwrite_unicode
    from realtime.result_title_screen import identify_result_title_screen
    from login_screen import login_title_visible, lobby_entry_usable


def _params(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw:
        return json.loads(raw)
    return {}


def _wait_unless_stopping(context: Context, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if context.tasker.stopping:
            return False
        time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
    return not context.tasker.stopping


def _wait_for_adb(adb_path: str, serial: str, timeout: float = 90.0) -> bool:
    """Wait until ``serial`` is back online after an emulator reboot."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            output = subprocess.run(
                [adb_path, "-s", serial, "get-state"],
                capture_output=True,
                text=True,
                timeout=8,
            )
            if output.returncode == 0 and output.stdout.strip() == "device":
                return True
        except Exception:
            pass
        time.sleep(2.0)
    return False


def _reboot_ldplayer(
    console_path: str,
    index: int,
    adb_path: str,
    serial: str,
) -> bool:
    """Reboot the LDPlayer emulator instance via its console."""
    try:
        result = subprocess.run(
            [console_path, "reboot", "--index", str(index)],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except Exception as exc:
        log_task(
            "游戏启动",
            "模拟器",
            "ERROR",
            f"模拟器重启命令失败：{type(exc).__name__}: {exc}",
        )
        return False
    log_task(
        "游戏启动",
        "模拟器",
        "INFO",
        f"模拟器重启命令已发送：rc={result.returncode} {result.stdout.strip()}",
    )
    return _wait_for_adb(adb_path, serial)


def _package_running(controller: Any, package: str) -> bool | None:
    try:
        output = controller.post_shell(f"pidof {package}", 5000).wait().get()
    except Exception:
        return None
    return bool(str(output or "").strip())



def _prepare_game(
    context: Context,
    package: str,
) -> tuple[bool, bool]:
    """Return (ready, app_was_started_or_focused)."""

    controller = context.tasker.controller
    running = _package_running(controller, package)
    actual = foreground_package(controller)
    if context.tasker.stopping:
        return False, False

    if running is False:
        log_task("游戏启动", "进程", "INFO", "游戏未运行，正在启动")
        controller.post_start_app(package).wait()
        return True, True

    if actual == package:
        log_task(
            "游戏启动",
            "进程",
            "INFO",
            "游戏进程已运行，当前位于游戏前台",
        )
        return True, False

    if running is True:
        log_task(
            "游戏启动",
            "进程",
            "INFO",
            f"游戏已运行但位于后台，正在从 {actual or 'unknown'} 切回游戏",
        )
        controller.post_start_app(package).wait()
        return True, True

    if running is None:
        log_task(
            "游戏启动",
            "进程",
            "WARN",
            "无法查询游戏进程，尝试启动或切回游戏",
        )
        controller.post_start_app(package).wait()
        return True, True

@AgentServer.custom_action("CompletedLiveRecover")
class CompletedLiveRecover(CustomAction):
    """仅供已确认完成的演出使用；恢复失败不撤销演出，也不结束任务。"""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        if context.tasker.stopping:
            return True
        try:
            recovered = CommonRecover().run(context, argv)
        except Exception as exc:
            recovered = False
            print(f"CompletedLiveRecover warning={type(exc).__name__}: {exc}", flush=True)
        if not recovered and not context.tasker.stopping:
            log_task("演出结算", "恢复", "WARNING", "演出已完成，主页恢复失败不终止任务；下一局入口重新确认页面")
        return True


@AgentServer.custom_action("CommonRecover")
class CommonRecover(CustomAction):
    """Recover an unknown page with BACK, then bounded app restarts."""

    def run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        try:
            return self._run(context, argv)
        except ScreenRefreshCancelled:
            return bool(context.tasker.stopping)
        except Exception as exc:
            log_task(
                "游戏启动",
                "异常",
                "ERROR",
                f"主页恢复回调异常：{type(exc).__name__}: {exc}",
            )
            traceback.print_exc()
            return False

    def _run(self, context: Context, argv: CustomAction.RunArg) -> bool:
        params = _params(argv.custom_action_param)
        home_node = str(params.get("home_node", "HomeMarker"))
        interval = int(params.get("escape_interval_ms", 1500)) / 1000
        home_ready_node = str(params.get("home_ready_node", "RecoveryHomeLiveMarker"))
        home_stable_seconds = max(0, int(params.get("home_stable_ms", 500))) / 1000
        timeout = min(60.0, max(.001, int(params.get("escape_timeout_ms", 60000)) / 1000))
        package = str(params.get("package", "com.bilibili.star.bili"))
        restart_limit = int(params.get("restart_limit", 2))
        restart_wait = int(params.get("restart_wait_ms", 5000)) / 1000
        reboot_emulator_on_failure = bool(
            params.get("reboot_emulator_on_failure", False)
        )
        emulator_console = str(
            params.get(
                "emulator_console",
                "E:/leidian/mrfz/ldconsole.exe",
            )
        )
        emulator_index = int(params.get("emulator_index", 1000))
        adb_path = str(params.get("adb_path", "E:/leidian/mrfz/adb.exe"))
        adb_serial = str(params.get("adb_serial", "emulator-7554"))
        startup_grace = int(params.get("startup_grace_ms", 0)) / 1000
        click_nodes = [str(node) for node in params.get("click_nodes", [])]
        story_click_nodes = [
            str(node)
            for node in params.get(
                "story_click_nodes",
                [
                    "AutoLiveStorySkipConfirmLarge",
                    "AutoLiveStorySkipConfirm",
                    "AutoLiveStorySkip",
                ],
            )
        ]
        resource_download_click_node = str(
            params.get("resource_download_click_node", "ResourceDownloadConfirm")
        )
        configured_download_page_nodes = params.get(
            "resource_download_page_nodes"
        )
        if configured_download_page_nodes is None:
            configured_download_page_nodes = [
                params.get(
                    "resource_download_page_node",
                    "ResourceDownloadPageMarker",
                ),
                "ResourceDownloadProgressMarker",
            ]
        resource_download_page_nodes = [
            str(node)
            for node in configured_download_page_nodes
            if str(node).strip()
        ]
        resource_download_timeout = max(
            timeout,
            int(params.get("resource_download_timeout_ms", 1_200_000)) / 1000,
        )
        modal_cancel_nodes = [
            str(node) for node in params.get("modal_cancel_nodes", [])
        ]
        live_failed_continue_node = str(
            params.get("live_failed_continue_node", "LiveFailedContinue")
        )
        live_failed_exit_node = str(
            params.get("live_failed_exit_node", "LiveFailedExit")
        )
        quit_confirm_exit_node = str(
            params.get("quit_confirm_exit_node", "QuitConfirmExit")
        )
        back_only = bool(params.get("back_only", False))
        result_title_guard = back_only or bool(params.get("result_title_guard", False))
        back_only_click_nodes = [
            str(node) for node in params.get("back_only_click_nodes", [])
        ]
        back_acceleration_click_point = params.get(
            "back_acceleration_click_point"
        )
        if not (
            isinstance(back_acceleration_click_point, (list, tuple))
            and len(back_acceleration_click_point) == 2
        ):
            back_acceleration_click_point = None
        login_start_node = str(params.get("login_start_node", ""))
        login_start_target = params.get("login_start_target")
        login_mode = bool(login_start_node)
        if login_mode and "startup_grace_ms" not in params:
            startup_grace = 12.0
        controller = context.tasker.controller

        if context.tasker.stopping:
            return True
        ready, app_started = _prepare_game(context, package)
        if not ready:
            if context.tasker.stopping:
                return True
            return False

        emulator_rebooted = False
        restart = 0
        while restart <= restart_limit + (1 if emulator_rebooted else 0):
            restart_round = restart
            restart += 1
            login_seen = False
            title_taps = 0
            next_title_tap = 0.
            last_title_seen = float("-inf")
            resource_download_clicked = False
            resource_download_visible = False
            download_exit_budget_started = False
            resource_download_deadline: float | None = None
            exiting_failed_live = False
            iteration_grace = max(startup_grace, 30.0) if app_started else startup_grace
            grace_deadline = time.monotonic() + iteration_grace
            deadline = time.monotonic() + timeout
            escape_count = 0
            home_candidate_since: float | None = None
            home_confirmation_until = time.monotonic() + .75
            home_confirmation_pending = (
                home_stable_seconds > 0
                and bool(params.get("home_confirmation_pending", False))
            )
            while time.monotonic() < deadline:
                if context.tasker.stopping:
                    return True
                # 快速结算节点只在未重启游戏的 back-only 阶段使用；登录恢复仍用通用节拍。
                refresh_node = (
                    str(params.get("screen_refresh_node") or "CommonRefreshScreen")
                    if back_only and restart_round == 0 else "CommonRefreshScreen"
                )
                image = capture_image(context, node=refresh_node)
                # run_task() may replace/invalidate the remote Controller proxy.
                controller = context.tasker.controller
                if context.tasker.stopping:
                    return True
                try:
                    require_game_foreground(controller, package)
                except ForegroundAppMismatch as exc:
                    actual = foreground_package(controller) or ""
                    is_system_shell = actual.startswith("com.android.launcher") or actual == "com.android.systemui"
                    if time.monotonic() < grace_deadline or is_system_shell:
                        if not _wait_unless_stopping(context, interval):
                            return True
                        continue
                    print(f"CommonRecover {exc}", flush=True)
                    return False
                # 生命归零的“演出失败”弹窗必须先点“退出”再确认退出，否则
                # ESC 会在弹窗与退出确认框之间来回切换，形成死循环。
                if not exiting_failed_live:
                    failed_confirm = context.run_recognition(
                        live_failed_continue_node, image
                    )
                    if failed_confirm and failed_confirm.hit:
                        failed_exit = context.run_recognition(
                            live_failed_exit_node, image
                        )
                        if failed_exit and failed_exit.hit and failed_exit.box:
                            if context.tasker.stopping:
                                return True
                            box = failed_exit.box
                            controller.post_click(
                                box.x + box.w // 2,
                                box.y + box.h // 2,
                            ).wait()
                            exiting_failed_live = True
                            log_task(
                                "游戏启动",
                                "演出失败",
                                "INFO",
                                "检测到演出失败弹窗，已点击退出",
                            )
                            if not _wait_unless_stopping(context, interval):
                                return True
                            continue
                if exiting_failed_live:
                    quit_exit = context.run_recognition(
                        quit_confirm_exit_node, image
                    )
                    if quit_exit and quit_exit.hit and quit_exit.box:
                        if context.tasker.stopping:
                            return True
                        box = quit_exit.box
                        controller.post_click(
                            box.x + box.w // 2,
                            box.y + box.h // 2,
                        ).wait()
                        exiting_failed_live = False
                        log_task(
                            "游戏启动",
                            "演出失败",
                            "INFO",
                            "已确认退出失败演出，正在返回主页",
                        )
                        if not _wait_unless_stopping(context, interval):
                            return True
                        continue
                # 下载是已知阶段，必须先于取消和主页；即使主页从蒙层后透出也不能提前结束。
                download_result = (context.run_recognition(resource_download_click_node, image)
                                   if resource_download_click_node else None)
                download_confirm_present = bool(download_result and download_result.hit)
                download_page_visible = any(
                    bool((result := context.run_recognition(node, image)) and result.hit)
                    for node in resource_download_page_nodes
                )
                if download_confirm_present or download_page_visible:
                    now = time.monotonic()
                    if resource_download_deadline is None:
                        resource_download_deadline = now + resource_download_timeout
                    if now >= resource_download_deadline:
                        log_task("游戏启动", "资源下载", "ERROR", "数据下载超过等待上限，保留现场")
                        return False
                    if (download_confirm_present and not resource_download_clicked
                            and download_result.box):
                        if context.tasker.stopping:
                            return True
                        box = download_result.box
                        context.tasker.controller.post_click(box.x + box.w // 2, box.y + box.h // 2).wait()
                        resource_download_clicked = True
                        log_task("游戏启动", "资源下载", "INFO", "已点击下载，等待资源更新完成")
                    resource_download_visible = True
                    login_seen = True
                    home_candidate_since = None
                    home_confirmation_pending = False
                    deadline = min(resource_download_deadline, now + timeout)
                    if not _wait_unless_stopping(context, interval):
                        return True
                    continue
                if resource_download_visible:
                    resource_download_visible = False
                    # 只在确实离开已知下载页时开启一次新的未知页预算。
                    now = time.monotonic()
                    if not download_exit_budget_started:
                        deadline = now + timeout
                        download_exit_budget_started = True
                    grace_deadline = now + max(startup_grace, 12.)

                modal_dismissed = False
                if not exiting_failed_live and not download_confirm_present:
                    for node in modal_cancel_nodes:
                        result = context.run_recognition(node, image)
                        if not result or not result.hit or not result.box:
                            continue
                        if context.tasker.stopping:
                            return True
                        box = result.box
                        controller.post_click(
                            box.x + box.w // 2,
                            box.y + box.h // 2,
                        ).wait()
                        modal_dismissed = True
                        log_task(
                            "游戏启动",
                            "弹窗",
                            "INFO",
                            f"检测到模态弹窗，已点击取消：{node}",
                        )
                        break
                if modal_dismissed:
                    if home_stable_seconds > 0:
                        home_confirmation_pending = True
                        home_confirmation_until = time.monotonic() + .75
                        home_candidate_since = None
                    if not _wait_unless_stopping(context, interval):
                        return True
                    continue
                initial_result_recovery = back_only and restart_round == 0
                title_state = identify_result_title_screen(image) if result_title_guard else None
                ordinary_title = not initial_result_recovery and login_title_visible(image)
                if not initial_result_recovery:
                    safe_nodes = [node for node in dict.fromkeys([*click_nodes, *story_click_nodes])
                                  if node not in {"AutoLiveLoginTap", "LoginTapToStart", login_start_node}
                                  and not ((title_state or ordinary_title) and node.endswith("StoryMenu"))]
                    handled = False
                    for node in safe_nodes:
                        result = context.run_recognition(node, image)
                        if not result or not result.hit or not result.box:
                            continue
                        if context.tasker.stopping:
                            return True
                        box = result.box
                        context.tasker.controller.post_click(box.x + box.w // 2, box.y + box.h // 2).wait()
                        login_seen = True
                        home_candidate_since = None
                        home_confirmation_pending = False
                        grace_deadline = time.monotonic() + 12.
                        log_task("游戏启动", "登录", "INFO", f"处理登录遮挡或剧情节点：{node}")
                        handled = True
                        break
                    if handled:
                        if not _wait_unless_stopping(context, interval):
                            return True
                        continue
                result = context.run_recognition(home_node, image)
                home_visible = bool(result and result.hit)
                if home_visible and home_ready_node:
                    entry = context.run_recognition(home_ready_node, image)
                    home_visible = bool(entry and entry.hit and lobby_entry_usable(image))
                if home_visible:
                    if home_stable_seconds > 0:
                        # 主页可能只是 BACK 后弹窗出现前的一帧；确认期间只采样，
                        # 不能再用 BACK 打开退出框，也不能拿取消动画帧当已送达。
                        home_confirmation_pending = True
                        home_confirmation_until = time.monotonic() + .75
                        now = time.monotonic()
                        if home_candidate_since is None:
                            home_candidate_since = now
                        if now - home_candidate_since < home_stable_seconds:
                            if not _wait_unless_stopping(context, 0.05):
                                return True
                            continue
                    login_status = "登录完成" if login_seen else "已登录"
                    log_task(
                        "游戏启动",
                        "登录",
                        "SUCCESS",
                        f"已识别主页，状态：{login_status}",
                    )
                    return True
                home_candidate_since = None
                # 结算初始阶段仍只认原有双装饰强证据；普通登录另用固定文字与菜单联合证据。
                now = time.monotonic()
                if ordinary_title or title_state:
                    home_confirmation_pending = False
                    last_title_seen = now
                    marker = None
                    if title_state == "title-screen" and not ordinary_title:
                        marker = context.run_recognition(login_start_node or "AutoLiveLoginScreenMarker", image)
                    can_start = ordinary_title or (title_state == "title-screen" and marker and marker.hit)
                    if can_start and title_taps < 3 and now >= next_title_tap:
                        if context.tasker.stopping:
                            return True
                        point = (login_start_target if isinstance(login_start_target, (list, tuple))
                                 and len(login_start_target) == 2 else (640, 635))
                        context.tasker.controller.post_click(int(point[0]), int(point[1])).wait()
                        if context.tasker.stopping:
                            return True
                        back_only = False
                        login_seen = True
                        title_taps += 1
                        next_title_tap = now + 3.
                        grace_deadline = now + 12.
                        if not click_nodes:
                            click_nodes = ["AutoLiveLoginNext", "AutoLiveCommonClose", *back_only_click_nodes]
                        log_task("游戏启动", "登录", "INFO", f"已核实标题页，点击开始（{title_taps}/3）")
                    if not _wait_unless_stopping(context, max(interval, .05)):
                        return True
                    continue
                if home_confirmation_pending and (initial_result_recovery or now < home_confirmation_until):
                    # 一帧主页或关闭动画不算送达；等待仍受当前未知页预算约束。
                    if not _wait_unless_stopping(context, .05):
                        return True
                    continue
                home_confirmation_pending = False
                if now - last_title_seen < 3.:
                    # TAP 字样闪烁时只短暂观察，不能仅凭菜单再次点击。
                    if not _wait_unless_stopping(context, max(interval, .05)):
                        return True
                    continue
                if back_only and restart_round == 0:
                    safe_story_clicked = False
                    for node in back_only_click_nodes:
                        result = context.run_recognition(node, image)
                        if not result or not result.hit or not result.box:
                            continue
                        if context.tasker.stopping:
                            return True
                        box = result.box
                        controller.post_click(
                            box.x + box.w // 2,
                            box.y + box.h // 2,
                        ).wait()
                        safe_story_clicked = True
                        log_task(
                            "游戏启动",
                            "主页恢复",
                            "INFO",
                            f"处理安全剧情节点：{node}",
                        )
                        break
                    if safe_story_clicked:
                        if not _wait_unless_stopping(context, interval):
                            return True
                        continue
                # Result recovery is ESC-only for the full initial window.
                # If that cannot escape a page whose BACK dialog toggles
                # between open/cancel (for example an unlocked story), a
                # bounded app restart must switch to the normal login state
                # machine instead of continuing to press BACK on the title
                # screen.
                if back_only and restart_round == 0:
                    if context.tasker.stopping:
                        return True
                    accelerate_back = (
                        back_only
                        and restart_round == 0
                        and back_acceleration_click_point is not None
                    )
                    if accelerate_back:
                        x, y = (
                            int(value)
                            for value in back_acceleration_click_point
                        )
                        controller.post_click(x, y).wait()
                        if context.tasker.stopping:
                            return True
                    context.tasker.controller.post_click_key(4).wait()
                    if context.tasker.stopping:
                        return True
                    if accelerate_back:
                        context.tasker.controller.post_click(x, y).wait()
                        if context.tasker.stopping:
                            return True
                    escape_count += 1
                    if not _wait_unless_stopping(context, interval):
                        return True
                    continue
                # 登录后的过渡期被动等待；已知下一步/关闭/剧情仍在上方处理。
                if time.monotonic() >= grace_deadline:
                    if context.tasker.stopping:
                        return True
                    context.tasker.controller.post_click_key(4).wait()
                    escape_count += 1
                    log_task("游戏启动", "主页恢复", "INFO", f"未知页面，发送 BACK（第 {escape_count} 次）")
                if not _wait_unless_stopping(context, interval):
                    return True
            if (resource_download_visible and resource_download_deadline is not None
                    and time.monotonic() >= resource_download_deadline):
                log_task("游戏启动", "资源下载", "ERROR", "下载等待达到上限，保留当前页面，不重启游戏")
                return False
            if restart_round < restart_limit:
                if context.tasker.stopping:
                    return True
                try:
                    evidence_dir = Path(__file__).resolve().parents[1] / "debug"
                    evidence_dir.mkdir(parents=True, exist_ok=True)
                    evidence_path = evidence_dir / (
                        "recovery-restart-"
                        f"{datetime.now().strftime('%Y%m%d-%H%M%S')}"
                        f"-{restart_round}.png"
                    )
                    imwrite_unicode(evidence_path, image)
                    print(
                        f"CommonRecover restart_evidence={evidence_path}",
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001 - 证据失败不阻断重启
                    print(
                        "CommonRecover restart_evidence_failed="
                        f"{type(exc).__name__}: {exc}",
                        flush=True,
                    )
                controller.post_stop_app(package).wait()
                if context.tasker.stopping:
                    return True
                controller.post_start_app(package).wait()
                app_started = True
                log_task(
                    "游戏启动",
                    "重启",
                    "WARN",
                    f"{int(timeout)} 秒内未识别主页，"
                    f"正在重启游戏（第 {restart_round + 1}/{restart_limit} 次）",
                )
                if not _wait_unless_stopping(context, restart_wait):
                    return True
            elif (
                not emulator_rebooted
                and reboot_emulator_on_failure
                and restart_round == restart_limit
            ):
                if context.tasker.stopping:
                    return True
                log_task(
                    "游戏启动",
                    "模拟器",
                    "WARN",
                    f"游戏重启 {restart_limit} 次仍未识别主页，正在重启模拟器",
                )
                if _reboot_ldplayer(
                    emulator_console,
                    emulator_index,
                    adb_path,
                    adb_serial,
                ):
                    emulator_rebooted = True
                    app_started = True
                    controller = context.tasker.controller
                    controller.post_start_app(package).wait()
                    if not _wait_unless_stopping(context, restart_wait):
                        return True
                else:
                    log_task(
                        "游戏启动",
                        "模拟器",
                        "ERROR",
                        "模拟器重启后 adb 未恢复；本次任务停止",
                    )
                    return False
        log_task(
            "游戏启动",
            "结束",
            "ERROR",
            f"经过初次启动和 {restart_limit} 次重启仍未识别主页；"
            "可能停留在账号、验证码、实名或未收录页面",
        )
        return False
