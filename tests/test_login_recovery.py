from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agent import common_recover, login_screen
from test_common_recover import Context


ROOT = Path(__file__).resolve().parents[1]


class RecoveryContext(Context):
    def __init__(self, frames):
        super().__init__()
        self.frames = list(frames)
        self.current = {}

    def run_task(self, node):
        assert node == "CommonRefreshScreen"
        self.current = self.frames[min(self.refreshes, len(self.frames) - 1)]
        self.refreshes += 1
        self.tasker.controller.cached_image = self.current
        return SimpleNamespace(status=SimpleNamespace(succeeded=True))

    def run_recognition(self, node, image):
        hit = bool(image.get(node))
        return SimpleNamespace(hit=hit, box=SimpleNamespace(x=10, y=20, w=30, h=40) if hit else None)


@pytest.fixture
def recovery_clock(monkeypatch):
    now = [0.]
    monkeypatch.setattr(common_recover.time, "monotonic", lambda: now[0])

    def wait(context, seconds):
        now[0] += max(seconds, .05)
        return not context.tasker.stopping

    monkeypatch.setattr(common_recover, "_wait_unless_stopping", wait)
    monkeypatch.setattr(common_recover, "login_title_visible", lambda image: image.get("title", False))
    monkeypatch.setattr(common_recover, "lobby_entry_usable", lambda image: image.get("usable", True))
    return now


def recover(context, **params):
    return common_recover.CommonRecover().run(context, SimpleNamespace(custom_action_param=json.dumps({
        "restart_limit": 0, "escape_interval_ms": 100, "escape_timeout_ms": 60000,
        "modal_cancel_nodes": ["QuitConfirmCancel"],
        "click_nodes": ["AutoLiveLoginTap", "AutoLiveLoginNext", "AutoLiveCommonClose", "AutoLiveStoryMenu"],
        **params,
    })))


HOME = {"HomeMarker": True, "RecoveryHomeLiveMarker": True}


def test_login_download_and_next_close_are_processed_before_stable_home(recovery_clock):
    context = RecoveryContext([
        {"title": True}, {},
        {"ResourceDownloadConfirm": True, "QuitConfirmCancel": True, **HOME},
        {"ResourceDownloadProgressMarker": True, **HOME},
        {"AutoLiveLoginNext": True, **HOME},
        {"AutoLiveCommonClose": True, **HOME},
        HOME,
    ])
    assert recover(context)
    assert context.tasker.controller.clicks == [(640, 635), (25, 40), (25, 40), (25, 40)]
    assert context.tasker.controller.keys == []
    assert context.refreshes >= 12


def test_title_return_after_cancel_retries_without_back_or_center_tap(recovery_clock):
    context = RecoveryContext([
        {"title": True}, {}, {"QuitConfirmCancel": True},
        {"title": True}, {}, {"title": True}, HOME,
    ])
    assert recover(context, escape_interval_ms=1600, login_tap_target=[640, 360])
    assert context.tasker.controller.clicks == [(640, 635), (25, 40), (640, 635), (640, 635)]
    assert context.tasker.controller.keys == []


def test_title_retry_is_limited_and_does_not_renew_deadline(recovery_clock):
    context = RecoveryContext([{"title": True}])
    assert not recover(context, escape_interval_ms=1000, escape_timeout_ms=10000)
    assert context.tasker.controller.clicks == [(640, 635)] * 3
    assert context.tasker.controller.keys == []
    assert 10 <= recovery_clock[0] <= 11
    assert not context.tasker.controller.starts


def test_transient_home_missing_entry_and_dimmed_home_do_not_complete(recovery_clock):
    context = RecoveryContext([
        {"HomeMarker": True}, HOME, {}, {**HOME, "usable": False}, HOME,
    ])
    assert recover(context, startup_grace_ms=12000)
    assert context.refreshes >= 14
    assert context.tasker.controller.clicks == context.tasker.controller.keys == []


@pytest.mark.parametrize("frame", [{}, {"QuitConfirmCancel": True}, {"AutoLiveCommonClose": True}])
def test_unknown_and_repeated_overlays_never_extend_sixty_seconds(recovery_clock, frame):
    context = RecoveryContext([frame])
    assert not recover(context, escape_interval_ms=1000, escape_timeout_ms=999999)
    assert 60 <= recovery_clock[0] <= 61


def test_known_download_has_fixed_timeout_even_with_home_behind_it(recovery_clock):
    context = RecoveryContext([{**HOME, "ResourceDownloadProgressMarker": True}])
    assert not recover(context, escape_interval_ms=1000, escape_timeout_ms=2000,
                       resource_download_timeout_ms=5000, restart_limit=2)
    assert 5 <= recovery_clock[0] <= 6
    assert context.tasker.controller.keys == context.tasker.controller.clicks == []
    assert context.tasker.controller.stops == context.tasker.controller.starts == []


def test_stopping_after_title_recognition_prevents_input(monkeypatch, recovery_clock):
    context = RecoveryContext([{"title": True}])

    def title(_image):
        context.tasker.stopping = True
        return True

    monkeypatch.setattr(common_recover, "login_title_visible", title)
    assert recover(context)
    assert context.tasker.controller.keys == context.tasker.controller.clicks == []
    assert context.refreshes == 1


def test_ordinary_title_evidence_does_not_expand_back_only_input(monkeypatch, recovery_clock):
    context = RecoveryContext([{"title": True}, HOME])
    monkeypatch.setattr(common_recover, "identify_result_title_screen", lambda _: None)
    assert recover(context, back_only=True)
    assert context.tasker.controller.clicks == []
    assert context.tasker.controller.keys == [4]


def test_back_only_pending_waits_through_close_animation(recovery_clock):
    context = RecoveryContext([{}, {}, {}, HOME])
    assert recover(context, back_only=True, home_confirmation_pending=True,
                   escape_interval_ms=0)
    assert context.tasker.controller.clicks == context.tasker.controller.keys == []


@pytest.mark.parametrize("stop_after", ["corner", "back"])
def test_back_only_acceleration_checks_stop_after_every_input(recovery_clock, stop_after):
    context = RecoveryContext([{}])
    controller = context.tasker.controller
    original_click, original_key = controller.post_click, controller.post_click_key

    def click(*point):
        job = original_click(*point)
        if stop_after == "corner":
            context.tasker.stopping = True
        return job

    def key(value):
        job = original_key(value)
        if stop_after == "back":
            context.tasker.stopping = True
        return job

    controller.post_click, controller.post_click_key = click, key
    assert recover(context, back_only=True, back_acceleration_click_point=[1279, 719])
    assert controller.clicks == [(1279, 719)]
    assert controller.keys == ([] if stop_after == "corner" else [4])
    assert context.refreshes == 1


def synthetic_title(*, text=True, menu=True, offset=0, background=40):
    frame = np.full((720, 1280, 3), background, dtype=np.uint8)
    for enabled, name, x, y in [(text, "login_tap_to_start", 570 + offset, 625),
                                 (menu, "login_menu_marker", 1183, 626)]:
        if enabled:
            marker = login_screen._template(name)
            h, w = marker.shape[:2]
            frame[y:y+h, x:x+w] = marker
    return frame


@pytest.mark.parametrize("background", [0, 60, 220])
def test_title_requires_local_text_and_independent_menu(background):
    assert login_screen.login_title_visible(synthetic_title(background=background))
    assert not login_screen.login_title_visible(synthetic_title(text=False, background=background))
    assert not login_screen.login_title_visible(synthetic_title(menu=False, background=background))
    assert not login_screen.login_title_visible(synthetic_title(offset=-400, background=background))
    assert not login_screen.login_title_visible(None)


def test_dimmed_entry_is_not_usable_even_when_correlation_is_perfect():
    image = np.zeros((720, 1280, 3), np.uint8)
    marker = login_screen._template("home_live")
    h, w = marker.shape[:2]
    image[600:600+h, 1100:1100+w] = marker
    assert login_screen.lobby_entry_usable(image)
    for gain in (.5, .8, .9):
        assert not login_screen.lobby_entry_usable((image.astype(float) * gain).astype(np.uint8))


def test_template_supports_portable_resource_layout_and_missing_files(monkeypatch, tmp_path):
    target = tmp_path / "resource/resource/image"
    target.mkdir(parents=True)
    shutil.copyfile(ROOT / "resource/image/home_live.png", target / "home_live.png")
    monkeypatch.setattr(login_screen, "__file__", str(tmp_path / "agent/login_screen.py"))
    login_screen._template.cache_clear()
    try:
        assert login_screen._template("home_live") is not None
        assert login_screen._template("login_menu_marker") is None
        assert not login_screen.login_title_visible(np.zeros((720, 1280, 3), np.uint8))
    finally:
        login_screen._template.cache_clear()


def test_return_to_lobby_has_no_business_successor_and_is_last_task():
    interface = json.loads((ROOT / "interface.json").read_text(encoding="utf-8"))
    task = interface["task"][-1]
    assert task["name"] == task["entry"] == "ReturnToLobby"
    assert task["label"] == "🏠 返回大厅" and not task.get("option")
    pipeline = json.loads((ROOT / "resource/pipeline/return_to_lobby.json").read_text(encoding="utf-8"))
    node = pipeline[task["entry"]]
    assert set(pipeline) == {"ReturnToLobby"}
    assert node["custom_action"] == "CommonRecover"
    assert not node.get("next") and not node.get("on_error")
    assert not node["custom_action_param"].get("reboot_emulator_on_failure")


@pytest.mark.parametrize("prefix,filename", [("Cooperative", "cooperative_live"), ("Versus", "versus_live")])
def test_missing_home_entry_recovers_once_after_successful_speed_gate(prefix, filename):
    nodes = json.loads((ROOT / f"resource/pipeline/{filename}.json").read_text(encoding="utf-8"))
    gate, entry, fallback = (prefix + suffix for suffix in ("SpeedSettingsGate", "HomeLive", "HomeEntryRecover"))
    assert nodes[gate]["next"] == [entry, fallback]
    assert nodes[fallback]["recognition"] == "DirectHit"
    assert nodes[fallback]["custom_action"] == "CommonRecover"
    assert nodes[fallback]["custom_action_param"]["restart_limit"] == 0
    assert nodes[fallback]["next"] == [entry]
    assert nodes[entry]["on_error"] == nodes[gate]["on_error"] == nodes[fallback]["on_error"] == [prefix + "Failure"]
    assert fallback not in nodes[entry]["next"]
    assert nodes[entry]["custom_action"] == "StaminaHomeEntry"
