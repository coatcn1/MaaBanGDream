from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from agent.profile_manager import handle_request
from agent.realtime import (
    calibration_action, cooperative_action, medley_action, performance_settings_action,
    profile_play_action, versus_action,
)
from agent.realtime.calibration_action import _warm_start_offset
from agent.realtime.display import LOGICAL_SIZE, TouchSurface, display_metrics
from agent.realtime.native_play import NativeMinitouchBackend
from agent.realtime.profile_store import RealtimeProfileStore
from tests.test_realtime_profile import SIGNATURE, payload


HD = {"high_resolution_enabled": True}
FRAME = np.zeros((720, 1280, 3), dtype=np.uint8)


def job(value):
    return SimpleNamespace(wait=lambda: SimpleNamespace(succeeded=True, get=lambda: value))


class Controller:
    def __init__(self, size, density="Physical density: 240\r\nOverride density: 360\r\n"):
        self.resolution = size
        self.density = density
        self.calls = []

    def post_screencap(self):
        return job(FRAME)

    def post_shell(self, command, timeout):
        self.calls.append((command, timeout))
        return job(self.density)


def test_opt_in_does_not_change_default_or_guess_hd_density(tmp_path):
    store = RealtimeProfileStore(tmp_path)
    options = store.runtime_options()
    assert options["high_resolution_enabled"] is False
    source = Controller(LOGICAL_SIZE)
    assert display_metrics(source, LOGICAL_SIZE, options) == (LOGICAL_SIZE, 240)
    source.resolution = (1920, 1080)
    with pytest.raises(ValueError, match="高分辨率演奏"):
        display_metrics(source, LOGICAL_SIZE, options)
    assert source.calls == []
    with pytest.raises(ValueError, match="high_resolution_enabled"):
        store.update_runtime_options({"high_resolution_enabled": 1})
    store.update_runtime_options(HD)
    assert display_metrics(source, LOGICAL_SIZE, store.runtime_options()) == ((1920, 1080), 360)
    assert source.calls == [("wm density", 3000)]
    store.write(payload())
    result = handle_request(
        {"operation": "list", "difficulty": "Easy", "environment": SIGNATURE.to_mapping()},
        root=tmp_path,
    )
    assert result["profiles"][0]["environment_match"] is None


@pytest.mark.parametrize("size", [(0, 0), (1920, 1200), (1080, 1920), (960, 540), None])
def test_no_display_guess_from_normalized_screenshot(size):
    with pytest.raises(ValueError, match="分辨率|横屏"):
        display_metrics(Controller(size), LOGICAL_SIZE, HD)


@pytest.mark.parametrize("density", ["", "error 127", None, "Physical density: 240\nOverride density: 0"])
def test_unknown_dpi_is_not_a_profile_match(density):
    with pytest.raises(ValueError, match="DPI"):
        display_metrics(Controller((1920, 1080), density), LOGICAL_SIZE, HD)


def test_reject_unscaled_image_even_if_display_is_valid():
    with pytest.raises(ValueError, match="归一"):
        display_metrics(Controller((1920, 1080)), (1920, 1080), HD)


def test_failed_density_query_cannot_reuse_previous_shell_output():
    source = Controller((1920, 1080))
    source.post_shell = lambda *_: SimpleNamespace(wait=lambda: SimpleNamespace(
        succeeded=False, get=lambda: pytest.fail("失败后不应读取上次 shell 输出"),
    ))
    with pytest.raises(ValueError, match="DPI"):
        display_metrics(source, LOGICAL_SIZE, HD)


def test_calibration_draft_and_nested_tasks_use_physical_display(tmp_path, monkeypatch):
    monkeypatch.setattr(calibration_action, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(calibration_action, "calibration_difficulty", lambda: "Expert")
    monkeypatch.setattr(calibration_action, "calibration_song_mode", lambda: "current")
    monkeypatch.setattr(calibration_action, "calibration_resume_mode", lambda: "auto")
    store = RealtimeProfileStore(tmp_path / "profiles")
    store.update_runtime_options(HD)
    source = Controller((2560, 1440), "Physical density: 480")
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=False, controller=source))
    rounds = []

    def stop_at_round(entry, override):
        rounds.append(override)
        context.tasker.stopping = True

    context.run_task = stop_at_round
    assert calibration_action.RealtimeCalibration().run(context, SimpleNamespace(custom_action_param="{}"))
    draft, = store.list_profiles()
    assert draft["accepted"] is False
    assert draft["environment"]["resolution"] == [2560, 1440]
    assert draft["environment"]["dpi"] == 480
    override, = rounds
    for node in ("RealtimeLiveFormalSettingsGate", "RealtimeLiveRehearsalSettingsGate",
                 calibration_action.PLAY_NODES["Expert"]):
        params = override[node]["custom_action_param"]
        assert params["calibration_resolution"] == [2560, 1440]
        assert params["dpi"] == 480


@pytest.mark.parametrize("size", [(1920, 1080), (2560, 1440)])
def test_profile_selection_and_calibration_across_modes(tmp_path, monkeypatch, size):
    for module in (cooperative_action, versus_action, performance_settings_action, profile_play_action):
        monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(profile_play_action, "verified_settings", lambda *_: None)
    source = Controller(size)
    context = SimpleNamespace(tasker=SimpleNamespace(stopping=False, controller=source))
    store = RealtimeProfileStore(tmp_path / "profiles")
    store.update_runtime_options(HD)
    old = store.write(payload())
    store.pin("Easy", old.name)
    signature = replace(SIGNATURE, resolution=size, dpi=360)
    assert _warm_start_offset(store, "Easy", 0, signature) == 0
    with pytest.raises(ValueError, match="分辨率"):
        profile_play_action.resolve_profile(context, {})
    assert "分辨率" in cooperative_action.cooperative_profile_preflight(context, "Easy")
    assert "分辨率" in versus_action.versus_profile_preflight(context, "Easy")
    new = store.write(payload(environment=signature.to_mapping(), created_at="2026-12-16T01:00:00"))
    store.pin("Easy", new.name)
    assert _warm_start_offset(store, "Easy", 0, signature) == 12
    assert profile_play_action.resolve_profile(context, {}).environment == signature
    assert profile_play_action.resolve_profile_for_settings_gate(context, {}).environment == signature
    assert cooperative_action.cooperative_profile_preflight(context, "Easy") is None
    assert versus_action.versus_profile_preflight(context, "Easy") is None
    assert medley_action._resolve_profile("Easy", FRAME, store=store, controller=source) == (new.name, 2.0)
    assert performance_settings_action._expected_speed(
        context, {"require_profile": True}, FRAME,
    ) == (2.0, new.name)
    source.density = "Physical density: 420"
    with pytest.raises(ValueError, match="DPI"):
        performance_settings_action._expected_speed(
            context, {"calibration_resolution": list(size), "dpi": 360}, FRAME,
        )
    with pytest.raises(ValueError, match="DPI"):
        profile_play_action.resolve_profile(context, {})


@pytest.mark.parametrize("size,rotation,raw,down,move", [
    ((1280, 720), 0, (1280, 720), "190 590", "321 241"),
    ((1920, 1080), 0, (1920, 1080), "285 885", "482 362"),
    ((1920, 1080), 1, (1080, 1920), "194 285", "717 482"),
    ((1920, 1080), 2, (1919, 1079), "1634 194", "1437 717"),
    ((1920, 1080), 3, (1080, 1920), "885 1634", "362 1437"),
    ((2560, 1440), 0, (2560, 1440), "380 1180", "642 482"),
    ((2560, 1440), 0, (1440, 2560), "259 380", "957 642"),
])
def test_native_scale_then_rotate_without_changing_contact_or_timing(size, rotation, raw, down, move):
    backend = object.__new__(NativeMinitouchBackend)
    backend._device = SimpleNamespace(max_x=raw[0], max_y=raw[1], surface_rotation=rotation)
    backend.configure_touch_surface(size)
    script = ["d 7 190 590 50", "c", "w 20", "m 7 321 241 45", "c", "u 7", "c"]
    assert backend._apply_touch_surface_mapping(script) == [
        f"d 7 {down} 50", "c", "w 20", f"m 7 {move} 45", "c", "u 7", "c",
    ]


@pytest.mark.parametrize("raw,rotation", [((0, 0), 0), ((1280, 720), 0), ((1920, 1080), 1)])
def test_mismatched_native_handshake_is_blocked(raw, rotation):
    device = SimpleNamespace(max_x=raw[0], max_y=raw[1], surface_rotation=rotation)
    with pytest.raises(ValueError, match="触摸面"):
        TouchSurface.from_device(device, (1920, 1080))
