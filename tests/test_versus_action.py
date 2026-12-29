"""竞演演出（VersusLive）的模式契约与设置校验。

竞演与协力高度同构（五人对战房、准备页、最终封面、结算），差异集中在：
- 房间选择页只有两张卡（活动歌曲房间 / 自由选歌房间），选卡后点右下「确定」入房；
- 由 `run_mode="versus"` 贯穿 profile_play / native 预武装，并复用协力的漏键抖动。
"""
from __future__ import annotations

import dataclasses
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from agent.realtime.live_session import LiveRunContext
from agent.realtime.vision_io import imread_unicode
import agent.realtime.versus_action as versus
from agent.realtime.versus_action import (
    ROOM_TYPE_INDEX,
    VERSUS_DIFFICULTY_TARGETS,
    VERSUS_SONG_CHOICES,
    classify_room_type,
    configure_versus_settings,
    versus_play_params,
)


ROOT = Path(__file__).parents[1]


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_versus_interface_exposes_room_types_difficulties_and_flow_options():
    interface = load(ROOT / "interface.json")
    task = next(t for t in interface["task"] if t["name"] == "VersusLive")
    assert task["entry"] == "VersusLive"
    assert task["label"] == "⚔️ 竞演演出"
    assert task["option"] == [
        "VersusRoomType",
        "VersusDifficulty",
        "VersusCount",
        "VersusSongChoice",
        "VersusDebug",
        "VersusDisconnectJump",
        "VersusLiveStaminaRefill",
    ]
    options = interface["option"]
    assert options["VersusRoomType"]["default_case"] == "Free"
    assert [c["name"] for c in options["VersusRoomType"]["cases"]] == ["Free", "Activity"]
    assert options["VersusRoomType"]["cases"][1]["pipeline_override"] == {
        "VersusRoomTypeConfigure": {"custom_action_param": {"room_type": "activity"}}
    }
    assert [c["name"] for c in options["VersusDifficulty"]["cases"]] == [
        "Easy", "Normal", "Hard", "Expert", "Special",
    ]
    for case in options["VersusDifficulty"]["cases"]:
        assert case["pipeline_override"]["VersusSpeedSettingsGate"][
            "custom_action_param"
        ] == {
            "entry_mode": "home",
            "difficulty": case["name"],
            "require_profile": True,
            "dpi": 240,
            "game_fps": 60,
            "render_quality": "standard",
        }
    assert [c["name"] for c in options["VersusSongChoice"]["cases"]] == [
        "Unspecified", "Random", "Current",
    ]
    debug = options["VersusDebug"]
    assert debug["default_case"] == "Adaptive"
    assert {
        c["name"]: c["pipeline_override"]["VersusDebugConfigure"]["custom_action_param"]
        for c in debug["cases"]
    } == {
        "Light": {"debug_recording": False, "diagnostic_trace": True, "opening_recording": False, "adaptive_diagnostics": False},
        "Off": {"debug_recording": False, "diagnostic_trace": False, "opening_recording": False, "adaptive_diagnostics": False},
        "Full": {"debug_recording": True, "diagnostic_trace": True, "opening_recording": False, "adaptive_diagnostics": False},
        "Opening": {"debug_recording": False, "diagnostic_trace": True, "opening_recording": True, "adaptive_diagnostics": False},
        "Adaptive": {"debug_recording": False, "diagnostic_trace": True, "opening_recording": True, "adaptive_diagnostics": True},
    }
    count = options["VersusCount"]
    assert count["inputs"][0]["verify"] == r"^(?:0|[1-9][0-9]{0,2})$"
    assert count["pipeline_override"]["VersusCountConfigure"][
        "custom_action_param"
    ] == {"count": "{Count}"}
    assert [c["name"] for c in options["VersusDisconnectJump"]["cases"]] == ["Off", "On"]
    assert set(VERSUS_DIFFICULTY_TARGETS) == {
        "Easy", "Normal", "Hard", "Expert", "Special",
    }
    assert VERSUS_SONG_CHOICES == ("unspecified", "random", "current")
    assert ROOM_TYPE_INDEX == {"activity": 0, "free": 1}


def test_versus_pipeline_creates_room_and_returns_home():
    nodes = load(ROOT / "resource" / "pipeline" / "versus_live.json")
    assert nodes["VersusLive"]["next"] == ["VersusLiveStaminaRefillConfigure"]
    assert nodes["VersusEntryConfigure"]["custom_action"] == "VersusLiveConfigure"
    assert nodes["VersusEntryConfigure"]["custom_action_param"] == {
        "reset": True, "entry_method": "confirm",
    }
    assert nodes["VersusRoomTypeConfigure"]["custom_action_param"] == {"room_type": "free"}
    assert nodes["VersusSpeedSettingsGate"]["custom_action"] == (
        "RealtimeGameSpeedSettingsGate"
    )
    assert nodes["VersusSpeedSettingsGate"]["next"] == ["VersusHomeLive", "VersusHomeEntryRecover"]
    assert nodes["VersusLiveEntryTemplate"]["template"] == "versus/live_entry.png"
    assert nodes["VersusEnterLive"]["custom_action"] == "LiveSelectFind"
    assert nodes["VersusEnterLive"]["custom_action_param"]["expected"] == "竞演演出"
    assert nodes["VersusRun"]["custom_action"] == "VersusLiveFlow"
    assert nodes["VersusRun"]["next"] == ["VersusReturnHome"]
    assert "max_hit" not in nodes["VersusRun"]
    assert nodes["VersusReturnHome"]["custom_action"] == "VersusLiveFinalize"
    assert nodes["VersusReturnHome"]["next"] == ["VersusComplete"]
    params = nodes["VersusReturnHome"]["custom_action_param"]
    assert params["back_only"] is True
    assert params["back_acceleration_click_point"] == [1279, 719]
    assert params["home_node"] == "VersusHomeMarker"
    assert nodes["VersusComplete"]["custom_action_param"]["task_name"] == "VersusLive"
    assert nodes["VersusFailure"]["custom_action_param"]["reason_source"] == "latest"


def test_versus_home_live_click_reuses_the_known_good_navigation_contract():
    versus = load(ROOT / "resource" / "pipeline" / "versus_live.json")
    realtime = load(ROOT / "resource" / "pipeline" / "realtime_multi_live.json")
    shared_fields = {
        "recognition", "template", "threshold", "action",
        "custom_action", "target", "post_delay",
    }
    assert {k: versus["VersusHomeLive"][k] for k in shared_fields} == {
        k: realtime["RealtimeLiveHomeLive"][k] for k in shared_fields
    }


def test_versus_templates_are_deployed_and_nonempty():
    image_dir = ROOT / "resource" / "image" / "versus"
    required = {
        "live_entry.png",
        "room_search.png",
        "create_room.png",
        "room_type_activity.png",
        "room_type_free.png",
        "room_together.png",
        "song_unspecified.png",
        "song_random.png",
        "ready_button.png",
        "member_exit_title.png",
        "connect_failed_body.png",
        "room_match_wait.png",
    }
    assert required == {path.name for path in image_dir.glob("*.png")}
    assert all(
        cv2.imread(str(image_dir / name), cv2.IMREAD_COLOR) is not None
        for name in required
    )


def test_agent_server_registers_versus_action():
    source = (ROOT / "agent" / "server.py").read_text(encoding="utf-8")
    assert "import realtime.versus_action" in source


def test_versus_play_params_carry_the_versus_run_mode():
    params = versus_play_params({"difficulty": "Expert", "debug_recording": False,
                                 "diagnostic_trace": True, "opening_recording": False, "adaptive_diagnostics": False})
    assert params["run_mode"] == "versus"
    assert params["difficulty"] == "Expert"
    assert params["confirm_final_cover"] is True


def test_versus_settings_validation_and_defaults():
    try:
        settings = configure_versus_settings({"reset": True})
        assert settings["entry_method"] == "confirm"
        assert settings["room_type"] == "free"
        assert settings["count"] == 1
        assert settings["song_choice"] == "unspecified"
        with pytest.raises(ValueError):
            configure_versus_settings({"reset": True, "room_type": "legend"})
        with pytest.raises(ValueError):
            configure_versus_settings({"reset": True, "count": 1000})
        with pytest.raises(ValueError):
            configure_versus_settings({"reset": True, "song_choice": "bogus"})
    finally:
        configure_versus_settings({"reset": True})


def test_classify_room_type_matches_the_centred_card():
    for name, expected in (("room_type_activity", "activity"), ("room_type_free", "free")):
        card = cv2.imread(str(ROOT / "resource" / "image" / "versus" / f"{name}.png"),
                          cv2.IMREAD_COLOR)
        assert card is not None
        frame = np.zeros((720, 1280, 3), dtype="uint8")
        frame[140:140 + card.shape[0], 490:490 + card.shape[1]] = card
        assert classify_room_type(frame) == expected


def _room_card(room_type):
    card = imread_unicode(
        ROOT / "resource" / "image" / "versus" / f"room_type_{room_type}.png"
    )
    assert card is not None
    return card.copy()


def _room_card_frame(room_type="activity", *, dx=0, dy=0, rotate_cover=False):
    card = _room_card(room_type)
    if rotate_cover:
        # 用完全不同的图像覆盖轮换内容，保留两处固定房名。
        original = card.copy()
        card[:] = np.random.default_rng(28).integers(0, 256, card.shape, dtype=np.uint8)
        for x, y, w, h in ((70, 89, 192, 34), (37, 341, 218, 36)):
            card[y:y + h, x:x + w] = original[y:y + h, x:x + w]
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[140 + dy:545 + dy, 490 + dx:800 + dx] = card
    return frame


@pytest.mark.parametrize("room_type", ["activity", "free"])
@pytest.mark.parametrize("dx,dy", [(0, 0), (-8, -8), (8, 8), (-5, 6)])
def test_room_type_fixed_labels_survive_cover_rotation_and_small_offsets(room_type, dx, dy):
    frame = _room_card_frame(room_type, dx=dx, dy=dy, rotate_cover=True)
    assert classify_room_type(frame) == room_type


@pytest.mark.parametrize("room_type", ["activity", "free"])
def test_room_type_fixed_labels_survive_jpeg_compression(room_type):
    frame = _room_card_frame(room_type)
    frame[270:460, 510:780] = np.random.default_rng(35).integers(
        0, 256, (190, 270, 3), dtype=np.uint8
    )
    encoded, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 30])
    assert encoded
    assert classify_room_type(cv2.imdecode(data, cv2.IMREAD_COLOR)) == room_type


@pytest.mark.parametrize("case", ["dark", "side", "shifted", "mixed", "missing", "split-offset"])
def test_room_type_rejects_obscured_side_or_inconsistent_cards(case):
    frame = _room_card_frame()
    if case == "dark":
        frame = (frame * 0.35).astype(np.uint8)
    elif case == "side":
        frame[:] = 0
        frame[140:545, 100:410] = _room_card("activity")
        frame[140:545, 870:1180] = _room_card("free")
    elif case == "shifted":
        frame = _room_card_frame(dx=30)
    else:
        x, y, w, h = 37, 341, 218, 36
        frame[140 + y:140 + y + h, 490 + x:490 + x + w] = 0
        if case == "mixed":
            frame[140 + y:140 + y + h, 490 + x:490 + x + w] = _room_card("free")[y:y + h, x:x + w]
        elif case == "split-offset":
            frame = _room_card_frame(dx=-8)
            frame[140 + y:140 + y + h, 490 + x - 8:490 + x + w - 8] = 0
            frame[140 + y:140 + y + h, 490 + x + 8:490 + x + w + 8] = _room_card("activity")[y:y + h, x:x + w]
    assert classify_room_type(frame) is None


@pytest.mark.parametrize("frame", [None, np.zeros((0, 0, 3), np.uint8),
    np.zeros((720, 1280), np.uint8), np.zeros((720, 1280, 4), np.uint8),
    np.zeros((360, 640, 3), np.uint8), np.zeros((720, 1280, 3), np.float32)])
def test_room_type_rejects_invalid_frames(frame):
    assert classify_room_type(frame) is None


def test_room_type_rejects_missing_or_ambiguous_templates(monkeypatch):
    frame = _room_card_frame()
    card = _room_card("activity")
    for templates in (
        {"room_type_activity": card, "room_type_free": None},
        {"room_type_activity": card, "room_type_free": card},
    ):
        monkeypatch.setattr(versus, "_ROOM_TYPE_TEMPLATES", templates)
        assert classify_room_type(frame) is None


def _selection_flow(monkeypatch, frames, *, target="activity"):
    flow = versus.VersusLiveFlow.__new__(versus.VersusLiveFlow)
    flow.settings = {"room_type": target}
    flow.context = object()
    flow.room_recovery_trial = True
    flow.stopped = lambda: False
    images = iter(frames)
    last = frames[-1]
    flow.capture = lambda: next(images, last)
    flow.ensure_room_page = lambda: next(images, last)
    flow.visible = lambda image, name, *args: name in image["markers"]
    flow.clicks = []
    flow.click = flow.clicks.append
    flow.swipes = []
    monkeypatch.setattr(versus, "_maa_swipe", lambda *args: flow.swipes.append(args))
    monkeypatch.setattr(versus, "classify_room_type", lambda image: image["room"])
    monkeypatch.setattr(versus, "check_preplay_connection_failed", lambda *args: None)
    now = [0.0]
    def monotonic():
        now[0] += 1.0
        return now[0]
    monkeypatch.setattr(versus.time, "monotonic", monotonic)
    monkeypatch.setattr(versus.time, "sleep", lambda seconds: None)
    return flow


def _selection_frame(room="activity", markers=("room_search",)):
    return {"room": room, "markers": markers}


@pytest.mark.parametrize("target", ["activity", "free"])
def test_select_room_confirms_matching_card_without_another_capture(monkeypatch, target):
    flow = _selection_flow(monkeypatch, [_selection_frame(target)], target=target)
    flow.capture = lambda: pytest.fail("确认前不能额外抓帧复用不同画面")
    flow.verify_room_entry = lambda *args, **kwargs: None
    flow.select_room_type()
    assert flow.clicks == [versus.VERSUS_CONFIRM_POINT]
    assert not flow.swipes


@pytest.mark.parametrize("room,markers", [(None, ("room_search",)),
    ("activity", ()), ("activity", ("room_search", "room_match_wait"))])
def test_select_room_never_clicks_or_swipes_unknown_or_blocked_page(monkeypatch, room, markers):
    flow = _selection_flow(monkeypatch, [_selection_frame(room, markers)])
    with pytest.raises(RuntimeError, match="房型复核失败"):
        flow.select_room_type()
    assert not flow.clicks
    assert not flow.swipes


@pytest.mark.parametrize("target,other", [("activity", "free"), ("free", "activity")])
def test_select_room_swipes_only_known_other_card_then_confirms(monkeypatch, target, other):
    flow = _selection_flow(monkeypatch, [_selection_frame(other), _selection_frame(target)], target=target)
    flow.verify_room_entry = lambda *args, **kwargs: None
    flow.select_room_type()
    start, end = ((250, 360), (1050, 360)) if target == "activity" else ((1050, 360), (250, 360))
    assert flow.swipes == [(flow.context, start, end, 500)]
    assert flow.clicks == [versus.VERSUS_CONFIRM_POINT]


@pytest.mark.parametrize("room,markers,expected_clicks", [
    ("activity", ("room_search",), 2),
    ("free", ("room_search",), 0),
    (None, ("room_search",), 0),
    ("activity", (), 0),
])
def test_room_entry_reclick_requires_current_selection_and_target(monkeypatch, room, markers, expected_clicks):
    flow = _selection_flow(monkeypatch, [_selection_frame(room, markers)])
    try:
        flow.verify_room_entry("未入房", confirm_point=versus.VERSUS_CONFIRM_POINT)
    except versus.RoomEntryTransient:
        pass
    assert flow.clicks == [versus.VERSUS_CONFIRM_POINT] * expected_clicks


def test_room_entry_does_not_reclick_after_matching_popup(monkeypatch):
    flow = _selection_flow(monkeypatch, [
        _selection_frame("activity", ("room_search", "room_match_wait")),
        _selection_frame("activity"),
    ])
    with pytest.raises(versus.RoomEntryTransient):
        flow.verify_room_entry("未入房", confirm_point=versus.VERSUS_CONFIRM_POINT)
    assert not flow.clicks


def test_versus_action_only_references_existing_live_run_fields():
    """防护机械改名遗留：`run.<attr>` 必须是 LiveRunContext 的真实字段。

    竞演 action 由协力 action 改写而来，共享对象上的字段若被一并加上 `versus_`
    前缀，就会在真机上抛 AttributeError（`versus_prestart_image` 已踩过一次）。
    这里静态核对 `run.` 属性访问集合，避免同类问题再进真机。
    """
    source = (ROOT / "agent" / "realtime" / "versus_action.py").read_text(
        encoding="utf-8"
    )
    fields = {field.name for field in dataclasses.fields(LiveRunContext)}
    referenced = set(re.findall(r"\brun\.([a-z_][a-z0-9_]*)", source))
    unknown = referenced - fields
    assert not unknown, (
        f"versus_action.py 引用了不存在的 LiveRunContext 字段：{sorted(unknown)}"
    )
