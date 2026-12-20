from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agent.realtime.exchange_shop import ExchangeReader, ExchangeStopped, REGIONS
from agent.realtime import exchange_shop_navigation as nav
from agent.realtime.vision_io import imread_unicode


ROOT = Path(__file__).resolve().parents[1]


def test_exchange_resource_inventory_and_animation_dimensions():
    paths = list((ROOT / "resource/image/exchange_shop").glob("*.png"))
    assert {path.stem for path in paths} == (
        set(REGIONS) | set(nav._ANIMATION_REGIONS) | {"draw_confirm_currency", "main_currency"})
    for name, (_, _, w, h) in nav._ANIMATION_REGIONS.items():
        assert nav._animation_templates()[name].shape == (h, w, 3)


def settings_image():
    reader = ExchangeReader()
    image = np.full((720, 1280, 3), 255, np.uint8)
    for name in ("settings_title", "settings_all", "settings_special", "settings_close",
                 "settings_off_all", "settings_off_special"):
        x, y, w, h = REGIONS[name]
        image[y:y+h, x:x+w] = reader.templates[name]
    for y in (222, 408):
        image[y-6:y+6, 199:211] = 250
    return image


def enable_row(image, y):
    image[y-6:y+6, 199:211] = image[y-6:y+6, 321:333].copy()
    image[y-6:y+6, 321:333] = 250


def settings_ui(monkeypatch, enabled=(), *, ignored=False):
    image = settings_image()
    for y in enabled:
        enable_row(image, y)
    clicks = []
    ui = SimpleNamespace(last_frame=image, reader=ExchangeReader(), navigation={},
                         context=SimpleNamespace(tasker=SimpleNamespace(stopping=False)), sleep=lambda _: None)
    def stopped():
        if ui.context.tasker.stopping:
            raise ExchangeStopped("停止")
    ui.stopped = stopped
    ui.main_ready = lambda: (18, 80, 180, 1, None)
    ui.open_from_main = lambda *args: ui.reader.settings(ui.last_frame)
    ui.capture_new = lambda: ui.last_frame
    ui.stable = lambda page, read: read(ui.last_frame) if page == "settings" else ui.main_ready()
    ui.close_verified = lambda *args: clicks.append(args[3])
    def click(x, y):
        clicks.append((x, y))
        if not ignored:
            image[y-6:y+6, 321:333] = (125, 75, 255)
            image[y-6:y+6, 199:211] = 250
        return SimpleNamespace(wait=lambda: None, succeeded=True)
    ui.context.tasker.controller = SimpleNamespace(post_click=click)
    monkeypatch.setattr(nav, "require_game_foreground", lambda _: None)
    return ui, clicks


@pytest.mark.parametrize("enabled", ((), (222,), (408,), (222, 408)))
def test_settings_corrects_only_enabled_rows_and_rechecks(monkeypatch, enabled):
    ui, clicks = settings_ui(monkeypatch, enabled)
    nav.check_settings(ui)
    assert clicks == [(327, y) for y in enabled] + [(640, 603)]
    assert ui.reader.settings(ui.last_frame) == (True, True)


def test_settings_ambiguous_radio_has_no_click(monkeypatch):
    ui, clicks = settings_ui(monkeypatch, (222,))
    ui.last_frame[216:228, 199:211] = 0
    with pytest.raises(ValueError, match="单选状态不明确"):
        nav.check_settings(ui)
    assert clicks == []


def test_settings_delivery_exhaustion_blocks_consumption(monkeypatch):
    ui, clicks = settings_ui(monkeypatch, (222,), ignored=True)
    with pytest.raises(RuntimeError, match="未成功关闭"):
        nav.check_settings(ui)
    assert clicks == [(327, 222)] * 3


def test_settings_delayed_delivery_becomes_correct_during_guard(monkeypatch):
    ui, clicks = settings_ui(monkeypatch, (222,))
    def guard(_):
        ui.last_frame[216:228, 321:333] = (125, 75, 255)
        ui.last_frame[216:228, 199:211] = 250
    monkeypatch.setattr(nav, "require_game_foreground", guard)
    nav.check_settings(ui)
    assert clicks == [(640, 603)]


@pytest.mark.parametrize("occlusion_at", ("after_click", "guard", "both"))
def test_settings_waits_through_old_occluded_correct_frames_without_reclick(monkeypatch,occlusion_at):
    ui, clicks = settings_ui(monkeypatch, (222,408))
    both_on=ui.last_frame.copy()
    first_off=settings_image()
    enable_row(first_off,408)
    both_off=settings_image()
    occluded=first_off.copy()
    x,y,w,h=REGIONS["settings_all"]
    occluded[y:y+h,x:x+w]=0
    frames=[]
    fallback=[both_on]
    def capture():
        ui.stopped()
        ui.last_frame=(frames.pop(0) if frames else fallback[0]).copy()
        return ui.last_frame
    ui.capture_new=capture
    def click(x,y):
        clicks.append((x,y))
        if y==222:
            fallback[0]=first_off
            frames.extend([both_on,both_on]+([occluded] if occlusion_at!="guard" else [])+[first_off,first_off])
        else:
            fallback[0]=both_off
            frames.extend([first_off,first_off,occluded,both_off,both_off])
        return SimpleNamespace(wait=lambda:None,succeeded=True)
    def guard(_):
        if clicks and occlusion_at!="after_click":
            frames[:0]=[occluded,occluded,first_off,first_off]
    ui.context.tasker.controller.post_click=click
    monkeypatch.setattr(nav,"require_game_foreground",guard)
    nav.check_settings(ui)
    assert clicks==[(327,222),(327,408),(640,603)]
    assert nav._radio_states(ui)==(True,True)


def test_settings_occlusion_exhaustion_never_reclicks_confirmed_row(monkeypatch):
    ui,clicks=settings_ui(monkeypatch,(222,408))
    original_click=ui.context.tasker.controller.post_click
    def click(x,y):
        job=original_click(x,y)
        px,py,w,h=REGIONS["settings_all"]
        ui.last_frame[py:py+h,px:px+w]=0
        return job
    ui.context.tasker.controller.post_click=click
    with pytest.raises(ValueError,match="稳定读取耗尽"):
        nav.check_settings(ui)
    assert clicks==[(327,222)]


@pytest.mark.parametrize("phase", ("stop", "page"))
def test_settings_guard_change_prevents_click(monkeypatch, phase):
    ui, clicks = settings_ui(monkeypatch, (222,))
    def guard(_):
        if phase == "stop":
            ui.context.tasker.stopping = True
        else:
            ui.last_frame[:] = 0
    monkeypatch.setattr(nav, "require_game_foreground", guard)
    with pytest.raises((ExchangeStopped, ValueError)):
        nav.check_settings(ui)
    assert clicks == []


def animation_image():
    image = np.zeros((720, 1280, 3), np.uint8)
    for name, (x, y, w, h) in nav._ANIMATION_REGIONS.items():
        image[y:y+h, x:x+w] = nav._animation_templates()[name]
    return image


def animation_ui(monkeypatch):
    ui, clicks = settings_ui(monkeypatch)
    ui.last_frame = animation_image()
    ui.reader.page = lambda *args: False
    ui.operation = {"action": "draw", "phase": "submitted", "submit_gesture": {"succeeded": True}}
    ui.monotonic = lambda: ui.now
    ui.now = 0
    ui.context.tasker.controller.post_click = lambda *point: (
        clicks.append(point) or SimpleNamespace(wait=lambda: None, succeeded=True))
    return ui, clicks


def test_animation_skip_is_bounded_and_spaced(monkeypatch):
    ui, clicks = animation_ui(monkeypatch)
    assert nav.try_skip_animation(ui)
    assert not nav.try_skip_animation(ui)
    for index in range(1, 8):
        ui.now = index
        assert nav.try_skip_animation(ui) == (index < 4)
    assert clicks == [(110, 630)] * 4


@pytest.mark.parametrize("failure", ("status", "exception", "stop"))
def test_animation_input_failure_only_degrades_optional_skip(monkeypatch, failure):
    ui, clicks = animation_ui(monkeypatch)
    def click(*point):
        clicks.append(point)
        if failure == "exception":
            raise RuntimeError("输入异常")
        if failure == "stop":
            ui.context.tasker.stopping = True
        return SimpleNamespace(wait=lambda: None, succeeded=False)
    ui.context.tasker.controller.post_click = click
    if failure == "stop":
        with pytest.raises(ExchangeStopped):
            nav.try_skip_animation(ui)
    else:
        assert not nav.try_skip_animation(ui)
        assert ui.operation["phase"] == "submitted"
        assert ui.operation["animation_skip"]["degraded"]
        ui.now = 10
        assert not nav.try_skip_animation(ui)
    assert clicks == [(110, 630)]


def test_animation_menu_signature_ignores_new_badge(monkeypatch):
    ui, clicks = animation_ui(monkeypatch)
    ui.last_frame[:63, 1234:] = 250
    assert nav.try_skip_animation(ui)
    assert clicks == [(110, 630)]


@pytest.mark.parametrize("change", ("missing_submit", "failed_submit", "wrong_action", "wrong_phase",
                                      "missing_template", "known_page", "guard_page", "stop"))
def test_animation_has_no_input_without_current_authorization(monkeypatch, change):
    ui, clicks = animation_ui(monkeypatch)
    if change == "missing_submit":
        ui.operation = None
    elif change == "failed_submit":
        ui.operation["submit_gesture"]["succeeded"] = False
    elif change == "wrong_action":
        ui.operation["action"] = "reset"
    elif change == "wrong_phase":
        ui.operation["phase"] = "result_verified"
    elif change == "missing_template":
        ui.last_frame[20:86, 18:86] = 0
    elif change == "known_page":
        ui.reader.page = lambda *args: True
    elif change == "guard_page":
        monkeypatch.setattr(nav, "require_game_foreground", lambda _: ui.last_frame.fill(0))
    else:
        monkeypatch.setattr(nav, "require_game_foreground", lambda _: setattr(ui.context.tasker, "stopping", True))
    if change == "stop":
        with pytest.raises(ExchangeStopped):
            nav.try_skip_animation(ui)
    else:
        assert not nav.try_skip_animation(ui)
    assert clicks == []


FRAMES = ROOT / ".local/box-device-1217/single-ten-v2"


@pytest.mark.skipif(not FRAMES.exists(), reason="实拍帧保存在本地，不入库")
def test_offline_real_animation_frames_accept_only_29_through_33():
    ui = SimpleNamespace(stopped=lambda: None, reader=ExchangeReader())
    accepted = []
    for path in sorted(FRAMES.glob("frame-*.png")):
        ui.last_frame = imread_unicode(path)
        if nav._animation_frame(ui):
            accepted.append(path.stem)
    assert accepted == [f"frame-{index:04}" for index in range(29, 34)]


@pytest.mark.parametrize("path", (".local/exchange-shop-20261024/settings-page.png",
                                  ".local/box-device-1217/single-ten-v2/frame-0004.png"))
def test_offline_real_settings_and_simulated_on_radio(path):
    image = imread_unicode(ROOT / path)
    if image is None:
        pytest.skip("实拍帧保存在本地，不入库")
    ui = SimpleNamespace(last_frame=image, stopped=lambda: None, reader=ExchangeReader())
    assert nav._radio_states(ui) == (True, True)
    enable_row(image, 222)
    assert nav._radio_states(ui) == (False, True)
    enable_row(image, 408)
    assert nav._radio_states(ui) == (False, False)


def test_offline_real_click_star_is_waited_out_before_second_correction(monkeypatch):
    failure=imread_unicode(ROOT/".local/shop-20261220/live/20261220-231431-12e014b6/013-failure-last-frame.png")
    final=imread_unicode(ROOT/".local/shop-20261220/live/20261220-231604-c816e351/003-recovery-off-1.png")
    if failure is None or final is None:
        pytest.skip("实拍失败帧保存在本地，不入库")
    ui,clicks=settings_ui(monkeypatch,(408,))
    clean=failure.copy()
    x,y,w,h=REGIONS["settings_all"]
    clean[y:y+h,x:x+w]=ui.reader.templates["settings_all"]
    ui.last_frame=failure.copy()
    assert not ui.reader.page(ui.last_frame,"settings")
    frames=[failure,failure,clean,clean]
    final_occluded=final.copy()
    final_occluded[391:397,370:380]=0
    assert ui.reader.settings(final)==(True,True)
    ui.last_frame=final_occluded
    assert nav._radio_states(ui)==(True,True)
    assert ui.reader.settings(final_occluded)!=(True,True)
    ui.open_from_main=lambda *args:(True,False)
    base_click=ui.context.tasker.controller.post_click
    def capture():
        if frames:
            ui.last_frame=frames.pop(0).copy()
        return ui.last_frame
    def click(x,y):
        assert (x,y)==(327,408)
        job=base_click(x,y)
        frames.extend([clean,clean,final_occluded,final_occluded,final,final])
        return job
    ui.capture_new=capture
    ui.context.tasker.controller.post_click=click
    nav.check_settings(ui)
    assert clicks==[(327,408),(640,603)]
