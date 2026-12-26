import numpy as np

from agent.realtime import result_navigation as navigation
from agent.realtime.result_title_screen import _markers, identify_result_title_screen
from test_result_navigation import Clock, Job


def title_frame(*, quit_dialog=False, omit=None, gain=1.):
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    for i, (marker, (x, y, _w, _h)) in enumerate(_markers()):
        if i == omit or i == 2 and not quit_dialog:
            continue
        assert marker is not None
        h, w = marker.shape
        frame[y:y+h, x:x+w] = np.clip(marker[:, :, None] * gain, 0, 255).astype(np.uint8)
    return frame


def test_title_requires_two_independent_fixed_markers():
    assert identify_result_title_screen(title_frame()) == 'title-screen'
    assert identify_result_title_screen(title_frame(quit_dialog=True)) == 'title-exit-confirm'
    assert identify_result_title_screen(title_frame(gain=1.25)) == 'title-screen'
    assert identify_result_title_screen(title_frame(gain=.7)) == 'title-screen'
    for omitted in (0, 1):
        assert identify_result_title_screen(title_frame(quit_dialog=True, omit=omitted)) is None
    assert identify_result_title_screen(np.zeros((720, 1280, 3), np.uint8)) is None
    assert identify_result_title_screen(None) is None


def test_title_stops_before_back_and_does_not_report_terminal_success():
    clock, actions = Clock(), []
    class Controller:
        def post_click(self, *point):
            actions.append(('click', point))
            return Job()
        def post_click_key(self, *_args):
            raise AssertionError('标题页不能继续发BACK')
        def post_screencap(self):
            actions.append(('capture',))
            return Job(title_frame(quit_dialog=True))
    result = navigation.navigate_result_pages(
        Controller(), lambda: False, lambda _image: None,
        clock=clock.monotonic, sleeper=clock.sleep)
    assert result.status is navigation.ResultNavigationStatus.INTERRUPTED
    assert result.page_state == 'title-exit-confirm'
    assert result.back_attempts == 0 and result.elapsed_seconds < 1.
    assert [a[0] for a in actions] == ['click', 'capture']


def test_stopping_during_title_recognition_wins(monkeypatch):
    clock, stopped = Clock(), [False]
    def detect(_image):
        stopped[0] = True
        return 'title-screen'
    monkeypatch.setattr(navigation, 'identify_result_title_screen', detect)
    class Controller:
        def post_click(self, *_args):
            return Job()
        def post_screencap(self):
            return Job(title_frame())
        def post_click_key(self, *_args):
            raise AssertionError('人工停止后不能继续输入')
    result = navigation.navigate_result_pages(
        Controller(), lambda: stopped[0], lambda _image: None,
        clock=clock.monotonic, sleeper=clock.sleep)
    assert result.status is navigation.ResultNavigationStatus.STOPPED
