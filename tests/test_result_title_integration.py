from types import SimpleNamespace

import numpy as np
import pytest

from agent import common_recover
from agent.realtime import profile_play_action as play
from agent.realtime.cooperative_action import CooperativeLiveFlow
from agent.realtime.medley_action import MedleyFlow
from agent.realtime.versus_action import VersusLiveFlow
from test_common_recover import Context, argv
from test_result_navigation import Clock, Job
from test_result_title_exit import title_frame


@pytest.mark.parametrize("cooperative", [False, True])
@pytest.mark.parametrize("dialog", [True, False])
def test_title_return_interrupts_before_reading_scores_or_back(cooperative, dialog):
    clock = Clock()
    controller = SimpleNamespace(
        post_click=lambda *args: Job(), post_screencap=lambda: Job(title_frame(quit_dialog=dialog)),
        post_click_key=lambda *_: pytest.fail('标题页不能发送 BACK'))
    outcome = play.collect_result(controller, lambda: False, robust_navigation=True,
        cooperative_mode=cooperative, clock=clock.monotonic, sleeper=clock.sleep)
    assert outcome.status is play.ResultCollectionStatus.INTERRUPTED
    assert outcome.page_state == ('title-exit-confirm' if dialog else 'title-screen')
    assert outcome.result is None and outcome.elapsed_seconds < 1.


@pytest.mark.parametrize("back_only", [False, True])
def test_title_return_cancels_exit_and_waits_for_login_without_back(monkeypatch, back_only):
    ctx = Context({"AutoLiveHomeMarker": [False, False, False, True],
                   "QuitConfirmCancel": [True, False, False, False, False],
                   "AutoLiveLoginScreenMarker": [True]})
    controller = ctx.tasker.controller
    title = title_frame()
    blank = np.zeros_like(title)
    controller.image = iter([title_frame(quit_dialog=True), title, title, blank, blank])
    monkeypatch.setattr(common_recover, "_wait_unless_stopping", lambda *_: True)
    if back_only:
        assert common_recover.CommonRecover().run(ctx, argv(home_node="AutoLiveHomeMarker",
            back_only=True, modal_cancel_nodes=["QuitConfirmCancel"], restart_limit=0))
    else:
        assert play._recover_completed_result(ctx, title_return=True)
    assert controller.keys == []
    assert controller.clicks == [(25, 40), (640, 635)]
    assert not controller.stops and not controller.starts


@pytest.mark.parametrize("flow", [VersusLiveFlow, CooperativeLiveFlow])
def test_late_title_page_is_not_a_room_or_successful_home(flow):
    runner = SimpleNamespace(wait_for=lambda *a, **kw: (None, title_frame(quit_dialog=True)))
    with pytest.raises(RuntimeError, match='标题页'):
        flow.wait_for_post_score_destination(runner, ('room_search',), timeout=1)


def test_medley_title_does_not_fabricate_missing_result():
    sentinel = object()
    session = {'results_completed': 1}
    def recover(current, *, results_completed, reason):
        assert current is session and results_completed == 1 and '标题页' in reason
        return sentinel
    runner = SimpleNamespace(capture=lambda: title_frame(quit_dialog=True),
                             continue_after_result_error=recover)
    assert MedleyFlow._collect_results(runner, session, ()) is sentinel
