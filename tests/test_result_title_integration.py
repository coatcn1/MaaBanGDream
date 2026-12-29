from datetime import datetime, timezone
from itertools import chain, repeat
from types import SimpleNamespace

import numpy as np
import pytest

from agent import common_recover
from agent.realtime import profile_play_action as play
from agent.realtime.cooperative_action import CooperativeLiveFlow
from agent.realtime.engine import EngineStats
from agent.realtime.live_session import LiveRunContext, catalog_record_fields
from agent.realtime.medley_action import MedleyFlow
from agent.realtime.run_reporting import result_report_payload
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
    ctx = Context({"AutoLiveHomeMarker": [False, False, False] + [True] * 20,
                   "RecoveryHomeLiveMarker": [True] * 20,
                   "QuitConfirmCancel": [True, False, False, False, False],
                   "AutoLiveLoginScreenMarker": [True]})
    controller = ctx.tasker.controller
    title = title_frame()
    blank = np.zeros_like(title)
    controller.image = chain([title_frame(quit_dialog=True), title, title], repeat(blank))
    clock = Clock()
    monkeypatch.setattr(common_recover.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(common_recover, "lobby_entry_usable", lambda _: True)
    monkeypatch.setattr(common_recover, "_wait_unless_stopping", lambda _ctx, seconds: (clock.sleep(max(seconds, .1)), True)[1])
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


@pytest.mark.parametrize("title,expected", [('EXIST', 'EXIST'), (None, 'EXISTAAAA'), ('', 'EXISTAAAA')])
def test_catalog_title_is_only_used_for_reports(title, expected):
    chart = SimpleNamespace(title=title, bestdori_song_id=325)
    run = LiveRunContext("id", datetime.now(timezone.utc), "versus", "Expert",
        song_title="EXISTAAAA", song_title_confidence=.61, **catalog_record_fields(chart))
    result = result_report_payload(None, EngineStats(10, 7, False, completed=True),
        timing_offset_ms=108, suggested_timing_offset_ms=None, run_context=run,
        result_status="title_interrupted")
    assert result["completed"] and not result["valid"] and not result["eligible_for_profile_acceptance"]
    assert result["song_title"] == result["session"]["song_title"] == expected
    assert result["session"]["observed_song_title"] == run.song_title == 'EXISTAAAA'
    assert result["session"]["observed_song_title_confidence"] == run.song_title_confidence == .61
    assert result["bestdori_song_id"] == (325 if title else None)
    metadata = []
    play._recorder_update_metadata(SimpleNamespace(update_session_metadata=metadata.append), run)
    assert metadata == [result['session']]
