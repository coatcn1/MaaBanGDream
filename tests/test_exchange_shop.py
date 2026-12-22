from dataclasses import replace
import json
import os
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from agent.realtime.exchange_shop import (
    ExchangeFlow, ExchangeReader, ExchangeShopConfigure, ExchangeShopRun,
    ExchangeStopped, ExchangeUI, ExchangeBudget, validate_options, _OPTIONS,
)
from agent.realtime.exchange_shop_policy import BoxState, THRESHOLDS, decide, validate_draw, validate_reset


def state(**changes):
    return replace(BoxState(19, 180, 180, 10, 1, 30822), **changes)


@pytest.mark.parametrize("total", (180, 230))
@pytest.mark.parametrize("y", (1, 2, 3, 4, 5, 6, 7, 8))
def test_long_run_threshold_continues_through_maximum(total, y):
    threshold = THRESHOLDS[total][y-1]
    base = state(total=total, remaining=threshold, cans=y, special=0)
    assert decide(replace(base, remaining=threshold-1)).action == "draw"
    assert decide(base).action == "draw"
    assert decide(replace(base, remaining=threshold+1)).action == "reset"


@pytest.mark.parametrize("y", (9, 10))
def test_many_cans_only_requests_next_ten(y):
    assert decide(state(cans=y)).amount == 10
    assert decide(state(cans=y)).max_steps is None


def test_zero_cans_requires_special_unlock_and_empty_box_waits():
    assert decide(state(cans=0, special=0)).action == "reset"
    assert decide(state(cans=0, special=1)).action == "draw"
    assert decide(state(remaining=0, cans=0, special=0)).action == "wait"
    assert decide(state(remaining=5, cans=1, special=1)).amount == 5


def test_no_obsolete_n_countdown():
    assert decide(state(remaining=50,cans=1,special=0),budget=20).max_steps is None


@pytest.mark.parametrize("changes", ({"remaining":181}, {"cans":11}, {"special":2},
    {"currency":-1}, {"box":0}, {"remaining":5,"cans":6}, {"total":200}, {"cans":True}))
def test_bad_state_rejected(changes):
    with pytest.raises(ValueError):
        decide(state(**changes))


class UI:
    def __init__(self, states, fail_draw=False):
        self.initial_currency=states[0].currency
        self.states = iter(states)
        self.actions = []
        self.fail_draw = fail_draw

    def stopped(self):
        pass

    def initialize_budget(self, automatic):
        return self.initial_currency if automatic else None

    def check_settings(self):
        self.actions.append("settings")

    def read_state(self):
        self.actions.append("read")
        return next(self.states)

    def begin_operation(self,operation_id,before,decision,budget):
        self.operation={"operation_id":operation_id,"before":before.__dict__,"phase":"pool_verified"}

    def complete_operation(self,after):
        self.operation["after"]=after.__dict__
        return self.operation

    def commit_operation(self):
        self.operation["phase"]="completed"

    def draw_once(self, amount):
        self.actions.append(("draw",amount))
        if self.fail_draw:
            raise TimeoutError("unknown draw result")

    def reset_once(self):
        self.actions.append("reset")


def flow(ui, tmp_path, **options):
    return ExchangeFlow(ui, {"execute":True} | options, report=lambda text:None)


def test_preview_performs_zero_consumption(tmp_path):
    ui = UI([state()])
    assert flow(ui,tmp_path,execute=False).run()
    assert ui.actions == ["read"]
    assert not (tmp_path/"ledger.json").exists()


def test_budget_cumulative_and_each_ten_reads_again(tmp_path):
    ui = UI([state(),state(remaining=170,currency=30722,cans=9),state(remaining=160,currency=30622,cans=8)])
    f=flow(ui,tmp_path,max_draws=25)
    assert f.run()
    assert f.draws == 20
    assert ui.actions.count(("draw",10)) == 2
    assert ui.actions.count("read") == 3


@pytest.mark.parametrize("amount,budget", ((10,9),(5,4)))
def test_no_single_draw_to_fill_budget(tmp_path,amount,budget):
    ui=UI([state(remaining=amount,cans=1)])
    assert flow(ui,tmp_path,max_draws=budget).run()
    assert not any(isinstance(a,tuple) for a in ui.actions)


def test_tail_cost_and_insufficient_currency_keep_balance(tmp_path):
    ui=UI([state(remaining=5,cans=1,currency=50),state(box=20,currency=0)])
    assert flow(ui,tmp_path,max_draws=5).run()
    assert ("draw",5) in ui.actions
    ui=UI([state(currency=99)])
    assert flow(ui,tmp_path).run()
    assert ("draw",10) not in ui.actions


def test_special_zero_unlocks_reset_then_draws_are_rechecked(tmp_path):
    ui=UI([state(cans=0,special=0),state(box=20),state(box=20,remaining=170,cans=9,currency=30722)])
    assert flow(ui,tmp_path,max_draws=10).run()
    assert ui.actions == ["settings","read","reset","read",("draw",10),"read"]


@pytest.mark.parametrize("options", ({"execute":1},{"max_draws":True},{"max_draws":-1},{"mode":"other"}))
def test_options_strict(options):
    with pytest.raises(ValueError):validate_options(options)


def test_reader_rejects_wrong_page_and_dimmed_overlay():
    reader=ExchangeReader()
    with pytest.raises(ValueError):reader.main(np.zeros((720,1280,3),np.uint8))
    with pytest.raises(ValueError):reader.contents(np.zeros((720,1280,3),np.uint8))


def test_low_confidence_and_invalid_ocr_are_not_guessed():
    reader=ExchangeReader(ocr=lambda *a,**k:SimpleNamespace(text="10/10",confidence=.89))
    with pytest.raises(ValueError):reader.ratio(None,"cans",(0,0,10,10),(10,))
    reader.ocr=lambda *a,**k:SimpleNamespace(text="1O/10",confidence=.999)
    with pytest.raises(ValueError):reader.ratio(None,"cans",(0,0,10,10),(10,))


def test_stop_before_capture_recognition_and_callback_is_neutral(tmp_path):
    context=SimpleNamespace(tasker=SimpleNamespace(stopping=True))
    captures=[]
    ui=ExchangeUI(context,capture=lambda context:captures.append(True))
    with pytest.raises(ExchangeStopped):ui.stable("main")
    assert captures == []
    assert ExchangeShopRun().run(context,SimpleNamespace())
    assert ExchangeShopConfigure().run(context,SimpleNamespace())


def test_stop_after_foreground_check_does_not_click(monkeypatch):
    clicks=[]
    context=SimpleNamespace(tasker=SimpleNamespace(stopping=False,controller=SimpleNamespace(post_click=lambda *p:clicks.append(p))))
    ui=ExchangeUI(context)
    def foreground(controller):context.tasker.stopping=True
    monkeypatch.setattr("agent.realtime.exchange_shop.require_game_foreground",foreground)
    with pytest.raises(ExchangeStopped):ui.click(1,2)
    assert clicks == []


def test_stop_during_capture_prevents_recognition():
    context=SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    recognition=[]
    reader=SimpleNamespace(page=lambda *args:recognition.append(True),readings={})
    def capture(context):
        context.tasker.stopping=True
        return np.zeros((720,1280,3),np.uint8)
    ui=ExchangeUI(context,reader=reader,capture=capture)
    with pytest.raises(ExchangeStopped):ui.stable("main")
    assert recognition == []


def test_stop_during_consumption_keeps_memory_stage_and_no_followup(tmp_path):
    ui=UI([state()])
    def draw(amount):
        ui.actions.append(("draw",amount))
        raise ExchangeStopped()
    ui.draw_once=draw
    with pytest.raises(ExchangeStopped):flow(ui,tmp_path).run()
    assert ui.actions == ["settings","read",("draw",10)]
    assert not (tmp_path/"ledger.json").exists()


def test_stable_requires_two_matching_new_frames():
    context=SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    captures=[]
    reader=SimpleNamespace(page=lambda image,name:True,readings={})
    ui=ExchangeUI(context,reader=reader,capture=lambda context:captures.append(True),sleep=lambda seconds:None)
    reads=iter([1,2,2])
    assert ui.stable("main",lambda image:next(reads)) == 2
    assert len(captures)==3


def test_config_is_current_task_only_and_run_cleans_it(monkeypatch):
    context=SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    argv=SimpleNamespace(task_detail=SimpleNamespace(task_id=1701),custom_action_param='{"reset":true,"mode":"auto"}')
    assert ExchangeShopConfigure().run(context,argv)
    argv.custom_action_param='{"max_draws":30}'
    assert ExchangeShopConfigure().run(context,argv)
    assert _OPTIONS[1701]=={"mode":"auto","execute":False,"continue_result":False,"max_draws":30,"currency_budget":0}
    def stop_ui(context):raise ExchangeStopped()
    monkeypatch.setattr("agent.realtime.exchange_shop.ExchangeUI",stop_ui)
    assert ExchangeShopRun().run(context,argv)
    assert 1701 not in _OPTIONS


def test_unknown_confirmation_is_never_clicked(monkeypatch):
    context=SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    ui=ExchangeUI(context);ui.current_state=state()
    clicks=[]
    values=iter([((19,180,180,1,30822),(10,100))])
    def stable(*args,**kwargs):
        value=next(values)
        if isinstance(value,Exception):raise value
        return value
    ui.stable=stable;ui.click=lambda *p:clicks.append(p)
    ui.open_from_main=lambda *a,**k:(_ for _ in ()).throw(RuntimeError("unknown popup"))
    with pytest.raises(RuntimeError):ui.draw_once(10)
    assert clicks == []


def test_confirmation_balance_mismatch_is_never_confirmed():
    context=SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    ui=ExchangeUI(context);ui.current_state=state()
    clicks=[];values=iter([((19,180,180,1,30822),(10,100))])
    ui.stable=lambda *a,**k:next(values);ui.click=lambda *p:clicks.append(p)
    ui.open_from_main=lambda *a,**k:(10,100,30822,30723)
    with pytest.raises(RuntimeError):ui.draw_once(10)
    assert clicks == []


def test_complete_draw_only_clicks_right_result_close():
    context=SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    ui=ExchangeUI(context);ui.current_state=state()
    values=iter([((19,180,180,1,30822),(10,100)),30722,(19,170,180,1,30722)])
    clicks=[];ui.stable=lambda *a,**k:next(values);ui.click=lambda *p:clicks.append(p)
    ui.open_from_main=lambda *a,**k:ui.click(1025,618) or (10,100,30822,30722)
    ui.submit_draw=lambda expected:ui.click(770,525)
    ui.draw_once(10)
    assert clicks == [(1025,618),(770,525),(1068,648)]


def test_policy_logs_explain_unlimited_and_rechecking(tmp_path):
    messages=[]
    assert ExchangeFlow(UI([state()]),{"execute":False},report=messages.append).run()
    assert "可用预算=3082抽" in messages[0] and "重读并重算" in messages[0]
    assert "N=" not in messages[0]
    assert "抽数上限=不限" in messages[0]
    assert "None" not in "".join(messages)


def reset_ui(frames):
    context=SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    def page(image,name):
        if name=="main":return isinstance(image,tuple)
        if name=="reset_done":return isinstance(image,str) and image in ("done","wrong_done")
        return True
    reader=SimpleNamespace(main=lambda image:image,page=page,matches=lambda *args:True,
        reset_confirmation=lambda image:True,reset_done=lambda image:image=="done",readings={})
    sequence=iter(frames);captures=[]
    def capture(context):
        value=next(sequence);captures.append(value);return value
    ui=ExchangeUI(context,reader=reader,capture=capture,sleep=lambda seconds:None)
    ui.current_state=state(remaining=140,cans=7,special=0,currency=30422)
    clicks=[];ui.click=lambda *p:clicks.append(p)
    return ui,clicks,captures


def test_reset_waits_through_two_old_box_frames_then_new_box():
    old=(19,140,180,0,30422);new=(20,180,180,1,30422)
    ui,clicks,captures=reset_ui([old,old,True,True,old,old,new,new])
    ui.reset_once()
    assert clicks == [(773,465),(769,526)]
    assert len(captures)==8 and captures[-2:]==[new,new]


def test_reset_wait_exhaustion_never_resends_confirmation():
    old=(19,140,180,0,30422)
    ui,clicks,captures=reset_ui([old,old,True,True]+[old]*100)
    with pytest.raises(RuntimeError,match="未稳定"):ui.reset_once()
    assert clicks == [(773,465),(769,526)]
    assert len(captures)==104


@pytest.mark.parametrize("box", (state(remaining=140,cans=7,special=1),state(remaining=0,cans=0,special=0)))
def test_reset_refuses_locked_special_or_empty_box(box):
    ui,clicks,captures=reset_ui([]);ui.current_state=box
    with pytest.raises(RuntimeError,match="不允许手动换箱"):ui.reset_once()
    assert clicks == [] and captures == []


def test_reset_main_change_or_disabled_button_blocks_before_open():
    ui,clicks,_=reset_ui([(19,130,180,0,30422)]*2)
    with pytest.raises(RuntimeError,match="主页面已变化"):ui.reset_once()
    assert clicks == []
    ui,clicks,_=reset_ui([(19,140,180,0,30422)]*2)
    ui.reader.matches=lambda *args:False
    with pytest.raises(RuntimeError,match="按钮未确认可用"):ui.reset_once()
    assert clicks == []


def test_unknown_reset_popup_never_confirms():
    old=(19,140,180,0,30422)
    ui,clicks,_=reset_ui([old,old]+[False]*10)
    def reject(image):raise ValueError("这是交换确认")
    ui.reader.reset_confirmation=reject
    with pytest.raises(RuntimeError):ui.reset_once()
    assert clicks == [(773,465)]


@pytest.mark.parametrize("stop_at", ((773,465),(769,526)))
def test_reset_stop_sends_no_followup_input(stop_at):
    old=(19,140,180,0,30422)
    ui,clicks,_=reset_ui([old,old,True,True])
    def click(*target):
        clicks.append(target)
        if target==stop_at:ui.context.tasker.stopping=True
    ui.click=click
    with pytest.raises(ExchangeStopped):ui.reset_once()
    assert clicks[-1]==stop_at


def test_reset_success_prompt_acknowledges_once_then_checks_new_main():
    old=(19,140,180,0,30422);new=(20,180,180,1,30422)
    ui,clicks,captures=reset_ui([old,old,True,True,"done","done",new,new])
    ui.reset_once()
    assert clicks == [(773,465),(769,526),(640,448)]
    assert captures[-2:]==[new,new]


def test_finish_reset_only_acknowledges_and_never_sends_reset_confirmation():
    new=(20,180,180,1,30422)
    ui,clicks,_=reset_ui(["done","done",new,new])
    assert ui.finish_reset_result(ui.current_state)==new
    assert clicks == [(640,448)]


def test_reset_without_success_prompt_still_accepts_new_main():
    new=(20,180,180,1,30422)
    ui,clicks,_=reset_ui([new,new])
    assert ui.finish_reset_result(ui.current_state)==new
    assert clicks == []


def test_repeated_reset_done_only_acknowledged_once():
    new=(20,180,180,1,30422)
    ui,clicks,_=reset_ui(["done"]*4+[new,new])
    assert ui.finish_reset_result(ui.current_state)==new
    assert clicks == [(640,448)]
    ui,clicks,_=reset_ui(["done"]*100)
    with pytest.raises(RuntimeError,match="未稳定"):ui.finish_reset_result(ui.current_state)
    assert clicks == [(640,448)]


def test_wrong_or_unknown_reset_done_sends_no_acknowledgement():
    for frame in ("wrong_done","unknown"):
        ui,clicks,_=reset_ui([frame]*100)
        with pytest.raises(RuntimeError,match="未稳定"):ui.finish_reset_result(ui.current_state)
        assert clicks == []


def test_stop_before_reset_ack_sends_no_input():
    ui,clicks,_=reset_ui(["done","done"])
    capture=ui.capture;count=0
    def stop_capture(context):
        nonlocal count
        count+=1
        image=capture(context)
        if count==2:context.tasker.stopping=True
        return image
    ui.capture=stop_capture
    with pytest.raises(ExchangeStopped):ui.finish_reset_result(ui.current_state)
    assert clicks == []


def test_stop_during_reset_ack_prevents_followup_capture_or_input():
    ui,clicks,captures=reset_ui(["done","done"])
    def click(*target):
        clicks.append(target);ui.context.tasker.stopping=True
    ui.click=click
    with pytest.raises(ExchangeStopped):ui.finish_reset_result(ui.current_state)
    assert clicks == [(640,448)] and len(captures)==2


FIXTURES=Path(__file__).resolve().parents[1]/".local/exchange-shop-20261024"


@pytest.mark.skipif(not (FIXTURES/"contents-page.png").exists(),reason="本地真实截图不入库")
def test_local_real_pages_use_production_ocr():
    from agent.realtime.vision_io import imread_unicode
    reader=ExchangeReader()
    main=imread_unicode(FIXTURES/"main-after-contents.png")
    assert reader.main(main)==(19,180,180,1,30822)
    assert reader.contents(imread_unicode(FIXTURES/"contents-page.png"))==(180,180,10,1)
    assert reader.settings(imread_unicode(FIXTURES/"settings-page.png"))==(True,True)
    with pytest.raises(ValueError):reader.main((main.astype(float)*.6).astype(np.uint8))


@pytest.mark.skipif(not (FIXTURES/"ten-01-result.png").exists(),reason="本地消费样本不入库")
def test_local_real_confirmation_and_result_exclude_animation():
    from agent.realtime.vision_io import imread_unicode
    reader=ExchangeReader()
    for file in ("ten-01-early.png","ten-01-late.png"):
        assert reader.draw_confirmation(imread_unicode(FIXTURES/file))==(10,100,30822,30722)
    assert reader.draw_result(imread_unicode(FIXTURES/"ten-01-result.png"))==30722
    for file in ("main-after-contents.png","ten-01-early.png","ten-01-reward-early.png","ten-01-reward-late.png"):
        with pytest.raises(ValueError):reader.draw_result(imread_unicode(FIXTURES/file))


@pytest.mark.skipif(not (FIXTURES/"ten-01-main-stable.png").exists(),reason="本地消费样本不入库")
def test_local_post_draw_reconciliation_rejects_sliding_panel():
    from agent.realtime.vision_io import imread_unicode
    reader=ExchangeReader()
    assert reader.main(imread_unicode(FIXTURES/"ten-01-main-stable.png"))==(19,170,180,1,30722)
    assert reader.contents(imread_unicode(FIXTURES/"ten-01-contents.png"))==(170,180,10,1)
    with pytest.raises(ValueError):reader.main(imread_unicode(FIXTURES/"ten-01-main.png"))
    validate_draw(state(),state(remaining=170,currency=30722),10)


@pytest.mark.skipif(not (FIXTURES/"replay/device-v3-failure.png").exists(),reason="本地特别礼物已获得截图不入库")
def test_local_special_zero_uses_tight_roi_without_lowering_confidence():
    from agent.realtime.song_title_ocr import recognize_song_title
    from agent.realtime.vision_io import imread_unicode
    image=imread_unicode(FIXTURES/"replay/device-v3-failure.png")
    old=recognize_song_title(image,roi=(424,291,57,31))
    assert old is not None and old.confidence < .90
    reader=ExchangeReader()
    assert reader.contents(image)==(150,180,9,0)
    assert reader.readings["contents_special"]["roi"]==(433,295,42,23)
    assert reader.readings["contents_special"]["confidence"] >= .90
    validate_draw(state(remaining=160,currency=30622),state(remaining=150,cans=9,special=0,currency=30522),10)


@pytest.mark.skipif(not (FIXTURES/"reset-confirm-b.png").exists(),reason="本地换箱确认截图不入库")
def test_local_reset_confirmation_is_specific_and_draw_is_rejected():
    from agent.realtime.vision_io import imread_unicode
    reader=ExchangeReader()
    for file in ("reset-confirm-a.png","reset-confirm-b.png"):
        image=imread_unicode(FIXTURES/file)
        assert reader.reset_confirmation(image) is True
        with pytest.raises(ValueError):reader.draw_confirmation(image)
    for file in ("ten-01-early.png","ten-01-late.png","contents-page.png","settings-page.png","ten-01-result.png"):
        with pytest.raises(ValueError):reader.reset_confirmation(imread_unicode(FIXTURES/file))
    main=imread_unicode(FIXTURES/"reset-before-main.png")
    assert reader.main(main)==(19,140,180,0,30422)
    assert reader.matches(main,"main_reset_enabled")
    assert not reader.matches(imread_unicode(FIXTURES/"main-after-contents.png"),"main_reset_enabled")


@pytest.mark.skipif(not (FIXTURES/"replay/device-v5-failure.png").exists(),reason="本地已重置提示截图不入库")
def test_local_reset_done_requires_specific_title_body_and_ack():
    from agent.realtime.vision_io import imread_unicode
    reader=ExchangeReader()
    image=imread_unicode(FIXTURES/"replay/device-v5-failure.png")
    assert reader.reset_done(image) is True
    for file in ("reset-done-a.png","reset-done-b.png"):
        assert reader.reset_done(imread_unicode(FIXTURES/file)) is True
    for file in ("reset-confirm-a.png","reset-confirm-b.png","ten-01-early.png","ten-01-result.png","contents-page.png","settings-page.png"):
        with pytest.raises(ValueError):reader.reset_done(imread_unicode(FIXTURES/file))
    partial=image.copy();partial[324:355,519:762]=255
    with pytest.raises(ValueError):reader.reset_done(partial)


def test_regression_finite_budget_can_reverse_long_run_choice():
    assert decide(state(remaining=20,cans=1,special=0), budget=10).action == "reset"
    assert decide(state(remaining=10,cans=1,special=0), budget=10).action == "draw"


@pytest.mark.parametrize("amount", (5,10))
def test_regression_empty_box_automatically_advances(amount):
    before=state(remaining=amount,cans=1,special=0,currency=1000)
    after=state(box=20,currency=1000-10*amount)
    validate_draw(before,after,amount)


def test_regression_long_run_high_density_continues():
    assert decide(state(remaining=20,cans=1,special=0)).action == "draw"
    assert decide(state(remaining=60,cans=1,special=0)).action == "reset"


@pytest.mark.parametrize("total", (180,230))
def test_finite_dp_matches_independent_fraction_bellman(total):
    from fractions import Fraction
    from functools import lru_cache
    from math import comb
    from agent.realtime.exchange_shop_policy import FiniteBudgetPolicy

    @lru_cache(None)
    def exact(b,x,y,s):
        if x == 0:
            return exact(b,total,10,1)
        n=min(10,x)
        draw=Fraction(0)
        if b >= n:
            for got in range(min(n,y)+1):
                for special in range(s+1):
                    other=n-got-special
                    if 0 <= other <= x-y-s:
                        p=Fraction(comb(y,got)*comb(s,special)*comb(x-y-s,other),comb(x,n))
                        draw+=p*(got+exact(b-n,x-n,y-got,s-special))
        return max(draw,exact(b,total,10,1)) if s == 0 else draw

    policy=FiniteBudgetPolicy(total)
    probes=((7,1,0),(10,1,0),(17,1,0),(20,1,0),(30,1,0),(20,2,1),(total,10,1))
    for budget in (0,7,10,17,20,30):
        policy.extend(budget,lambda:None)
        for probe in probes:
            actual=policy.values[budget%11][policy.index[probe]]
            assert actual == pytest.approx(float(exact(budget,*probe)),abs=2e-13)
            decision=decide(state(total=total,remaining=probe[0],cans=probe[1],special=probe[2]),budget)
            reset_value=exact(budget,total,10,1)
            if decision.action == "reset":
                assert probe[2] == 0 and reset_value == exact(budget,*probe)


@pytest.mark.parametrize("total,expected", ((180,172.73183118016208),(230,135.74040279370951)))
def test_normal_balance_dp_matches_independent_decimal_benchmark(total,expected):
    from agent.realtime.exchange_shop_policy import FiniteBudgetPolicy
    policy=FiniteBudgetPolicy(total)
    policy.extend(2812,lambda:None)
    assert policy.values[2812%11][policy.full] == pytest.approx(expected,abs=1e-10)


@pytest.mark.parametrize("budget,action", ((10,"reset"),(20,"reset"),(50,"draw"),(200,"reset"),(2810,"draw")))
def test_finite_policy_does_not_assume_large_budget_monotonicity(budget,action):
    assert decide(state(total=230,remaining=30,cans=1,special=0),budget).action == action


def test_dp_cancel_is_immediate_and_cache_resumes_completed_layers():
    from agent.realtime.exchange_shop_policy import FiniteBudgetPolicy
    policy=FiniteBudgetPolicy(180)
    calls=[]
    def stopped():
        calls.append(True)
        if len(calls)==4:raise ExchangeStopped()
    with pytest.raises(ExchangeStopped):policy.extend(100,stopped)
    assert policy.horizon == 3
    policy.extend(10,lambda:None)
    assert policy.horizon == 10 and len(policy.actions)==11


def test_flow_uses_smaller_of_coin_and_cumulative_draw_budget(tmp_path):
    before=state(remaining=20,cans=1,special=0,currency=100)
    after=state(box=20,currency=100)
    end=state(box=20,remaining=170,currency=0)
    ui=UI([before,after,end])
    messages=[]
    f=flow(ui,tmp_path,max_draws=100,currency_budget=100)
    f.report=messages.append
    assert f.run() and f.draws == 10
    assert ui.actions == ["settings","read","reset","read",("draw",10),"read"]
    assert "可用预算=10抽" in messages[0]


@pytest.mark.parametrize("changes", ({"box":21},{"remaining":179},{"cans":9},{"special":0},{"currency":899},
    {"total":230,"remaining":230}))
def test_auto_new_box_requires_exact_next_full_state(changes):
    with pytest.raises(RuntimeError):
        validate_draw(state(remaining=10,cans=1,special=0,currency=1000),replace(state(box=20,currency=900),**changes),10)
    with pytest.raises(RuntimeError):
        validate_draw(state(remaining=20,cans=1,special=0,currency=1000),state(box=20,currency=900),10)


@pytest.mark.parametrize("amount", (5,10))
def test_last_batch_passively_waits_and_only_closes_result_and_optional_done(amount):
    old=(19,0,180,0,1000-10*amount);new=(20,180,180,1,1000-10*amount)
    ui,clicks,_=reset_ui([old,old,"done","done","done",new,new])
    ui.stable=lambda *args,**kwargs:1000-10*amount
    ui.reader.draw_result=lambda image:1000-10*amount
    ui.finish_draw_result(1000-10*amount,state(remaining=amount,cans=1,special=0,currency=1000))
    assert clicks == [(1068,648),(640,448)]


def test_empty_start_waits_for_auto_new_box_before_opening_contents():
    old=(19,0,180,0,30422);new=(20,180,180,1,30422)
    ui,clicks,captures=reset_ui([old,old,new,new,"contents","contents",new,new])
    ui.reader.contents=lambda image:(180,180,10,1)
    assert ui.read_state() == state(box=20,currency=30422)
    assert clicks == [(1029,465),(640,642)]
    assert captures[:4]==[old,old,new,new]


def test_auto_new_box_timeout_never_clicks_next_or_confirms_reset():
    old=(19,0,180,0,30422)
    ui,clicks,_=reset_ui([old]*100)
    with pytest.raises(RuntimeError,match="未稳定"):ui.wait_new_box(old,30422)
    assert clicks == []


@pytest.mark.parametrize("cost,amount", (("消费蓝色礼物币100枚",10),("消费红币50枚",5),("活动兑换用礼物币100枚",10)))
def test_currency_name_and_color_are_not_used_in_confirmation(cost,amount):
    reader,image,_=confirmation_reader()
    balance=str(1000-amount*10)
    values=iter([cost,f"领取礼物{amount}个奖品。","确认吗？","1000","1000",balance,balance])
    reader.ocr=lambda *args,**kwargs:SimpleNamespace(text=next(values),confidence=.99)
    assert reader.draw_confirmation(image) == (amount,amount*10,1000,1000-amount*10)


@pytest.mark.parametrize("cost", ("消费第2种礼物币100枚","消费礼物币1000枚","消费礼物币100","消费礼物币10.0枚","消费礼物币-100枚"))
def test_confirmation_requires_one_unsigned_integer_cost_and_unit(cost):
    reader=ExchangeReader();reader.page=lambda *args:True
    values=iter([cost,"领取礼物10个奖品。","确认吗？"])
    reader.ocr=lambda *args,**kwargs:SimpleNamespace(text=next(values),confidence=.99)
    with pytest.raises(ValueError):reader.draw_confirmation(None)


@pytest.mark.skipif(not (FIXTURES/"ten-01-result.png").exists(),reason="本地真实截图不入库")
def test_synthetic_currency_color_and_label_changes_keep_numeric_contract():
    from agent.realtime.vision_io import imread_unicode
    reader=ExchangeReader()
    for file,kind,expected in (("main-after-contents.png","main",(19,180,180,1,30822)),
                               ("ten-01-early.png","draw_confirm",(10,100,30822,30722)),
                               ("ten-01-result.png","draw_result",30722)):
        image=imread_unicode(FIXTURES/file)
        # 合成变更仅证明签名不绑定货币外观，不冒充另一活动真机样本。
        regions=((554,387,153,30),) if kind == "draw_confirm" else ((671,540,192,30),)
        for x,y,w,h in regions:
            image[y:y+h,x:x+w]=[31,80,220]
        read={"main":reader.main,"draw_confirm":reader.draw_confirmation,"draw_result":reader.draw_result}[kind]
        assert read(image)==expected


def manual_clear_evidence():
    return {"operator_confirmed_manual_full_clear":True,
            "fresh_main_frames":["main-a.png","main-b.png"],
            "fresh_contents_frames":["contents-a.png","contents-b.png"]}


@pytest.mark.parametrize("total", (180,230))
@pytest.mark.parametrize("remaining", (10,180))
def test_zero_can_locked_box_does_not_spend_last_batch_for_zero_reward(total,remaining):
    box=state(total=total,remaining=remaining,cans=0,special=1,currency=1000)
    assert decide(box,budget=10).action == "stop"
    assert decide(box,budget=20).action == "draw"


def test_zero_reward_stop_sends_no_consumption_and_does_not_create_pending(tmp_path):
    ui=UI([state(remaining=180,cans=0,special=1,currency=100)])
    assert flow(ui,tmp_path).run()
    assert ui.actions == ["settings","read"]
    assert not (tmp_path/"ledger.json").exists()


def navigation_ui(frames):
    context=SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    sequence=iter(frames);captures=[];clicks=[]
    def page(image,name):
        return isinstance(image,tuple) if name == "main" else image == name
    reader=SimpleNamespace(page=page,main=lambda image:image,contents=lambda image:(180,180,10,1),
        settings=lambda image:(True,True),reset_confirmation=lambda image:True,
        matches=lambda *args:True,readings={"contents_remaining":{"text":"30/180"},"cans":{"text":"0/10"}})
    def capture(context):
        value=next(sequence)
        captures.append(value)
        if isinstance(value,Exception):raise value
        return value
    ui=ExchangeUI(context,reader=reader,capture=capture,sleep=lambda seconds:None)
    ui.click=lambda *point:clicks.append(point)
    shell_job=SimpleNamespace(get=lambda:"mCurrentFocus=Window com.bilibili.star.bili/Main")
    shell_job.wait=lambda:shell_job
    context.tasker.controller=SimpleNamespace(post_shell=lambda *args:shell_job,
        post_click=lambda *point:SimpleNamespace(wait=lambda:ui.click(*point),succeeded=True))
    return ui,clicks,captures


def test_contents_open_retries_delivery_after_unchanged_main_then_reads_new_box():
    main=(29,180,180,1,19522)
    ui,clicks,captures=navigation_ui([main]*14+["contents"]*2+[main]*2)
    assert ui.read_state() == state(box=29,currency=19522)
    assert clicks == [(1029,465),(1029,465),(640,642)]
    assert len(captures) == 18


def test_contents_open_three_misses_only_retries_non_consuming_entry():
    main=(29,180,180,1,19522)
    ui,clicks,captures=navigation_ui([main]*36)
    with pytest.raises(RuntimeError,match="入口未稳定"):ui.read_state()
    assert clicks == [(1029,465)]*3 and len(captures)==36
    assert ui.navigation["attempt"] == 3 and not ui.navigation["target_seen"]
    assert "contents_remaining" not in ui.reader.readings and "cans" not in ui.reader.readings


@pytest.mark.parametrize("changed", ((30,180,180,1,19522),(29,170,180,1,19522),
    (29,180,230,1,19522),(29,180,180,0,19522),(29,180,180,1,19422)))
def test_contents_open_changed_main_stops_before_retry(changed):
    main=(29,180,180,1,19522)
    ui,clicks,captures=navigation_ui([main]*2+[changed])
    with pytest.raises(RuntimeError,match="主页面已变化"):ui.read_state()
    assert clicks == [(1029,465)] and len(captures)==3


def test_unknown_opening_animation_can_only_wait_for_target_not_retry_entry():
    main=(29,180,180,1,19522)
    ui,clicks,_=navigation_ui([main]*2+["unknown"]+["contents"]*2+[main]*2)
    assert ui.read_state() == state(box=29,currency=19522)
    assert clicks == [(1029,465),(640,642)]
    ui,clicks,_=navigation_ui([main]*2+["unknown"]+[main]*11+["contents"]*2+[main]*2)
    assert ui.read_state() == state(box=29,currency=19522)
    assert clicks == [(1029,465)]*2+[(640,642)]


@pytest.mark.parametrize("guard", ("unknown",(29,180,180,1,19422)))
def test_retry_requires_two_extra_new_frames_of_exact_original_main(guard):
    main=(29,180,180,1,19522)
    ui,clicks,captures=navigation_ui([main]*12+[main,guard])
    with pytest.raises(RuntimeError):ui.read_state()
    assert clicks == [(1029,465)] and len(captures)==14


def test_target_arrives_during_retry_guard_no_second_opener_is_sent():
    main=(29,180,180,1,19522)
    ui,clicks,_=navigation_ui([main]*12+["contents"]*3+[main]*2)
    assert ui.read_state() == state(box=29,currency=19522)
    assert clicks == [(1029,465),(640,642)]


def test_target_signature_seen_but_bad_ocr_never_reopens_or_uses_old_contents():
    main=(29,180,180,1,19522)
    ui,clicks,_=navigation_ui([main]*2+["contents"]*10)
    def bad_ocr(image):raise ValueError("本次数字低置信")
    ui.reader.contents=bad_ocr
    with pytest.raises(RuntimeError,match="本次数字低置信"):ui.read_state()
    assert clicks == [(1029,465)] and ui.navigation["target_seen"]
    assert ui.reader.readings == {}
    ui,clicks,_=navigation_ui([main]*2+["contents"]+[main]*9)
    with pytest.raises(RuntimeError):ui.read_state()
    assert clicks == [(1029,465)] and ui.navigation["target_seen"]


def test_unreadable_main_in_wait_never_authorizes_retry():
    main=(29,180,180,1,19522)
    ui,clicks,_=navigation_ui([main]*12)
    original=ui.reader.main;reads=0
    def fail_new_main(image):
        nonlocal reads
        reads+=1
        if reads>2:raise ValueError("主页面数字低置信")
        return original(image)
    ui.reader.main=fail_new_main
    with pytest.raises(RuntimeError,match="入口未稳定"):ui.read_state()
    assert clicks == [(1029,465)]


def test_capture_exception_after_opener_never_retries():
    main=(29,180,180,1,19522)
    ui,clicks,captures=navigation_ui([main]*2+[RuntimeError("截图框架错误")])
    with pytest.raises(RuntimeError,match="截图框架错误"):ui.read_state()
    assert clicks == [(1029,465)] and len(captures)==3


@pytest.mark.parametrize("stop_phase", ("before","after_click","during_capture","retry_guard"))
def test_open_navigation_stop_prevents_any_followup_input_or_capture(stop_phase):
    main=(29,180,180,1,19522)
    ui,clicks,captures=navigation_ui([main]*14)
    if stop_phase == "before":
        ui.context.tasker.stopping=True
    elif stop_phase == "after_click":
        def click(*point):
            clicks.append(point);ui.context.tasker.stopping=True
        ui.click=click
    elif stop_phase == "during_capture":
        original=ui.capture
        def capture(context):
            image=original(context)
            if len(captures)==3:context.tasker.stopping=True
            return image
        ui.capture=capture
    else:
        original=ui.reader.main
        def stop_main(image):
            if len(captures)==14:ui.context.tasker.stopping=True
            return original(image)
        ui.reader.main=stop_main
    with pytest.raises(ExchangeStopped):ui.read_state()
    assert len(captures) == {"before":0,"after_click":2,"during_capture":3,"retry_guard":14}[stop_phase]
    assert clicks == ([] if stop_phase == "before" else [(1029,465)])


def test_settings_opener_uses_same_delivery_retry_without_changing_options():
    main=(29,180,180,1,19522)
    ui,clicks,_=navigation_ui([main]*14+["settings"]*2+[main]*2)
    ui.check_settings()
    assert clicks == [(1068,127),(1068,127),(640,603)]


def test_manual_reset_only_retries_opener_and_confirm_stays_single():
    main=(28,30,180,0,19522);new=(29,180,180,1,19522)
    ui,clicks,_=navigation_ui([main]*14+["reset_confirm"]*2+[new]*2)
    ui.current_state=state(box=28,remaining=30,cans=0,special=0,currency=19522)
    ui.reset_once()
    assert clicks == [(773,465),(773,465),(769,526)]


DELIVERY_FAILURE=Path(__file__).resolve().parents[1]/"debug/exchange-shop/1792863019256890400/failure.png"


@pytest.mark.skipif(not DELIVERY_FAILURE.exists(),reason="本地真实导航失败图不入库")
def test_real_delivery_failure_is_new_box_main_and_not_contents():
    from agent.realtime.vision_io import imread_unicode
    reader=ExchangeReader()
    image=imread_unicode(DELIVERY_FAILURE)
    assert reader.main(image) == (29,180,180,1,19522)
    assert not reader.page(image,"contents")
    with pytest.raises(ValueError):reader.contents(image)


CONFIRM_FAILURE=Path(__file__).resolve().parents[1]/"debug/exchange-shop/1792889140576223500/failure.png"


@pytest.mark.skipif(not CONFIRM_FAILURE.exists(),reason="本地真实确认失败图不入库")
def test_real_confirmation_four_digit_balance_reads_then_reconciles():
    from agent.realtime.song_title_ocr import recognize_song_title
    from agent.realtime.vision_io import imread_unicode
    image=imread_unicode(CONFIRM_FAILURE)
    original=recognize_song_title(image,roi=(733,425,106,33))
    assert original is not None and original.confidence < .90
    reader=ExchangeReader()
    assert reader.draw_confirmation(image) == (10,100,10022,9922)
    assert reader.readings["confirm_after"]["confidence"] >= .90
    assert reader.readings["confirm_after"]["roi"] == (759,429,57,24)
    validate_draw(state(box=37,remaining=100,cans=6,special=0,currency=10022),
                  state(box=37,remaining=90,cans=6,special=0,currency=9922),10)


BALANCE_ROIS = {"confirm_before": (454,425,105,33), "confirm_after": (733,425,106,33)}


def confirmation_reader(after="9922", *, original_after="9922", original_confidence=.87, tight_confidence=.999,
                        field="confirm_after"):
    image=np.full((720,1280,3),255,np.uint8)
    values={"confirm_before":"10022","confirm_after":"9922"}
    values[field]=after
    # 两个字段都保留完整墨迹，避免固定高置信的另一字段掩盖遗漏。
    for key,(x,y,w,h) in BALANCE_ROIS.items():
        width=len(values[key])*8-4
        left=x+(w-width)//2
        for index in range(len(values[key])):
            image[y+7:y+25,left+index*8:left+index*8+4]=(255,170,80)
    calls=[]
    fixed={(460,251,360,31):"消费礼物币100枚",
           (528,281,221,31):"领取礼物10个奖品。",(586,311,115,30):"确认吗？"}
    def ocr(image, *, roi):
        calls.append(roi)
        if roi in fixed:return SimpleNamespace(text=fixed[roi],confidence=.999)
        key=next(key for key,(x,y,w,h) in BALANCE_ROIS.items() if x <= roi[0] < x+w)
        if roi == BALANCE_ROIS[field]:
            return SimpleNamespace(text=original_after,confidence=original_confidence)
        return SimpleNamespace(text=values[key],confidence=tight_confidence if key==field else .999)
    reader=ExchangeReader(ocr=ocr)
    reader.page=lambda *args:True
    return reader,image,calls


@pytest.mark.parametrize("field", BALANCE_ROIS)
def test_confirmation_low_confidence_balance_failure_pattern(field):
    reader,image,_=confirmation_reader("9922",field=field,original_confidence=.841663)
    expected=(10,100,9922,9922) if field=="confirm_before" else (10,100,10022,9922)
    assert reader.draw_confirmation(image)==expected
    assert reader.readings[field]["method"]=="complete_ink_crop"


@pytest.fixture(params=BALANCE_ROIS)
def balance_field(request):
    return request.param


def read_balance(reader,image,field):
    return reader.confirmation_balance(image,field,BALANCE_ROIS[field])


@pytest.mark.parametrize("value", ("0","22","122","9922","10022","999999999"))
def test_confirmation_ink_crop_handles_full_integer_widths(balance_field,value):
    field=balance_field
    reader,image,calls=confirmation_reader(value,original_after=value,field=field)
    assert read_balance(reader,image,field)==value
    x,y,w,h=calls[-1]
    assert (x,y,w,h)!=BALANCE_ROIS[field]
    assert np.all(image[y:y+h,x:x+w][[0,-1]]==255)
    assert reader.readings[field+"_original"]["confidence"]==.87
    assert reader.readings[field]["method"]=="complete_ink_crop"


@pytest.mark.parametrize("original,tight", (("9922","9923"),("0","9922"),("10022","9922")))
def test_confirmation_high_confidence_disagreement_is_rejected(balance_field,original,tight):
    reader,image,_=confirmation_reader(tight,original_after=original,original_confidence=.999,field=balance_field)
    with pytest.raises(ValueError,match="高置信读数冲突"):read_balance(reader,image,balance_field)


@pytest.mark.parametrize("invalid", ("-9922","99.22","9O22","9922枚","1000000000",""))
@pytest.mark.parametrize("original_confidence", (.87,.999))
def test_confirmation_requires_complete_integer_from_every_high_confidence_read(balance_field,invalid,original_confidence):
    field=balance_field
    reader,image,_=confirmation_reader("9922",original_after=invalid,original_confidence=original_confidence,field=field)
    if original_confidence < .90:
        original_ocr=reader.ocr
        reader.ocr=lambda image,*,roi:(SimpleNamespace(text=invalid,confidence=.999)
            if roi!=BALANCE_ROIS[field] else original_ocr(image,roi=roi))
    with pytest.raises(ValueError,match="余额.*无效"):read_balance(reader,image,field)


@pytest.mark.parametrize("confidence", (.0,.45,.899999))
def test_confirmation_does_not_lower_tight_ocr_threshold(balance_field,confidence):
    reader,image,_=confirmation_reader(tight_confidence=confidence,field=balance_field)
    with pytest.raises(ValueError,match="低置信"):read_balance(reader,image,balance_field)


def test_confirmation_keeps_exact_point_nine_threshold(balance_field):
    reader,image,_=confirmation_reader(tight_confidence=.90,field=balance_field)
    assert read_balance(reader,image,balance_field)=="9922"


@pytest.mark.parametrize("phase", ("original","tight"))
def test_confirmation_ocr_exception_does_not_use_stale_reading_or_try_crop(balance_field,phase):
    field=balance_field
    reader,image,calls=confirmation_reader(field=field)
    read_balance(reader,image,field)
    original_ocr=reader.ocr
    def fail(image,*,roi):
        if (roi==BALANCE_ROIS[field])==(phase=="original"):raise ValueError("识别器异常")
        return original_ocr(image,roi=roi)
    reader.ocr=fail;calls.clear()
    with pytest.raises(ValueError,match="识别器异常"):read_balance(reader,image,field)
    assert field not in reader.readings
    assert (field+"_original" in reader.readings)==(phase=="tight")
    assert len(calls)==(0 if phase=="original" else 1)


@pytest.mark.parametrize("damage", ("blank","left","right","top","bottom","overlay"))
def test_confirmation_empty_or_border_ink_cannot_authorize_consumption(balance_field,damage):
    reader,image,calls=confirmation_reader(original_confidence=.999,field=balance_field)
    x,y,w,h=BALANCE_ROIS[balance_field]
    region=image[y:y+h,x:x+w]
    if damage=="blank":region[:]=255
    elif damage=="left":region[9:23,:2]=0
    elif damage=="right":region[9:23,-2:]=0
    elif damage=="top":region[:2,32:42]=0
    elif damage=="bottom":region[-2:,32:42]=0
    else:region[:]=80
    with pytest.raises(ValueError,match="墨迹"):read_balance(reader,image,balance_field)
    assert calls==[BALANCE_ROIS[balance_field]]


def test_confirmation_ink_crop_keeps_nonblue_marks_instead_of_selecting_digits(balance_field):
    reader,image,calls=confirmation_reader(field=balance_field)
    x,y,_,_=BALANCE_ROIS[balance_field]
    image[y+9:y+21,x+5:x+8]=0
    read_balance(reader,image,balance_field)
    left,_,width,_=calls[-1]
    assert left < x+5 and left+width > x+8


@pytest.mark.parametrize("phase", ("original","tight"))
@pytest.mark.parametrize("error", (None,ValueError,RuntimeError))
def test_stop_during_balance_ocr_has_priority(balance_field,phase,error):
    reader,image,calls=confirmation_reader(field=balance_field)
    stopped=False
    original_ocr=reader.ocr
    def ocr(image,*,roi):
        nonlocal stopped
        value=original_ocr(image,roi=roi)
        if (roi==BALANCE_ROIS[balance_field])==(phase=="original"):
            stopped=True
            if error:raise error("识别器异常")
        return value
    def stop():
        if stopped:raise ExchangeStopped()
    reader.ocr=ocr;reader.stopped=stop
    with pytest.raises(ExchangeStopped):read_balance(reader,image,balance_field)
    assert len(calls)==(1 if phase=="original" else 2)


def test_tight_confirmation_requires_two_equal_frames_and_exact_balance_before_click(balance_field):
    reader,image,_=confirmation_reader()
    context=SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    captures=[];clicks=[]
    ui=ExchangeUI(context,reader=reader,capture=lambda context:captures.append(True) or image,
                  sleep=lambda seconds:None)
    assert ui.stable("draw_confirm",reader.draw_confirmation) == (10,100,10022,9922)
    assert len(captures) == 2
    ui.current_state=state(box=37,remaining=100,cans=6,special=0,currency=10022)
    real_stable=ui.stable
    ui.stable=lambda page,read=None,**kwargs: (((37,100,180,0,10022),(10,100)) if page == "main"
        else real_stable(page,read,**kwargs))
    ui.open_from_main=lambda *a,**k:ui.click(1025,618) or real_stable("draw_confirm",ui.reader.draw_confirmation)
    ui.click=lambda *point:clicks.append(point)
    ui.finish_draw_result=lambda *args:None
    ui.submit_draw=lambda expected:ui.click(770,525)
    ui.draw_once(10)
    assert clicks == [(1025,618),(770,525)]
    wrong="10023" if balance_field=="confirm_before" else "9923"
    reader,image,_=confirmation_reader(wrong,original_after=wrong,field=balance_field)
    ui.reader=reader
    with pytest.raises(RuntimeError,match="余额冲突"):ui.draw_once(10)
    assert clicks == [(1025,618),(770,525),(1025,618)]


@pytest.mark.parametrize("field", BALANCE_ROIS)
def test_confirmation_changed_balance_between_frames_never_authorizes_click(field):
    first,image,_=confirmation_reader()
    wrong="10023" if field=="confirm_before" else "9923"
    second,_,_=confirmation_reader(wrong,original_after=wrong,field=field)
    readers=iter([first,second]*5)
    context=SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    ui=ExchangeUI(context,reader=first,capture=lambda context:image,sleep=lambda seconds:None)
    with pytest.raises(RuntimeError,match="未稳定"):
        ui.stable("draw_confirm",lambda frame:next(readers).draw_confirmation(frame))


# 外部清单使用 {"cases":[{"image":"相对清单的图片路径","expected":[10,100,9922,9822]}]}。
# 图片与环境清单均不入库，CI 未提供清单时明确跳过真实 OCR 回放。
CONFIRMATION_REPLAY_MANIFEST=os.environ.get("MAABANGDREAM_EXCHANGE_CONFIRMATION_REPLAY_MANIFEST")


@pytest.mark.skipif(not CONFIRMATION_REPLAY_MANIFEST,reason="未提供可移植真实确认图回放清单")
def test_real_confirmation_balances_from_portable_manifest():
    from agent.realtime.vision_io import imread_unicode
    manifest=Path(CONFIRMATION_REPLAY_MANIFEST)
    cases=json.loads(manifest.read_text(encoding="utf-8"))["cases"]
    assert cases
    for case in cases:
        kind=case.get("kind","draw_confirm")
        reader=ExchangeReader()
        reader.read_currency=case.get("read_currency",True)
        if kind=="new_box":
            images=[imread_unicode(manifest.parent/name) for name in case["images"]]
            assert len(images)>=2 and len(set(case["images"]))==len(images)
            frames=iter(images)
            ui=ExchangeUI(SimpleNamespace(tasker=SimpleNamespace(stopping=False)),reader=reader,
                          capture=lambda context:next(frames),sleep=lambda seconds:None)
            assert ui.wait_new_box(tuple(case["before"]),None)==tuple(case["expected"])
        else:
            image=imread_unicode(manifest.parent/case["image"])
            actual=getattr(reader,{"main":"main","contents":"contents","draw_confirm":"draw_confirmation",
                                   "draw_result":"draw_result"}[kind])(image)
            expected=tuple(case["expected"]) if isinstance(case["expected"],list) else case["expected"]
            assert actual==expected
        if kind=="draw_confirm" and reader.read_currency:
            for key in BALANCE_ROIS:
                assert reader.readings[key]["confidence"]>=.90
                assert reader.readings[key]["method"]=="complete_ink_crop"
        if not reader.read_currency:
            assert not any(key.startswith(("currency","confirm_before","confirm_after","result_currency"))
                           for key in reader.readings)


@pytest.mark.parametrize("options", ({"max_draws":10},{"currency_budget":100}))
def test_user_budget_needs_no_actual_currency(tmp_path,options):
    ui=UI([state(currency=None),state(remaining=170,cans=9,currency=None)])
    f=flow(ui,tmp_path,**options)
    assert f.run()
    assert f.draws==10
    data={"receipt":ui.operation, "budget":f.budget.snapshot(), "status":"confirmed" if ui.operation["phase"]=="completed" else "pending"}
    assert data["budget"]["source"]=="user_budget"
    assert data["budget"]["estimated_spent_currency"]==100
    assert ui.operation["after"]["currency"] is None


def test_production_budget_mode_skips_all_balance_ocr():
    reader,image,_=confirmation_reader()
    reader.read_currency=False
    original=reader.ocr
    def ocr(image,*,roi):
        if roi[1]==425 or roi==(1017,539,111,31):pytest.fail("预算模式不得读取余额")
        return original(image,roi=roi)
    reader.ocr=ocr
    assert reader.draw_confirmation(image)==(10,100,None,None)
    assert reader.draw_result(image) is True


def test_auto_budget_reads_initial_balance_on_exactly_two_new_frames():
    reader=SimpleNamespace(read_currency=True,readings={},page=lambda image,page:True,
                           main=lambda image:(19,180,180,1,30822))
    captures=[]
    ui=ExchangeUI(SimpleNamespace(tasker=SimpleNamespace(stopping=False)),reader=reader,
                  capture=lambda context:captures.append(True),sleep=lambda seconds:None)
    assert ui.initialize_budget(True)==30822
    assert len(captures)==2 and reader.read_currency is False


@pytest.mark.parametrize("maximum,currency,expected", ((0,99,9),(20,105,10),(5,100,5),(0,9,0),(10,0,10)))
def test_explicit_budget_uses_tighter_limit_and_whole_ten_coin_units(maximum,currency,expected):
    budget=ExchangeBudget.from_options(validate_options({"max_draws":maximum,"currency_budget":currency}),None)
    assert budget.source=="user_budget" and budget.remaining==expected


@pytest.mark.parametrize("value", (True,-1,1.5,"100",1000000000))
def test_currency_budget_strict_type_and_bounds(value):
    with pytest.raises(ValueError):validate_options({"currency_budget":value})


def paint_main_digits(frame,current):
    if current["page"] == "main":
        frame[184:223,666:769]=current["box"]%255
        frame[184:222,853:953]=current["remaining"]%255
        frame[377:406,875:924]=current["special"]%255


def production_budget_ui(*, initial_currency=200, failure=None):
    reader=ExchangeReader()
    current={"page":"main","box":19,"remaining":180,"cans":10,"special":1,"balance_reads":0,"gestures":[]}
    clock=[0.0]
    clicks=[]
    image=np.full((720,1280,3),255,np.uint8)
    reader.page=lambda image,page:current["page"]==page
    reader.settings=lambda image:(True,True)
    reader.contents=lambda image:(current["remaining"],180,current["cans"],current["special"])
    def ocr(image,*,roi):
        if roi==(1017,539,111,31):
            current["balance_reads"]+=1
            if not current.get("allow_initial"):pytest.fail("用户预算或初始化后不得OCR余额")
            return SimpleNamespace(text=str(initial_currency)+"枚",confidence=.999)
        if roi[1]==425:pytest.fail("不得OCR确认前后余额")
        values={(666,184,103,39):f'第{current["box"]}箱',(853,184,100,38):f'{current["remaining"]}/180',
                (875,377,49,29):f'{current["special"]}/1',
                (989,599,128,31):"10个交换",(1030,635,94,31):"100枚",
                (460,251,360,31):"消费礼物币100枚",(528,281,221,31):"领取礼物10个奖品。",
                (586,311,115,30):"确认吗？"}
        return SimpleNamespace(text=values[roi],confidence=.999)
    reader.ocr=ocr
    context=SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    ui=ExchangeUI(context,reader=reader,capture=lambda context:image,sleep=lambda seconds:clock.__setitem__(0,clock[0]+seconds))
    def capture(context):
        frame=image.copy()
        paint_main_digits(frame,current)
        return frame
    ui.capture=capture
    ui.monotonic=lambda:clock[0]
    current["clock"]=clock
    ui.check_settings=lambda:None
    original_initialize=ui.initialize_budget
    def initialize(automatic):
        current["allow_initial"]=automatic
        result=original_initialize(automatic)
        current["allow_initial"]=False
        return result
    ui.initialize_budget=initialize
    def click(x,y):
        clicks.append((x,y))
        if (x,y)==(1068,127):current["page"]="settings"
        elif (x,y)==(640,603):current["page"]="main"
        elif (x,y)==(1029,465):current["page"]="contents"
        elif (x,y)==(640,642):current["page"]="main"
        elif (x,y)==(1025,618):
            current["page"]="unknown" if failure=="insufficient" else "draw_confirm"
            current["popup_opened_at"]=clock[0]
        elif (x,y)==(770,525):
            if clock[0]-current["popup_opened_at"]<current.get("interactive_after",0):return
            current["remaining"]-=11 if failure=="delta" else 10
            current["cans"]-=1
            current["page"]="unknown" if failure=="result" else "draw_result"
            if failure=="stop":
                context.tasker.stopping=True
                ui.stopped()
        elif (x,y)==(1068,648):current["page"]="main"
        else:pytest.fail(f"意外输入{(x,y)}")
    def swipe(x1,y1,x2,y2,duration):
        current["gestures"].append((x1,y1,x2,y2,duration))
        return SimpleNamespace(wait=lambda:click(x1,y1),succeeded=True)
    shell_job=SimpleNamespace(get=lambda:"mCurrentFocus=Window com.bilibili.star.bili/Main")
    shell_job.wait=lambda:shell_job
    context.tasker.controller=SimpleNamespace(post_swipe=swipe,post_shell=lambda *args:shell_job,
        post_click=lambda *point:SimpleNamespace(wait=lambda:ui.click(*point),succeeded=True))
    ui.click=click
    return ui,current,clicks


@pytest.mark.parametrize("options,reads", (({"max_draws":20},0),({"currency_budget":200},0),({},2)))
def test_production_flow_reads_actual_currency_only_for_auto_initialization(tmp_path,options,reads):
    ui,current,clicks=production_budget_ui()
    f=flow(ui,tmp_path,**options)
    assert f.run() and f.draws==20
    assert current["balance_reads"]==reads
    assert clicks.count((770,525))==2
    assert ui.current_state.currency is None
    data={"receipt":ui.operation, "budget":f.budget.snapshot(), "status":"confirmed" if ui.operation["phase"]=="completed" else "pending"}
    assert data["budget"]["source"]==("initial_balance_ocr" if reads else "user_budget")
    assert data["budget"]["estimated_spent_currency"]==200
    assert ui.operation["after"]["currency"] is None
    assert not any(key.startswith("confirm_before") or key.startswith("confirm_after") or key=="result_currency"
                   for key in ui.reader.readings)


@pytest.mark.parametrize("failure", ("result","delta","stop","insufficient"))
def test_budget_is_not_deducted_when_real_transaction_evidence_is_missing(tmp_path,failure):
    ui,current,clicks=production_budget_ui(failure=failure)
    f=flow(ui,tmp_path,max_draws=20)
    with pytest.raises((RuntimeError,ExchangeStopped)):f.run()
    assert f.draws==0 and f.budget.spent_draws==0
    assert clicks.count((770,525))==(0 if failure=="insufficient" else 1)
    data={"receipt":ui.operation, "budget":f.budget.snapshot(), "status":"confirmed" if ui.operation["phase"]=="completed" else "pending"}
    assert data["budget"]["estimated_spent_currency"]==0
    assert not (tmp_path/"ledger.json").exists()


@pytest.mark.parametrize("changes", ({"box":20},{"remaining":169},{"cans":11},{"special":1},{"total":230,"remaining":170}))
def test_unobserved_currency_still_requires_exact_random_pool_transition(changes):
    before=state(currency=None,cans=9,special=0)
    after=state(currency=None,remaining=170,cans=8,special=0)
    with pytest.raises((ValueError,RuntimeError)):validate_draw(before,replace(after,**changes),10)


def test_completed_receipt_contains_ordered_local_observations(tmp_path):
    ui,_,_=production_budget_ui()
    f=flow(ui,tmp_path,max_draws=10)
    assert f.run()
    data={"receipt":ui.operation, "budget":f.budget.snapshot(), "status":"confirmed" if ui.operation["phase"]=="completed" else "pending"}
    receipt=data["receipt"]
    observations=receipt["observations"]
    assert observations["prepared"]<observations["confirmation_verified"]
    assert observations["submitted"]<observations["result_verified"]<observations["result_closed"]<observations["pool_verified"]
    assert receipt["phase"]=="completed" and receipt["budget"]["source"]=="user_budget"
    assert "device_timestamp" not in receipt


def test_result_before_submission_and_duplicate_submit_are_rejected():
    from agent.realtime.exchange_shop_policy import Decision
    ui,current,clicks=production_budget_ui()
    ui.initialize_budget(False)
    ui.current_state=state(currency=None)
    ui.begin_operation("operation",ui.current_state,Decision("draw",10),{"source":"user_budget"})
    current["page"]="draw_result"
    with pytest.raises(RuntimeError,match="唯一提交"):ui.finish_draw_result(None)
    assert clicks==[]
    current["page"]="main"
    ui.draw_once(10)
    assert clicks.count((770,525))==1
    with pytest.raises(RuntimeError,match="禁止重复确认"):ui.draw_once(10)
    assert clicks.count((770,525))==1
    with pytest.raises(RuntimeError,match="上一笔"):ui.begin_operation("next",ui.current_state,Decision("draw",10),{})


def test_result_page_instead_of_new_confirmation_never_submits(tmp_path):
    ui,current,clicks=production_budget_ui()
    original=ui.click
    def click(x,y):
        original(x,y)
        if (x,y)==(1025,618):current["page"]="draw_result"
    ui.click=click
    f=flow(ui,tmp_path,max_draws=10)
    with pytest.raises(RuntimeError,match="未稳定"):f.run()
    assert (770,525) not in clicks and f.budget.spent_draws==0


@pytest.mark.parametrize("metadata", ({"reused":True,"sequence":2},{"sequence":1},{"sequence":0}))
def test_native_capture_metadata_cannot_reuse_or_reverse_frame_sequence(metadata):
    context=SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    captures=iter([{"image":"fresh","sequence":1},metadata|{"image":"stale"}])
    reader=SimpleNamespace(page=lambda *args:True,readings={})
    ui=ExchangeUI(context,reader=reader,capture=lambda context:next(captures),sleep=lambda seconds:None)
    with pytest.raises(RuntimeError,match="截图复用或序号未前进"):ui.stable("main")
    assert ui.observation==1 and ui.last_frame=="fresh"


def test_user_budget_tail_and_exact_next_box_without_observed_currency(tmp_path):
    ui=UI([state(currency=None,remaining=5,cans=1),state(box=20,currency=None)])
    f=flow(ui,tmp_path,currency_budget=59)
    assert f.run() and f.draws==5
    assert ui.actions.count(("draw",5))==1
    assert f.budget.remaining==0


@pytest.mark.parametrize("success_at", (0,1,2,3))
def test_initial_dark_balance_uses_bounded_complete_field_paths_and_stops_at_first_valid(success_at):
    calls=[]
    def ocr(image,*,roi):
        calls.append(roi)
        return SimpleNamespace(text="9922枚",confidence=.999 if len(calls)>success_at else .84)
    reader=ExchangeReader(ocr=ocr)
    assert reader.initial_balance(np.zeros((720,1280,3),np.uint8))==9922
    assert len(calls)==success_at+1
    x,y,w,h=calls[0]
    for left,top,width,height in calls:
        assert left<=x and top<=y and left+width>=x+w and top+height>=y+h


@pytest.mark.parametrize("invalid", ("9O22枚","-9922枚","99.22枚","9922星石","1000000000枚"))
def test_initial_balance_invalid_text_and_low_confidence_cannot_initialize(invalid):
    reader=ExchangeReader(ocr=lambda *a,**k:SimpleNamespace(text=invalid,confidence=.999))
    with pytest.raises(ValueError,match="请填写"):reader.initial_balance(None)


@pytest.mark.parametrize("exception", (ValueError,RuntimeError))
def test_initial_balance_recognizer_exception_is_not_hidden(exception):
    calls=[]
    def ocr(*a,**k):
        calls.append(True)
        raise exception("识别器异常")
    reader=ExchangeReader(ocr=ocr)
    with pytest.raises(exception,match="识别器异常"):reader.initial_balance(None)
    assert len(calls)==1


@pytest.mark.parametrize("stopped", (False,True))
def test_real_input_failed_receipt_keeps_budget_unspent_and_sends_no_result_work(tmp_path,monkeypatch,stopped):
    ui,current,clicks=production_budget_ui()
    original=ui.click
    context=ui.context
    def post(x,y,x2,y2,duration):
        clicks.append((x,y))
        def wait():
            if stopped:context.tasker.stopping=True
        return SimpleNamespace(wait=wait,succeeded=False)
    context.tasker.controller=SimpleNamespace(post_swipe=post)
    monkeypatch.setattr("agent.realtime.exchange_shop.require_game_foreground",lambda controller:None)
    def click(x,y):
        if (x,y)==(770,525):ExchangeUI.click(ui,x,y)
        else:original(x,y)
    ui.click=click
    f=flow(ui,tmp_path,max_draws=10)
    with pytest.raises(ExchangeStopped if stopped else RuntimeError):f.run()
    assert clicks.count((770,525))==1 and (1068,648) not in clicks
    assert f.budget.spent_draws==0 and ui.operation["phase"]=="submitted"
    assert not (tmp_path/"ledger.json").exists()


def test_animation_can_ignore_old_short_submit_but_one_guarded_hold_completes(tmp_path):
    ui,current,clicks=production_budget_ui()
    current["interactive_after"]=.8
    f=flow(ui,tmp_path,max_draws=10)
    assert f.run() and f.draws==10
    assert current["gestures"]==[(770,525,770,525,150)]
    assert clicks.count((770,525))==1
    data={"receipt":ui.operation, "budget":f.budget.snapshot(), "status":"confirmed" if ui.operation["phase"]=="completed" else "pending"}
    assert data["receipt"]["submit_stability"]["elapsed_seconds"]>=.8
    assert data["receipt"]["submit_gesture"]["succeeded"] is True


@pytest.mark.parametrize("change", ("guard_page","guard_stop","read_stop","amount","fee","reused","reverse","timeout"))
def test_submit_gate_rejects_new_page_stop_changed_fields_or_stale_frames(tmp_path,monkeypatch,change):
    ui,current,clicks=production_budget_ui()
    original_capture=ui.capture
    original_read=ui.reader.draw_confirmation
    sequence=[0]
    def capture(context):
        image=original_capture(context)
        sequence[0]+=1
        if ui.operation is not None and "submit_stability" in ui.operation:
            if change=="timeout":current["clock"][0]+=4.1
            if change=="reused":return {"image":image,"sequence":sequence[0],"reused":True}
            if change=="reverse":return {"image":image,"sequence":sequence[0]-2}
        return {"image":image,"sequence":sequence[0]}
    ui.capture=capture
    def read(image):
        value=original_read(image)
        if ui.operation is not None and "submit_stability" in ui.operation:
            if change=="read_stop":ui.context.tasker.stopping=True
            if change=="amount":return (9,100,None,None)
            if change=="fee":return (10,90,None,None)
        return value
    ui.reader.draw_confirmation=read
    def guard(controller):
        if change=="guard_page":current["page"]="draw_result"
        if change=="guard_stop":ui.context.tasker.stopping=True
    monkeypatch.setattr("agent.realtime.exchange_shop.require_game_foreground",guard)
    f=flow(ui,tmp_path,max_draws=10)
    with pytest.raises((RuntimeError,ExchangeStopped)):f.run()
    assert current["gestures"]==[] and (770,525) not in clicks
    assert f.budget.spent_draws==0
    assert not (tmp_path/"ledger.json").exists()


def test_successful_gesture_receipt_with_original_confirmation_still_visible_is_never_retried(tmp_path):
    ui,current,clicks=production_budget_ui()
    def swipe(*parameters):
        current["gestures"].append(parameters)
        return SimpleNamespace(wait=lambda:clicks.append((770,525)),succeeded=True)
    ui.context.tasker.controller.post_swipe=swipe
    f=flow(ui,tmp_path,max_draws=10)
    with pytest.raises(RuntimeError,match="draw_result未稳定"):f.run()
    assert current["page"]=="draw_confirm" and f.budget.spent_draws==0
    assert current["gestures"]==[(770,525,770,525,150)]
    with pytest.raises(RuntimeError,match="禁止重复确认"):ui.draw_once(10)
    assert len(current["gestures"])==1
    assert ui.operation["submit_gesture"]["succeeded"] is True


def test_locked_contents_skip_really_avoids_navigation_then_reads_budget_tail():
    ui,current,clicks=production_budget_ui()
    receipts=[]
    complete=ui.complete_operation
    def completed(after):
        receipts.append(after)
        return complete(after)
    ui.complete_operation=completed
    f=flow(ui,None,max_draws=40)
    assert f.run() and f.draws==40
    assert [receipt.cans for receipt in receipts]==[None,None,7,6]
    assert clicks.count((1029,465))==3
    assert current["remaining"]==140 and ui.operation["phase"]=="completed"


def test_locked_contents_unlock_restores_full_read():
    ui,current,clicks=production_budget_ui()
    ui.initialize_budget(False)
    before=ui.read_state()
    current.update(remaining=170,cans=9,special=0)
    ui._stable_main=None
    ui.operation={"phase":"result_closed","action":"draw","before":before.__dict__,"amount":10}
    after=ui.read_after_draw(before,10,100)
    assert after.cans==9 and after.special==0
    assert clicks.count((1029,465))==2
    assert ui.operation["contents_read"]=={"skipped":False}


def test_locked_contents_recovery_rejects_increased_known_cans():
    ui,current,_=production_budget_ui()
    ui.initialize_budget(False)
    current["cans"]=5
    before=ui.read_state()
    current.update(remaining=170,cans=5)
    ui._stable_main=None
    ui.operation={"phase":"result_closed","action":"draw","before":before.__dict__,"amount":10}
    unknown=ui.read_after_draw(before,10,100)
    assert unknown.cans is None
    current.update(remaining=160,cans=6,special=0)
    ui._stable_main=None
    ui.operation={"phase":"result_closed","action":"draw","before":unknown.__dict__,"amount":10}
    with pytest.raises(RuntimeError,match="上次实读奖池冲突"):
        ui.read_after_draw(unknown,10,90)


@pytest.mark.parametrize("change", ({"box":20},{"remaining":169},{"total":230},{"currency":101}))
def test_locked_contents_skip_still_rejects_wrong_main_or_currency(change):
    ui,_,clicks=production_budget_ui()
    before=state(currency=200)
    ui._last_full_pool=before
    after=replace(before,**({"remaining":170,"cans":None,"currency":100}|change))
    ui.main_ready=lambda:(after.box,after.remaining,after.total,after.special,after.currency)
    ui.operation={"phase":"result_closed","action":"draw","before":before.__dict__,"amount":10}
    with pytest.raises((ValueError,RuntimeError)):
        ui.read_after_draw(before,10,100)
    assert clicks==[]


@pytest.mark.parametrize("failure", (None,"box","balance","confirmation_delta","increased_cans"))
def test_locked_unknown_cans_retry_rechecks_shared_evidence_without_rewriting_before(monkeypatch,failure):
    from agent.realtime.exchange_shop_policy import Decision
    ui,current,clicks=retry_confirmation_ui(monkeypatch,failure=failure)
    ui.initialize_budget(False)
    current.update(remaining=170,cans=9)
    before=state(box=current["box"],remaining=170,cans=None,currency=None)
    ui.current_state=before
    ui._last_full_pool=state(box=current["box"],cans=10,currency=None)
    if failure=="increased_cans":
        ui._last_full_pool=replace(ui._last_full_pool,cans=8)
    ui.begin_operation("unknown-cans-retry",before,Decision("draw",10),{"remaining_draws":30})
    if failure:
        with pytest.raises((ValueError,RuntimeError)):
            ui.draw_once(10)
        assert len(current["gestures"])==1
    else:
        ui.draw_once(10)
        assert len(current["gestures"])==2 and clicks.count((510,525))==1
        assert ui.current_state==before and ui.operation["before"]==before.__dict__
        assert ui.operation["retry"]["pool"]["cans"]==9
        after=ui.read_after_draw(before,10,20)
        validate_draw(before,after,10)
        assert ui.complete_operation(after)["phase"]=="pool_verified"


def test_gate_stays_bounded_even_when_injected_clock_does_not_advance(tmp_path):
    ui,current,clicks=production_budget_ui()
    ui.monotonic=lambda:0.0
    f=flow(ui,tmp_path,max_draws=10)
    with pytest.raises(RuntimeError,match="未持续稳定"):f.run()
    assert current["gestures"]==[] and current["clock"][0]<20


def retry_confirmation_ui(monkeypatch, *, failure=None):
    ui,current,clicks=production_budget_ui()
    current.update(box=12,ignored=False,result_wait_frames=0,cancelled=False,
                   balance_checks=[],initial_checks=[],opens=0)
    image=np.full((720,1280,3),255,np.uint8)
    # 只有新用例提供可读余额区；旧纯白 mock 不能获得重试授权。
    image[431:449,465:489]=30
    image[431:449,757:781]=30
    original_click=ui.click
    original_swipe=ui.context.tasker.controller.post_swipe
    def click(x,y):
        if (x,y)==(1025,618):current["opens"]+=1
        original_click(x,y)
    ui.click=click
    def swipe(*parameters):
        if not current["gestures"] or failure=="twice":
            current["gestures"].append(parameters)
            def wait():
                clicks.append((770,525))
                current["ignored"]=True
            return SimpleNamespace(wait=wait,succeeded=True)
        return original_swipe(*parameters)
    ui.context.tasker.controller.post_swipe=swipe
    def cancel(x,y):
        assert (x,y)==(510,525)
        def wait():
            clicks.append((x,y))
            current.update(page="main",cancelled=True)
            if failure=="pool":current["cans"]-=1
            if failure=="box":current["box"]+=1
            if failure=="cancel_stop":ui.context.tasker.stopping=True
        return SimpleNamespace(wait=wait,succeeded=True)
    ui.context.tasker.controller.post_click=cancel
    def capture(context):
        result=image.copy()
        if current["ignored"] and not current["cancelled"]:
            current["result_wait_frames"]+=1
            if current["result_wait_frames"]==2:
                if failure=="page":current["page"]="unknown"
                if failure=="changed_pixels":result[300:340,500:550]=30
                if failure=="result":current["page"]="draw_result"
            elif failure in ("page","result") and current["result_wait_frames"]==3:
                current["page"]="draw_confirm"
        paint_main_digits(result,current)
        return result
    ui.capture=capture
    def confirmation_balance(image,key,roi):
        current["balance_checks"].append(key)
        if failure=="unreadable":raise ValueError("本次确认余额无法读取")
        if failure=="confirmation_delta" and current["cancelled"]:
            return "199" if "before" in key else "99"
        return "200" if "before" in key else "100"
    ui.reader.confirmation_balance=confirmation_balance
    def initial_balance(image):
        current["initial_checks"].append(current["page"])
        return 199 if failure=="balance" else 200
    ui.reader.initial_balance=initial_balance
    original_confirmation=ui.reader.draw_confirmation
    def confirmation(image):
        if current["opens"]>1:
            if failure=="amount":return (9,100,None,None)
            if failure=="fee":return (10,90,None,None)
        return original_confirmation(image)
    ui.reader.draw_confirmation=confirmation
    if failure=="result":ui.reader.draw_result=lambda image:123
    def guard(controller):
        if current["ignored"] and not current["cancelled"]:
            if failure=="guard_stop":ui.context.tasker.stopping=True
            if failure=="guard_page":current["page"]="unknown"
    monkeypatch.setattr("agent.realtime.exchange_shop.require_game_foreground",guard)
    return ui,current,clicks


def test_original_confirmation_retry_rechecks_pool_balance_and_only_spends_once(tmp_path,monkeypatch):
    ui,current,clicks=retry_confirmation_ui(monkeypatch)
    f=flow(ui,tmp_path,max_draws=10)
    assert f.run() and f.draws==10 and f.budget.spent_draws==10
    assert 20<=current["result_wait_frames"]<40
    assert clicks.count((510,525))==1 and current["opens"]==2
    assert current["initial_checks"]==["main","main"]
    assert current["remaining"]==170 and current["cans"]==9
    assert current["gestures"]==[(770,525,770,525,150)]*2
    data={"receipt":ui.operation, "budget":f.budget.snapshot(), "status":"confirmed" if ui.operation["phase"]=="completed" else "pending"}
    assert data["status"]=="confirmed" and data["budget"]["estimated_spent_currency"]==100


@pytest.mark.parametrize("failure", ("changed_pixels","result","unreadable",
    "pool","box","balance","confirmation_delta","amount","fee","guard_page"))
def test_original_confirmation_retry_requires_complete_unchanged_evidence(tmp_path,monkeypatch,failure):
    ui,current,clicks=retry_confirmation_ui(monkeypatch,failure=failure)
    f=flow(ui,tmp_path,max_draws=10)
    with pytest.raises((RuntimeError,ValueError)):f.run()
    assert len(current["gestures"])==1 and f.draws==0 and f.budget.spent_draws==0
    assert clicks.count((510,525))<=1 and clicks.count((1068,648))==0
    if failure in ("page","changed_pixels","result","unreadable","guard_page"):
        assert (510,525) not in clicks
    assert not (tmp_path/"ledger.json").exists()


@pytest.mark.parametrize("failure", ("guard_stop","cancel_stop"))
def test_original_confirmation_retry_stop_blocks_all_later_inputs(tmp_path,monkeypatch,failure):
    ui,current,clicks=retry_confirmation_ui(monkeypatch,failure=failure)
    f=flow(ui,tmp_path,max_draws=10)
    with pytest.raises(ExchangeStopped):f.run()
    assert len(current["gestures"])==1 and f.budget.spent_draws==0
    assert current["opens"]==1 and (1068,648) not in clicks
    assert clicks.count((510,525))==(1 if failure=="cancel_stop" else 0)


def test_original_confirmation_retry_budget_never_allows_third_submission(tmp_path,monkeypatch):
    ui,current,clicks=retry_confirmation_ui(monkeypatch,failure="twice")
    f=flow(ui,tmp_path,max_draws=10)
    with pytest.raises(RuntimeError):f.run()
    assert len(current["gestures"])==2 and clicks.count((510,525))==1
    assert current["opens"]==2 and f.draws==0 and f.budget.spent_draws==0
    with pytest.raises(RuntimeError,match="禁止重复确认"):ui.draw_once(10)
    assert len(current["gestures"])==2


def result_close_ui(monkeypatch, *, missed=1, failure=None, emptied=False):
    ui,current,clicks=production_budget_ui()
    current.update(close_attempts=0,close_frames=0)
    if emptied:
        current.update(remaining=10,cans=1,special=0)
    original_click=ui.click
    def click(x,y):
        if (x,y)!=(1068,648):
            return original_click(x,y)
        clicks.append((x,y))
        current["close_attempts"]+=1
        if failure=="click_stop":ui.context.tasker.stopping=True
        if current["close_attempts"]>missed:
            current["page"]="main"
            if emptied:current.update(box=20,remaining=180,cans=10,special=1)
    ui.click=click
    def post_click(x,y):
        return SimpleNamespace(wait=lambda:click(x,y),succeeded=True)
    ui.context.tasker.controller.post_click=post_click
    image=np.full((720,1280,3),255,np.uint8)
    original_capture=ui.capture
    def capture(context):
        if not current["close_attempts"]:return original_capture(context)
        current["close_frames"]+=1
        n=current["close_frames"]
        result=image.copy()
        if failure=="delayed" and n==6:current["page"]="main"
        if failure=="page" and n==2:current["page"]="unknown"
        if failure=="page" and n==3:current["page"]="draw_result"
        if failure=="award" and n==2:result[250:275,750:775]=0
        if failure=="balance" and n==2:result[543:555,1050:1060]=0
        if failure=="animation":result[220:300,300:400]=n%255
        if failure=="capture_stop" and n==5:context.tasker.stopping=True
        paint_main_digits(result,current)
        return result
    ui.capture=capture
    def guard(controller):
        if current["close_attempts"]:
            if failure=="guard_stop":ui.context.tasker.stopping=True
            if failure=="guard_page":current["page"]="unknown"
    monkeypatch.setattr("agent.realtime.exchange_shop.require_game_foreground",guard)
    return ui,current,clicks


@pytest.mark.parametrize("missed", (1,2,3))
@pytest.mark.parametrize("emptied", (False,True))
def test_result_close_retries_only_close_and_confirms_one_draw(tmp_path,monkeypatch,missed,emptied):
    ui,current,clicks=result_close_ui(monkeypatch,missed=missed,emptied=emptied)
    f=flow(ui,tmp_path,max_draws=10)
    assert f.run() and f.draws==10 and f.budget.spent_draws==10
    assert current["close_attempts"]==missed+1
    assert current["gestures"]==[(770,525,770,525,150)]
    assert clicks.count((1025,618))==1
    assert ui.operation["phase"]=="completed"


@pytest.mark.parametrize("failure", ("page","award","balance","guard_page",None))
@pytest.mark.parametrize("emptied", (False,True))
def test_result_close_exhaustion_or_changed_evidence_stops_current_round(tmp_path,monkeypatch,failure,emptied):
    ui,current,clicks=result_close_ui(monkeypatch,missed=9,failure=failure,emptied=emptied)
    f=flow(ui,tmp_path,max_draws=10)
    with pytest.raises(RuntimeError):f.run()
    assert current["close_attempts"]==(4 if failure is None else 1)
    assert len(current["gestures"])==1 and f.draws==0 and f.budget.spent_draws==0
    assert ui.operation["phase"]=="result_verified"
    assert not (tmp_path/"ledger.json").exists()


@pytest.mark.parametrize("failure", ("click_stop","capture_stop","guard_stop"))
def test_result_close_stop_prevents_retry(tmp_path,monkeypatch,failure):
    ui,current,clicks=result_close_ui(monkeypatch,missed=9,failure=failure)
    with pytest.raises(ExchangeStopped):flow(ui,tmp_path,max_draws=10).run()
    assert current["close_attempts"]==1 and len(current["gestures"])==1
    assert not (tmp_path/"ledger.json").exists()


@pytest.mark.parametrize("failure,expected_clicks", (("delayed",1),("animation",2)))
def test_result_close_waits_for_delayed_main_and_ignores_background_animation(tmp_path,monkeypatch,failure,expected_clicks):
    ui,current,clicks=result_close_ui(monkeypatch,failure=failure)
    assert flow(ui,tmp_path,max_draws=10).run()
    assert current["close_attempts"]==expected_clicks and len(current["gestures"])==1


@pytest.mark.parametrize("page,point,region", (
    ("settings",(640,603),(181,76,920,475)),
    ("contents",(640,642),(365,39,517,565)),
    ("reset_done",(640,448),(365,231,519,166))))
@pytest.mark.parametrize("changed", (False,True))
def test_nonconsuming_close_paths_retry_only_unchanged_page(monkeypatch,page,point,region,changed):
    ui,current,clicks=production_budget_ui()
    ui.reader.read_currency=False
    current["page"]=page
    ui.capture_new()
    def click(*target):
        assert target==point
        clicks.append(target)
        if len(clicks)==2:current["page"]="main"
    ui.click=click
    ui.context.tasker.controller.post_click=lambda *target:SimpleNamespace(wait=lambda:click(*target),succeeded=True)
    monkeypatch.setattr("agent.realtime.exchange_shop.require_game_foreground",lambda controller:None)
    ui.close_verified(page,lambda image:True,True,point,region)
    capture=ui.capture;n=0
    def changed_capture(context):
        nonlocal n
        n+=1
        image=capture(context).copy()
        if changed and n==2:
            x,y,_,_=region
            image[y:y+10,x:x+10]=0
        return image
    ui.capture=changed_capture
    if changed:
        with pytest.raises(RuntimeError):ui.stable("main",ui.reader.main)
        assert clicks==[point]
    else:
        assert ui.stable("main",ui.reader.main)==(19,180,180,1,None)
        assert clicks==[point,point]


@pytest.mark.parametrize("missed", (1,9))
def test_reset_done_retry_uses_next_box_gate_without_reconfirming_reset(monkeypatch,missed):
    ui,current,clicks=production_budget_ui()
    current["page"]="reset_done"
    ui.reader.reset_done=lambda image:True
    new=(20,180,180,1,200)
    ui.reader.main=lambda image:new
    def click(*target):
        assert target==(640,448)
        clicks.append(target)
        if len(clicks)>missed:current["page"]="main"
    ui.click=click
    ui.context.tasker.controller.post_click=lambda *target:SimpleNamespace(wait=lambda:click(*target),succeeded=True)
    monkeypatch.setattr("agent.realtime.exchange_shop.require_game_foreground",lambda controller:None)
    before=state(remaining=140,special=0,currency=200)
    if missed==1:
        assert ui.finish_reset_result(before)==new
        assert len(clicks)==2
    else:
        with pytest.raises(RuntimeError):ui.finish_reset_result(before)
        assert len(clicks)==4


@pytest.mark.parametrize("ignore_tenth", (False,True))
def test_nonfull_box_six_draws_then_reset_then_three_draws_keep_transaction_identity(tmp_path,monkeypatch,ignore_tenth):
    from agent.realtime.exchange_shop_policy import Decision
    ui,current,clicks=production_budget_ui()
    current.update(box=37,remaining=90,cans=6,special=0)
    original_click=ui.click
    def click(x,y):
        if (x,y)==(773,465):
            clicks.append((x,y));current["page"]="reset_confirm"
        elif (x,y)==(769,526):
            clicks.append((x,y));current.update(box=38,remaining=180,cans=10,special=1,page="main")
        else:original_click(x,y)
    ui.click=click
    ui.reader.matches=lambda image,name:name=="main_reset_enabled"
    ui.reader.reset_confirmation=lambda image:current["page"]=="reset_confirm"
    # 此回归固定已观测的随机掉落路径，只检查连续导航／提交，不替代策略数学测试。
    monkeypatch.setattr("agent.realtime.exchange_shop.decide",lambda state,budget,stopped:
        Decision("stop") if budget<10 else Decision("reset") if state.cans==0 else Decision("draw",10))
    original_swipe=ui.context.tasker.controller.post_swipe
    def swipe(*parameters):
        if ignore_tenth and len(current["gestures"])==9:
            current["gestures"].append(parameters)
            return SimpleNamespace(wait=lambda:clicks.append((770,525)),succeeded=True)
        return original_swipe(*parameters)
    ui.context.tasker.controller.post_swipe=swipe
    f=flow(ui,tmp_path,max_draws=100 if ignore_tenth else 90)
    if ignore_tenth:
        with pytest.raises(RuntimeError,match="draw_result未稳定"):f.run()
    else:assert f.run()
    assert f.draws==90 and f.budget.spent_draws==90
    assert current["box"]==38 and current["remaining"]==150 and current["cans"]==7
    assert clicks.count((769,526))==1
    assert len(current["gestures"])==(10 if ignore_tenth else 9)
    data={"receipt":ui.operation, "budget":f.budget.snapshot(), "status":"confirmed" if ui.operation["phase"]=="completed" else "pending"}
    assert data["status"]==("pending" if ignore_tenth else "confirmed")
    assert data["budget"]["estimated_spent_currency"]==900


def test_actual_maafw_custom_controller_keeps_same_point_150ms_and_failed_job_contract(tmp_path):
    import subprocess
    import sys
    code="""
from maa.controller import CustomController
from maa.toolkit import Toolkit
import sys,time
import numpy as np
Toolkit.init_option(sys.argv[1])
class Memory(CustomController):
    def connect(self):return True
    def request_uuid(self):return 'offline-exchange-submit'
    def screencap(self):return np.zeros((720,1280,3),np.uint8)
    def swipe(self,x1,y1,x2,y2,duration):
        raise AssertionError('core should manage the touch sequence')
    def touch_down(self,contact,x,y,pressure):
        self.calls.append(('down',contact,x,y,time.monotonic()))
        return self.result
    def touch_move(self,contact,x,y,pressure):
        self.calls.append(('move',contact,x,y,time.monotonic()))
        return self.result
    def touch_up(self,contact):
        self.calls.append(('up',contact,None,None,time.monotonic()))
        return self.result
for result in (True,False):
    controller=Memory();controller.calls=[];controller.result=result
    assert controller.post_connection().wait().succeeded
    assert controller.post_screencap().wait().succeeded
    job=controller.post_swipe(770,525,770,525,150)
    job.wait()
    assert bool(job.succeeded)==result,(result,controller.calls)
    assert controller.calls[0][0]=='down' and controller.calls[-1][0]=='up',controller.calls
    assert all(call[2:4]==(770,525) for call in controller.calls if call[0]!='up')
    assert controller.calls[-1][-1]-controller.calls[0][-1]>=.12
print('same-point-150ms-job-contract')
"""
    result=subprocess.run([sys.executable,"-c",code,str(tmp_path/"maa-logs")],cwd=tmp_path,
                          capture_output=True,text=True,timeout=20)
    assert result.returncode==0,result.stdout+result.stderr
    assert "same-point-150ms-job-contract" in result.stdout


@pytest.mark.parametrize("maximum", (10001,999999))
def test_large_user_budget_is_accepted_without_cross_task_limit(maximum):
    budget=ExchangeBudget.from_options(validate_options({"max_draws":maximum}),None)
    assert budget.remaining==maximum


def test_preview_does_not_open_or_correct_settings(tmp_path):
    ui=UI([state()])
    ui.check_settings=lambda:pytest.fail("预览不应打开设置")
    assert flow(ui,tmp_path,execute=False).run()
    assert ui.actions==["read"]


def test_selected_mode_uses_actual_box_instead_of_blocking(tmp_path):
    ui=UI([state(),state(remaining=170,cans=9,currency=30722)])
    f=flow(ui,tmp_path,max_draws=10,mode="five230")
    assert f.run() and f.draws==10


def test_historical_lock_and_pending_are_never_accessed_or_modified(tmp_path,monkeypatch):
    old=tmp_path/"consumption.json"
    lock=tmp_path/"consumption.lock"
    old.write_bytes(b'{"status":"pending"}')
    lock.write_bytes(b'old-lock')
    before=(old.read_bytes(),lock.read_bytes())
    ui,current,clicks=production_budget_ui()
    def no_read(*args,**kwargs):pytest.fail("正式抽箱不能访问历史账本")
    with monkeypatch.context() as patch:
        patch.setattr(Path,"read_text",no_read)
        patch.setattr(Path,"open",no_read)
        assert flow(ui,tmp_path,max_draws=10).run()
    assert (old.read_bytes(),lock.read_bytes())==before
    assert len(current["gestures"])==1


def test_precommit_failure_does_not_block_next_fresh_task(tmp_path):
    first,current,_=production_budget_ui(failure="insufficient")
    with pytest.raises(RuntimeError,match="未提交"):flow(first,tmp_path,max_draws=10).run()
    assert current["gestures"]==[]
    fresh,current,_=production_budget_ui()
    assert flow(fresh,tmp_path,max_draws=10).run()
    assert len(current["gestures"])==1


@pytest.mark.parametrize("changed", (None,"page","state","offer"))
def test_draw_opener_retry_rechecks_main_and_fee(tmp_path,changed):
    ui,current,clicks=production_budget_ui()
    original_click=ui.click
    misses=[0]
    def click(x,y):
        if (x,y)==(1025,618) and misses[0]==0:
            misses[0]+=1
            clicks.append((x,y))
            if changed=="page":current["page"]="unknown"
            if changed=="state":current["remaining"]-=1
            if changed=="offer":ui.reader.draw_offer=lambda image:(9,90)
            return
        original_click(x,y)
    ui.click=click
    f=flow(ui,tmp_path,max_draws=10)
    if changed is None:
        assert f.run() and f.draws==10
        assert clicks.count((1025,618))==2 and len(current["gestures"])==1
    else:
        with pytest.raises(RuntimeError):f.run()
        assert clicks.count((1025,618))==1 and current["gestures"]==[]


@pytest.mark.parametrize("amount", range(1,10))
def test_actual_tail_offer_and_confirmation_support_every_remaining_amount(tmp_path,amount):
    ui,current,clicks=production_budget_ui()
    current.update(remaining=amount,cans=1,special=0)
    original_ocr=ui.reader.ocr
    def ocr(image,*,roi):
        values={(989,599,128,31):f"{amount}个交换",(1030,635,94,31):f"{amount*10}枚",
                (460,251,360,31):f"消费礼物币{amount*10}枚",(528,281,221,31):f"领取礼物{amount}个奖品。"}
        return SimpleNamespace(text=values[roi],confidence=.999) if roi in values else original_ocr(image,roi=roi)
    ui.reader.ocr=ocr
    original_click=ui.click
    def click(x,y):
        if (x,y)==(1068,648):
            clicks.append((x,y));current.update(page="main",box=20,remaining=180,cans=10,special=1)
        else:original_click(x,y)
    ui.click=click
    def swipe(*params):
        current["gestures"].append(params)
        def wait():
            clicks.append((770,525));current.update(page="draw_result",remaining=0,cans=0)
        return SimpleNamespace(wait=wait,succeeded=True)
    ui.context.tasker.controller.post_swipe=swipe
    f=flow(ui,tmp_path,max_draws=amount)
    assert f.run() and f.draws==amount and len(current["gestures"])==1


def test_exact_pixel_ocr_cache_saves_calls_but_changes_and_failures_reread():
    calls=[]
    def ocr(image,*,roi):
        calls.append(roi)
        return SimpleNamespace(text="170/180",confidence=.999)
    reader=ExchangeReader(ocr=ocr)
    image=np.zeros((720,1280,3),np.uint8)
    for _ in range(8):assert reader.ratio(image,"remaining",(853,184,100,38),(180,))==(170,180)
    assert len(calls)==1
    image[190,860]=1
    assert reader.ratio(image,"remaining",(853,184,100,38),(180,))==(170,180)
    assert len(calls)==2
    reader.ocr=lambda *a,**k:SimpleNamespace(text="170/180",confidence=.89)
    with pytest.raises(ValueError):reader.ratio(image,"remaining",(853,184,100,38),(180,))


@pytest.mark.parametrize("field,roi,valid", (("box",(666,184,103,39),"第19箱"),
    ("remaining",(853,184,100,38),"17/180")))
def test_full_field_low_confidence_fallback_does_not_change_threshold(field,roi,valid):
    calls=[]
    def ocr(image,*,roi):
        calls.append(roi)
        return SimpleNamespace(text=valid,confidence=.89 if len(calls)==1 else .999)
    reader=ExchangeReader(ocr=ocr)
    assert reader.field_text(np.zeros((720,1280,3),np.uint8),field,roi)==valid
    assert len(calls)==2
    x,y,w,h=roi
    assert calls[1]==(x-2,y-2,w+4,h+4)


def test_normal_transaction_reduces_ocr_and_polling_without_shortening_confirmation(tmp_path):
    ui,current,_=production_budget_ui()
    calls=[];original=ui.reader.ocr
    def ocr(*args,**kwargs):
        calls.append(kwargs["roi"])
        return original(*args,**kwargs)
    ui.reader.ocr=ocr
    f=flow(ui,tmp_path,max_draws=10)
    assert f.run()
    assert current["clock"][0]<1.7
    assert len(calls)<=12
    assert ui.operation["submit_stability"]["elapsed_seconds"]>=.8



def test_original_confirmation_fast_retry_keeps_slow_transition_timeout(tmp_path,monkeypatch):
    ui,current,_=retry_confirmation_ui(monkeypatch)
    assert flow(ui,tmp_path,max_draws=10).run()
    assert 20<=current["result_wait_frames"]<40
    assert current["clock"][0]<8
    slow,current,_=retry_confirmation_ui(monkeypatch,failure="unreadable")
    with pytest.raises(RuntimeError):flow(slow,tmp_path,max_draws=10).run()
    assert current["result_wait_frames"]>=200
    assert len(current["gestures"])==1


@pytest.mark.parametrize("disturbance", ("page", "small_pixels", "ocr"))
def test_original_confirmation_rebuilds_full_stability_after_transient_failure(tmp_path,monkeypatch,disturbance):
    ui,current,clicks=retry_confirmation_ui(monkeypatch,failure="page" if disturbance=="page" else None)
    original_capture=ui.capture
    def capture(context):
        frame=original_capture(context)
        if current["ignored"] and not current["cancelled"] and current["result_wait_frames"]==2:
            frame[300,500]=0
        return frame
    ui.capture=capture
    original_balance=ui.reader.confirmation_balance
    def balance(image,key,roi):
        if disturbance=="ocr" and image[300,500,0]==0:
            raise ValueError("短暂遮挡")
        return original_balance(image,key,roi)
    ui.reader.confirmation_balance=balance
    assert flow(ui,tmp_path,max_draws=10).run()
    assert len(current["gestures"])==2 and clicks.count((510,525))==1
    assert current["result_wait_frames"]>=23


@pytest.mark.parametrize("conflict", ("balance", "amount", "other_page", "animation", "unknown", "continued"))
def test_original_confirmation_conflict_or_missing_identity_never_resubmits(tmp_path,monkeypatch,conflict):
    ui,current,clicks=retry_confirmation_ui(monkeypatch)
    original_capture=ui.capture
    def capture(context):
        frame=original_capture(context)
        if current["ignored"] and not current["cancelled"]:
            n=current["result_wait_frames"]
            if n==2:
                frame[300,500]=0
                if conflict=="other_page":current["page"]="settings"
            if n==3 and conflict=="other_page":current["page"]="draw_confirm"
            if conflict=="unknown":current["page"]="unknown"
        return frame
    ui.capture=capture
    original_balance=ui.reader.confirmation_balance
    ui.reader.confirmation_balance=lambda image,key,roi: (
        "199" if "before" in key else "99") if conflict=="balance" and image[300,500,0]==0 else original_balance(image,key,roi)
    original_confirmation=ui.reader.draw_confirmation
    ui.reader.draw_confirmation=lambda image: (9,90,None,None) if conflict=="amount" and image[300,500,0]==0 else original_confirmation(image)
    if conflict=="animation":
        monkeypatch.setattr("agent.realtime.exchange_shop_navigation._animation_frame",
                            lambda ui:current["ignored"] and current["result_wait_frames"]==2)
    if conflict=="continued":
        begin=ui.begin_operation
        def begin_continued(*args):
            begin(*args)
            ui.operation["continuation_from"]={"operation_id":"previous"}
        ui.begin_operation=begin_continued
    with pytest.raises(RuntimeError):flow(ui,tmp_path,max_draws=10).run()
    assert len(current["gestures"])==1 and (510,525) not in clicks
    assert ui.operation["phase"]=="submitted"


def test_nonconsuming_entry_recovers_transient_main_ocr_failure():
    main=(29,180,180,1,19522)
    ui,clicks,captures=navigation_ui([main]*14+["contents"]*2+[main]*2)
    original=ui.reader.main
    def read(image):
        if len(captures)==3:raise ValueError("数字短暂遮挡")
        return original(image)
    ui.reader.main=read
    assert ui.read_state()==state(box=29,currency=19522)
    assert clicks==[(1029,465)]*2+[(640,642)]


def pressed_draw_entry_ui(monkeypatch, *, target_after=3, conflict=False):
    ui,current,clicks=production_budget_ui()
    current.update(entry_waiting=False,entry_frames=0,pressed_offer_reads=0)
    original_click=ui.click
    def click(x,y):
        original_click(x,y)
        if (x,y)==(1025,618):
            current.update(page="main",entry_waiting=True)
    ui.click=click
    original_capture=ui.capture
    def capture(context):
        if current["entry_waiting"]:
            current["entry_frames"]+=1
            if target_after is not None and current["entry_frames"]>=target_after:
                current.update(page="draw_confirm",entry_waiting=False)
        return original_capture(context)
    ui.capture=capture
    original_offer=ui.reader.draw_offer
    def offer(image):
        if current["entry_waiting"]:
            current["pressed_offer_reads"]+=1
            return (10,0)
        return original_offer(image)
    ui.reader.draw_offer=offer
    if conflict:
        ui.reader.draw_confirmation=lambda image:(9,90,None,None)
    monkeypatch.setattr("agent.realtime.exchange_shop.require_game_foreground",lambda controller:None)
    return ui,current,clicks


def test_pressed_offer_distortion_waits_for_correct_confirmation_and_submits_once(monkeypatch):
    ui,current,clicks=pressed_draw_entry_ui(monkeypatch)
    f=flow(ui,None,max_draws=10)
    assert f.run() and f.draws==10
    assert current["pressed_offer_reads"]==0
    assert clicks.count((1025,618))==1 and len(current["gestures"])==1


def test_pressed_offer_persistent_conflict_never_authorizes_entry_retry(monkeypatch):
    ui,current,clicks=pressed_draw_entry_ui(monkeypatch,target_after=None)
    with pytest.raises(RuntimeError,match="费用已变化"):
        flow(ui,None,max_draws=10).run()
    assert current["entry_frames"]==11 and current["pressed_offer_reads"]==1
    assert clicks.count((1025,618))==1 and current["gestures"]==[]


def test_pressed_offer_distortion_does_not_allow_conflicting_confirmation(monkeypatch):
    ui,current,clicks=pressed_draw_entry_ui(monkeypatch,conflict=True)
    with pytest.raises(RuntimeError,match="交换确认与本次预算或余额冲突"):
        flow(ui,None,max_draws=10).run()
    assert current["pressed_offer_reads"]==0
    assert clicks.count((1025,618))==1 and current["gestures"]==[]


def balance_limited_ui(*, balance=70, offer=(7,70)):
    ui,current,clicks=production_budget_ui()
    current.update(actual_balance=balance,actual_balance_reads=0)
    ui.reader.draw_offer=lambda image:offer
    def initial_balance(image):
        current["actual_balance_reads"]+=1
        return current["actual_balance"]
    ui.reader.initial_balance=initial_balance
    return ui,current,clicks


@pytest.mark.parametrize("balance,offer", ((70,(7,70)),(79,(7,70)),(0,(0,0)),(9,(0,0))))
def test_smaller_explicit_offer_and_three_actual_balances_end_without_consumption(tmp_path,balance,offer):
    ui,current,clicks=balance_limited_ui(balance=balance,offer=offer)
    reports=[]
    f=ExchangeFlow(ui,{"execute":True,"max_draws":600},report=reports.append)
    assert f.run() and f.draws==0 and f.budget.spent_draws==0
    assert current["actual_balance_reads"]==3
    assert current["gestures"]==[] and (1025,618) not in clicks
    assert ui.operation["phase"]=="not_submitted"
    assert ui.operation["unaffordable_offer"]["balance"]==balance
    assert f"已抽0次，剩余{balance}币全部保留" in reports[-1]


def test_actual_balance_stop_preserves_already_completed_draws_and_user_budget(tmp_path):
    ui,current,clicks=balance_limited_ui(balance=170)
    ui.reader.draw_offer=lambda image:(min(10,current["actual_balance"]//10),min(100,current["actual_balance"]//10*10))
    original_swipe=ui.context.tasker.controller.post_swipe
    def swipe(*args):
        job=original_swipe(*args)
        wait=job.wait
        def complete():
            wait()
            current["actual_balance"]-=100
        job.wait=complete
        return job
    ui.context.tasker.controller.post_swipe=swipe
    reports=[]
    f=ExchangeFlow(ui,{"execute":True,"max_draws":600},report=reports.append)
    assert f.run() and f.draws==10 and f.budget.spent_draws==10 and f.budget.remaining==590
    assert len(current["gestures"])==1 and clicks.count((1025,618))==1
    assert current["actual_balance_reads"]==3 and ui.current_state.cans is None
    assert "已抽10次，剩余70币全部保留" in reports[-1]


@pytest.mark.parametrize("balance,offer", ((100,(7,70)),(60,(7,70)),(70,(7,60)),(70,(11,110)),(70,(7,100)),(70,(0,0))))
def test_small_offer_conflicting_with_price_or_affordability_still_fails(tmp_path,balance,offer):
    ui,current,clicks=balance_limited_ui(balance=balance,offer=offer)
    with pytest.raises(RuntimeError):flow(ui,tmp_path,max_draws=20).run()
    assert current["gestures"]==[] and (1025,618) not in clicks
    assert ui.operation["phase"]=="prepared"


@pytest.mark.parametrize("change", ("balance","offer","page","stop"))
def test_actual_balance_stop_requires_stable_fresh_page_offer_and_balance(tmp_path,change):
    ui,current,clicks=balance_limited_ui()
    read_balance=ui.reader.initial_balance
    def balance(image):
        result=read_balance(image)
        if current["actual_balance_reads"]==1:
            if change=="balance":current["actual_balance"]=71
            if change=="offer":ui.reader.draw_offer=lambda image:(6,60)
            if change=="page":current["page"]="unknown"
            if change=="stop":ui.context.tasker.stopping=True
        return result
    ui.reader.initial_balance=balance
    f=flow(ui,tmp_path,max_draws=20)
    with pytest.raises(ExchangeStopped if change=="stop" else (RuntimeError,ValueError)):f.run()
    assert current["gestures"]==[] and (1025,618) not in clicks
    assert f.draws==0 and f.budget.spent_draws==0


@pytest.mark.parametrize("phase", ("retry_ready","submitted"))
def test_small_offer_does_not_hide_retry_or_unresolved_consumption(phase):
    ui,current,clicks=balance_limited_ui()
    before=state(currency=None)
    ui.current_state=before
    ui.begin_operation("pending",before,SimpleNamespace(action="draw",amount=10),{"remaining_draws":20})
    ui.operation["phase"]=phase
    assert ui._unaffordable_offer(before,10,(7,70)) is None
    assert current["actual_balance_reads"]==0 and clicks==[]
