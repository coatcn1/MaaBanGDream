"""连续入口使用动态页面与余额回放，禁止测试替身悄悄跳过实际提交链。"""
from types import SimpleNamespace

import pytest

from agent.realtime.exchange_shop import ExchangeStopped, validate_options
from test_exchange_shop import production_budget_ui, flow


def continued_ui(monkeypatch, *, response="confirm", special_at=0, valid=True):
    ui, current, clicks = production_budget_ui(initial_currency=2000)
    current.update(balance=2000, settled=0, fast=0, valid=valid)
    import agent.realtime.exchange_shop_result as visual
    monkeypatch.setattr(visual, "can_continue_result", lambda reader, image:
                        current["page"] == "draw_result" and current["valid"] and current["special"] == 1)
    monkeypatch.setattr(visual, "result_balance", lambda reader, image: current["balance"])
    monkeypatch.setattr("agent.realtime.exchange_shop.require_game_foreground", lambda controller: None)
    ui.reader.initial_balance = lambda image: current["balance"]
    original_confirmation = ui.reader.draw_confirmation
    ui.reader.draw_confirmation = lambda image: ((10,100,current["balance"],current["balance"]-100)
        if ui.reader.read_currency else original_confirmation(image))
    original_click = ui.click
    def settle():
        current["settled"] += 1
        current["balance"] -= 100
        if current["settled"] == special_at:
            current["special"] = 0
    def click(x, y):
        if (x,y) == (770,620):
            clicks.append((x,y)); current["fast"] += 1
            if response == "confirm":
                current["page"] = "draw_confirm"
                current["popup_opened_at"] = current["clock"][0]
            elif response == "direct":
                current["remaining"] -= 10; current["cans"] -= 1; settle()
            elif response == "unknown":
                current["page"] = "unknown"
            return
        original_click(x,y)
        if (x,y) == (770,525):settle()
    ui.click = click
    ui.context.tasker.controller.post_click = lambda *point: SimpleNamespace(wait=lambda: click(*point), succeeded=True)
    ui.context.tasker.controller.post_swipe = lambda *args: SimpleNamespace(wait=lambda: (current["gestures"].append(args), click(770,525)), succeeded=True)
    return ui,current,clicks


def test_continued_many_draws_keep_independent_operations_and_real_final_reconciliation(monkeypatch,tmp_path):
    ui,current,clicks = continued_ui(monkeypatch)
    receipts=[]; original=ui.complete_operation
    def complete(after):
        receipt=original(after); receipts.append(dict(receipt)); return receipt
    ui.complete_operation=complete
    f=flow(ui,tmp_path,max_draws=60,continue_result=True)
    assert f.run() and f.draws == 60
    assert current["fast"] == 4 and current["balance"] == 1400
    assert len({r["operation_id"] for r in receipts}) == 6
    assert [r.get("result_evidence",{}).get("pool_source") for r in receipts[:4]] == ["result_inference"]*4
    assert ui.continuation_chain is None and current["page"] == "main"
    assert any("回主实读对账完成" in message for r in receipts for message in r.get("continuation_audit",[]))


@pytest.mark.parametrize("options", ({}, {"continue_result":False}, {"execute":False,"continue_result":True}))
def test_disabled_and_preview_never_click_result_left(monkeypatch,tmp_path,options):
    ui,current,_=continued_ui(monkeypatch)
    assert flow(ui,tmp_path,max_draws=40,**options).run()
    assert current["fast"] == 0


@pytest.mark.parametrize("maximum", (10,19,20))
def test_budget_boundary_does_not_retain_result(monkeypatch,tmp_path,maximum):
    ui,current,_=continued_ui(monkeypatch)
    assert flow(ui,tmp_path,max_draws=maximum,continue_result=True).run()
    assert current["fast"] == 0


@pytest.mark.parametrize("valid,special_at", ((False,0),(True,1)))
def test_special_or_unknown_labels_return_main_and_read_contents(monkeypatch,tmp_path,valid,special_at):
    ui,current,clicks=continued_ui(monkeypatch,valid=valid,special_at=special_at)
    if special_at:
        from agent.realtime.exchange_shop_policy import decide, Decision
        monkeypatch.setattr("agent.realtime.exchange_shop.decide", lambda state, **kwargs:
                            Decision("stop") if state.special == 0 else decide(state, **kwargs))
    assert flow(ui,tmp_path,max_draws=30,continue_result=True).run()
    assert current["fast"] == 0
    assert clicks.count((1029,465)) >= 2


def test_direct_debit_returns_main_reconciles_and_disables_fast_path(monkeypatch,tmp_path):
    ui,current,_=continued_ui(monkeypatch,response="direct")
    f=flow(ui,tmp_path,max_draws=50,continue_result=True)
    assert f.run() and f.draws == 50
    assert current["fast"] == 1 and current["balance"] == 1500
    assert not ui.continue_result and ui.continuation_chain is None


@pytest.mark.parametrize("response", ("miss","unknown"))
def test_missed_or_unknown_result_opener_never_repeats_input(monkeypatch,tmp_path,response):
    ui,current,_=continued_ui(monkeypatch,response=response)
    with pytest.raises(RuntimeError,match="连续入口响应未明确"):
        flow(ui,tmp_path,max_draws=40,continue_result=True).run()
    assert current["fast"] == 1 and current["settled"] == 1


def test_changed_result_before_click_closes_and_replans_without_fast_input(monkeypatch,tmp_path):
    ui,current,_=continued_ui(monkeypatch)
    def guard(controller):current["valid"] = False
    monkeypatch.setattr("agent.realtime.exchange_shop.require_game_foreground",guard)
    assert flow(ui,tmp_path,max_draws=40,continue_result=True).run()
    assert current["fast"] == 0 and current["settled"] == 4


def test_stop_at_foreground_guard_prevents_result_left_and_close(monkeypatch,tmp_path):
    ui,current,clicks=continued_ui(monkeypatch)
    def guard(controller):
        if ui.continuation is not None:ui.context.tasker.stopping=True
    monkeypatch.setattr("agent.realtime.exchange_shop.require_game_foreground",guard)
    with pytest.raises(ExchangeStopped):flow(ui,tmp_path,max_draws=40,continue_result=True).run()
    assert current["fast"] == 0 and (1068,648) not in clicks


def test_final_main_balance_conflict_blocks_further_consumption(monkeypatch,tmp_path):
    ui,current,_=continued_ui(monkeypatch)
    ui.reader.initial_balance=lambda image:current["balance"]+1
    with pytest.raises(RuntimeError,match="累计实读对账失败"):
        flow(ui,tmp_path,max_draws=40,continue_result=True).run()
    assert current["settled"] == 3


@pytest.mark.parametrize("value", (1,None,"true"))
def test_continue_option_strict_boolean(value):
    with pytest.raises(ValueError):validate_options({"continue_result":value})

@pytest.mark.parametrize("remaining,balance", ((19,2000),(180,190)))
def test_tail_or_insufficient_result_balance_never_authorizes_fast_entry(monkeypatch,tmp_path,remaining,balance):
    ui,current,_=continued_ui(monkeypatch)
    current.update(remaining=remaining,balance=balance,cans=1 if remaining==19 else 10)
    from agent.realtime.exchange_shop_policy import decide, Decision
    monkeypatch.setattr("agent.realtime.exchange_shop.decide", lambda state, **kwargs:
                        Decision("stop") if current["settled"] else decide(state, **kwargs))
    assert flow(ui,tmp_path,max_draws=40,continue_result=True).run()
    assert current["fast"] == 0 and ui.continuation is None


def test_conflicting_continuation_confirmation_is_not_submitted(monkeypatch,tmp_path):
    ui,current,_=continued_ui(monkeypatch)
    original=ui.reader.draw_confirmation
    ui.reader.draw_confirmation=lambda image: ((10,100,1999,1899) if ui.reader.read_currency else original(image))
    with pytest.raises(RuntimeError,match="确认余额、数量或金额不符"):
        flow(ui,tmp_path,max_draws=40,continue_result=True).run()
    assert current["fast"] == 1 and current["settled"] == 1


def test_freshness_failure_after_retained_result_never_clicks_or_closes(monkeypatch,tmp_path):
    ui,current,clicks=continued_ui(monkeypatch)
    original=ui.capture
    def capture(context):
        if ui.continuation is not None:return {"image":original(context),"reused":True}
        return original(context)
    ui.capture=capture
    with pytest.raises(RuntimeError,match="截图复用"):
        flow(ui,tmp_path,max_draws=40,continue_result=True).run()
    assert current["fast"] == 0 and (1068,648) not in clicks


def test_direct_consumption_empty_box_uses_automatic_next_box_gate(monkeypatch,tmp_path):
    ui,current,_=continued_ui(monkeypatch,response="direct")
    current.update(remaining=20,cans=2)
    original=ui.click
    def click(x,y):
        original(x,y)
        if (x,y)==(1068,648) and current["remaining"]==0:
            current.update(box=20,remaining=180,cans=10,special=1)
    ui.click=click
    ui.context.tasker.controller.post_click=lambda *point:SimpleNamespace(wait=lambda:click(*point),succeeded=True)
    f=flow(ui,tmp_path,max_draws=30,continue_result=True)
    assert f.run() and f.draws == 30
    assert current["fast"] == 1 and current["box"] == 20 and current["remaining"] == 170


def test_short_lived_confirmation_cache_reuses_identical_pixels_and_rereads_changes(monkeypatch):
    ui,current,_=continued_ui(monkeypatch)
    current["page"]="draw_confirm"
    ui.operation={"continue_confirmation":(10,100,2000,1900)}
    frame=ui.capture(ui.context)
    calls=[];original=ui.reader.draw_confirmation
    ui.reader.draw_confirmation=lambda image:(calls.append(True),original(image))[1]
    assert ui._read_draw_confirmation(frame)==(10,100,2000,1900)
    assert ui._read_draw_confirmation(frame.copy())==(10,100,2000,1900)
    assert len(calls)==1
    frame[426,454]=0
    assert ui._read_draw_confirmation(frame)==(10,100,2000,1900)
    assert len(calls)==2
    ui._continue_dialog_cache=None
    assert ui._read_draw_confirmation(frame)==(10,100,2000,1900)
    assert len(calls)==3

@pytest.mark.parametrize("change_at_guard", (False,True))
def test_confirmation_changes_during_window_or_after_foreground_guard_block_submit(monkeypatch,tmp_path,change_at_guard):
    ui,current,_=continued_ui(monkeypatch)
    original_capture=ui.capture
    original_confirmation=ui.reader.draw_confirmation
    current["conflicting"]=False
    def capture(context):
        frame=original_capture(context)
        if not change_at_guard and ui.operation and ui.operation.get("continue_confirmation"):
            current["conflicting"]=True
            frame[300,500]=0
        return frame
    ui.capture=capture
    ui.reader.draw_confirmation=lambda image: ((10,100,1901,1801)
        if ui.reader.read_currency and current["conflicting"] else original_confirmation(image))
    def guard(controller):
        if change_at_guard and ui.operation and ui.operation.get("continue_confirmation"):
            current["conflicting"]=True
    monkeypatch.setattr("agent.realtime.exchange_shop.require_game_foreground",guard)
    with pytest.raises(RuntimeError,match="提交前确认数量或费用变化"):
        flow(ui,tmp_path,max_draws=40,continue_result=True).run()
    assert current["fast"] == 1 and current["settled"] == 1


def test_unreadable_continued_result_balance_closes_and_requires_main_reconciliation(monkeypatch,tmp_path):
    ui,current,_=continued_ui(monkeypatch)
    import agent.realtime.exchange_shop_result as visual
    def balance(reader,image):
        if current["fast"] and current["page"]=="draw_result":raise ValueError("低置信")
        return current["balance"]
    monkeypatch.setattr(visual,"result_balance",balance)
    f=flow(ui,tmp_path,max_draws=40,continue_result=True)
    assert f.run() and f.draws == 40
    assert current["fast"] == 1 and ui.continuation_chain is None


def test_explicit_continued_result_balance_conflict_never_closes_or_consumes_again(monkeypatch,tmp_path):
    ui,current,clicks=continued_ui(monkeypatch)
    import agent.realtime.exchange_shop_result as visual
    monkeypatch.setattr(visual,"result_balance",lambda reader,image:current["balance"]+(1 if current["settled"]>=2 else 0))
    with pytest.raises(RuntimeError,match="提交后余额无法对账"):
        flow(ui,tmp_path,max_draws=40,continue_result=True).run()
    assert current["fast"] == 1 and current["settled"] == 2
    assert (1068,648) not in clicks
