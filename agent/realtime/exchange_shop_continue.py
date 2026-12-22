"""结果页连续十连的短期凭据；所有推算最终须回主页面实读核账。"""
from .exchange_shop_policy import BoxState, locked_draw_is_certain


def _audit(ui, message):
    from .exchange_shop import log_task
    ui.operation.setdefault("continuation_audit", []).append(message)
    try:
        log_task("交换所抽箱", "连续十连", "INFO", message)
    except Exception:
        pass


def _result(ui, image):
    from .exchange_shop_result import can_continue_result, result_balance
    if not can_continue_result(ui.reader, image):
        raise ValueError("十格、特别标签或连续十连报价未确认")
    balance = result_balance(ui.reader, image)
    if type(balance) is not int or balance < 0:
        raise ValueError("结果余额未确认")
    ui.stopped()
    return balance


def observe_result(ui, image):
    from .exchange_shop_result import can_continue_result, result_balance
    observed = ui.reader.draw_result(image)
    operation = ui.operation
    before = ui.current_state
    eligible = (ui.continue_result and operation and before.special == 1
                and operation["amount"] == 10 and before.remaining >= 20
                and operation.get("submit_gesture", {}).get("succeeded") is True
                and locked_draw_is_certain(before.remaining-10, 1, ui.next_budget))
    if not eligible and not operation.get("continue_confirmation"):
        return observed, False, None
    try:
        balance = result_balance(ui.reader, image)
        eligible = bool(eligible and type(balance) is int and balance >= 100
                        and can_continue_result(ui.reader, image))
    except ValueError:
        balance, eligible = None, False
    ui.stopped()
    return observed, eligible, balance


def retain_result(ui):
    operation = ui.operation
    before = ui.current_state
    observation, eligible, balance = ui._continuation_result or (None, False, None)
    if operation and operation.get("continue_confirmation"):
        if balance is not None and balance != operation["continue_confirmation"][3]:
            raise RuntimeError("连续十连提交后余额无法对账，禁止再次输入")
        # 已确认结果但余额低置信时仅允许右关闭，累计实读对账成功前不再消费。
        if balance is None:
            _audit(ui, "本笔结果余额未读，关闭后必须回主实读核账")
            return False
    if not eligible or observation != ui.observation:
        return False
    if balance < 100:
        return False
    if ui.continuation_chain is None:
        ui.continuation_chain = {"box":before.box, "total":before.total,
                                 "remaining":before.remaining-10, "balance":balance,
                                 "first_operation":operation["operation_id"], "draws":10}
    else:
        chain = ui.continuation_chain
        if balance != chain["balance"]-100:
            raise RuntimeError("连续结果累计余额不符")
        chain.update(remaining=before.remaining-10, balance=balance, draws=chain["draws"]+10)
    ui.continuation = {"operation_id":operation["operation_id"], "balance":balance,
                       "observation":ui.observation}
    ui.current_state = BoxState(before.box, before.remaining-10, before.total, None, 1, before.currency-100 if before.currency is not None else None).validate()
    operation["phase"] = "result_retained"
    operation["result_evidence"] = {"special_absent":True, "balance":balance,
                                    "observation":ui.observation, "pool_source":"result_inference"}
    _audit(ui, f"已核本笔未中特别，保留结果供下一笔独立规划；余额={balance}")
    return True


def reconcile_main(ui, additional=0):
    chain = ui.continuation_chain
    if chain is None:
        return
    ui.stopped()
    expected_remaining = chain["remaining"]-additional
    expected_box = chain["box"]
    if expected_remaining == 0:
        expected_box += 1
        expected_remaining = chain["total"]
    def read(image):
        main = ui.reader.main(image)
        balance = ui.reader.initial_balance(image)
        return main, balance
    main, balance = ui.stable("main", read)
    if (main[:3] != (expected_box, expected_remaining, chain["total"])
            or balance != chain["balance"]-additional*10):
        raise RuntimeError("连续交换回主页面累计实读对账失败，禁止后续消费")
    _audit(ui, f"回主实读对账完成：箱={main[0]} 剩余={main[1]} 余额={balance}；累计={chain['draws']+additional}抽")
    ui.continuation_chain = None


def open_continuation(ui, before, amount):
    from .exchange_shop import require_game_foreground, _ContinueReplan
    proof = ui.continuation
    operation = ui.operation
    if (not ui.continue_result or amount != 10 or before.special != 1 or before.remaining < 10
            or proof["operation_id"] != operation.get("previous_operation")
            or not locked_draw_is_certain(before.remaining, before.special, operation["budget"]["remaining_draws"])):
        raise RuntimeError("结果页缺少上一笔独立凭据或下一笔预算授权")
    ui.stopped()
    require_game_foreground(ui.context.tasker.controller)
    ui.stopped()
    ui.capture_new()
    try:
        if _result(ui, ui.last_frame) != proof["balance"] or proof["balance"] < 100:
            raise ValueError("连续入口余额变化")
    except ValueError:
        ui.stopped()
        # 消费入口尚未点击；仅关闭当前明确结果，回主实读后重新规划。
        if not ui.reader.page(ui.last_frame, "draw_result"):
            raise RuntimeError("连续入口复核时页面未知，禁止输入")
        ui.close_verified("draw_result", ui.reader.draw_result, ui.reader.draw_result(ui.last_frame),
                          (1068,648), (660,185,475,300))
        ui.stable("main", ui.reader.main)
        reconcile_main(ui)
        ui.continuation = None
        _audit(ui, "连续入口复核失效，回主重新规划")
        raise _ContinueReplan()
    ui.continuation = None
    operation["continuation_from"] = dict(proof)
    operation["phase"] = "continue_opener_sent"
    ui.stopped()
    # 此输入可能直接消费，严禁补点，也不调用可重试的主页面入口。
    job = ui.context.tasker.controller.post_click(770,620)
    job.wait()
    ui.stopped()
    if not job.succeeded:
        raise RuntimeError("连续入口点击失败，消费未明且不再输入")
    from .exchange_shop_result import result_balance
    previous = None
    for _ in range(100):
        ui.capture_new()
        try:
            if ui.reader.page(ui.last_frame, "draw_confirm"):
                operation["continue_confirmation"] = (10,100,proof["balance"],proof["balance"]-100)
                confirmation = ui._read_draw_confirmation(ui.last_frame)
                if confirmation != operation["continue_confirmation"]:
                    raise RuntimeError("连续入口确认余额、数量或金额不符，禁止提交")
                operation["phase"] = "prepared"
                return confirmation
            elif ui.reader.page(ui.last_frame, "draw_result"):
                balance = result_balance(ui.reader, ui.last_frame)
                marker = ("direct_result", balance)
                if balance == proof["balance"]-100 and previous == marker:
                    operation["phase"] = "submitted"
                    operation["direct_debit"] = {"balance":balance, "observation":ui.observation}
                    operation["observations"]["submitted"] = proof["observation"]
                    ui.continue_result = False
                    _audit(ui, "观察到左侧直接扣款100币的新结果，回主实读核账并停用连续入口")
                    return None
            else:
                marker = None
            previous = marker
        except ValueError:
            previous = None
        ui.stopped()
        ui.sleep(.15)
    raise RuntimeError("连续入口响应未明确，禁止补点或再次消费")
