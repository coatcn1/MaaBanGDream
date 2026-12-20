"""交换所只以火罐期望数量为收益，特别礼物仅约束换箱权限。"""
from dataclasses import dataclass
from functools import lru_cache
from math import comb

import numpy as np


# 长期平均收益的继续上界；实际任务使用余额与抽数上限约束的有限预算 DP。
THRESHOLDS = {
    180: (23, 46, 66, 86, 106, 125, 144, 163),
    230: (31, 60, 87, 112, 137, 161, 185, 209),
}


@dataclass(frozen=True)
class BoxState:
    box: int
    remaining: int
    total: int
    cans: int | None
    special: int
    currency: int | None

    def validate(self):
        if (any(type(value) is not int for key,value in self.__dict__.items() if key not in ("currency", "cans"))
                or self.currency is not None and type(self.currency) is not int
                or self.cans is not None and type(self.cans) is not int):
            raise ValueError("抽箱读数必须是整数")
        if (self.total not in THRESHOLDS or self.box < 1
                or not 0 <= self.remaining <= self.total
                or self.cans is not None and not 0 <= self.cans <= 10
                or self.special not in (0, 1) or (self.currency is not None and self.currency < 0)
                or (self.cans or 0) + self.special > self.remaining
                or self.cans is None and (self.special != 1 or self.remaining == 0)):
            raise ValueError("抽箱读数范围或剩余物品关系冲突")
        return self


@dataclass(frozen=True)
class Decision:
    action: str
    amount: int = 0
    threshold: int | None = None
    max_steps: int | None = None
    reason: str = ""


class FiniteBudgetPolicy:
    """无放回超几何 Bellman 递推；浮点计算概率，不截断期限或近似长期策略。"""

    def __init__(self, total):
        self.states = [(x,y,s) for x in range(1,total+1)
                       for y in range(min(10,x)+1) for s in (0,1) if y+s <= x]
        self.index = {state:i for i,state in enumerate(self.states)}
        self.full = self.index[(total,10,1)]
        self.amount = np.array([min(10,x) for x,_,_ in self.states])
        self.unlocked = np.array([s == 0 for _,_,s in self.states])
        count = len(self.states)
        self.next = np.zeros((22,count),dtype=np.int32)
        self.probability = np.zeros((22,count),dtype=np.float64)
        self.reward = np.array([min(10,x)*y/x for x,y,_ in self.states])
        for i,(x,y,s) in enumerate(self.states):
            amount=min(10,x)
            denominator=comb(x,amount)
            outcomes=[]
            for got in range(min(y,amount)+1):
                for special in range(s+1):
                    other=amount-got-special
                    if 0 <= other <= x-y-s:
                        following=(x-amount,y-got,s-special)
                        target=self.full if x == amount else self.index[following]
                        probability=comb(y,got)*comb(s,special)*comb(x-y-s,other)/denominator
                        outcomes.append((target,probability))
            for j,(target,probability) in enumerate(outcomes):
                self.next[j,i]=target
                self.probability[j,i]=probability
        self.box_steps = total // 10
        self.stable_actions = {}
        self.values = [np.zeros(count) for _ in range(11)]
        # 每层只缓存一个字节的动作：0 停止、1 继续、2 换箱；零收益并列时保留货币。
        self.actions = [np.zeros(count,dtype=np.uint8)]
        self.horizon = 0

    def extend(self, budget, stopped, *, actions_only=False):
        while self.horizon < budget:
            stopped()
            if actions_only and budget % 10 in self.stable_actions:
                break
            horizon=self.horizon+1
            residue = horizon % 10
            tail = self.amount <= residue
            if horizon < 10:
                continuation = np.where(tail, self.reward, 0.0)
            else:
                previous = self.values[(horizon-10) % 11]
                continuation = self.reward + np.sum(self.probability * previous[self.next], axis=0)
                # 新箱容量为十的倍数。尾数够清箱时，清完仍保留本层全部十连，
                # 否则会少一次十连，已由上面的上一层新箱价值覆盖。
                continuation[tail] = self.reward[tail] + continuation[self.full]
            # 新箱特别礼物未获得，不能立即重置；先求它才能消除零费用换箱的同层依赖。
            fresh=continuation[self.full]
            reset=self.unlocked & (fresh > continuation+1e-12)
            values=np.where(reset,fresh,continuation)
            self.values[horizon%11]=values
            self.actions.append(np.where(values > 0,np.where(reset,2,1),0).astype(np.uint8))
            self.horizon=horizon
            if horizon >= 10 and residue not in self.stable_actions:
                # 固定预算尾数，每多十抽的价值增量经概率加权和取最大值后仍在
                # 上一轮增量区间内。两种决策至多在一箱内回到新箱，逐步累积
                # 的相对误差不超过两倍箱长乘区间宽度。只有全部决策的差距
                # 都超过此界才复用动作。用尾数清箱与直接重置的差距恒为火罐数。
                spread = np.ptp(values - previous)
                margin = np.min(np.abs(continuation[self.unlocked & ~tail] - fresh))
                if margin > 2 * self.box_steps * spread + 1e-9 and values.min() > 0:
                    self.stable_actions[residue] = self.actions[-1]
        stopped()

    def action_at(self, budget, state, stopped):
        self.extend(budget, stopped, actions_only=True)
        actions = self.actions[budget] if budget <= self.horizon else self.stable_actions[budget % 10]
        return int(actions[self.index[state]])


@lru_cache(maxsize=2)
def finite_policy(total):
    return FiniteBudgetPolicy(total)


def locked_draw_is_certain(remaining, special, budget):
    # 即使剩余火罐为零，也有正概率先解锁／清箱后抽到新箱火罐；换箱仍被锁定。
    return (type(remaining) is int and remaining > 0 and special == 1
            and type(budget) is int and budget >= min(10, remaining) + 10)


def decide(state: BoxState, budget=None, stopped=lambda: None) -> Decision:
    state.validate()
    x,y=state.remaining,state.cans
    if y is None:
        stopped()
        if not locked_draw_is_certain(x, state.special, budget):
            raise ValueError("火罐未读且下一步决策不唯一，须完整读取内容页")
        return Decision("draw", min(10, x), reason="特别礼物未获得且预算充足，所有合法火罐数均应继续抽取")
    if x == 0:
        return Decision("wait",reason="空箱由游戏自动换新箱，只等待送达")
    threshold=THRESHOLDS[state.total][y-1] if 1 <= y <= 8 else None
    if budget is None:
        reset=state.special == 0 and (y == 0 or threshold is not None and x > threshold)
        return Decision("reset" if reset else "draw",0 if reset else min(10,x),threshold,
                        reason="长期火罐期望策略；特别礼物仅限制换箱")
    if type(budget) is not int or budget < 0:
        raise ValueError("有限预算必须是非负整数抽数")
    policy=finite_policy(state.total)
    action=policy.action_at(budget, (x,y,state.special), stopped)
    if action == 0:
        return Decision("stop",reason="可用预算内火罐期望为零，保留礼物币")
    if action == 2:
        return Decision("reset",reason=f"有限预算{budget}抽的火罐期望以换新箱更高")
    amount=min(10,x)
    if amount > budget:
        return Decision("stop",reason="剩余预算不足本次十抽或尾数，不发送单抽补足")
    return Decision("draw",amount,reason=f"有限预算{budget}抽的火罐期望以继续抽取最优或并列")


def validate_draw(before: BoxState, after: BoxState, amount: int):
    before.validate()
    after.validate()
    common=(amount == min(10,before.remaining) and amount > 0
            and after.total == before.total
            and ((before.currency is None and after.currency is None)
                 or (before.currency is not None and after.currency == before.currency-10*amount)))
    automatic=(amount == before.remaining and after.box == before.box+1
               and after.remaining == after.total and after.cans == 10 and after.special == 1)
    ordinary=(amount < before.remaining and after.box == before.box
              and after.remaining == before.remaining-amount
              and after.special <= before.special
              and (before.cans is None or after.cans is None
                   or (after.cans <= before.cans
                       and before.cans-after.cans+before.special-after.special <= amount)))
    if not common or not (automatic or ordinary):
        raise RuntimeError("抽取结果无法完整对账，禁止重复消费")


def validate_reset(before: BoxState, after: BoxState):
    before.validate()
    after.validate()
    if (before.special != 0 or before.remaining == 0 or after.box != before.box + 1
            or after.total != before.total or after.remaining != after.total
            or after.cans != 10 or after.special != 1 or after.currency != before.currency):
        raise RuntimeError("换箱结果无法确认，禁止重复确认")
