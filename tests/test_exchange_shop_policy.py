"""任意余量起步及大预算规划。"""
from functools import lru_cache
from math import comb

import numpy as np
import pytest

from agent.realtime.exchange_shop_policy import BoxState, FiniteBudgetPolicy, decide


@pytest.mark.parametrize("total", (180, 230))
def test_every_starting_position_and_partial_last_batch(total):
    for remaining in range(1, total + 1):
        amount = min(10, remaining)
        state = BoxState(3, remaining, total, min(remaining, 10), 0, None)
        decision = decide(state, budget=amount)
        assert (decision.action, decision.amount) == ("draw", amount)
        assert decide(state, budget=amount - 1).action == "stop"
        empty_reward = BoxState(3, remaining, total, 0, 0, None)
        assert decide(empty_reward, budget=10).action == "reset"


@pytest.mark.parametrize("total", (180, 230))
def test_off_grid_values_match_independent_draw_recursion(total):
    @lru_cache(None)
    def expected(budget, remaining, cans, special):
        if not remaining:
            return expected(budget, total, 10, 1)
        n = min(10, remaining)
        draw = 0.0
        if n <= budget:
            others = remaining - cans - special
            for got in range(min(n, cans) + 1):
                for hit in range(special + 1):
                    rest = n - got - hit
                    if 0 <= rest <= others:
                        ways = comb(cans, got) * comb(special, hit) * comb(others, rest)
                        draw += ways / comb(remaining, n) * (
                            got + expected(budget - n, remaining - n, cans - got, special - hit)
                        )
        return draw if special else max(draw, expected(budget, total, 10, 1))

    policy = FiniteBudgetPolicy(total)
    for budget in range(40):
        policy.extend(budget, lambda: None)
        for remaining in range(1, 31):
            for special in (0, 1):
                state = (remaining, min(2, remaining - special), special)
                value = policy.values[budget % 11][policy.index[state]]
                assert value == pytest.approx(expected(budget, *state), abs=1e-11)


@pytest.mark.parametrize("total", (180, 230))
def test_large_budget_matches_later_unshortened_layers_for_all_states(total):
    policy = FiniteBudgetPolicy(total)
    for residue in range(10):
        policy.action_at(99_999_980 + residue, (total, 10, 1), lambda: None)
    assert policy.horizon < 4000
    policy.extend(4009, lambda: None)
    for residue, actions in policy.stable_actions.items():
        np.testing.assert_array_equal(actions, policy.actions[4000 + residue])
    assert len(policy.stable_actions) == 10


@pytest.mark.parametrize("total", (180, 230))
def test_locked_unknown_cans_matches_every_legal_known_decision(total):
    for remaining in range(1, total+1):
        amount = min(10, remaining)
        budget = amount+10
        unknown = BoxState(19, remaining, total, None, 1, None)
        assert (decide(unknown, budget).action, decide(unknown, budget).amount) == ("draw", amount)
        for cans in range(min(10, remaining-1)+1):
            known = BoxState(19, remaining, total, cans, 1, None)
            assert (decide(known, budget).action, decide(known, budget).amount) == ("draw", amount)


@pytest.mark.parametrize("remaining,budget,special", ((170,19,1), (5,14,1), (170,None,1),
                                                       (170,20,0), (0,20,1)))
def test_locked_unknown_cans_cannot_decide_without_unique_draw(remaining,budget,special):
    with pytest.raises(ValueError):
        decide(BoxState(19, remaining, 180, None, special, None), budget)
