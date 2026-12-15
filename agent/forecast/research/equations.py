"""R203 短窗推理公式，按 2026-12-06 冻结的研究源码静态裁剪。

保留多阶段计算的浮点运算顺序和互相独立的历史池。原工程的入口、动态加载、
磁盘缓存、签发与评分均不参与推理。执行顺序和同场状态移交见 core.compute。
"""

from __future__ import annotations

import gzip
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from copy import copy, deepcopy
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, pairwise
from json import dumps
from math import exp, floor, hypot, inf, isclose, isfinite, log, sqrt
from pathlib import Path
from statistics import fmean, mean, median

from ..tsukushi.order import project_ranked
from ..tsukushi.points import normalize_points

JOINT_METHOD = "delete_one_whole_recipient_across_all_native_history_donors"
INC_METHOD = "portable_real_old_ordinary_from_one_sealed_input"
SURVIVAL_METHOD = "retain_the_top1500_adjustment_confirmed_after_each_comparison_mode_leaves"
VC_METHOD = "every_joint_group_direct_confirmation"
raw_board_FIELDS = ("event_id", "issue", "horizon", "input_sha256", "current", "role", "references")
paired_issue_f_MODELS = (
    "paired_reward_premium",
    "with_reference_range",
    "zero_extra_premium",
    "absolute_on_same_neighbours",
    "all_paired_middle",
    "unchanged_reward",
)
outer_controls_outer_MODELS = (
    "two_paces_common",
    "cumulative_only",
    "recent_only",
    "without_removal",
    "near_duration",
    "without_bridge",
)
cal_model_f_CHANNELS = ("cum_500", "recent_500", "cum_2000", "recent_2000")
agree_MODES = (
    "all_individuals_clear_base",
    "leave_one_and_reward_anchors_clear_base",
    "median_after_every_donor_agrees",
    "all_individuals_across_reward_anchors",
    "leave_one_with_base_anchor",
)
agree_B = "leave_one_and_reward_anchors_clear_base"
agree_AM = "median_after_every_donor_agrees"
agree_AX = "all_individuals_across_reward_anchors"
duration_bridge_agree_B = "leave_one_and_reward_anchors_clear_base"
duration_bridge_joint_BASE_MODE = "old_outer_confirmed_by_current_and_previous"
joint_voice_BASE_MODE = "old_outer_confirmed_by_current_and_previous"
joint_voice_METHODS = (
    "old_source_quantile_and_premium_interval",
    "joint_voice_and_previous_issue",
    "old_source_percentile_interval_only",
    "old_source_realized_fraction_interval_only",
    "both_voice_measures_without_deletion",
)
joint_voice_JOINT = "old_source_quantile_and_premium_interval"
joint_voice_TIME = "joint_voice_and_previous_issue"
joint_voice_QONLY = "old_source_percentile_interval_only"
joint_voice_FONLY = "old_source_realized_fraction_interval_only"
joint_voice_NODEL = "both_voice_measures_without_deletion"
duration_bridge_joint_TIME = "joint_voice_and_previous_issue"
duration_bridge_pair_d_SEED = "joint_voice_and_previous_issue"
calibrated_ranges_d_SEED = "joint_voice_and_previous_issue"
calibrated_ranges_METHODS = (
    "settled_equal_price_interval",
    "interval_with_previously_signed_misses",
    "equal_price_interval_only_old",
    "equal_price_interval_only_new",
    "single_median_of_equal_quotes",
    "entire_range_of_equal_quotes",
    "interval_allow_previously_different_prices",
    "only_protect_r163_inside_interval",
    "equal_price_interval_reward_only",
    "equal_price_interval_outer_only",
)
calibrated_ranges_CAL = "interval_with_previously_signed_misses"
calibrated_ranges_POINT = "single_median_of_equal_quotes"
calibrated_ranges_ANY = "interval_allow_previously_different_prices"
calibrated_ranges_BASE_ONLY = "only_protect_r163_inside_interval"
calibrated_ranges_OLD = "equal_price_interval_only_old"
calibrated_ranges_NEW = "equal_price_interval_only_new"
calibrated_ranges_VOICE = "equal_price_interval_reward_only"
calibrated_ranges_OUTER = "equal_price_interval_outer_only"
duration_bridge_equal_d_SEED = "joint_voice_and_previous_issue"
paired_voice_model_METHODS = (
    "overlap_of_two_duration_matched_voice_ranges",
    "interpolate_inside_old_quote_disagreement",
    "all_single_deletions_still_bracket_disagreement",
    "use_only_old_r163_residual",
    "use_only_old_default_residual",
    "union_of_both_anchor_ranges",
    "physical_old_interpolation_on_identical_sources",
    "physical_placebo_at_real_voice_coordinates",
)
paired_voice_model_d_SEED = "joint_voice_and_previous_issue"
paired_voice_model_DEFAULT = "use_only_old_default_residual"
paired_voice_model_PAIR = "overlap_of_two_duration_matched_voice_ranges"
paired_voice_model_SYN = "physical_old_interpolation_on_identical_sources"
paired_voice_model_LOCAL = "interpolate_inside_old_quote_disagreement"
paired_voice_model_LSYN = "physical_placebo_at_real_voice_coordinates"
paired_voice_model_ROBUST = "all_single_deletions_still_bracket_disagreement"
duration_bridge_pair_PAIR = "overlap_of_two_duration_matched_voice_ranges"
duration_bridge_joint_JOINT = "old_source_quantile_and_premium_interval"
replay_outer_quote_d_BASEBOARD = "every_joint_group_direct_confirmation"
final_pipeline_coredata_i_GEOMETRY = "every_joint_group_direct_confirmation"
reference_action_rule_METHODS = (
    "allow_direct_old_voice_only_when_the_ordinary_references_differ",
    "use_reachable_reference_quotes_from_matching_automatic_ticks",
    "use_reachable_reference_quotes_from_both_real_tick_alignments",
    "also_change_an_already_unanimous_new_ordinary_quote",
    "only_extend_an_ordinary_price_already_beyond_every_reference",
    "disable_the_direct_ordinary_change",
    "change_only_reached_numeric_ranks",
    "omit_the_indirect_ordinary_reference",
    "use_only_the_full_prefix_alignment",
    "require_both_tick_alignments_to_reach_the_reference",
    "use_the_farthest_reached_reference",
    "use_three_fixed_old_event_weights_for_numeric_references",
    "keep_the_uncapped_historical_numeric_update",
    "take_the_ordinary_quote_of_the_selected_numeric_reference_board",
    "apply_reference_changes_only_in_new_events",
    "apply_reference_changes_only_in_old_events",
)
reference_action_rule_SPECS = {
    "allow_direct_old_voice_only_when_the_ordinary_references_differ": (
        "different",
        "none",
        "none",
        "near",
        "all",
    ),
    "use_reachable_reference_quotes_from_matching_automatic_ticks": (
        "different",
        "auto",
        "gain",
        "near",
        "all",
    ),
    "use_reachable_reference_quotes_from_both_real_tick_alignments": (
        "different",
        "either",
        "gain",
        "near",
        "all",
    ),
    "also_change_an_already_unanimous_new_ordinary_quote": ("every", "either", "gain", "near", "all"),
    "only_extend_an_ordinary_price_already_beyond_every_reference": (
        "extends",
        "either",
        "gain",
        "near",
        "all",
    ),
    "disable_the_direct_ordinary_change": ("none", "either", "gain", "near", "all"),
    "change_only_reached_numeric_ranks": ("none", "either", "none", "near", "all"),
    "omit_the_indirect_ordinary_reference": ("different", "either", "none", "near", "all"),
    "use_only_the_full_prefix_alignment": ("different", "full", "gain", "near", "all"),
    "require_both_tick_alignments_to_reach_the_reference": ("different", "both", "gain", "near", "all"),
    "use_the_farthest_reached_reference": ("different", "either", "gain", "far", "all"),
    "use_three_fixed_old_event_weights_for_numeric_references": ("different", "stable", "gain", "near", "all"),
    "keep_the_uncapped_historical_numeric_update": ("different", "raw", "none", "near", "all"),
    "take_the_ordinary_quote_of_the_selected_numeric_reference_board": (
        "different",
        "either",
        "board",
        "near",
        "all",
    ),
    "apply_reference_changes_only_in_new_events": ("different", "either", "gain", "near", "new"),
    "apply_reference_changes_only_in_old_events": ("different", "either", "gain", "near", "old"),
}
tsukushi_consecutive_actual_ticks_model_inp_BOARD = "keep_the_real_voice_and_change_only_new_outer_ranks"
physical_rule_d_BOARD = "every_joint_group_direct_confirmation"
tsukushi_consecutive_actual_ticks_model_inp_GEOMETRY = "every_joint_group_direct_confirmation"
reference_action_rule_d_BOARD = "keep_the_real_voice_and_change_only_new_outer_ranks"
final_pipeline_action_M = "use_reachable_reference_quotes_from_both_real_tick_alignments"
ordinary_stream_GENESIS = "0000000000000000000000000000000000000000000000000000000000000000"
replay_outer_quote_d_raw_flow_GENESIS = "0000000000000000000000000000000000000000000000000000000000000000"
physical_rule_d_data_PAIRS = (("500", "1000"), ("1000", "500"), ("1000", "2000"), ("2000", "1000"))
intersect_two_rank_forecasts_d_BASEBOARD = "every_joint_group_direct_confirmation"
tsukushi_consecutive_actual_ticks_model_inp_raw_flow_GENESIS = (
    "0000000000000000000000000000000000000000000000000000000000000000"
)
tsukushi_consecutive_actual_ticks_model_CASES = (
    ("full", "real"),
    ("auto", "real"),
    ("current", "real"),
    ("donor", "real"),
    ("full", "target_research"),
    ("full", "target_default"),
    ("full", "anchor_default"),
    ("full", "both_research"),
)
reference_action_rule_d_ROOT_FIELDS = (
    "key",
    "issue",
    "input_sha256",
    "role",
    "current",
    "references",
    "physical",
    "ordinary_link",
    "membership",
    "prefix_rows",
)
reference_action_rule_d_i_GEOMETRY = "every_joint_group_direct_confirmation"
reference_action_rule_d_day_VA = "match_both_automatic_day_frames_for_the_voice"
reference_action_rule_d_day_KA = "match_both_automatic_day_frames_for_the_same_sources"
reference_action_rule_d_day_K = "require_both_references_to_use_the_same_old_source_pairs"
executable_step_rule_d_INC = "portable_real_old_ordinary_from_one_sealed_input"
executable_step_rule_METHODS = (
    "learn_the_step_at_the_earlier_research_quote",
    "match_the_earlier_donors_fraction_of_the_executable_gap",
    "delete_one_whole_recipient_across_all_native_history_donors",
    "learn_the_same_width_step_at_the_earlier_default_end",
    "match_donor_share_but_learn_at_the_default_end",
    "delete_a_recipient_but_learn_at_the_default_end",
    "take_the_full_executable_donor_step",
    "replace_earlier_finishes_with_the_earlier_research_quote",
)
executable_step_rule_A = "learn_the_step_at_the_earlier_research_quote"
executable_step_rule_D = "learn_the_same_width_step_at_the_earlier_default_end"
executable_step_rule_L = "match_the_earlier_donors_fraction_of_the_executable_gap"
executable_step_rule_LD = "match_donor_share_but_learn_at_the_default_end"
executable_step_rule_J = "delete_one_whole_recipient_across_all_native_history_donors"
executable_step_rule_JD = "delete_a_recipient_but_learn_at_the_default_end"
executable_step_rule_FULL = "take_the_full_executable_donor_step"
executable_step_rule_NULL = "replace_earlier_finishes_with_the_earlier_research_quote"
outside_range_policy_d_INC = "portable_real_old_ordinary_from_one_sealed_input"
surviving_rule_METHODS = (
    "retain_the_top1500_adjustment_confirmed_after_each_old_event_leaves",
    "retain_the_top1500_adjustment_confirmed_after_each_comparison_mode_leaves",
    "require_both_old_event_and_play_mode_removal_confirmation",
    "remove_one_old_event_on_the_same_mode_supported_origins",
    "remove_only_old_sources_of_the_targets_own_play_mode",
    "remove_only_the_other_individual_old_sources",
    "zero_old_errors_on_event_removal_support",
    "zero_old_errors_on_mode_removal_support",
    "divide_the_old_adjustment_in_half_on_mode_removal_support",
)
surviving_rule_I = "retain_the_top1500_adjustment_confirmed_after_each_old_event_leaves"
surviving_rule_Z = "zero_old_errors_on_event_removal_support"
surviving_rule_OWN = "remove_only_old_sources_of_the_targets_own_play_mode"
surviving_rule_OTHER = "remove_only_the_other_individual_old_sources"
surviving_rule_SHARED = "remove_one_old_event_on_the_same_mode_supported_origins"
surviving_rule_M = "retain_the_top1500_adjustment_confirmed_after_each_comparison_mode_leaves"
surviving_rule_B = "require_both_old_event_and_play_mode_removal_confirmation"
surviving_rule_ZM = "zero_old_errors_on_mode_removal_support"
surviving_rule_HALF = "divide_the_old_adjustment_in_half_on_mode_removal_support"
substitute_rule_METHODS = (
    "require_the_joint_price_to_be_supported_against_both_common_new_substitutes",
    "require_the_weight_change_to_be_supported_against_both_paired_substitutes",
    "nearest_joint_new_sources_direct_confirmation",
    "nearest_joint_new_sources_paired_confirmation",
    "every_joint_group_direct_confirmation",
    "every_joint_group_paired_confirmation",
    "direct_confirmation_with_only_the_common_research_price",
    "direct_confirmation_with_only_the_common_default_price",
    "paired_confirmation_with_only_the_common_research_price",
    "paired_confirmation_with_only_the_common_default_price",
)
joint_growth_METHODS = (
    "average_jointly_feasible_new_recipient_weights_before_pricing",
    "use_the_most_local_jointly_feasible_new_recipients",
    "retain_only_the_move_supported_by_every_minimal_joint_combination",
    "average_the_feasible_new_recipients_independently_on_each_axis",
    "replace_each_earlier_new_finish_with_its_own_signed_price",
    "keep_joint_new_sources_but_zero_real_old_ordinary_errors",
    "change_only_the_research_axis_to_joint_new_sources",
    "change_only_the_default_axis_to_joint_new_sources",
)
joint_growth_C = "average_jointly_feasible_new_recipient_weights_before_pricing"
joint_growth_N = "use_the_most_local_jointly_feasible_new_recipients"
joint_growth_A = "retain_only_the_move_supported_by_every_minimal_joint_combination"
joint_growth_MC = "average_the_feasible_new_recipients_independently_on_each_axis"
joint_growth_ZN = "replace_each_earlier_new_finish_with_its_own_signed_price"
joint_growth_ZO = "keep_joint_new_sources_but_zero_real_old_ordinary_errors"
joint_growth_ONE = "change_only_the_research_axis_to_joint_new_sources"
joint_growth_TWO = "change_only_the_default_axis_to_joint_new_sources"
substitute_rule_C = "require_the_joint_price_to_be_supported_against_both_common_new_substitutes"
substitute_rule_D = "require_the_weight_change_to_be_supported_against_both_paired_substitutes"
substitute_rule_NC = "nearest_joint_new_sources_direct_confirmation"
substitute_rule_ND = "nearest_joint_new_sources_paired_confirmation"
substitute_rule_VC = "every_joint_group_direct_confirmation"
substitute_rule_VD = "every_joint_group_paired_confirmation"
substitute_rule_C1 = "direct_confirmation_with_only_the_common_research_price"
substitute_rule_C2 = "direct_confirmation_with_only_the_common_default_price"
substitute_rule_D1 = "paired_confirmation_with_only_the_common_research_price"
substitute_rule_D2 = "paired_confirmation_with_only_the_common_default_price"


def stable_live_v2_need(ok, msg):
    if not ok:
        raise ValueError(msg)


def foundation_need(ok, msg):
    stable_live_v2_need(ok, msg)


def public_frame_earlier_pair(points, start, end, issue):
    left = issue - 48 * 3600000
    if left <= start:
        return None
    times = [p["time"] for p in points]
    nodes = []
    for cutoff in (left, issue):
        i = bisect_right(times, cutoff) - 1
        while i >= 0:
            p = points[i]
            at = p["time"]
            if at <= start or cutoff - at > 90 * 60000:
                return None
            available = p.get("available_at", at)
            if p["ep"] > 0 and (not p.get("isFinal", False)) and (available <= cutoff):
                nodes.append([at, p["ep"], available])
                break
            i -= 1
        if i < 0:
            return None
    (t0, x, _), (t1, y, _) = nodes
    if y <= x or t1 <= t0:
        return None
    return {"nodes": nodes, "scale": (y - x) * (end - t1) / (t1 - t0)}


def public_frame_ranked_targets(histories, current, role, start, end, issue):
    channels = {"500": "500", "voice": role, "2000": "2000"}
    if role == "1500":
        channels["1000"] = "1000"
    out = {}
    for channel, t in channels.items():
        w = public_frame_earlier_pair(histories.get(t, []), start, end, issue)
        if w and w["nodes"][-1][1] == current[t]:
            out[channel] = w
    return out


def paths_tier_map(role):
    m = {"500": "500", "voice": role, "2000": "2000"}
    if role == "1500":
        m["1000"] = "1000"
    return m


def rank_forecast_calculate(donors, method, channel, target, role, duration, fixed, default):
    pool = [
        d
        for d in donors
        if channel in d["series"]
        and (method != "without_288" or d["id"] != 288)
        and (method != "new_history" or role != "1500" or d["role"] == "1500")
    ]
    near = [d for d in pool if abs(round(d["duration"] / 60000) - round(duration / 60000)) <= 1441]
    limited = len(near) >= 9 or method == "strict_duration"
    chosen = near if limited else pool
    o = {
        "pool": "near" if limited else "all_same_play",
        "n_all": len(pool),
        "n_near": len(near),
        "ids": [d["id"] for d in chosen],
        "order": [],
        "k": (len(chosen) + 1) // 10,
        "range": None,
        "center": None,
        "ruling": "few_donors" if target else "no_target",
    }
    if target is None or o["k"] < 1:
        return o
    ordered = []
    for d in chosen:
        val = d["series"][channel]["y"]
        if method == "neutral_old" and channel == "voice" and (d["role"] == "1000"):
            val = sqrt(d["series"]["500"]["y"] * d["series"]["2000"]["y"])
        ordered.append([val, d["id"]])
    ordered.sort()
    o["order"] = ordered
    c = target["nodes"][-1][1]
    scale = target["scale"]
    rank = o["k"]
    lo = c + ordered[rank - 1][0] * scale
    hi = c + ordered[-rank][0] * scale
    o.update(range=[lo, hi], center=c + scale * median((x for x, _ in ordered)))
    mid = (fixed + default) / 2
    if default == fixed:
        flag = "references_equal"
    elif hi < mid - 1e-07:
        flag = "default" if default < fixed else "fixed"
    elif lo > mid + 1e-07:
        flag = "default" if default > fixed else "fixed"
    else:
        flag = "ambiguous"
    o["ruling"] = flag
    return o


def tsukushi_r97_support_apply_rank(base, fixed, cur, role, value):
    p = dict(base)
    p[role] = value
    return {str(k): v for k, v in project_ranked(p, cur).items()} if p != fixed else dict(fixed)


def tsukushi_r97_support_middle(x, y):
    return 2 * x * y / (x + y)


def tsukushi_r97_support_target_range(box, scale, cur, role, base, fixed):
    if box is None:
        return None
    a, b = (cur[role] + scale * box[k]["value"] for k in ("low", "high"))
    p = lambda f: tsukushi_r97_support_apply_rank(base, fixed, cur, role, f)[role]
    lo, hi = (p(a), p(b))
    if not (lo <= hi + 1e-07):
        raise ValueError("研究模型的历史、时间或榜序校验未通过")
    desired = tsukushi_r97_support_middle(lo, hi)
    raw = tsukushi_r97_support_middle(a, b)
    if abs(p(raw) - desired) > 1e-07:
        l, u = (a, b)
        for _ in range(54):
            mid = (l + u) / 2
            if p(mid) < desired:
                l = mid
            else:
                u = mid
        raw = (l + u) / 2
    if not (isclose(p(raw), desired, abs_tol=1e-06, rel_tol=2e-12)):
        raise ValueError("研究模型的历史、时间或榜序校验未通过")
    return {
        "raw_interval": [a, b],
        "issued_interval": [lo, hi],
        "minimax": desired,
        "raw_for_minimax": raw,
        "raw_harmonic": tsukushi_r97_support_middle(a, b),
    }


def asof_fast_forecast(q, bank, closed_set=True):
    ids = q["history_ids"]
    bank.legal(ids, q, closed_set)
    current, role = (q["current"], q["role"])
    target = q["target"]
    duration = q["end"] - q["start"]
    remaining = q["end"] - q["issue"]
    full = all((c in target for c in ("500", "voice", "2000")))
    training = []
    if full:
        for i in ids:
            if bank.records[i]["event_type"] != q["type"]:
                continue
            hist = bank.previous(i, remaining)
            if hist and hist["available"] <= q["issue"]:
                training.append(hist)
    default = q["references"]["default"]
    fixed = q["references"].get("fixed", default)
    peers = dict(fixed)
    for channel, t in paths_tier_map(role).items():
        if t not in fixed:
            continue
        est = rank_forecast_calculate(
            training,
            "regular",
            channel,
            target.get(channel) if full else None,
            role,
            duration,
            fixed[t],
            default[t],
        )
        if est["range"] and est["ruling"] == "default":
            peers[t] = default[t]
    old = [d for d in training if d["role"] == "1000"]
    z = rank_forecast_calculate(
        old,
        "regular",
        "voice",
        target.get("voice") if full else None,
        role,
        duration,
        fixed[role],
        default[role],
    )
    old_ids = z["ids"] if z["center"] is not None else []
    raw = z["center"] if z["center"] is not None else peers[role]
    interval = None
    if old_ids:
        selected = set(old_ids)
        gain = [d["series"]["voice"]["y"] for d in old if d["id"] in selected]
        box = {"low": {"value": min(gain)}, "high": {"value": max(gain)}}
        interval = tsukushi_r97_support_target_range(box, target["voice"]["scale"], current, role, peers, fixed)
        raw = interval["raw_for_minimax"]
    panel = tsukushi_r97_support_apply_rank(peers, fixed, current, role, raw)
    receipt = {
        k: q[k] for k in ("event_id", "issue", "horizon", "role", "current", "references", "input_sha256")
    }
    receipt.update(
        actual_hours=remaining / 3600000,
        remaining_ms=remaining,
        old_ids=old_ids,
        eligible_same_play=len(training),
        target=target,
        peer_raw=peers,
        old_interval=interval,
        predictions={"without_conditions": panel},
        report_kind="component_replay",
    )
    return (receipt, training)


def physical_watch_validate(board, current):
    if set(board) != set(current) or not board:
        raise ValueError("预测与起报实分的档位不齐")
    ranks = sorted(board, key=int)
    if any(
        (not (isfinite(board[t]) and isfinite(current[t]) and (0 <= current[t] <= board[t])) for t in ranks)
    ):
        raise ValueError("档位预测或实分超出可用范围")
    if any((board[a] < board[b] for a, b in zip(ranks, ranks[1:]))):
        raise ValueError("档位顺序冲突")
    return board


def raw_board_steady_value(q, receipt):
    if any((q[k] != receipt[k] for k in raw_board_FIELDS)):
        raise ValueError("稳健端与该份起报的时间、输入或口径不一致")
    return physical_watch_validate(receipt["predictions"]["latest_win"], q["current"])


def physical_watch_midpoint(a, h):
    return {k: (x + h[k]) / 2 for k, x in a.items()}


def physical_watch_physical(board, default, current, role, mode):
    physical_watch_validate(board, current)
    physical_watch_validate(default, current)
    if role not in ("1000", "1500") or role not in current:
        raise ValueError("奖励档不符")
    if mode not in (
        "spacing_half",
        "spacing_full",
        "default_half",
        "shape_half",
        "default_quarter",
        "unchanged",
    ):
        raise ValueError("未知物理档规则")
    if role != "1500" or mode == "unchanged" or min((current[t] for t in ("500", "1000", "2000"))) <= 0:
        return (dict(board), None)
    x = board["1000"]
    proxy = current["1000"] * sqrt(board["500"] / current["500"] * (board["2000"] / current["2000"]))
    d = default["1000"]
    agreed = min(max(x, d), max(min(x, d), proxy))
    target = d if mode in ("default_half", "default_quarter") else proxy if mode == "shape_half" else agreed
    w = 1 if mode == "spacing_full" else 0.25 if mode == "default_quarter" else 0.5
    raw = x + w * (target - x)
    lower = max(current["1000"], board["1500"])
    price = min(board["500"], max(lower, raw))
    return (
        physical_watch_validate(dict(board, **{"1000": price}), current),
        {
            "base": x,
            "default": d,
            "proxy": proxy,
            "agreed": agreed,
            "raw": raw,
            "lower": lower,
            "upper": board["500"],
        },
    )


def raw_board_base_board(q, f, steady, full, has_old):
    if q["role"] == "1000":
        return dict(steady)
    c = q["current"]
    b = physical_watch_midpoint(f, steady)
    if full and has_old:
        b["1500"] = max(c["1500"], b["2000"], min(b["1000"], f["1500"]))
    return physical_watch_physical(b, q["references"]["default"], c, q["role"], "spacing_half")[0]


def raw_board_lower_board(q, b, target, curves, old):
    c = q["current"]
    t = "2000"
    mid = b[t]
    calibrated = mid
    lo = hi = None
    if len(curves) >= 2:
        ext = [c[t] + z * target[t]["scale"] for d in curves for z in d["scales"]]
        lo, hi = (min(ext), max(ext))
        calibrated = min(min((v for k, v in b.items() if int(k) < 2000)), max(c[t], min(hi, max(mid, lo))))
    board = b | {t: calibrated}
    real = calibrated
    neutral = calibrated
    used = []
    if len(old) >= 2 and calibrated > c[t] and (b["500"] > c["500"]) and (b["1500"] > c["1500"]):
        a = (b["500"] - c["500"]) / target["500"]["scale"]
        v = (b["1500"] - c["1500"]) / target["1500"]["scale"]

        def estimate(key):
            signals = []
            for d in old:
                voice = d["uv"] if key == "true" else sqrt(d["u5"])
                signals.append(target[t]["scale"] * sqrt(a / d["u5"] * (v / voice)))
            raw = c[t] + exp(mean((log(z) for z in signals)))
            return max(c[t], min(min((px for r, px in b.items() if int(r) < 2000)), raw))

        real, neutral = (estimate("true"), estimate("physical"))
        used = [d["id"] for d in old]
    return (
        {"inverse": board | {t: real}, "without_inverse": board, "substitute": board | {t: neutral}},
        {"band": [lo, hi] if lo is not None else None, "calibrated": calibrated, "inverse_ids": used},
    )


def raw_board_forecast(q, histories, providers, bank, stable=None, closed_set=True):
    if q["horizon"] not in (24, 48, 72):
        raise ValueError("缺少约定时距")
    if not set(q["current"]) <= set(histories):
        raise ValueError("原签档位历史不齐")
    for t in q["current"]:
        ps = histories[t]
        if any((max(z["time"], z.get("available_at", z["time"])) > q["issue"] for z in ps)) or any(
            (i["time"] > j["time"] for i, j in zip(ps, ps[1:]))
        ):
            raise ValueError("目标前缀含未来、迟到或逆序报点")
        if not ps or ps[-1]["ep"] != q["current"][t]:
            raise ValueError("原签当前实分与历史前缀不符")
    target = public_frame_ranked_targets(histories, q["current"], q["role"], q["start"], q["end"], q["issue"])
    gain, _ = asof_fast_forecast(q | {"target": target}, bank.catalog, closed_set=closed_set)
    f = gain["predictions"]["without_conditions"]
    frame = {q["role"] if t == "voice" else t: v for t, v in target.items()}
    curves, old = bank.physical_evidence(q, frame, providers)
    fixed = q["references"].get("fixed", q["references"]["default"])
    has_old = bool(gain["old_ids"])
    steps = {}
    boards = {}
    inputs = [("middle", fixed, False), ("whole", fixed, True)]
    if stable is not None:
        inputs.append(("original", raw_board_steady_value(q, stable), False))
    for name, hold, full in inputs:
        initial = raw_board_base_board(q, f, hold, full, has_old)
        family, trace = raw_board_lower_board(q, initial, frame, curves, old)
        steps[name] = trace | {"initial": initial}
        if name == "whole":
            boards.update(
                raw_voice_inverse=family["inverse"],
                raw_voice_without_inverse=family["without_inverse"],
                raw_voice_surrogate_bottom=family["substitute"],
            )
        else:
            boards["reference_midpoint" if name == "middle" else "paired_original"] = family["inverse"]
    for b in boards.values():
        physical_watch_validate(b, q["current"])
    return {k: q[k] for k in raw_board_FIELDS} | {
        "type": q["type"],
        "start": q["start"],
        "end": q["end"],
        "runtime_version": bank.version,
        "fast": f,
        "ordinary_old_ids": gain["old_ids"],
        "lower_history_ids": [d["id"] for d in curves],
        "old_ratios": old,
        "stages": steps,
        "predictions": boards,
    }


def switch_logic_pick(hist, cut):
    out = {}
    for t in ("500", "1000", "1500"):
        ps = hist[t]
        z = next(
            (
                z
                for z in reversed(ps)
                if not z.get("isFinal")
                and z["ep"] > 0
                and (max(z["time"], z.get("available_at", z["time"])) <= cut)
            ),
            None,
        )
        if not z or cut - z["time"] > 1.5 * 3600000:
            return None
        out[t] = [z["time"], z["ep"], z.get("available_at", z["time"])]
    return out if max((v[0] for v in out.values())) - min((v[0] for v in out.values())) <= 15000 else None


def switch_logic_measure(current, early, hist, early_hist, providers, early_providers, kind):
    meta = {
        "kind": kind,
        "event_id": current["event_id"],
        "horizon": current["horizon"],
        "issue": current["issue"],
        "input_sha256": current["input_sha256"],
    }
    if current["role"] != "1500":
        return meta | {"status": "old_role"}
    if early is None:
        return meta | {"status": "no_prior_signed"}
    a = early["issue"]
    c = current["issue"]
    mid = a + 12 * 3600000
    due = a + 24 * 3600000
    h = current["horizon"]
    if early["event_id"] != current["event_id"] or a >= c:
        raise ValueError("跨场或事后早报")
    meta.update(
        prior_issue=a,
        prior_horizon=early["horizon"],
        prior_input=early["input_sha256"],
        providers=[early_providers, providers],
    )
    if early["horizon"] != h + 24 or abs(c - a - 24 * 3600000) > 1.5 * 3600000:
        return meta | {"status": "non_adjacent"}
    known = {src.get(t) for t in ("500", "1000", "1500") for src in (providers, early_providers)} - {None}
    if len(known) > 1:
        return meta | {"status": "source_changed"}
    start = switch_logic_pick(early_hist, a)
    middle = switch_logic_pick(hist, mid)
    end = switch_logic_pick(hist, c)
    if not start or not middle or (not end) or (switch_logic_pick(hist, a) != start):
        return meta | {"status": "unconfirmed_nodes"}
    if any(
        (
            start[t][1] != early["current"][t] or end[t][1] != current["current"][t]
            for t in ("500", "1000", "1500")
        )
    ):
        return meta | {"status": "mismatched_signed_current"}
    basis = early["base"]
    budget = {t: basis[t] - start[t][1] for t in ("500", "1000", "1500")}
    other = early["references"]["default"]["1000"] - start["1000"][1]
    meta.update(mid=mid, due=due, nodes=[start, middle, end], budgets=budget, default_budget=other)
    if min(other, *budget.values()) <= 0:
        return meta | {"status": "nonpositive_budget"}
    g = [{t: v[t][1] - u[t][1] for t in ("500", "1000", "1500")} for u, v in ((start, middle), (middle, end))]
    if any((x <= 0 for half in g for x in half.values())):
        return meta | {"status": "nonpositive_increment"}
    b = [budget["1000"], other]
    scales = [x / sqrt(budget["500"] * budget["1500"]) for x in b]
    estimate = [[s * sqrt(half["500"] * half["1500"]) for s in scales] for half in g]
    error = [[100 * abs(v / half["1000"] - 1) for v in px] for px, half in zip(estimate, g)]
    advance_gain = {t: g[0][t] * (due - mid) / (middle[t][0] - start[t][0]) for t in ("500", "1500")}
    advance = [s * sqrt(advance_gain["500"] * advance_gain["1500"]) for s in scales]
    due_nodes = switch_logic_pick(hist, due) if c >= due else None
    actual = due_nodes["1000"][1] - middle["1000"][1] if due_nodes else None
    adv_error = [100 * abs(v / actual - 1) for v in advance] if actual is not None and actual > 0 else None
    return meta | {
        "status": "measured",
        "gains": g,
        "conditional_gain": estimate,
        "conditional_ape": error,
        "advance_from_midpoint": advance,
        "advance_ape": adv_error,
        "advance_end": due_nodes,
        "first_choice_index": int(error[0][1] < error[0][0] - 1e-10),
    }


def switch_logic_decisions(q, trace):
    base = q["base"]
    target = base["1000"]
    if q["role"] == "1500":
        target = min(base["500"], max(q["current"]["1000"], base["1500"], q["references"]["default"]["1000"]))
    seen = trace["status"] == "measured"
    first = seen and bool(trace["first_choice_index"])
    second = trace["conditional_ape"][1] if seen else None
    adv = trace["advance_ape"] if seen else None
    short = q["horizon"] in (24, 48)
    change = base | {"1000": target}
    flags = {
        "full_prefix": first,
        "signed_short_prefix": first and short,
        "confirm_conditional": first and second[1] < second[0] - 1e-10,
        "confirm_advance": first and adv is not None and (adv[1] < adv[0] - 1e-10),
        "default_when_measurable": seen,
        "short_without_check": seen and short,
    }
    return {k: change if use else dict(base) for k, use in flags.items()}


# 从本次可见曲线恢复各档初始预测，上一窗口只提供当时已知的比较基准。
def foundation(request, index, earlier=None):
    q = request["q"]
    h = q["horizon"]
    actual = (q["end"] - q["issue"]) / 3600000
    foundation_need(h in (24, 48, 72) and abs(actual - h) <= 1.5, "实际时距不在名义族90分钟内")
    foundation_need(q["event_id"] not in q["history_ids"], "本期不得混入历史")
    for t, rows in request["histories"].items():
        foundation_need(
            rows
            and all(
                (
                    not z.get("isFinal") and max(z["time"], z.get("available_at", z["time"])) <= q["issue"]
                    for z in rows
                )
            ),
            "原始前缀含终线、未来或迟到点",
        )
        foundation_need(rows[-1]["ep"] == q["current"][t], "现分与真实末报不一致")
    bank = Bank(index)
    bank.catalog.bind(q)
    raw = raw_board_forecast(q, request["histories"], request["providers"], bank, stable=None, closed_set=True)
    head = q | {"base": raw["predictions"]["raw_voice_inverse"]}
    early = eh = ep = None
    if earlier:
        early = earlier["head"]
        eh = earlier["request"]["histories"]
        ep = earlier["request"]["providers"]
        foundation_need(
            early["event_id"] == q["event_id"] and early["issue"] < q["issue"], "早报身份或时间不合法"
        )
    trace = switch_logic_measure(
        head,
        early,
        request["histories"],
        eh,
        request["providers"],
        ep,
        "raw_external_early" if earlier else "none",
    )
    short = switch_logic_decisions(head, trace)["signed_short_prefix"]
    return {
        "key": request["key"],
        "head": head,
        "request": request,
        "raw": raw,
        "trace": trace,
        "signed_short_prefix": short,
        "actual_hours": actual,
        "upstream_latest_win_used_by_main": False,
        "full_r203_issued": False,
    }


def role_projection_slot(cuts, j, role):
    fields = [cuts[t] for t in ("500", role, "2000")]
    if any((not f or not f["nodes"][j] for f in fields)) or len({f["source"] for f in fields}) != 1:
        return None
    pts = [f["nodes"][j] for f in fields]
    times = [z[0] for z in pts]
    levels = [z[1] for z in pts]
    if max(times) - min(times) > 60000 or not levels[0] >= levels[1] >= levels[2] > 0:
        return None
    return {"at": times, "levels": levels, "source": fields[0]["source"]}


def role_projection_delta(a, b):
    if not a or not b or a["source"] != b["source"] or any((t >= u for t, u in zip(a["at"], b["at"]))):
        return None
    vals = [y - x for x, y in zip(a["levels"], b["levels"])]
    return vals if min(vals) > 0 else None


def role_projection_value(row, w):
    return row[2] * (row[0] / row[2]) ** w


def role_projection_response(a, b, w):
    change = role_projection_delta(a, b)
    return (
        change[1] / (role_projection_value(b["levels"], w) - role_projection_value(a["levels"], w))
        if change
        else None
    )


def closing_model_donor(d):
    b = role_projection_slot(d["cuts"], 1, "1000")
    c = role_projection_slot(d["cuts"], 2, "1000")
    ratio = role_projection_response(b, c, 0.5)
    if not ratio:
        return None
    L = [d["labels"][k]["ep"] for k in ("500", "1000", "2000")]
    if sorted(L, reverse=True) != L or any((v <= x for v, x in zip(L, c["levels"]))):
        return None
    physical = role_projection_value(L, 0.5) - role_projection_value(c["levels"], 0.5)
    close = (L[1] - c["levels"][1]) / physical
    return {"day": ratio, "closing": close, "multiplier": close / ratio, "clock": d["at"], "known": d["known"]}


class membership_HistoricalSources:
    def __init__(self, cat, raw):
        self.cat = cat
        self.raw = raw
        self.objects = {}
        self.precut = {}

    def donor(self, recipient, h, earlier, bound):
        rec = self.cat.records[earlier]
        at = recipient["issue"]
        remain = recipient["end"] - at
        if (
            earlier == recipient["event_id"]
            or bound.get(earlier) != rec["object_sha256"]
            or rec["available_at"] > at
            or (rec["end_at"] >= at)
        ):
            raise ValueError("原签接收时钟或历史对象身份不符")
        if rec["era"] != "voice1000" or rec["event_type"] != recipient["type"]:
            raise ValueError("玩法或奖励制不符")
        if earlier not in self.objects:
            e = self.cat.event(earlier)
            tiers = e["tiers"]
            labels = {t: tiers.get(t, {}).get("label") for t in ("500", "1000", "2000")}
            valid = all(
                (
                    v and v["quality"] == "post_end_final" and (v["ep"] > 0) and (v["time"] >= rec["end_at"])
                    for v in labels.values()
                )
            )
            known = (
                max(
                    [
                        rec["available_at"],
                        *(max(v["time"], v.get("available_at", v["time"])) for v in labels.values() if v),
                    ]
                )
                if valid
                else None
            )
            coords = {
                t: {
                    (v["time"], v["ep"])
                    for v in tiers.get(t, {}).get("points", [])
                    if not v.get("isFinal") and v["ep"] > 0
                }
                for t in ("500", "1000", "2000")
            }
            self.objects[earlier] = (labels, known, coords)
        labels, known, coords = self.objects[earlier]
        if known is None or known > at:
            return ("缺当时可靠终值", None)
        clk = rec["end_at"] - remain
        key = (earlier, h, remain)
        if key not in self.precut:
            cuts = {t: self.raw.cut(earlier, int(t), h, clk, rec["start_at"]) for t in ("500", "1000", "2000")}
            day = role_projection_slot(cuts, 1, "1000")
            now = role_projection_slot(cuts, 2, "1000")
            if not (day and now) or day["source"] != now["source"]:
                self.precut[key] = ("缺完整同源前一日观测", None)
            elif any(
                (
                    (pt[0], pt[1]) not in coords[t]
                    for t in ("500", "1000", "2000")
                    for pt in cuts[t]["nodes"][1:]
                )
            ):
                self.precut[key] = ("原签对象与原始同源观测未逐点对应", None)
            else:
                donor = closing_model_donor({"cuts": cuts, "labels": labels, "at": clk, "known": known})
                if donor is None:
                    self.precut[key] = ("三档余分或日涨分无效", None)
                else:
                    for t in ("500", "1000", "2000"):
                        for j, boundary in [(1, clk - 86400000), (2, clk)]:
                            tm, ep, av = cuts[t]["nodes"][j]
                            if not (tm <= boundary and av <= boundary and (boundary - tm <= 5400000)):
                                raise ValueError("研究模型的历史、时间或榜序校验未通过")
                    self.precut[key] = (
                        "有效",
                        donor
                        | {
                            "id": earlier,
                            "object": rec["object_sha256"],
                            "start": rec["start_at"],
                            "end": rec["end_at"],
                            "source": now["source"],
                            "labels": {
                                t: [labels[t]["time"], labels[t]["ep"]] for t in ("500", "1000", "2000")
                            },
                            "points": {t: cuts[t]["nodes"][1:] for t in ("500", "1000", "2000")},
                            "payloads": {t: cuts[t]["sha"] for t in ("500", "1000", "2000")},
                        },
                    )
        return self.precut[key]


def digest(x):
    return sha256(
        dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def raw_controls_cut(rows, provider, start, at, sha):
    def point(clock):
        z = next(
            (
                z
                for z in reversed(rows)
                if not z.get("isFinal")
                and z["ep"] > 0
                and (start <= z["time"] <= clock)
                and (z.get("available_at", z["time"]) <= clock)
            ),
            None,
        )
        return (
            [z["time"], z["ep"], z.get("available_at", z["time"])]
            if z and clock - z["time"] <= 90 * 60000
            else None
        )

    return (
        {"source": provider, "sha": sha, "nodes": [point(at - 2 * 86400000), point(at - 86400000), point(at)]}
        if point(at)
        else None
    )


def outer_data_samples(earlier, current, start, at):
    left = at - earlier * 86400000

    def recent(k, cut):
        f = current.get(k)
        if not f:
            return None
        j = {0: 2, 1: 1, 2: 0}[(at - cut) // 86400000]
        point = f["nodes"][j]
        if point is None:
            return None
        t, v, known = point
        if t < start or max(t, known) > cut or cut - t > 90 * 60000 or (v <= 0):
            return None
        return [t, v, known]

    if (
        any((not current.get(k) for k in ("500", "2000")))
        or len({current[k]["source"] for k in ("500", "2000")}) != 1
    ):
        return None
    lo = {k: recent(k, left) for k in ("500", "2000")}
    hi = {k: recent(k, at) for k in ("500", "2000")}
    if not all((v for v in (*lo.values(), *hi.values()))):
        return None
    for nodes in (lo, hi):
        if abs(nodes["500"][0] - nodes["2000"][0]) > 60000 or nodes["500"][1] < nodes["2000"][1]:
            return None
    if any((lo[k][0] >= hi[k][0] or lo[k][1] >= hi[k][1] or hi[k][0] <= start for k in ("500", "2000"))):
        return None
    return {"days": earlier, "then": lo, "now": hi, "source": current["500"]["source"]}


def outer_model_two_rates(w, t, start):
    a, b = (w["then"][t], w["now"][t])
    return {"cum": b[1] / (b[0] - start), "recent": (b[1] - a[1]) / (b[0] - a[0])}


def tail_issue_current(q, w, t):
    a = w["now"][t]
    rates = outer_model_two_rates(w, t, q["start"])
    x = rates["recent"] / rates["cum"]
    unit = rates["cum"] * (q["end"] - a[0])
    return {"x": x, "unit": unit, "implied": (q["base"][t] - a[1]) / unit - x}


def tail_issue_peers(x, pool):
    values = {j: v["x"] for j, v in pool.items()}
    exact = [j for j, val in values.items() if val == x]
    below = [v for v in values.values() if v < x]
    above = [v for v in values.values() if v > x]
    if exact and len(exact) >= 2:
        return sorted(exact)
    if below and above and (not exact):
        adjacent = (max(below), min(above))
        return sorted((j for j, val in values.items() if val in adjacent))
    distances = sorted((abs(val - x) for val in values.values()))
    return sorted((j for j, val in values.items() if abs(val - x) <= distances[1]))


def tail_issue_summarize(target, pool):
    if not target or len(pool) < 3:
        return {"ids": [], "interval": None, "outside": None}
    ids = tail_issue_peers(target["x"], pool)
    values = [pool[j]["premium"] for j in ids]
    all_u = sorted((v["premium"] for v in pool.values()))
    mid = median(all_u)
    robust = [median(all_u[:-1]), mid, median(all_u[1:])]
    xs = [v["x"] for v in pool.values()]
    return {
        "ids": ids,
        "interval": [min(values), max(values)],
        "point": median(values),
        "all_middle": [min(robust), max(robust)],
        "outside": target["x"] < min(xs) or target["x"] > max(xs),
    }


def role_projection_weight(rank):
    return log(2000 / int(rank)) / log(4)


def voice_issue_rates(values, times, start, end, final=None):
    b, c = values
    past, now = times
    cumulative = c / (now - start)
    recent = (c - b) / (now - past)
    unit = cumulative * (end - now)
    x = recent / cumulative
    return {"x": x, "unit": unit, "premium": (final - c) / unit - x if final is not None else None}


def paired_issue_current(q):
    w = q["segment"]
    if not w:
        return None
    role = q["role"]
    physical = q["controls"]["outside_only"]
    weight = role_projection_weight(role)
    pts = w["points"]
    times = [a[0] for a in pts[role]]
    vp = [role_projection_value([pts[t][k][1] for t in ("500", role, "2000")], weight) for k in (0, 1)]
    terminal = role_projection_value([physical[t] for t in ("500", role, "2000")], weight)
    real = voice_issue_rates([a[1] for a in pts[role]], times, q["start"], q["end"], q["base"][role])
    virtual = voice_issue_rates(vp, times, q["start"], q["end"], terminal)
    return {
        "real": real,
        "virtual": virtual,
        "x_gap": real["x"] - virtual["x"],
        "premium_gap": real["premium"] - virtual["premium"],
        "virtual_price": terminal,
        "weight": weight,
    }


def voice_issue_bounds(q, board, cap):
    role = q["role"]
    order = sorted(board, key=int)
    at = order.index(role)
    low = max(q["current"][role], board[order[at + 1]])
    high = board[order[at - 1]]
    if cap:
        quotes = [q["base"][role]] + [z[role] for z in q["references"].values() if z and role in z]
        low = max(low, min(quotes))
        high = min(high, max(quotes))
    if not (low <= q["base"][role] + 1e-06 and q["base"][role] <= high + 1e-06):
        raise ValueError("研究模型的历史、时间或榜序校验未通过")
    return (low, high)


def paired_issue_quote(q, c, sources):
    role = q["role"]
    board = q["controls"]["outside_only"]
    base = board[role]
    eligible = c is not None and len(sources) >= 3
    ids = tail_issue_peers(c["x_gap"], {j: {"x": s["x_gap"]} for j, s in sources.items()}) if eligible else []
    result, raw, detail = ({}, {}, {})
    for mode in paired_issue_f_MODELS:
        lo, hi = voice_issue_bounds(q, board, mode == "with_reference_range")
        original = base
        interval = None
        if eligible and mode != "unchanged_reward":
            old = c["premium_gap"]
            data = [sources[j]["premium_gap"] for j in ids]
            if mode == "zero_extra_premium":
                data = [0.0]
            elif mode == "absolute_on_same_neighbours":
                data = [sources[j]["real"]["premium"] for j in ids]
                old = c["real"]["premium"]
            elif mode == "all_paired_middle":
                vals = sorted((s["premium_gap"] for s in sources.values()))
                data = [median(vals[:-1]), median(vals), median(vals[1:])]
            interval = [min(data), max(data)]
            shifted = max(interval[0], min(old, interval[1]))
            original = base + (shifted - old) * c["real"]["unit"]
        signed = min(hi, max(lo, original))
        result[mode] = board | {role: signed}
        raw[mode] = board | {role: original}
        detail[mode] = {
            "bounds": interval,
            "floor": lo,
            "ceiling": hi,
            "before_rank_bounds": original,
            "signed": signed,
        }
    return (result, raw, ids, detail)


def raw_controls_controls(record, index, raw):
    req = record["request"]
    q = record["head"]
    q = q | {
        "base": record["signed_short_prefix"],
        "key": record["key"],
        "old_ids": record["raw"]["ordinary_old_ids"],
        "kind": "origin" if q.get("archived") else "public",
        "archived": bool(q.get("archived")),
    }
    bank = Bank(index)
    bank.catalog.bind(q)
    bound = {i: bank.catalog.records[i]["object_sha256"] for i in q["history_ids"]}
    source = membership_HistoricalSources(bank.catalog, raw)
    allowed = {}
    rejections = {}
    for i in q["history_ids"]:
        meta = bank.catalog.records[i]
        if meta["era"] != "voice1000" or meta["event_type"] != q["type"]:
            continue
        why, w = source.donor(q, q["horizon"], i, bound)
        if w:
            allowed[str(i)] = w
        else:
            rejections[str(i)] = why
    sha = digest(req["histories"])
    cuts = {
        t: raw_controls_cut(ps, req["providers"][t], q["start"], q["issue"], sha)
        for t, ps in req["histories"].items()
    }
    windows = {
        str(n): outer_data_samples(n, {t: cuts[t] for t in ("500", "2000")}, q["start"], q["issue"])
        for n in (1, 2)
    }
    window = windows["1"] or windows["2"]
    proof = {}
    physical = None
    if window:
        for t in ("500", "2000"):
            target = tail_issue_current(q, window, t)
            pool = {}
            for j, w in allowed.items():
                if window["days"] == 1:
                    past = {
                        "days": 1,
                        "then": {t: z[0] for t, z in w["points"].items()},
                        "now": {t: z[1] for t, z in w["points"].items()},
                    }
                else:
                    meta = bank.catalog.records[int(j)]
                    at = w["clock"]
                    c = {t: raw.cut(int(j), int(t), q["horizon"], at, w["start"]) for t in ("500", "2000")}
                    past = outer_data_samples(2, c, w["start"], at)
                    if not past:
                        continue
                rates = outer_model_two_rates(past, t, w["start"])
                now = past["now"][t]
                x = rates["recent"] / rates["cum"]
                premium = (w["labels"][t][1] - now[1]) / ((w["end"] - now[0]) * rates["cum"]) - x
                pool[j] = {"x": x, "premium": premium}
            note = tail_issue_summarize(target, pool)
            proof[t] = {
                "target": target,
                "subset": pool,
                "note": note,
                "reason": "合格严格子集已夹住当前x，完整原池也必夹住；outside_only恒等"
                if note["outside"] is False
                else "尚未证明outside_only不启用，缺四组物理端点域",
            }
        if all((z["note"]["outside"] is False for z in proof.values())):
            physical = dict(q["base"])
    points = {}
    segment = None
    for t in ("500", q["role"], "2000"):
        if not cuts[t] or any((x is None for x in cuts[t]["nodes"][1:])):
            break
        points[t] = cuts[t]["nodes"][1:]
    if len(points) == 3 and len({cuts[t]["source"] for t in points}) == 1:
        if all(
            (max((x[0] for x in pair)) - min((x[0] for x in pair)) <= 15000 for pair in zip(*points.values()))
        ):
            segment = {
                "source": cuts["500"]["source"],
                "points": points,
                "raw": {t: cuts[t]["sha"] for t in points},
            }
    result = {
        "key": q["key"],
        "issue": q["issue"],
        "input_sha256": q["input_sha256"],
        "head": q,
        "members": {str(i): sha for i, sha in bound.items()},
        "cuts": cuts,
        "windows": windows,
        "outside_proof": proof,
        "allowed_old": allowed,
        "rejected_old": rejections,
        "segment": segment,
        "physical": physical,
        "status": "raw_endpoints_ready" if physical is not None else "partial_refusal",
        "full_r203_issued": False,
    }
    if physical is not None:
        q = q | {"segment": segment, "controls": {"outside_only": physical}}
        current = paired_issue_current(q)
        pool = {}
        if current:
            for j, w in allowed.items():
                times = [x[0] for x in w["points"]["1000"]]
                real = voice_issue_rates(
                    [x[1] for x in w["points"]["1000"]], times, w["start"], w["end"], w["labels"]["1000"][1]
                )
                virtual = voice_issue_rates(
                    [sqrt(a[1] * b[1]) for a, b in zip(w["points"]["500"], w["points"]["2000"], strict=True)],
                    times,
                    w["start"],
                    w["end"],
                    sqrt(w["labels"]["500"][1] * w["labels"]["2000"][1]),
                )
                pool[j] = {
                    "object": w["object"],
                    "known": w["known"],
                    "real": real,
                    "virtual": virtual,
                    "x_gap": real["x"] - virtual["x"],
                    "premium_gap": real["premium"] - virtual["premium"],
                }
        bids, raws, selected, note = paired_issue_quote(q, current, pool)
        result.update(
            paired_quotes=bids,
            paired_raw=raws,
            paired_current=current,
            paired_old=pool,
            paired_selected=selected,
            paired_note=note,
        )
    return result


def outer_controls_source_pool(q, windows, bank, raw):
    cut = q["end"] - q["issue"]
    history = {}
    for i in q["history_ids"]:
        rec = bank.catalog.records[i]
        if rec["era"] != "voice1000" or rec["event_type"] != q["type"]:
            continue
        if not (i != q["event_id"] and rec["end_at"] < q["issue"] and (rec["available_at"] <= q["issue"])):
            raise ValueError("研究模型的历史、时间或榜序校验未通过")
        e = bank.catalog.event(i)
        labels = {t: e["tiers"].get(t, {}).get("label") for t in ("500", "2000")}
        if not all(
            (
                l and l["quality"] == "post_end_final" and (l["ep"] > 0) and (l["time"] >= rec["end_at"])
                for l in labels.values()
            )
        ):
            continue
        known = max(
            rec["available_at"], *(max(l["time"], l.get("available_at", l["time"])) for l in labels.values())
        )
        if known > q["issue"]:
            continue
        clock = rec["end_at"] - cut
        sets = {
            t: {(p["time"], p["ep"]) for p in e["tiers"][t]["points"] if not p.get("isFinal")}
            for t in ("500", "2000")
        }
        cuts = {t: raw.cut(i, int(t), q["horizon"], clock, rec["start_at"]) for t in ("500", "2000")}
        segment = {}
        for n in (1, 2):
            w = outer_data_samples(n, cuts, rec["start_at"], clock)
            if (
                w
                and all((tuple(w[when][t][:2]) in sets[t] for when in ("then", "now") for t in ("500", "2000")))
                and all((labels[t]["ep"] > w["now"][t][1] for t in ("500", "2000")))
            ):
                segment[str(n)] = w
        history[str(i)] = {
            "id": i,
            "object": rec["object_sha256"],
            "start": rec["start_at"],
            "end": rec["end_at"],
            "known": known,
            "at": clock,
            "true": {t: labels[t]["ep"] for t in ("500", "2000")},
            "windows": segment,
        }
    return history


def outer_model_factors(q, cur, donor):
    old = donor["windows"].get(str(cur["days"]))
    if old is None:
        return None
    mult = {}
    for t in ("500", "2000"):
        x = cur["now"][t]
        y = old["now"][t]
        predicted = q["base"][t] - x[1]
        if predicted <= 0:
            return None
        target = outer_model_two_rates(cur, t, q["start"])
        historical = outer_model_two_rates(old, t, donor["start"])
        tail = (donor["true"][t] - y[1]) / (donor["end"] - y[0])
        ask = predicted / (q["end"] - x[0])
        for clock in ("cum", "recent"):
            mult[f"{clock}_{t}"] = target[clock] / historical[clock] * tail / ask
    return mult


def outer_model_propose(q, cur, by_source, mode):
    b = q["base"]
    original = {"factor": 1.0, "signed_factor": 1.0, "source_count": 0, "support": None, "status": "缺同源观测"}
    if not cur or (mode == "without_bridge" and cur["days"] != 1):
        return (b, original)
    data = {i: v["factors"] for i, v in by_source.items() if mode != "near_duration" or v["near"]}
    n = len(data)
    original["source_count"] = n
    if n < 3:
        return (b, original | {"status": "较早旧源不足三场"})
    span = (
        ["cum", "recent"]
        if mode not in ("cumulative_only", "recent_only")
        else ["cum" if mode == "cumulative_only" else "recent"]
    )
    vals = []
    for clock in span:
        for t in ("500", "2000"):
            a = [v[f"{clock}_{t}"] for v in data.values()]
            vals.append(median(a))
            if mode != "without_removal":
                vals.extend((median(a[:j] + a[j + 1 :]) for j in range(n)))
    lo, hi = (min(vals), max(vals))
    proposed = hi if hi < 1 else lo if lo > 1 else 1.0
    record = original | {"factor": proposed, "support": [lo, hi], "status": "意见相交"}
    if abs(proposed - 1) <= 1e-10:
        return (b, record)
    up, down = ("500", "2000")
    ordered = sorted(b, key=int)
    g = {t: b[t] - q["current"][t] for t in ("500", "2000")}
    if not (min(g.values()) > 0):
        raise ValueError("研究模型的历史、时间或榜序校验未通过")
    lower = max(0, (b[ordered[1]] - q["current"][up]) / g[up])
    upper = (b[ordered[-2]] - q["current"][down]) / g[down]
    if not lower <= 1 + 1e-10 or not upper >= 1 - 1e-10:
        return (b, record | {"status": "基础档序不足"})
    signed = max(lower, min(proposed, upper))
    if abs(signed - 1) <= 1e-10:
        return (b, record | {"status": "受邻档限制"})
    board = b | {t: q["current"][t] + g[t] * signed for t in ("500", "2000")}
    if not (all((board[t] >= q["current"][t] - 1e-06 for t in ("500", "2000")))):
        raise ValueError("研究模型的历史、时间或榜序校验未通过")
    if not (all((board[a] >= board[c] - 1e-06 for a, c in zip(ordered, ordered[1:])))):
        raise ValueError("研究模型的历史、时间或榜序校验未通过")
    return (board, record | {"signed_factor": signed, "status": "下调" if signed < 1 else "上调"})


def cal_data_digest_value(v):
    return sha256(
        dumps(v, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def cal_model_bounds(values):
    seq = sorted(values)
    m = median(seq)
    return [min(m, median(seq[:-1])), m, max(m, median(seq[1:]))]


def cal_model_snapshot(q):
    src = q["raw_factors"]
    if len(src) < 3:
        return None
    ranges = {k: cal_model_bounds([v[k] for v in src.values()]) for k in cal_model_f_CHANNELS}
    gain = {k: (q["base"][k.split("_")[1]] - q["current"][k.split("_")[1]]) * v[1] for k, v in ranges.items()}
    if min(gain.values()) <= 0:
        return None
    info = {
        "id": q["event_id"],
        "h": q["horizon"],
        "issued": q["issue"],
        "origin": q["input_sha256"],
        "game": q["type"],
        "era": q["era"],
        "current": {t: q["current"][t] for t in ("500", "2000")},
        "gain": gain,
        "ranges": ranges,
        "source": q["old_trace"],
    }
    return info | {"receipt": cal_data_digest_value(info)}


def cal_model_voters(q, history, method):
    era = "voice1000" if method == "old_era_settlements" else q["era"]
    pool = [v for v in history if v["era"] == era]
    same = [v for v in pool if v["game"] == q["type"]]
    if len(same) >= 3:
        return ("同制同玩法", {str(v["id"]): [v] for v in same})
    groups = defaultdict(list)
    for v in pool:
        groups[v["game"]].append(v)
    if method != "same_play_only" and len(groups) >= 3:
        return ("各玩法等权", dict(groups))
    return ("较早同制样本不足", {})


def cal_model_price(q, original, history, n):
    base = q["base"]
    selected, groups = cal_model_voters(q, history, n)
    note = {
        "pool": selected,
        "members": {k: [v["id"] for v in vals] for k, vals in groups.items()},
        "bounds": None,
        "factor": None,
        "signed": None,
    }
    if not original or not groups:
        return (base, base, note)
    calibrated = {}
    for k in cal_model_f_CHANNELS:
        old = original["ranges"][k]
        votes = [median((v["ratio"][k] for v in z)) for z in groups.values()]
        ratio = cal_model_bounds(votes) if n != "same_support_uncalibrated" else [1.0, 1.0, 1.0]
        if n == "point_median":
            ratio = [ratio[1]] * 3
            old = [old[1]] * 3
        calibrated[k] = {"old": old, "bias": ratio, "total": [a * b for a, b in zip(old, ratio)]}
    bands = {
        t: [
            min((calibrated[c + "_" + t]["total"][0] for c in ("cum", "recent"))),
            max((calibrated[c + "_" + t]["total"][2] for c in ("cum", "recent"))),
        ]
        for t in ("500", "2000")
    }
    if n == "calibrated_common_factor":
        shared = [min((z[0] for z in bands.values())), max((z[1] for z in bands.values()))]
        bands = {t: shared for t in bands}
    factor = {t: hi if hi < 1 else lo if lo > 1 else 1.0 for t, (lo, hi) in bands.items()}
    raw = base | {
        t: q["current"][t] + (base[t] - q["current"][t]) * v for t, v in factor.items() if abs(v - 1) > 1e-10
    }
    order = sorted(base, key=int)
    up, lo = ("500", "2000")
    gu = base[up] - q["current"][up]
    gl = base[lo] - q["current"][lo]
    bound0 = max(0, (base[order[1]] - q["current"][up]) / gu)
    bound1 = (base[order[-2]] - q["current"][lo]) / gl
    if bound0 > 1 + 1e-10 or bound1 < 1 - 1e-10:
        signed = {t: 1.0 for t in bands}
    elif n == "calibrated_common_factor":
        common = max(bound0, min(factor[up], bound1))
        signed = {t: common for t in bands}
    else:
        signed = {up: max(bound0, factor[up]), lo: max(0, min(bound1, factor[lo]))}
    board = base | {
        t: q["current"][t] + (base[t] - q["current"][t]) * v for t, v in signed.items() if abs(v - 1) > 1e-10
    }
    if board != base:
        if not (
            all((board[t] >= q["current"][t] - 1e-06 for t in ("500", "2000")))
            and all((board[a] >= board[b] - 1e-06 for a, b in zip(order, order[1:])))
        ):
            raise ValueError("研究模型的历史、时间或榜序校验未通过")
    return (board, raw, note | {"bounds": calibrated, "factor": factor, "signed": signed})


def tail_issue_price(q, t, c, note, levels, mode):
    base = q["base"][t]
    if not note["ids"] or (mode == "outside_only" and (not note["outside"])):
        return (base, base)
    lo, hi = note["interval"]
    if mode == "all_old_middle":
        lo, hi = note["all_middle"]
    if mode == "local_point":
        lo = hi = note["point"]
    raw = base + (min(hi, max(lo, c["implied"])) - c["implied"]) * c["unit"]
    floor, ceiling = (min(levels), max(levels))
    if mode == "only_rank_fences":
        order = sorted(q["base"], key=int)
        floor = max(q["current"][t], q["base"][order[1]]) if t == "500" else q["current"][t]
        ceiling = float("inf") if t == "500" else q["base"][order[-2]]
    return (min(ceiling, max(floor, raw)), raw)


def outer_controls_complete(raw_record, index, raw, cal_index, overrides=None):
    q = dict(raw_record["head"])
    bank = Bank(index)
    bank.catalog.bind(q)
    q["members"] = {str(i): bank.catalog.records[i]["object_sha256"] for i in q["history_ids"]}
    w = raw_record["windows"]["1"] or raw_record["windows"]["2"]
    hist = outer_controls_source_pool(q, w, bank, raw)
    factors = {}
    for j, old in hist.items():
        factor = outer_model_factors(q, w, old) if w else None
        if factor:
            factors[j] = {
                "factors": factor,
                "near": abs(old["end"] - old["start"] - (q["end"] - q["start"])) <= 86460000,
                "witness": f"{j}/{q['horizon']}/{q['end'] - q['issue']}",
                "known": old["known"],
            }
    tracks = {}
    for n in outer_controls_outer_MODELS:
        board, note = outer_model_propose(q, w, factors, n)
        tracks[n] = note
        if n == "two_paces_common":
            old_board = board
    trace = {
        "key": raw_record["key"],
        "origin": q["input_sha256"],
        "at": q["issue"],
        "game": q["type"],
        "id": q["event_id"],
        "h": q["horizon"],
        "days": w["days"] if w else None,
        "window": w,
        "by_source": factors,
        "tracks": tracks,
    }
    q["old_trace"] = cal_data_digest_value(trace)
    q["raw_factors"] = {j: v["factors"] for j, v in factors.items()}
    snapshot = cal_model_snapshot(q)
    prior = calibration(q, bank, cal_index, overrides) if snapshot else []
    new_board, _, note = cal_model_price(q, snapshot, prior, "settled_same_era_by_rank")
    levels, proof, physical = ({}, {}, dict(q["base"]))
    order = sorted(q["base"], key=int)
    for t in ("500", "2000"):
        default = q["references"]["default"][t]
        legal = (
            max(q["current"][t], q["base"][order[1]], default)
            if t == "500"
            else max(q["current"][t], min(q["base"][order[-2]], default))
        )
        levels[t] = [q["base"][t], old_board[t], new_board[t], legal]
        pool = {}
        target = tail_issue_current(q, w, t) if w else None
        for j, old in hist.items():
            prior_w = old["windows"].get(str(w["days"])) if w else None
            if prior_w:
                rates = outer_model_two_rates(prior_w, t, old["start"])
                a = prior_w["now"][t]
                x = rates["recent"] / rates["cum"]
                pool[j] = {
                    "x": x,
                    "premium": (old["true"][t] - a[1]) / ((old["end"] - a[0]) * rates["cum"]) - x,
                }
        selection = tail_issue_summarize(target, pool)
        physical[t], uncapped = tail_issue_price(q, t, target, selection, levels[t], "outside_only")
        proof[t] = {"target": target, "pool": pool, "selection": selection, "uncapped": uncapped}
    joined = q | {"segment": raw_record["segment"], "controls": {"outside_only": physical}}
    cur = paired_issue_current(joined)
    oldarea = {}
    if cur:
        for j, donor in raw_record["allowed_old"].items():
            times = [p[0] for p in donor["points"]["1000"]]
            true = voice_issue_rates(
                [p[1] for p in donor["points"]["1000"]],
                times,
                donor["start"],
                donor["end"],
                donor["labels"]["1000"][1],
            )
            shadow = voice_issue_rates(
                [
                    sqrt(a[1] * b[1])
                    for a, b in zip(donor["points"]["500"], donor["points"]["2000"], strict=True)
                ],
                times,
                donor["start"],
                donor["end"],
                sqrt(donor["labels"]["500"][1] * donor["labels"]["2000"][1]),
            )
            oldarea[j] = {
                "object": donor["object"],
                "known": donor["known"],
                "real": true,
                "virtual": shadow,
                "x_gap": true["x"] - shadow["x"],
                "premium_gap": true["premium"] - shadow["premium"],
            }
    bids, uncapped, selected, pair_note = paired_issue_quote(joined, cur, oldarea)
    return {
        "key": raw_record["key"],
        "issue": q["issue"],
        "origin": q["input_sha256"],
        "source_known": {j: x["known"] for j, x in hist.items()},
        "base": q["base"],
        "two_paces_common": old_board,
        "settled_same_era_by_rank": new_board,
        "levels": levels,
        "old_trace_sha256": q["old_trace"],
        "current_snapshot": snapshot,
        "prior_settled_calibration": prior,
        "calibration_note": note,
        "outside_evidence": proof,
        "physical": physical,
        "paired_quotes": bids,
        "paired_raw": uncapped,
        "paired_selected": selected,
        "paired_note": pair_note,
    }


def enrich(rec, index, raw):
    out = raw_controls_controls(rec, index, raw)
    out["head"]["era"] = "voice500_1500" if out["head"]["role"] == "1500" else "voice1000"
    z = outer_controls_complete(out, index, raw, index)
    out.update(
        status="raw_endpoints_ready",
        physical=z["physical"],
        paired_quotes=z["paired_quotes"],
        paired_selected=z["paired_selected"],
    )
    if "paired_old" not in out:
        q = out["head"] | {"segment": out["segment"], "controls": {"outside_only": out["physical"]}}
        cur = paired_issue_current(q)
        pool = {}
        if cur:
            for key, w in out["allowed_old"].items():
                times = [a[0] for a in w["points"]["1000"]]
                real = voice_issue_rates(
                    [a[1] for a in w["points"]["1000"]], times, w["start"], w["end"], w["labels"]["1000"][1]
                )
                virt = voice_issue_rates(
                    [sqrt(a[1] * b[1]) for a, b in zip(w["points"]["500"], w["points"]["2000"], strict=True)],
                    times,
                    w["start"],
                    w["end"],
                    sqrt(w["labels"]["500"][1] * w["labels"]["2000"][1]),
                )
                pool[key] = {
                    "object": w["object"],
                    "known": w["known"],
                    "real": real,
                    "virtual": virt,
                    "x_gap": real["x"] - virt["x"],
                    "premium_gap": real["premium"] - virt["premium"],
                }
        out.update(paired_current=cur, paired_old=pool)
    return out


def spacing_data_usable(board):
    return (
        all((t in board for t in ("500", "1000", "1500")))
        and board["500"] >= board["1000"] >= board["1500"] > 0
        and (board["500"] > board["1500"])
    )


def spacing_data_released_prior(cat, q, previous):
    j = previous["id"]
    rec = cat.records[j]
    if not (j != q["event_id"] and rec["object_sha256"] == q["members"][str(j)]):
        raise ValueError("研究模型的历史、时间或榜序校验未通过")
    if (
        rec["era"] != q["era"]
        or previous["end"] != rec["end_at"]
        or (not previous["at"] < previous["end"] < q["issue"])
        or (rec["available_at"] > q["issue"])
    ):
        return None
    fields = cat.event(j)["tiers"]
    labels = {t: fields.get(t, {}).get("label") for t in ("500", "1000", "1500")}
    if not all(
        (y and y["quality"] == "post_end_final" and (y["time"] >= rec["end_at"]) for y in labels.values())
    ):
        return None
    known = max(
        [rec["available_at"], *(max(x["time"], x.get("available_at", x["time"])) for x in labels.values())]
    )
    scores = {t: y["ep"] for t, y in labels.items()}
    if known > q["issue"] or not spacing_data_usable(scores):
        return None
    return previous | {"object": rec["object_sha256"], "known": known, "final": scores}


def agree_training(q):
    records = q["history"]
    same = [z for z in records if z["game"] == q["type"]]
    return same if len(same) >= 3 else records if len(records) >= 3 else []


def agree_predict(q):
    base = q["controls"]["outside_only"]
    pool = agree_training(q)
    if not pool:
        return (
            {m: base.copy() for m in agree_MODES},
            {"ids": [], "offers": {}, "intervals": {}, "centres": {}},
        )
    if not (
        q["role"] == "1500"
        and all(
            (
                z["id"] != q["event_id"]
                and z["at"] < z["end"] < q["issue"]
                and (z["known"] <= q["issue"])
                and (z["h"] == q["horizon"])
                for z in pool
            )
        )
    ):
        raise ValueError("研究模型的历史、时间或榜序校验未通过")
    weights = []
    for z in pool:
        y = z["final"]
        weights.append(log(y["1000"] / y["1500"]) / log(y["500"] / y["1500"]))
    loo = [median(weights[:j] + weights[j + 1 :]) for j in range(len(pool))]
    prices = [base["1000"]] + [
        x["1000"] for x in [*q["references"].values(), q["controls"].get("observer")] if x and "1000" in x
    ]
    lo, hi = (max(q["current"]["1000"], base["1500"], min(prices)), min(base["500"], max(prices)))
    target = base["1000"]
    if not (lo <= target <= hi):
        raise ValueError("研究模型的历史、时间或榜序校验未通过")
    anchors = ("outside_only", "paired_reward_premium", "zero_extra_premium")
    offers, centres = ({}, {})
    for a in anchors:
        inner = q["controls"][a]["1500"]

        def price(weight):
            raw = exp(weight * log(base["500"]) + (1.0 - weight) * log(inner))
            return min(hi, max(lo, raw))

        offers[a] = {"individual": [price(w) for w in weights], "leave_one": [price(w) for w in loo]}
        centres[a] = price(median(weights))
    cases = {
        "all_individuals_clear_base": (anchors[:1], "individual"),
        agree_B: (anchors, "leave_one"),
        agree_AM: (anchors[:1], "individual"),
        agree_AX: (anchors, "individual"),
        "leave_one_with_base_anchor": (anchors[:1], "leave_one"),
    }
    outputs, intervals = ({}, {})
    for m, (which, group) in cases.items():
        pvals = [val for a in which for val in offers[a][group]]
        start, end = (min(pvals), max(pvals))
        chosen = min(end, max(start, target))
        if abs(chosen - target) <= 1e-07:
            chosen = target
        elif m == agree_AM:
            chosen = centres["outside_only"]
        outputs[m] = base | {"1000": chosen}
        intervals[m] = [start, end]
    return (
        outputs,
        {
            "ids": [z["id"] for z in pool],
            "positions": weights,
            "offers": offers,
            "intervals": intervals,
            "centres": centres,
        },
    )


def duration_bridge_make_offer(q, record):
    pool = record["paired_old"]
    cur = record["paired_current"]
    prices = {}
    role = q["role"]
    physical = record["physical"]
    lo = max(q["current"][role], physical["2000"])
    hi = physical["1000"]
    if record["paired_selected"]:
        for j, w in pool.items():
            prices[j] = min(
                hi, max(lo, q["base"][role] + (w["premium_gap"] - cur["premium_gap"]) * cur["real"]["unit"])
            )
    if len(prices) < 3:
        return None
    real = record["paired_quotes"]["paired_reward_premium"][role]
    zero = record["paired_quotes"]["zero_extra_premium"][role]
    values = [real, zero, q["base"][role], *prices.values()]
    body = {
        "id": q["event_id"],
        "h": q["horizon"],
        "origin": q["input_sha256"],
        "at": q["issue"],
        "end": q["end"],
        "role": role,
        "era": q["era"],
        "game": q["type"],
        "prices": prices,
        "objects": {j: q["members"][j] for j in prices},
        "range": [min(values), max(values)],
        "base": q["base"][role],
        "refs": {k: b[role] for k, b in q["references"].items()},
    }
    return body | {"receipt": cal_data_digest_value(body)}


def donor_issue_curve(offer, expanded):
    vals = sorted(offer["prices"].values())
    return [offer["range"][0], *vals, offer["range"][1]] if expanded else vals


def joint_voice_deposit(q):
    return (q["controls"]["paired_reward_premium"][q["role"]], q["controls"]["zero_extra_premium"][q["role"]])


def donor_issue_position(nodes, y):
    if nodes[-1] - nodes[0] <= 1e-07:
        return None
    if y < nodes[0]:
        return 0.0
    if y > nodes[-1]:
        return 1.0
    a = bisect_left(nodes, y)
    b = bisect_right(nodes, y)
    if a != b:
        return (a + b - 1) / (2 * (len(nodes) - 1))
    return (a - 1 + (y - nodes[a - 1]) / (nodes[a] - nodes[a - 1])) / (len(nodes) - 1)


def donor_issue_price(nodes, u):
    at = max(0.0, min(1.0, u)) * (len(nodes) - 1)
    i = floor(at)
    return nodes[i] + (at - i) * (nodes[min(i + 1, len(nodes) - 1)] - nodes[i])


def joint_voice_predict(q, prior):
    base = q["controls"][joint_voice_BASE_MODE]
    models = {m: base.copy() for m in joint_voice_METHODS}
    empty = {"ids": [], "grouping": "无充足同源先例", "intervals": {}, "previous": None}
    if q["role"] != "1500" or not q["nodes"] or (not q["history"]):
        return (models, empty)
    same = [z for z in q["history"] if z["game"] == q["type"]]
    groups = defaultdict(list)
    kind = "按玩法等权"
    if len(same) >= 3:
        for z in same:
            groups[str(z["id"])].append(z)
        kind = "同玩法逐场"
    else:
        for z in q["history"]:
            groups[z["game"]].append(z)
    if len(groups) < 3:
        return (models, empty)
    target = base["1500"]
    lo = max(q["nodes"][0], base["2000"], q["current"]["1500"])
    hi = min(q["nodes"][-1], base["1000"])
    if not (lo <= target + 1e-06 and hi >= target - 1e-06):
        raise ValueError("研究模型的历史、时间或榜序校验未通过")
    votes = {}
    centres = {}
    bands = {}
    for kind_key in ("pct", "fraction"):
        vs = [median((z[kind_key] for z in batch)) for batch in groups.values()]
        votes[kind_key] = vs

        def price(x):
            if kind_key == "pct":
                value = donor_issue_price(q["nodes"], x)
            else:
                value = q["zero"] + x * (q["real"] - q["zero"])
            return min(hi, max(lo, value))

        centres[kind_key] = price(median(vs))
        prices = [price(median(vs[:j] + vs[j + 1 :])) for j in range(len(vs))]
        bands[kind_key] = [min(prices), max(prices)]
    current = max(lo, min(hi, q["real"]))
    prev = None
    if prior and prior["base"] > prior["current"]:
        scale = (prior["joint"] - prior["base"]) / (prior["base"] - prior["current"])
        current = max(lo, min(hi, target + scale * (target - q["current"]["1500"])))
        prev = {"origin": prior["origin"], "at": prior["at"], "h": prior["h"], "ratio": scale}
    both = bands["pct"] + bands["fraction"]
    intervals = {}
    for m, arr in (
        (joint_voice_JOINT, both),
        (joint_voice_TIME, [*both, current]),
        (joint_voice_QONLY, bands["pct"]),
        (joint_voice_FONLY, bands["fraction"]),
        (joint_voice_NODEL, list(centres.values())),
    ):
        lower, upper = (min(arr), max(arr))
        point = min(upper, max(lower, target))
        if abs(point - target) <= 1e-07:
            point = target
        models[m]["1500"] = point
        intervals[m] = [lower, upper]
    return (
        models,
        {
            "ids": {k: [x["id"] for x in arr] for k, arr in groups.items()},
            "grouping": kind,
            "votes": votes,
            "centres": centres,
            "bounds": [lo, hi],
            "intervals": intervals,
            "previous": prev,
            "previous_or_real": current,
        },
    )


def tied_receipt_input_source_tier(q, t):
    if q["role"] == "1500" and t == "1000":
        return None
    return "1000" if t == q["role"] else t


def calibrated_ranges_select(rows):
    near = [row for row in rows if row["duration_difference"] <= 1441 * 60000]
    return near if len(near) >= 3 else rows


def calibrated_ranges_interval(xs):
    if len(xs) < 3:
        return None
    a = sorted(xs)
    return [median(a[:-1]), median(a[1:])]


def calibrated_ranges_choose(base, current, default, refs, frac):
    if frac is None or base <= current or abs(default - base) <= 1e-07:
        return base
    lo = min(base, default)
    hi = max(base, default)
    ends = [current + v * (base - current) for v in frac]
    for y in ends:
        radius = min((abs(y - v) for v in refs))
        lo = max(lo, y - radius, current)
        hi = min(hi, y + radius)
    if lo > hi + 1e-07:
        return base
    mid = 2 * ends[0] * ends[1] / sum(ends) if sum(ends) > 0 else 0.0
    return min(max(base, default), max(min(base, default), current, min(hi, max(lo, mid))))


def calibrated_ranges_predict(q, history):
    base = q["predictions"][calibrated_ranges_d_SEED]
    i, h = (q["event_id"], q["horizon"])
    quotes = {n: {} for n in calibrated_ranges_METHODS}
    note = {}
    new = {}
    is_old = q["role"] == "1000"
    for t, b in base.items():
        current = q["current"][t]
        default = q["references"]["default"][t]
        other = [b] + [x[t] for x in q["references"].values() if t in x]
        pool = q["source_rows"][t]
        tied = calibrated_ranges_select([x for x in pool if abs(x["B"] - x["D"]) <= 1e-07])
        usable = calibrated_ranges_select(pool)
        rate = lambda x: (x["final"] - x["C"]) / (x["B"] - x["C"])
        vals = [rate(x) for x in tied]
        raw = calibrated_ranges_interval(vals)
        uncert = []
        for x in tied:
            prev = history.get((x["id"], h, x["source_tier"]))
            if not prev:
                continue
            if not (prev["origin"] == x["origin"] and prev["at"] == x["at"] < x["available"] <= q["issue"]):
                raise ValueError("研究模型的历史、时间或榜序校验未通过")
            a, z = prev["raw"]
            g = rate(x)
            uncert.append(
                {
                    "id": x["id"],
                    "origin": prev["origin"],
                    "prior_band": [a, z],
                    "realized": g,
                    "miss": max(0.0, a - g, g - z),
                }
            )
        wide = None
        if raw and len(uncert) >= 3:
            margin = max((x["miss"] for x in uncert))
            wide = [max(0.0, raw[0] - margin), raw[1] + margin]
        med = [median(vals)] * 2 if raw else None
        full = [min(vals), max(vals)] if raw else None
        unrestricted = calibrated_ranges_interval([rate(x) for x in usable])
        bands = {
            "settled_equal_price_interval": raw,
            calibrated_ranges_CAL: wide,
            calibrated_ranges_POINT: med,
            "entire_range_of_equal_quotes": full,
            calibrated_ranges_ANY: unrestricted,
            calibrated_ranges_BASE_ONLY: raw,
        }
        prices = {
            n: calibrated_ranges_choose(
                b, current, default, [b] if n == calibrated_ranges_BASE_ONLY else other, band
            )
            for n, band in bands.items()
        }
        for n, active in (
            (calibrated_ranges_OLD, is_old),
            (calibrated_ranges_NEW, not is_old),
            (calibrated_ranges_VOICE, t == q["role"]),
            (calibrated_ranges_OUTER, t in ("500", "2000")),
        ):
            prices[n] = prices["settled_equal_price_interval"] if active else b
        for n in calibrated_ranges_METHODS:
            quotes[n][t] = prices[n]
        note[t] = {
            "tied": [x["id"] for x in tied],
            "all": [x["id"] for x in usable],
            "raw": raw,
            "calibrated": wide,
            "settled": uncert,
            "targets": prices,
            "source_tier": tied_receipt_input_source_tier(q, t),
        }
        if is_old and q["archived"] and raw:
            new[i, h, t] = {"origin": q["input_sha256"], "at": q["issue"], "raw": raw}
    ranks = sorted(base, key=int)
    veto = []
    for n, board in quotes.items():
        if any((board[a] < board[b] for a, b in zip(ranks, ranks[1:]))):
            veto.append(n)
            quotes[n] = base.copy()
    history.update(new)
    return (quotes, {"tiers": note, "rank_veto": veto})


def paired_voice_model_points(q):
    data = []
    for x in q["candidates"]:
        z = x["receipts"]
        c, b, f, y, _ = z["1000"]
        if not x["nominated"] or abs(x["duration_difference"]) > 1441 * 60000 or abs(b - f) <= 1e-07:
            continue
        synth = [sqrt(z["500"][j] * z["2000"][j]) for j in range(4)]
        sc, sb, sf, sy = synth
        data.append(
            {
                "id": x["id"],
                "u": log((f - c) / (b - c)),
                "b": (y - c) / (b - c),
                "d": (y - c) / (f - c),
                "sb": (sy - sc) / (sb - sc),
                "sd": (sy - sc) / (sf - sc),
            }
        )
    return data


def paired_voice_model_join(a, b):
    low = max(a[0], b[0])
    high = min(a[1], b[1])
    return [low, high] if low <= high else None


def paired_voice_model_between(data, u, gain="b"):
    left = [x for x in data if x["u"] <= u]
    right = [x for x in data if x["u"] >= u]
    if not left or not right:
        return None
    a = max((x["u"] for x in left))
    b = min((x["u"] for x in right))
    low = [log(x[gain]) for x in left if x["u"] == a]
    high = [log(x[gain]) for x in right if x["u"] == b]
    if a == b:
        return [exp(min(low)), exp(max(low))]
    t = (u - a) / (b - a)
    return [exp((1 - t) * min(low) + t * min(high)), exp((1 - t) * max(low) + t * max(high))]


def paired_voice_model_forecast(q):
    baseline = q["predictions"]["entire_range_of_equal_quotes"]
    boards = {n: baseline.copy() for n in paired_voice_model_METHODS}
    if q["role"] != "1500":
        return (boards, {"ids": [], "bands": {}, "veto": []})
    s = paired_voice_model_points(q)
    b = q["predictions"][paired_voice_model_d_SEED]["1500"]
    c = q["current"]["1500"]
    f = q["references"]["default"]["1500"]
    bands = {n: None for n in paired_voice_model_METHODS}
    u = log((f - c) / (b - c)) if min(b, f) > c else None
    deletions = []
    if len(s) >= 3 and u is not None:

        def bounds(key, anchor):
            votes = [c + x[key] * (anchor - c) for x in s]
            return [min(votes), max(votes)]

        a = bounds("b", b)
        z = bounds("d", f)
        bands.update(
            {
                "use_only_old_r163_residual": a,
                paired_voice_model_DEFAULT: z,
                paired_voice_model_PAIR: paired_voice_model_join(a, z),
                "union_of_both_anchor_ranges": [min(a[0], z[0]), max(a[1], z[1])],
                paired_voice_model_SYN: paired_voice_model_join(bounds("sb", b), bounds("sd", f)),
            }
        )
        fit = paired_voice_model_between(s, u)
        if fit:

            def score(bounds):
                return [c + (b - c) * x for x in bounds]

            bands[paired_voice_model_LOCAL] = score(fit)
            bands[paired_voice_model_LSYN] = score(paired_voice_model_between(s, u, "sb"))
            deletions = [paired_voice_model_between(s[:j] + s[j + 1 :], u) for j in range(len(s))]
            if all((x is not None for x in deletions)):
                bands[paired_voice_model_ROBUST] = score(
                    [min((x[0] for x in [fit, *deletions])), max((x[1] for x in [fit, *deletions]))]
                )
    refs = [b] + [z["1500"] for z in q["references"].values() if "1500" in z]
    veto = []
    for n, band in bands.items():
        if band is None:
            continue
        frac = [(x - c) / (b - c) for x in band]
        price = calibrated_ranges_choose(b, c, f, refs, frac)
        board = boards[n]
        board["1500"] = price
        order = sorted(board, key=int)
        if any((board[t] < board[v] for t, v in zip(order, order[1:]))):
            veto.append(n)
            boards[n] = baseline.copy()
    return (boards, {"ids": [x["id"] for x in s], "u": u, "bands": bands, "veto": veto, "deletions": deletions})


# 根据历史时长和同场的早一笔预测计算 TIME、FULL 与 PAIR。
def duration(record, index, store, prior=None):
    if record["status"] != "raw_endpoints_ready":
        return {"key": record["key"], "status": "partial_refusal", "missing": "outside_only当前四端点域"}
    q = record["head"] | {
        "members": record["members"],
        "era": "voice500_1500" if record["head"]["role"] == "1500" else "voice1000",
    }
    if q["role"] != "1500":
        return {
            "key": q["key"],
            "status": "partial_refusal",
            "missing": "旧制TIME两外档对照及前次外档状态未重生",
        }
    bank = Bank(index)
    bank.catalog.bind(q)
    signatures, offers, closed = store.earlier(q, bank)
    controls = {
        "outside_only": record["physical"],
        "paired_reward_premium": record["paired_quotes"]["paired_reward_premium"],
        "zero_extra_premium": record["paired_quotes"]["zero_extra_premium"],
    }
    space_history = []
    for i, past in offers.items():
        if past["role"] != "1500" or not spacing_data_usable(past["current"]):
            continue
        previous = {
            "id": i,
            "h": past["horizon"],
            "origin": past["input_sha256"],
            "at": past["issue"],
            "end": past["end"],
            "game": past["type"],
            "current": {t: past["current"][t] for t in ("500", "1000", "1500")},
        }
        row = spacing_data_released_prior(bank.catalog, q, previous)
        if row:
            space_history.append(row)
    s160 = agree_predict(q | {"controls": controls, "history": space_history})[0]
    base = s160[duration_bridge_agree_B]
    offer = duration_bridge_make_offer(q, record)
    real = controls["paired_reward_premium"]["1500"]
    zero = controls["zero_extra_premium"]["1500"]
    nodes = []
    history = []
    if offer and offer["range"][1] - offer["range"][0] > 1e-07 and (abs(real - zero) > 1e-07):
        nodes = donor_issue_curve(offer, True)
        for i, past in offers.items():
            old_offer = past["offer"]
            receipt = closed.get(i)
            if (
                i == q["event_id"]
                or past["kind"] == "public"
                or past["role"] != "1500"
                or (not old_offer)
                or (not receipt)
                or (old_offer["era"] != q["era"])
                or (old_offer["range"][1] - old_offer["range"][0] <= 1e-07)
            ):
                continue
            rr, zz = joint_voice_deposit(past)
            if abs(rr - zz) <= 1e-07:
                continue
            y = receipt["final"]
            pos = donor_issue_position(donor_issue_curve(old_offer, True), y)
            if pos is None:
                continue
            history.append({"id": i, "game": receipt["game"], "pct": pos, "fraction": (y - zz) / (rr - zz)})
    joined = q | {
        "controls": {duration_bridge_joint_BASE_MODE: base},
        "real": real,
        "zero": zero,
        "nodes": nodes,
        "history": history,
    }
    seed_models, seed_note = joint_voice_predict(joined, prior)
    seed = seed_models[duration_bridge_joint_TIME]
    source_rows = {}
    candidates = []
    for t in q["current"]:
        tier = tied_receipt_input_source_tier(q, t)
        parts = []
        for i in q["old_ids"] if tier else []:
            previous = signatures.get(i)
            if not previous:
                continue
            meta = bank.catalog.records[i]
            label = bank.catalog.event(i)["tiers"].get(tier, {}).get("label")
            C = previous["current"].get(tier)
            B = previous["predictions"][duration_bridge_pair_d_SEED].get(tier)
            D = previous["references"]["default"].get(tier)
            if not label or label["quality"] != "post_end_final" or label["time"] < meta["end_at"]:
                continue
            known = max(meta["available_at"], label["time"], label.get("available_at", label["time"]))
            if known > q["issue"] or C is None or B is None or (B <= C) or (label["ep"] < C):
                continue
            parts.append(
                {
                    "id": i,
                    "at": previous["issue"],
                    "origin": previous["input_sha256"],
                    "object": meta["object_sha256"],
                    "available": known,
                    "duration_difference": abs(meta["end_at"] - meta["start_at"] - q["end"] + q["start"]),
                    "final": label["ep"],
                    "source_tier": tier,
                    "C": C,
                    "B": B,
                    "D": D,
                }
            )
        source_rows[t] = parts
    full_models, full_note = calibrated_ranges_predict(
        q | {"predictions": {duration_bridge_equal_d_SEED: seed}, "source_rows": source_rows}, {}
    )
    for i, previous in signatures.items():
        if i == 288:
            continue
        meta = bank.catalog.records[i]
        receipts = {}
        for t in ("500", "1000", "2000"):
            label = bank.catalog.event(i)["tiers"].get(t, {}).get("label")
            C = previous["current"].get(t)
            B = previous["predictions"][duration_bridge_pair_d_SEED].get(t)
            D = previous["references"]["default"].get(t)
            if (
                not label
                or label["quality"] != "post_end_final"
                or label["time"] < meta["end_at"]
                or (C is None)
                or (min(B, D, label["ep"]) <= C)
                or (C <= 0)
            ):
                break
            known = max(meta["available_at"], label["time"], label.get("available_at", label["time"]))
            if known > q["issue"]:
                break
            receipts[t] = [C, B, D, label["ep"], known]
        if len(receipts) == 3:
            candidates.append(
                {
                    "id": i,
                    "nominated": i in q["old_ids"],
                    "object": meta["object_sha256"],
                    "origin": previous["input_sha256"],
                    "at": previous["issue"],
                    "receipts": receipts,
                    "duration_difference": meta["end_at"] - meta["start_at"] - q["end"] + q["start"],
                }
            )
    full = full_models["entire_range_of_equal_quotes"]
    predictions = {duration_bridge_pair_d_SEED: seed, "entire_range_of_equal_quotes": full}
    pair_models, pair_note = paired_voice_model_forecast(
        q | {"predictions": predictions, "candidates": candidates}
    )
    result = pair_models[duration_bridge_pair_PAIR]
    return {
        "key": q["key"],
        "issue": q["issue"],
        "input_sha256": q["input_sha256"],
        "status": "pair_ready",
        "TIME": seed,
        "JOINT": seed_models[duration_bridge_joint_JOINT],
        "seed_base": base,
        "seed_note": seed_note,
        "seed_nodes": nodes,
        "seed_history": history,
        "current_offer": offer,
        "full": full,
        "full_note": full_note,
        "pair": result,
        "pair_note": pair_note,
        "old_candidates": candidates,
        "source_rows": source_rows,
        "space_history": space_history,
        "paired_quotes": record["paired_quotes"],
        "archive_control_limit": "归档observer边界尚待原生复现，仅作逐价数值复核；公开输入原本无observer"
        if q.get("archived")
        else None,
        "old_prior_signature_boundary": "此阶段显式使用早场原封TIME及供体报价状态，当前目标研究价未读；赛后回放不计真实当年现签",
        "full_r203_issued": False,
    }


def replay_outer_quote_input_packet(q):
    return {
        "physical": q["physical"],
        "ordinary_link": q["ordinary_link"],
        "membership": q["membership"],
        "current": q["current"],
        "references": q["references"],
        "base": q["predictions"][replay_outer_quote_d_BASEBOARD],
    }


def inspect_which_existing_reference_a_physical_revision_reaches_boundary(base, target, values):
    delta = target - base
    if abs(delta) <= 1e-07:
        return []
    sign = 1 if delta > 0 else -1
    steps = sorted(set(values), key=lambda x: abs(x - base))
    return [x for x in steps if sign * (x - base) > 1e-07 and sign * (x - target) <= 1e-07]


def inspect_which_existing_reference_a_physical_revision_reaches_measured(q, base, direct, raw):
    voice = q["role"]
    refs = q["references"]
    vals = [b[voice] for b in refs.values()]
    separate = max(vals) - min(vals) > 1e-07
    extension = (
        direct > base[voice] + 1e-07
        and base[voice] > max(vals) + 1e-07
        or (direct < base[voice] - 1e-07 and base[voice] < min(vals) - 1e-07)
    )
    physical = {}
    adjacent = {}
    for tier, value in raw.items():
        if tier == "1500" or abs(value - base[tier]) <= 1e-07:
            continue
        prices = [b[tier] for b in refs.values()]
        reached = inspect_which_existing_reference_a_physical_revision_reaches_boundary(
            base[tier], value, prices
        )
        if max(prices) - min(prices) <= 1e-07 or not reached:
            continue
        physical[tier] = reached
        if tier == voice or base[tier] <= q["current"][tier]:
            continue
        gain = (reached[0] - q["current"][tier]) / (base[tier] - q["current"][tier])
        adjusted = q["current"][voice] + (base[voice] - q["current"][voice]) * gain
        adjacent[tier] = {
            "aim": adjusted,
            "crossed": inspect_which_existing_reference_a_physical_revision_reaches_boundary(
                base[voice], adjusted, vals
            ),
        }
    common = (
        set.intersection(*(set(v["crossed"]) for v in adjacent.values())) if adjacent and separate else set()
    )
    return {
        "voice_direct": direct,
        "disagree": separate,
        "extension": extension,
        "physical": physical,
        "map_to_voice": adjacent,
        "ordinary_boundaries": sorted(common, key=lambda x: abs(x - base[voice])),
    }


def rank_error_policy_safe_bounds(segment, refs, band):
    if band is None:
        return None
    lo, hi = segment
    for y in band:
        if y is None:
            lo = max(lo, *refs)
            continue
        radius = min((abs(y - v) for v in refs))
        lo = max(lo, y - radius)
        hi = min(hi, y + radius)
    return [lo, hi] if lo <= hi + 1e-07 else None


def rank_error_policy_quote(incumbent, physical, refs, band):
    safe = rank_error_policy_safe_bounds(physical, refs, band)
    if safe is None:
        return incumbent
    target = max(incumbent, band[0])
    if band[1] is not None:
        target = min(target, band[1])
    return min(physical[1], max(physical[0], min(safe[1], max(safe[0], target))))


def physical_rule_price(q, cells, spec):
    kind, scenario, term = spec
    base = q["predictions"][physical_rule_d_BOARD]
    keys = sorted(base, key=int)
    wishes = base.copy()
    for pos, t in enumerate(keys):
        data = [z for z in cells if z["target"] == t]
        if kind == "prefer":
            use = "length" if any((z["kind"] == "length" for z in data)) else "near"
            data = [z for z in data if z["kind"] == use]
        elif kind != "all":
            data = [z for z in data if z["kind"] == kind]
        if not data:
            continue
        cols = (0, 1) if scenario == "both" else (0,) if scenario == "research" else (1,)
        ranges = [z["ranges"][term][j] for z in data for j in cols]
        band = [min((a for a, b in ranges)), max((b for a, b in ranges))]
        floor = max(q["current"][t], base[keys[pos + 1]] if pos + 1 < len(keys) else q["current"][t])
        ceil = base[keys[pos - 1]] if pos else inf
        refs = [base[t], *(v[t] for v in q["references"].values())]
        wishes[t] = rank_error_policy_quote(base[t], [floor, ceil], refs, band)
    scale = 1.0
    for a, b in pairwise(keys):
        if wishes[a] < wishes[b]:
            shrink = (base[a] - base[b]) / (wishes[b] - base[b] - (wishes[a] - base[a]))
            scale = min(scale, shrink)
    if scale == 1:
        return wishes
    from math import nextafter

    scale = max(0.0, nextafter(scale, 0.0))
    out = {t: v + scale * (wishes[t] - v) for t, v in base.items()}
    for a, b in pairwise(keys):
        if out[b] > out[a] and out[b] - out[a] < 1e-07:
            out[b] = out[a]
    return out


def tsukushi_consecutive_actual_ticks_model_project(q, bands):
    base = q["predictions"][tsukushi_consecutive_actual_ticks_model_inp_BOARD]
    cells = [{"target": t, "kind": "length", "ranges": {"observed": [v, v]}} for t, v in bands.items()]
    return physical_rule_price(
        q | {"predictions": {tsukushi_consecutive_actual_ticks_model_inp_GEOMETRY: base}},
        cells,
        ("all", "both", "observed"),
    )


def reference_action_rule_proposals(q, source, stable=None, names=reference_action_rule_METHODS):
    base = source["base"]
    role = q["role"]
    voice = source["direct"][role] if role == "1500" else base[role]
    sources = {"auto": source["auto"], "full": source["full"]}
    if stable is not None:
        sources["stable"] = stable
    measured = {
        n: inspect_which_existing_reference_a_physical_revision_reaches_measured(q, base, voice, price)
        for n, price in sources.items()
    }
    by_ref = q["references"]
    vals = [z[role] for z in by_ref.values()]
    evidence = {}
    boards = {}
    for n in names:
        sign, driver, indirect, distance, era = reference_action_rule_SPECS[n]
        index = 0 if distance == "near" else -1
        desired = base.copy()
        numeric = {}
        implied = {}
        common = []
        ordinary = None
        use = era == "all" or (role == "1500") == (era == "new")
        choice = measured["auto"]
        direct = (
            use
            and role == "1500"
            and (abs(voice - base[role]) > 1e-07)
            and (
                sign == "every"
                or (sign == "different" and choice["disagree"])
                or (sign == "extends" and choice["extension"])
            )
        )
        if use:
            for t, px in base.items():
                if t == "1500" or driver == "none":
                    continue
                if driver == "raw":
                    if abs(source["auto"][t] - px) > 1e-07:
                        numeric[t] = source["auto"][t]
                    continue
                drivers = ("auto", "full") if driver in ("either", "both") else (driver,)
                paths = [set(measured[s]["physical"].get(t, [])) for s in drivers]
                if driver == "both" and (not all(paths)):
                    continue
                active = [path for path in paths if path]
                if active:
                    crossed = sorted(set.intersection(*active), key=lambda z: abs(z - px))
                    if crossed:
                        numeric[t] = crossed[index]
            desired.update(numeric)
            if direct:
                desired[role] = voice
            elif role not in numeric and indirect != "none" and numeric and (max(vals) - min(vals) > 1e-07):
                same = set(by_ref)
                sets = []
                for t, x in numeric.items():
                    denom = base[t] - q["current"][t]
                    if denom <= 0:
                        sets.append(set())
                        same.clear()
                        continue
                    implied[t] = q["current"][role] + (base[role] - q["current"][role]) * (
                        (x - q["current"][t]) / denom
                    )
                    sets.append(
                        set(
                            inspect_which_existing_reference_a_physical_revision_reaches_boundary(
                                base[role], implied[t], vals
                            )
                        )
                    )
                    same.intersection_update((ref for ref, b in by_ref.items() if abs(b[t] - x) <= 1e-07))
                if indirect == "gain":
                    common = sorted(set.intersection(*sets), key=lambda z: abs(z - base[role]))
                elif same:
                    same_values = {by_ref[ref][role] for ref in same}
                    if len(same_values) == 1:
                        common = list(same_values)
                if common and abs(common[index] - base[role]) > 1e-07:
                    ordinary = desired[role] = common[index]
        points = {t: [v, v] for t, v in desired.items() if abs(v - base[t]) > 1e-07}
        board = tsukushi_consecutive_actual_ticks_model_project(
            q | {"predictions": {reference_action_rule_d_BOARD: base}}, points
        )
        evidence[n] = {
            "direct": direct,
            "numeric": numeric,
            "gain_aim": implied,
            "common": common,
            "indirect": ordinary,
            "desired": points,
        }
        boards[n] = board
    return (boards, evidence)


def step(core, packet):
    bindings = [digest(packet[k]) for k in ("physical", "membership", "ordinary_link")]
    minimal = replay_outer_quote_input_packet(
        packet | {"predictions": {final_pipeline_coredata_i_GEOMETRY: packet["research"]}}
    )
    outer = deepcopy(core.outer)
    base = outer.step(minimal, digest(minimal), bindings)
    bindings.append(
        digest(
            {
                "origin": packet["input_sha256"],
                "source": packet["physical"]["panel"],
                "prefixes": {t: digest(rows) for t, rows in packet["prefix_rows"].items()},
                "base": base,
                "research": packet["research"],
                "references": packet["references"],
            }
        )
    )
    src = core.step(packet, digest(packet), bindings)
    boards, why = reference_action_rule_proposals(packet, src, names=(final_pipeline_action_M,))
    return (boards[final_pipeline_action_M], src, why, bindings)


def flow_data_rows(points):
    vals = sorted(
        (
            (int(x["time"]), float(x["ep"]), int(x.get("available_at", x["time"])))
            for x in points
            if not x.get("isFinal") and x["ep"] > 0
        )
    )
    return vals


def canonical(points, at):
    return [row for row in flow_data_rows(points) if max(row[0], row[2]) <= at]


def final_pipeline_observation(rows, owner, issue, current):
    pts = []
    at = issue
    for _ in range(2):
        valid = [z for z in rows if max(z[0], z[2]) <= at and z[0] >= at - 5400000]
        if not valid:
            break
        chosen = max(valid)
        pts.append(chosen)
        at = chosen[0] - 86400000
    if len(pts) != 2 or pts[0][1] != current or (not pts[0][1] > pts[1][1] > 0):
        pts = []
    return {"provider": owner, "prefix": digest(rows), "rows": pts}


# 仅将当时已经结算且可见的旧场加入历史，不能读取本场结果。
def final_packet(rec, vc, ordinary_sig, core, cat, seen, done):
    q = rec["head"]
    req = rec["request"]
    rows = {t: canonical(z, q["issue"]) for t, z in req["histories"].items()}
    obs = {
        t: final_pipeline_observation(rows[t], req["providers"][t], q["issue"], q["current"][t]) for t in rows
    }
    source = req["source_receipt"].get("panel_sha256", req["source_receipt"].get("prediction_lock_sha256"))
    proof = None
    if not q.get("archived"):
        source = req["source_receipt"]["prediction_lock_sha256"]
        proof = {"external_input_sha256": q["input_sha256"], "source_lock_sha256": source}
    closed = []
    for i in sorted(seen - {q["event_id"], 288}):
        meta = cat.records[i]
        if max(meta["end_at"], meta["available_at"]) > q["issue"] or meta["end_at"] >= q["issue"]:
            continue
        for t in ("500", "1000", "2000"):
            if (i, t) in done:
                continue
            lab = cat.event(i)["tiers"].get(t, {}).get("label")
            if not lab or lab["quality"] != "post_end_final" or lab["time"] < meta["end_at"]:
                continue
            known = max(meta["available_at"], lab["time"], lab.get("available_at", lab["time"]))
            if known > q["issue"]:
                continue
            closed.append(
                {
                    "id": i,
                    "tier": t,
                    "end": meta["end_at"],
                    "known": known,
                    "object": meta["object_sha256"],
                    "ep": lab["ep"],
                }
            )
            done.add((i, t))
    ev = {
        "key": rec["key"],
        "id": q["event_id"],
        "at": q["issue"],
        "start": q["start"],
        "end": q["end"],
        "h": q["horizon"],
        "mode": q["type"],
        "role": q["role"],
        "origin": q["input_sha256"],
        "archived": bool(q.get("archived")),
        "current": {t: q["current"][t] for t in ("500", "1000", "2000")},
        "prices": [{t: b[t] for t in ("500", "1000", "2000")} for b in (vc, q["references"]["default"])],
        "observations": {t: obs[t] for t in ("500", "1000", "2000")},
        "panel": source,
        "public_proof": proof,
        "closed": closed,
        "previous": core.outer.tip,
    }
    mem = {
        "key": rec["key"],
        "id": q["event_id"],
        "h": q["horizon"],
        "at": q["issue"],
        "origin": q["input_sha256"],
        "physical": digest(ev),
        "source": source,
        "history_ids": q["history_ids"],
    }
    link = {
        "key": rec["key"],
        "at": q["issue"],
        "origin": q["input_sha256"],
        "physical": digest(ev),
        "membership": digest(mem),
        "original_ordinary_packet": ordinary_sig,
        "observations": obs["1500"],
    }
    return {
        "key": rec["key"],
        "issue": q["issue"],
        "input_sha256": q["input_sha256"],
        "role": q["role"],
        "current": q["current"],
        "references": q["references"],
        "physical": ev,
        "ordinary_link": link,
        "membership": mem,
        "prefix_rows": rows,
        "research": vc,
    }


# 分开记录删一对原生预测的影响和榜序投影带来的变化。
def native_now(z, q):
    u = {}
    for deletion in z["deletions"]:
        i = deletion["removed_id"]
        if i == 288:
            continue
        for t, total in deletion["delta"].items():
            pre = deletion["delta_pre"][t]
            if max(abs(total), abs(pre), abs(total - pre)) > 1e-07:
                u.setdefault(t, {})[i] = (total, pre, total - pre)
    return {
        "origin": q["input_sha256"],
        "issue": q["issue"],
        "role": q["role"],
        "default": z["baseline"]["terminal"],
        "u": u,
    }


def patients(q, stock, cat):
    out = []
    minutes = (q["end"] - q["start"] + 30000) // 60000
    for (i, h), past in sorted(stock.items()):
        if i not in q["history_ids"] or i in (q["event_id"], 288) or h != q["horizon"]:
            continue
        meta = cat.records[i]
        if not past["issue"] < meta["end_at"] < q["issue"] or meta["available_at"] > q["issue"]:
            continue
        if abs(past["end"] - past["issue"] - (q["end"] - q["issue"])) > 5400000:
            continue
        length = (past["end"] - past["start"] + 30000) // 60000
        if abs(length - minutes) > 1440:
            continue
        role = past["role"]
        truth = {}
        known = []
        event = cat.event(i)
        for t in ("500", role, "2000"):
            label = event["tiers"].get(t, {}).get("label")
            if not label or label["quality"] != "post_end_final" or label["time"] < past["end"]:
                break
            at = max(meta["available_at"], label["time"], label.get("available_at", label["time"]))
            row = [past["current"][t], past["anchor"][t], past["refs"]["default"][t], label["ep"]]
            if at > q["issue"] or min(row[1:]) <= row[0]:
                break
            truth[t] = label["ep"]
            known.append(at)
        if len(truth) != 3:
            continue
        if role == "1500":
            t = "1000"
            label = event["tiers"].get(t, {}).get("label")
            if not label or label["quality"] != "post_end_final" or label["time"] < past["end"]:
                continue
            at = max(meta["available_at"], label["time"], label.get("available_at", label["time"]))
            vals = [past["current"][t], past["anchor"][t], past["refs"]["default"][t], label["ep"]]
            if at > q["issue"] or min(vals[1:]) <= vals[0]:
                continue
            truth[t] = label["ep"]
            known.append(at)
        out.append(
            {
                "id": i,
                "role": role,
                "mode": meta["event_type"],
                "minutes": length,
                "origin": past["origin"],
                "sha": meta["object_sha256"],
                "issue": past["issue"],
                "end": past["end"],
                "known": max(known),
                "truth": truth,
            }
        )
    return out


def ordinary_stream_digest(value):
    return sha256(
        dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def ordinary_stream_need(ok, message):
    if not ok:
        raise ValueError(message)


def single_origin_quote_digest_ok(s):
    return isinstance(s, str) and len(s) == 64 and all((c in "0123456789abcdef" for c in s))


def ordinary_stream_check_release(z, at, current):
    ordinary_stream_need(
        set(z) == {"id", "role", "mode", "start", "end", "object", "stored", "printed", "published", "ep"},
        "结算含未登记栏位",
    )
    ordinary_stream_need(
        z["role"] in ("1000", "1500")
        and single_origin_quote_digest_ok(z["object"])
        and isfinite(z["ep"])
        and (z["ep"] > 0),
        "结算档位、积分或摘要无效",
    )
    ordinary_stream_need(
        z["id"] != current
        and z["start"] < z["end"] < at
        and (z["printed"] >= z["end"])
        and (max(z["printed"], z["published"], z["stored"]) <= at),
        "不是当时已经公布的早场结算",
    )


def ordinary_stream_frame(h, prefix):
    if h["role"] != "1500":
        ordinary_stream_need(not prefix, "旧场不应含新制双档")
        return None
    ordinary_stream_need(set(prefix) == {"1000", "1500"}, "双档记录不全")
    out = {"end": h["end"], "source": prefix["1000"]["provider"], "prefixes": [], "now": [], "early": []}
    for t in ("1000", "1500"):
        z = prefix[t]
        seq = z["rows"]
        ordinary_stream_need(
            z["sha"] == ordinary_stream_digest(seq) and seq == sorted(seq), "原始报点摘要或顺序不符"
        )
        ordinary_stream_need(
            all((len(a) == 3 and max(a[0], a[2]) <= h["issue"] and isfinite(a[1]) and (a[1] > 0) for a in seq)),
            "当前前缀含尚不可见或无效报点",
        )
        out["prefixes"].append(z["sha"])
    if not out["source"] or prefix["1500"]["provider"] != out["source"]:
        return None
    for t in ("1000", "1500"):
        at = h["issue"]
        for key in ("now", "early"):
            valid = [a for a in prefix[t]["rows"] if max(a[0], a[2]) <= at and a[0] >= at - 5400000]
            if not valid:
                return None
            point = max(valid)
            out[key].append(point)
            at = point[0] - 86400000
        if out["now"][-1][1] != h["current"][t] or not out["now"][-1][1] > out["early"][-1][1] > 0:
            return None
    if any((abs(out[k][0][0] - out[k][1][0]) > 15000 for k in ("now", "early"))):
        return None
    return out


def ordinary_stream_envelope(h, fr, closed, prior_prices):
    roster = []
    if h["role"] == "1500":
        for i, z in sorted(closed.items()):
            past = prior_prices.get((i, h["h"]))
            if not past or i == 288:
                continue
            if abs(h["end"] - h["issue"] - (z["end"] - past["at"])) > 5400000:
                continue
            ordinary_stream_need(
                (past["role"], past["mode"], past["start"], past["end"])
                == (z["role"], z["mode"], z["start"], z["end"]),
                "历史原签和结算身份不一致",
            )
            ordinary = [*past["ordinary"], z["ep"]]
            if min(ordinary[1:]) <= ordinary[0]:
                continue
            row = {
                "id": i,
                "role": z["role"],
                "mode": z["mode"],
                "minutes": (z["end"] - z["start"] + 30000) // 60000,
                "end": z["end"],
                "issue": past["at"],
                "origin": past["origin"],
                "sha": z["object"],
                "known": max(z["printed"], z["published"], z["stored"]),
                "ordinary": ordinary,
            }
            if z["role"] == "1500":
                a = past["physical"]
                if min(a[1:]) <= a[0]:
                    continue
                row.update(physical_quote=a, frame=past["frame"])
            roster.append(row)
    data = {
        k: h[k]
        for k in (
            "id",
            "issue",
            "start",
            "end",
            "h",
            "origin",
            "mode",
            "role",
            "current",
            "base",
            "seed",
            "refs",
        )
    }
    return {"schema": "tsukushi-single-ordinary-1", **data, "frame": fr, "prior": roster}


def single_origin_quote_require(ok, message):
    if not ok:
        raise ValueError(message)


def single_origin_quote_checked_frame(frame, end, at, hcur, vcur):
    if frame is None:
        return
    single_origin_quote_require(
        set(frame) == {"source", "end", "prefixes", "early", "now"} and frame["end"] == end,
        "同源帧终点或字段不符",
    )
    single_origin_quote_require(
        isinstance(frame["source"], str)
        and bool(frame["source"].strip())
        and (len(frame["prefixes"]) == 2)
        and all((single_origin_quote_digest_ok(v) for v in frame["prefixes"])),
        "同源帧缺来源或前缀",
    )
    early = frame["early"]
    now = frame["now"]
    single_origin_quote_require(
        len(early) == len(now) == 2 and all((len(pt) == 3 for pair in (early, now) for pt in pair)),
        "报点格式无效",
    )
    for a, b, cur in zip(early, now, (hcur, vcur), strict=True):
        single_origin_quote_require(
            b[1] == cur and isfinite(cur) and (b[1] > a[1] > 0), "当前分数或双日增长无效"
        )
        single_origin_quote_require(max(b[0], b[2]) <= at and 0 <= at - b[0] <= 5400000, "起报后或陈旧的当前点")
        cut = b[0] - 86400000
        single_origin_quote_require(
            max(a[0], a[2]) <= cut and 0 <= cut - a[0] <= 5400000, "上一日截点尚不可得或陈旧"
        )
    single_origin_quote_require(
        all((abs(arr[0][0] - arr[1][0]) <= 15000 for arr in (early, now))), "两档截点时间不齐"
    )


def single_origin_quote_validate(q, identity):
    single_origin_quote_require(
        q["schema"] == "tsukushi-single-ordinary-1"
        and set(q)
        == {
            "schema",
            "id",
            "issue",
            "start",
            "end",
            "h",
            "origin",
            "mode",
            "role",
            "current",
            "base",
            "seed",
            "refs",
            "frame",
            "prior",
        },
        "起报信封字段不符",
    )
    single_origin_quote_require(
        (q["id"], q["issue"], q["origin"]) == identity and single_origin_quote_digest_ok(q["origin"]),
        "活动、实际时刻或原输入指纹不符",
    )
    single_origin_quote_require(
        q["start"] <= q["issue"] < q["end"] and q["h"] in (24, 48, 72) and (q["role"] in ("1000", "1500")),
        "目标时点或档位无效",
    )
    tiers = sorted(q["current"], key=int)
    for table in [q["base"], *q["refs"].values()]:
        single_origin_quote_require(
            set(table) == set(tiers) and all((isfinite(table[t]) and table[t] >= 0 for t in tiers)),
            "当前参考价格无效",
        )
    single_origin_quote_require(
        "default" in q["refs"]
        and all((isfinite(q["current"][t]) and q["base"][t] >= q["current"][t] >= 0 for t in tiers)),
        "底报低于实报",
    )
    single_origin_quote_require(
        all((q["base"][a] >= q["base"][b] for a, b in zip(tiers, tiers[1:]))), "底报名次倒序"
    )
    if q["role"] == "1500":
        single_origin_quote_require(
            all((t in tiers for t in ("1000", "1500", "2000"))) and isfinite(q["seed"]), "缺本期锚"
        )
        single_origin_quote_checked_frame(
            q["frame"], q["end"], q["issue"], q["current"]["1000"], q["current"]["1500"]
        )
    else:
        single_origin_quote_require(
            q["frame"] is None and (not q["prior"]) and (q["seed"] is None), "旧制起报含新制末层载荷"
        )
    ids = set()
    for z in q["prior"]:
        common = {"id", "role", "mode", "minutes", "end", "issue", "known", "origin", "sha", "ordinary"}
        expected = common if z["role"] == "1000" else common | {"physical_quote", "frame"}
        single_origin_quote_require(set(z) == expected and z["role"] in ("1000", "1500"), "历史收据字段不符")
        single_origin_quote_require(
            z["id"] not in ids
            and z["id"] not in (288, q["id"])
            and single_origin_quote_digest_ok(z["origin"])
            and single_origin_quote_digest_ok(z["sha"]),
            "供体重复、本期混入或来源指纹无效",
        )
        ids.add(z["id"])
        single_origin_quote_require(
            z["issue"] < z["end"] <= z["known"] <= q["issue"] and z["end"] < q["issue"] and (z["minutes"] > 0),
            "历史收官未在本期可见",
        )
        single_origin_quote_require(
            abs(z["end"] - z["issue"] - (q["end"] - q["issue"])) <= 5400000, "历史实际时距不符"
        )
        v = z["ordinary"]
        single_origin_quote_require(
            len(v) == 4 and all((isfinite(x) for x in v)) and (min(v[1:]) > v[0] >= 0), "历史普通价或增量无效"
        )
        if z["role"] == "1500":
            u = z["physical_quote"]
            single_origin_quote_require(
                len(u) == 3 and all((isfinite(x) for x in u)) and (min(u[1:]) > u[0] >= 0), "历史新物理签价无效"
            )
            single_origin_quote_checked_frame(z["frame"], z["end"], z["issue"], u[0], v[0])


def single_origin_quote_select(q):
    x = (q["end"] - q["start"] + 30000) // 60000
    cells = defaultdict(list)
    groups = defaultdict(lambda: defaultdict(set))
    peers = []
    for z in q["prior"]:
        role, mode, n = (z["role"], z["mode"], z["minutes"])
        cells[role, mode, n].append(z)
        groups[mode][role].add(n)
        if role != "1500" or abs(n - x) > 1440 or (not z["frame"]):
            continue
        fr = z["frame"]
        cur = q["frame"]
        if all(
            (
                abs(fr["end"] - u[0] - cur["end"] + v[0]) <= 5400000
                for key in ("now", "early")
                for u, v in zip(fr[key], cur[key], strict=True)
            )
        ):
            peers.append(z)
    lengths = groups[q["mode"]]["1000"]
    if x in lengths:
        own = [(x, 1.0)]
    else:
        lo = max((n for n in lengths if n < x), default=None)
        hi = min((n for n in lengths if n > x), default=None)
        if lo is None or hi is None:
            return None
        own = [(lo, (hi - x) / (hi - lo)), (hi, (x - lo) / (hi - lo))]
    other = {}
    for mode, kind in sorted(groups.items()):
        if mode == q["mode"]:
            continue
        hits = [n for n in kind["1000"] & kind["1500"] if abs(n - x) <= 1440]
        if hits:
            nearest = min((abs(n - x) for n in hits))
            other[mode] = sorted((n for n in hits if abs(n - x) == nearest))
    return (cells, own, other, peers) if other and len(peers) >= 2 else None


def single_origin_quote_phase(frame):
    rates = [(b[1] - a[1]) / (b[0] - a[0]) for a, b in zip(frame["early"], frame["now"], strict=True)]
    return log(rates[1] / rates[0])


def single_origin_quote_proposal(q, design, board, j):
    cells, own, other, peers = design
    base = q["current"]
    hp = board["1000"] - base["1000"]
    vp = board["1500"] - base["1500"]
    if min(hp, vp) <= 0:
        return None

    def old_error(mode, n):
        rows = [z["ordinary"] for z in cells["1000", mode, n]]
        return median((log((a[3] - a[0]) / (a[j] - a[0])) for a in rows))

    own_error = sum((w * old_error(q["mode"], n) for n, w in own))
    physical = own_error + median(
        (fmean((-old_error(mode, n) for n in lengths)) for mode, lengths in other.items())
    )
    bucket = defaultdict(list)
    day = single_origin_quote_phase(q["frame"])
    x = log(vp / hp) - day
    for z in peers:
        h = z["physical_quote"]
        v = z["ordinary"]
        before = single_origin_quote_phase(z["frame"])
        k = log((v[j] - v[0]) / (h[j] - h[0])) - before
        bucket[k].append(log((v[3] - v[0]) / (h[j] - h[0])) - before)
    xs = sorted(bucket)
    if x < xs[0] or x > xs[-1]:
        return None
    i = bisect_left(xs, x)
    if xs[i] == x:
        future = median(bucket[x])
    else:
        a, b = xs[i - 1 : i + 1]
        w = (x - a) / (b - a)
        future = (1 - w) * median(bucket[a]) + w * median(bucket[b])
    return base["1500"] + hp * exp(physical) * exp(day + future)


def issue(q):
    board = q["base"].copy()
    if not q["frame"]:
        return (board, False)
    design = single_origin_quote_select(q)
    if not design:
        return (board, False)
    prices = [single_origin_quote_proposal(q, design, b, j) for j, b in ((1, board), (2, q["refs"]["default"]))]
    if any((v is None for v in prices)):
        return (board, False)
    low, high = sorted(prices)
    inc = board["1500"]
    floor = max(board["2000"], q["current"]["1500"])
    ceil = board["1000"]
    refs = [inc, q["seed"], *(z["1500"] for z in q["refs"].values())]
    left, right = (floor, ceil)
    for x in (low, high):
        margin = min((abs(x - y) for y in refs))
        left = max(left, x - margin)
        right = min(right, x + margin)
    if left <= right + 1e-07:
        board["1500"] = min(ceil, max(floor, min(right, max(left, min(high, max(low, inc))))))
    return (board, True)


class Stream:
    def __init__(self):
        self.tip = ordinary_stream_GENESIS
        self.next_index = 0
        self.at = -1
        self.closed = {}
        self.prices = {}
        self.last = None

    def accept(self, packet, ref):
        h = packet["head"]
        sig = ordinary_stream_digest(packet)
        ordinary_stream_need(
            sig == ref["sha"]
            and [h["id"], h["issue"], h["origin"], packet["key"], packet["seq"]]
            == [ref[k] for k in ("id", "at", "origin", "key", "seq")],
            "本笔外部绑定或身份不符",
        )
        if self.last is not None and self.tip == sig:
            return self.last
        ordinary_stream_need(
            packet["previous"] == self.tip and packet["seq"] == self.next_index and (h["issue"] >= self.at),
            "历史报包缺失、重排或前一笔摘要不符",
        )
        merged = self.closed.copy()
        for z in packet["closed"]:
            ordinary_stream_check_release(z, h["issue"], h["id"])
            ordinary_stream_need(z["id"] not in merged, "同一活动的终线重复发布")
            merged[z["id"]] = z
        fr = ordinary_stream_frame(h, packet["prefix"])
        env = ordinary_stream_envelope(h, fr, merged, self.prices)
        single_origin_quote_validate(env, (h["id"], h["issue"], h["origin"]))
        board, supported = issue(env)
        new = None
        key = (h["id"], h["h"])
        if h["archived"]:
            ordinary_stream_need(key not in self.prices, "同一归档原签重复")

            def booked(t):
                return [h["current"][t], h["anchor"][t], h["refs"]["default"][t]]

            new = {
                "role": h["role"],
                "mode": h["mode"],
                "at": h["issue"],
                "start": h["start"],
                "end": h["end"],
                "origin": h["origin"],
                "ordinary": booked(h["role"]),
                "physical": booked("1000") if h["role"] == "1500" else None,
                "frame": fr,
            }
        self.closed = merged
        if new:
            self.prices[key] = new
        self.tip = sig
        self.next_index += 1
        self.at = h["issue"]
        self.last = (env, board, supported)
        return self.last


def replay_outer_quote_make_bindings(packet):
    return tuple((ordinary_stream_digest(packet[k]) for k in ("physical", "membership", "ordinary_link")))


def replay_outer_quote_unpack(packet, tip, last):
    ev = packet["physical"]
    link = packet["ordinary_link"]
    members = packet["membership"]
    now = ev["at"]
    ordinary_stream_need(ev["previous"] == tip and now >= last, "起报流缺包、重排或倒序")
    ordinary_stream_need(
        all(
            (
                z["at"] == now and z["key"] == ev["key"] and (z["origin"] == ev["origin"])
                for z in (members, link)
            )
        ),
        "同源起报身份不符",
    )
    ordinary_stream_need(
        members["id"] == ev["id"] and members["h"] == ev["h"] and (members["source"] == ev["panel"]),
        "早场名单与物理报点来源不符",
    )
    ordinary_stream_need(
        link["physical"] == members["physical"] == ordinary_stream_digest(ev)
        and link["membership"] == ordinary_stream_digest(members),
        "普通档与早场名单的绑定不符",
    )
    ranks = {"500", "1000", "2000"} | ({"1500"} if ev["role"] == "1500" else set())
    ordinary_stream_need(
        set(packet["base"]) == set(packet["current"]) == ranks
        and all((set(v) == ranks for v in packet["references"].values())),
        "报价或观察的名次缺失",
    )
    ordinary_stream_need(
        all((packet["current"][t] == x for t, x in ev["current"].items())), "物理实报与本次观察不符"
    )
    ordinary_stream_need(
        all(
            (
                isfinite(x) and x > 0
                for row in (packet["current"], packet["base"], *packet["references"].values())
                for x in row.values()
            )
        ),
        "输入含无效积分",
    )
    observations = ev["observations"] | ({"1500": link["observations"]} if ev["role"] == "1500" else {})
    for obs in observations.values():
        ordinary_stream_need(
            all((max(at, known) <= now and isfinite(ep) and (ep > 0) for at, ep, known in obs["rows"])),
            "观察包含起报后信息",
        )
    return packet | {"predictions": {replay_outer_quote_d_BASEBOARD: packet["base"]}, "role": ev["role"]}


def physical_pair_evidence_point(q, target, anchor):
    fr = q["observations"][target]
    fa = q["observations"][anchor]
    if not fr["provider"] or fr["provider"] != fa["provider"] or (not fr["rows"]) or (not fa["rows"]):
        return None
    if any((abs(a[0] - b[0]) > 15000 for a, b in zip(fr["rows"], fa["rows"]))):
        return None

    def rate(z):
        now, past = z["rows"]
        if not (max(now[0], now[2]) <= q["at"] and max(past[0], past[2]) <= now[0] - 86400000):
            raise ValueError("研究模型的历史、时间或榜序校验未通过")
        return (now[1] - past[1]) / (now[0] - past[0])

    current = q["current"]
    gs = [(b[target] - current[target], b[anchor] - current[anchor]) for b in q["prices"]]
    if min((min(g) for g in gs)) <= 0:
        return None
    phase = log(rate(fr) / rate(fa))
    return [log(g / h) - phase for g, h in gs]


def observed_anchor_brackets_remaining_from_day(q, t):
    now, past = q["observations"][t]["rows"]
    return (q["end"] - now[0]) * (now[1] - past[1]) / (now[0] - past[0])


def observed_anchor_brackets_length(q):
    return (q["end"] - q["start"] + 30000) // 60000


def observed_anchor_brackets_sources(q, past, closed, t, a):
    if physical_pair_evidence_point(q, t, a) is None:
        return ([], [])
    base = observed_anchor_brackets_remaining_from_day(q, a)
    x = [log((board[a] - q["current"][a]) / base) for board in q["prices"]]
    pts = []
    for z in past[q["h"]]:
        i = z["id"]
        if z["mode"] != q["mode"] or z["role"] != q["role"] or physical_pair_evidence_point(z, t, a) is None:
            continue
        if abs(q["end"] - q["at"] - (z["end"] - z["at"])) > 5400000:
            continue
        ends = [closed.get((i, s)) for s in (a, t)]
        if any((v is None for v in ends)):
            continue
        if not all(
            (
                v["ep"] > z["current"][s] and v["end"] == z["end"] < q["at"] and (v["known"] <= q["at"])
                for s, v in zip((a, t), ends)
            )
        ):
            continue
        if not (i != q["id"] and i != 288):
            raise ValueError("研究模型的历史、时间或榜序校验未通过")
        vals = [
            log((v["ep"] - z["current"][s]) / observed_anchor_brackets_remaining_from_day(z, s))
            for s, v in zip((a, t), ends)
        ]
        pts.append((i, observed_anchor_brackets_length(z), *vals))
    return (x, pts)


def observed_anchor_brackets_cut_at_length(points, minutes, kind):
    if kind == "near":
        return [((i,), x, y) for i, t, x, y in points if abs(t - minutes) <= 1441]
    knots = [((i,), x, y) for i, t, x, y in points if t == minutes]
    for aa, bb in combinations(points, 2):
        (i, t, x, y), (j, u, v, w) = sorted((aa, bb), key=lambda z: z[1])
        if t < minutes < u:
            f = (minutes - t) / (u - t)
            knots.append(((i, j), x + f * (v - x), y + f * (w - y)))
    return knots


def observed_anchor_brackets_intervals(q, t, a, x, pts, kind):
    if not x:
        return []
    knots = observed_anchor_brackets_cut_at_length(pts, observed_anchor_brackets_length(q), kind)
    lo, hi = (min(x), max(x))
    values = []
    scale = observed_anchor_brackets_remaining_from_day(q, t)
    for ka, kb in combinations(knots, 2):
        (ia, xa, ya), (ib, xb, yb) = sorted((ka, kb), key=lambda k: k[1])
        ids = sorted(set(ia) | set(ib))
        if len(ids) > 3 or xb - xa <= 1e-10 or xa > lo + 1e-10 or (xb < hi - 1e-10):
            continue
        bids = [q["current"][t] + scale * exp(ya + (v - xa) * (yb - ya) / (xb - xa)) for v in x]
        values.append({"ids": ids, "knots": [list(ia), list(ib)], "bids": bids})
    return values


def physical_rule_intervals(q, past, closed):
    ev = q["physical"]
    cells = []
    indexed = {z["id"]: z for z in past[ev["h"]]}
    for t, a in physical_rule_d_data_PAIRS:
        x, pts = observed_anchor_brackets_sources(ev, past, closed, t, a)
        for kind in ("near", "length"):
            entries = observed_anchor_brackets_intervals(ev, t, a, x, pts, kind)
            if not entries:
                continue
            price_sets = {"observed": entries}
            for j, label in enumerate(("research", "default")):
                null = []
                for i, duration, xx, _ in pts:
                    z = indexed[i]
                    residual = log(
                        (z["prices"][j][t] - z["current"][t])
                        / observed_anchor_brackets_remaining_from_day(z, t)
                    )
                    null.append((i, duration, xx, residual))
                price_sets[label] = observed_anchor_brackets_intervals(ev, t, a, x, null, kind)
                if not (
                    all(
                        (
                            real["knots"] == alt["knots"]
                            for real, alt in zip(entries, price_sets[label], strict=True)
                        )
                    )
                ):
                    raise ValueError("研究模型的历史、时间或榜序校验未通过")
            ranges = {}
            for tag, ls in price_sets.items():
                ranges[tag] = [
                    [min((s["bids"][j] for s in ls)), max((s["bids"][j] for s in ls))] for j in (0, 1)
                ]
            cells.append(
                {
                    "target": t,
                    "anchor": a,
                    "kind": kind,
                    "groups": len(entries),
                    "raw": ordinary_stream_digest(entries),
                    "ranges": ranges,
                }
            )
    return cells


def inspect_separate_physical_and_ordinary_quotes_old_quote(q, cells, policy, gate):
    prices = q["physical"]["prices"]
    if gate == "anchor":
        cells = [c for c in cells if abs(prices[0][c["anchor"]] - prices[1][c["anchor"]]) > 1e-07]
    elif gate == "target":
        cells = [c for c in cells if abs(prices[0][c["target"]] - prices[1][c["target"]]) > 1e-07]
    elif gate == "both":
        cells = [
            c
            for c in cells
            if all((abs(prices[0][c[key]] - prices[1][c[key]]) > 1e-07 for key in ("target", "anchor")))
        ]
    return physical_rule_price(q, cells, (policy, "both", "observed"))


def meeting_rule_substituted(ev, prior, closed, case):
    if case == "actual":
        return closed
    res = closed.copy()
    targets = ("1000",) if case.startswith("target") else ("500", "2000")
    col = 0 if case.endswith("research") else 1
    for old in prior[ev["h"]]:
        for t in targets:
            key = (old["id"], t)
            if key in res and res[key]["ep"] > old["current"][t]:
                res[key] = res[key] | {"ep": old["prices"][col][t]}
    return res


def intersect_two_rank_forecasts_synchronized(observations, t, a):
    one = observations[t]
    two = observations[a]
    if not one or not two or (not one["rows"]) or (not two["rows"]):
        return False
    return (
        bool(one["provider"])
        and one["provider"] == two["provider"]
        and all((abs(x[0] - y[0]) <= 15000 for x, y in zip(one["rows"], two["rows"], strict=True)))
    )


def signed_rank_relation_cut(points, minutes, kind):
    if kind == "near":
        return [((i,), v) for i, t, v in points if abs(t - minutes) <= 1441]
    result = [((i,), v) for i, t, v in points if t == minutes]
    for aa, bb in combinations(points, 2):
        (i, lo, lv), (j, hi, hv) = sorted((aa, bb), key=lambda z: z[1])
        if lo < minutes < hi:
            w = (minutes - lo) / (hi - lo)
            result.append(((i, j), [x + w * (y - x) for x, y in zip(lv, hv, strict=True)]))
    return result


def intersect_two_rank_forecasts_sub(a, b):
    return [x - y for x, y in zip(a, b, strict=True)]


def intersect_two_rank_forecasts_det(x, y):
    return x[0] * y[1] - x[1] * y[0]


def intersect_two_rank_forecasts_intersection(u, v, s, t):
    f = intersect_two_rank_forecasts_sub(v, u)
    g = intersect_two_rank_forecasts_sub(t, s)
    offset = intersect_two_rank_forecasts_sub(s, u)
    m, n = (hypot(*f), hypot(*g))
    if min(m, n) <= 1e-10:
        return ("point", None)
    cross = intersect_two_rank_forecasts_det(f, g)
    if abs(cross) <= 1e-10 * m * n:
        return (
            "collinear" if abs(intersect_two_rank_forecasts_det(offset, f)) <= 1e-10 * m else "parallel",
            None,
        )
    a = intersect_two_rank_forecasts_det(offset, g) / cross
    b = intersect_two_rank_forecasts_det(offset, f) / cross
    if min(a, b) < -1e-10 or max(a, b) > 1 + 1e-10:
        return ("disjoint", None)
    if min(a, b) <= 1e-10 or max(a, b) >= 1 - 1e-10:
        return ("boundary", None)
    point = [z + a * h for z, h in zip(u, f)]
    if not (all((abs(k - (z + b * h)) <= 1e-08 for k, z, h in zip(point, s, g, strict=True)))):
        raise ValueError("研究模型的历史、时间或榜序校验未通过")
    return ("interior", {"mix": [a, b], "log_point": point, "sine": abs(cross) / (m * n)})


def intersect_two_rank_forecasts_origin_curves(q, extra, prior, closed, t, a):
    ev = q["physical"]
    obs = ev["observations"] | ({"1500": extra} if ev["role"] == "1500" else {})
    if not intersect_two_rank_forecasts_synchronized(obs, t, a):
        return ([], Counter())
    base = q["predictions"][intersect_two_rank_forecasts_d_BASEBOARD]
    code = [base, q["references"]["default"]]
    current = [q["current"][a], q["current"][t]]
    gains = [[board[s] - v for s, v in zip((a, t), current)] for board in code]
    if any((min(v) <= 0 for v in gains)):
        return ([], Counter())
    scale = gains[0]
    shift = [[log(g / d0) for g, d0 in zip(gs, scale)] for gs in gains]
    ids = set(q["membership"]["history_ids"])
    points = []
    for old in prior[ev["h"]]:
        i = old["id"]
        if i == 288 or i not in ids or old["mode"] != ev["mode"] or (old["role"] != "1000"):
            continue
        if abs(
            ev["end"] - ev["at"] - (old["end"] - old["at"])
        ) > 5400000 or not intersect_two_rank_forecasts_synchronized(old["observations"], "1000", a):
            continue
        truth = [closed.get((i, s)) for s in (a, "1000")]
        if any((y is None or y["ep"] <= old["current"][s] for s, y in zip((a, "1000"), truth))):
            continue
        if not (all((y["end"] == old["end"] < ev["at"] and y["known"] <= ev["at"] for y in truth))):
            raise ValueError("研究模型的历史、时间或榜序校验未通过")
        div = [[board[s] - old["current"][s] for s in (a, "1000")] for board in old["prices"]]
        if min((min(v) for v in div)) <= 0:
            continue
        lograt = [
            log((y["ep"] - old["current"][s]) / v)
            for route in div
            for v, y, s in zip(route, truth, (a, "1000"))
        ]
        points.append((i, observed_anchor_brackets_length(old), lograt))
    results = []
    counts = Counter()
    for kind in ("near", "length"):
        knots = signed_rank_relation_cut(points, observed_anchor_brackets_length(ev), kind)
        for (ia, left), (ib, right) in combinations(knots, 2):
            own = sorted(set(ia) | set(ib))
            if len(own) > 3:
                continue
            x = [[left[j * 2 + b] + shift[j][b] for b in (0, 1)] for j in (0, 1)]
            y = [[right[j * 2 + b] + shift[j][b] for b in (0, 1)] for j in (0, 1)]
            tag, hit = intersect_two_rank_forecasts_intersection(x[0], y[0], x[1], y[1])
            counts[tag] += 1
            if not hit:
                continue
            st, sw = intersect_two_rank_forecasts_intersection(x[1][::-1], y[1][::-1], x[0][::-1], y[0][::-1])
            if not (
                st == "interior"
                and max((abs(u - v) for u, v in zip(hit["log_point"], sw["log_point"][::-1]))) <= 1e-08
            ):
                raise ValueError("研究模型的历史、时间或榜序校验未通过")
            pa, pt = [c + g * exp(z) for c, g, z in zip(current, scale, hit["log_point"])]
            if int(a) < int(t) and pa < pt or (int(t) < int(a) and pt < pa):
                counts["rank_conflict"] += 1
                continue
            results.append(
                {
                    "kind": kind,
                    "target": t,
                    "anchor": a,
                    "knots": [list(ia), list(ib)],
                    "ids": own,
                    "t_final": pt,
                    "a_final": pa,
                    "mix": hit["mix"],
                    "sine": hit["sine"],
                    "in_signed_anchor": min((b[a] for b in code)) <= pa <= max((b[a] for b in code)),
                    "same_weight": abs(hit["mix"][0] - hit["mix"][1]) < 1e-10,
                }
            )
    return (results, counts)


def meeting_rule_center(entries, key):
    by = defaultdict(list)
    for z in entries:
        for i in z["ids"]:
            by[i].append(z[key])
    return median((median(values) for values in by.values()))


def meeting_rule_interval(entries, key, rule):
    if rule == "range":
        return [min((z[key] for z in entries)), max((z[key] for z in entries))]
    values = [meeting_rule_center(entries, key)]
    if rule != "center":
        for i in {j for z in entries for j in z["ids"]}:
            values.append(meeting_rule_center([z for z in entries if i not in z["ids"]], key))
    return [min(values), max(values)]


def meeting_rule_summarize(q, hits, scope, rule):
    if scope != "all" and q["role"] != "1500":
        return []
    cells = defaultdict(list)
    for z in hits:
        if scope == "voice" and z["target"] != "1500":
            continue
        if rule == "between" and (not z["in_signed_anchor"]):
            continue
        cells[z["kind"], z["target"], z["anchor"]].append(z)
    out = []
    for (kind, t, a), group in cells.items():
        if not any((set(u["ids"]).isdisjoint(v["ids"]) for u, v in combinations(group, 2))):
            continue
        roles = ((t, "t_final"),) if scope == "voice" else ((t, "t_final"), (a, "a_final"))
        for tier, col in roles:
            band = meeting_rule_interval(group, col, rule)
            out.append(
                {
                    "kind": kind,
                    "target": tier,
                    "anchor": a if tier == t else t,
                    "ranges": {"observed": [band, band]},
                }
            )
    return out


def inspect_separate_physical_and_ordinary_quotes_new_quote(q, hits, source, tiers):
    if source == "ordinary":
        hits = [z for z in hits if z["target"] == "1500"]
    elif source == "numeric":
        hits = [z for z in hits if z["target"] == "1000"]
    cells = meeting_rule_summarize(q, hits, "new", "deletion")
    keep = {"500", "2000"} if tiers == "outer" else {"500", "1000", "2000"}
    return physical_rule_price(q, [c for c in cells if c["target"] in keep], ("prefer", "both", "observed"))


class replay_outer_quote_Replay:
    def __init__(self):
        self.past = defaultdict(list)
        self.closed = {}
        self.seen = {}
        self.tip = replay_outer_quote_d_raw_flow_GENESIS
        self.last = 0

    def step(self, packet, expected, bindings):
        ordinary_stream_need(
            set(packet) == {"physical", "ordinary_link", "membership", "current", "references", "base"}
            and ordinary_stream_digest(packet) == expected,
            "整包摘要或可见字段不符",
        )
        ordinary_stream_need(replay_outer_quote_make_bindings(packet) == tuple(bindings), "外部来源绑定不符")
        key = packet["physical"]["key"]
        if key in self.seen:
            h, price = self.seen[key]
            ordinary_stream_need(h == expected, "相同起报键已签了另一份输入")
            return price.copy()
        q = replay_outer_quote_unpack(deepcopy(packet), self.tip, self.last)
        ev = q["physical"]
        pending = self.closed.copy()
        for z in ev["closed"]:
            ordinary_stream_need(
                set(z) == {"id", "tier", "ep", "end", "known", "object"}
                and z["id"] not in (ev["id"], 288)
                and (z["tier"] in ev["current"])
                and (0 < z["end"] < ev["at"])
                and (z["end"] <= z["known"] <= ev["at"])
                and isfinite(z["ep"])
                and (z["ep"] > 0)
                and ((z["id"], z["tier"]) not in pending),
                "早场结算时间、名次或身份不符",
            )
            pending[z["id"], z["tier"]] = z
        past = defaultdict(list, self.past)
        if ev["role"] == "1000":
            cells = physical_rule_intervals(q, past, pending)
            price = inspect_separate_physical_and_ordinary_quotes_old_quote(q, cells, "all", "anchor")
        else:
            hits = []
            labels = meeting_rule_substituted(ev, past, pending, "target_default")
            for t in ("1000", "1500"):
                for a in ("500", "2000"):
                    roots, _ = intersect_two_rank_forecasts_origin_curves(
                        q, q["ordinary_link"]["observations"], past, labels, t, a
                    )
                    hits.extend(roots)
            price = inspect_separate_physical_and_ordinary_quotes_new_quote(q, hits, "both", "outer")
            ordinary_stream_need(all((price[t] == q["base"][t] for t in ("1000", "1500"))), "新制内档发生改价")
        ranks = sorted(price, key=int)
        ordinary_stream_need(
            all((price[t] >= q["current"][t] for t in ranks))
            and all((price[a] >= price[b] for a, b in zip(ranks, ranks[1:]))),
            "报价低于实报或名次颠倒",
        )
        if ev["archived"] and ev["role"] == "1000":
            past[ev["h"]] = [*past[ev["h"]], ev]
        self.closed = pending
        self.past = past
        self.tip = bindings[0]
        self.last = ev["at"]
        self.seen[key] = (expected, price.copy())
        return price


def physical_pair_evidence_advance(q, closed):
    for z in q["closed"]:
        key = (z["id"], z["tier"])
        if not (
            key not in closed
            and z["id"] != q["id"]
            and (z["id"] != 288)
            and (z["end"] < q["at"])
            and (z["end"] <= z["known"] <= q["at"])
            and (z["ep"] > 0)
        ):
            raise ValueError("研究模型的历史、时间或榜序校验未通过")
        closed[key] = z


def tsukushi_consecutive_actual_ticks_model_linked(a, b, strict):
    ev = b["ev"]
    old = a["ev"]
    if abs(ev["at"] - old["at"] - 86400000) > 5400000:
        return set()
    matched = set()
    for t, z in b["obs"].items():
        prior = a["obs"].get(t)
        if (
            not prior
            or not prior["rows"]
            or (not z["rows"])
            or (not z["provider"])
            or (z["provider"] != prior["provider"])
        ):
            continue
        early = prior["rows"][0]
        actual = z["rows"][0]
        if abs(actual[0] - early[0] - 86400000) > 5400000:
            continue
        present = early == z["rows"][1] if strict else tuple(early) in b["prefix"][t]
        if present:
            matched.add(t)
    result = set()
    for target in ("1000", "1500"):
        for anchor in ("500", "2000"):
            if not {target, anchor} <= matched:
                continue

            def sync_at(node):
                obs = node["obs"]
                if strict:
                    return intersect_two_rank_forecasts_synchronized(obs, target, anchor)
                return (
                    obs[target]["provider"] == obs[anchor]["provider"]
                    and abs(obs[target]["rows"][0][0] - obs[anchor]["rows"][0][0]) <= 15000
                )

            if sync_at(a) and sync_at(b):
                result.add((target, anchor))
    return result


def tsukushi_consecutive_actual_ticks_model_roots(q, src, t, a):
    out = {}
    for kind in ("length", "near"):
        cuts = signed_rank_relation_cut(src, observed_anchor_brackets_length(q["ev"]), kind)
        hits = []
        for (u, x), (v, y) in combinations(cuts, 2):
            ids = sorted(set(u) | set(v))
            if len(ids) > 3:
                continue
            status, hit = intersect_two_rank_forecasts_intersection(x[:2], y[:2], x[2:], y[2:])
            if status != "interior":
                continue
            va, vt = (h * q["prices"][0][s] for h, s in zip(hit["log_point"], (a, t)))
            if va < q["current"][a] or vt < q["current"][t] or (int(a) < int(t)) != (va >= vt):
                continue
            hits.append(
                {"ids": ids, "knots": [list(u), list(v)], "a_final": va, "t_final": vt, "mix": hit["mix"]}
            )
        out[kind] = hits
    return out


def tsukushi_consecutive_actual_ticks_model_points(q, early, facts, t, a, route, case):
    src = []
    for x, y, ends in facts:
        targets = list(ends)
        for j, s in enumerate((a, "1000")):
            replace = (
                case.startswith("both")
                or (case.startswith("target") and j == 1)
                or (case.startswith("anchor") and j == 0)
            )
            if replace:
                targets[j] = x["ev"]["prices"][int(case.endswith("default"))][s]
        nums = []
        for now, old in ((early, x), (q, y)):
            for nt, ot, terminal in zip((a, t), (a, "1000"), targets):
                u = now["current"][nt]
                v = old["current"][ot]
                du = now["prices"][route][nt] - u
                dv = old["ev"]["prices"][route][ot] - v
                if min(du, dv, terminal - v) <= 0:
                    break
                nums.append((u + du * ((terminal - v) / dv)) / q["prices"][0][nt])
            else:
                continue
            break
        if len(nums) == 4:
            src.append((x["ev"]["id"], observed_anchor_brackets_length(y["ev"]), nums))
    return src


def tsukushi_consecutive_actual_ticks_model_knot_key(hit):
    return tuple((tuple(v) for v in hit["knots"]))


def tsukushi_consecutive_actual_ticks_model_price_bands(groups, policy, base):
    bands = defaultdict(list)
    for edge, by_route in groups.items():
        t, a = edge.split("/")
        for kind in ("length", "near"):
            routes = {n: by_route[n][kind] for n in ("research", "default")}
            if policy == "same":
                joint = set.intersection(
                    *(
                        {tsukushi_consecutive_actual_ticks_model_knot_key(z) for z in xs}
                        for xs in routes.values()
                    )
                )
                routes = {
                    n: [z for z in xs if tsukushi_consecutive_actual_ticks_model_knot_key(z) in joint]
                    for n, xs in routes.items()
                }
            for route, xs in routes.items():
                if not any((set(x["ids"]).isdisjoint(y["ids"]) for x, y in combinations(xs, 2))):
                    continue
                stat = "center" if policy == "center" else "deletion"
                for rank, col in ((a, "a_final"), (t, "t_final")):
                    bands[route, rank, kind].append(meeting_rule_interval(xs, col, stat))
    out = {}
    for tier, px in base.items():
        take = (policy,) if policy in ("research", "default") else ("research", "default")
        intervals = []
        for route in take:
            available = bands[route, tier, "length"] or bands[route, tier, "near"]
            if available:
                intervals.append([min((z[0] for z in available)), max((z[1] for z in available))])
        if len(intervals) != len(take):
            continue
        outside = all((px + 1e-07 < a for a, b in intervals)) or all((px > b + 1e-07 for a, b in intervals))
        if not outside:
            continue
        if policy == "union":
            lo, hi = (min((z[0] for z in intervals)), max((z[1] for z in intervals)))
        else:
            lo, hi = (max((z[0] for z in intervals)), min((z[1] for z in intervals)))
        if lo <= hi:
            out[tier] = [lo, hi]
    return out


def tsukushi_consecutive_actual_ticks_model_scoped(role, bands, scope):
    if scope == "voice":
        return {t: z for t, z in bands.items() if t == "1500" and role == "1500"}
    if scope == "old" and role != "1000" or (scope == "new_physical" and role != "1500"):
        return {}
    return {t: z for t, z in bands.items() if scope != "new_physical" or t != "1500"}


class tsukushi_consecutive_actual_ticks_model_Stream:
    def __init__(self):
        self.seen = defaultdict(list)
        self.donors = {}
        self.closed = {}
        self.tip = tsukushi_consecutive_actual_ticks_model_inp_raw_flow_GENESIS

    def step(self, q, bind):
        ev = q["physical"]
        li = q["ordinary_link"]
        mem = q["membership"]
        obs = ev["observations"] | ({"1500": li["observations"]} if ev["role"] == "1500" else {})
        if not (
            ev["previous"] == self.tip
            and ev["at"] == q["issue"] == li["at"] == mem["at"]
            and (ev["origin"] == q["input_sha256"] == li["origin"] == mem["origin"])
        ):
            raise ValueError("研究模型的历史、时间或榜序校验未通过")
        if not (
            [ordinary_stream_digest(x) for x in (ev, mem, li)] == list(bind[:3])
            and li["physical"] == mem["physical"] == bind[0]
            and (li["membership"] == bind[1])
        ):
            raise ValueError("研究模型的历史、时间或榜序校验未通过")
        if not (set(q["prefix_rows"]) == set(obs)):
            raise ValueError("研究模型的历史、时间或榜序校验未通过")
        for t, xs in q["prefix_rows"].items():
            z = obs[t]
            if not (
                ordinary_stream_digest(xs) == z["prefix"] and all((max(x[0], x[2]) <= ev["at"] for x in xs))
            ):
                raise ValueError("研究模型的历史、时间或榜序校验未通过")
            if z["rows"]:
                if not (z["rows"][0] in xs and z["rows"][0][1] == q["current"][t]):
                    raise ValueError("研究模型的历史、时间或榜序校验未通过")
        base = q["predictions"][tsukushi_consecutive_actual_ticks_model_inp_BOARD]
        geo = q["predictions"][tsukushi_consecutive_actual_ticks_model_inp_GEOMETRY]
        if not (
            ordinary_stream_digest(
                {
                    "origin": ev["origin"],
                    "source": ev["panel"],
                    "prefixes": {t: z["prefix"] for t, z in obs.items()},
                    "base": base,
                    "research": geo,
                    "references": q["references"],
                }
            )
            == bind[3]
        ):
            raise ValueError("研究模型的历史、时间或榜序校验未通过")
        node = {
            "ev": ev,
            "current": q["current"],
            "prices": [geo, q["references"]["default"]],
            "obs": obs,
            "ids": set(mem["history_ids"]),
            "prefix": {t: {tuple(z) for z in zs} for t, zs in q["prefix_rows"].items()},
        }
        self.tip = bind[0]
        physical_pair_evidence_advance(ev, self.closed)
        earlier = [
            z
            for z in self.seen[ev["id"], ev["h"] + 24]
            if z["ev"]["at"] < ev["at"] and abs(ev["at"] - z["ev"]["at"] - 86400000) <= 5400000
        ]
        early = (
            min(
                earlier,
                key=lambda z: (abs(ev["at"] - z["ev"]["at"] - 86400000), z["ev"]["at"], z["ev"]["origin"]),
            )
            if earlier
            else None
        )
        links = {
            n: tsukushi_consecutive_actual_ticks_model_linked(early, node, n == "auto") if early else set()
            for n in ("full", "auto")
        }
        data = {s + "." + c: {} for s, c in tsukushi_consecutive_actual_ticks_model_CASES}
        sources = {}
        cache = {}
        for t, a in sorted(links["full"] | links["auto"]):
            edge = t + "/" + a
            facts = {"full": [], "auto": []}
            for i in sorted((early["ids"] & node["ids"]) - {288}):
                donor = self.donors.get((i, ev["h"]))
                if not donor:
                    continue
                x, y, matches = donor
                if y["ev"]["mode"] != ev["mode"] or any(
                    (
                        abs(u["end"] - u["at"] - (v["end"] - v["at"])) > 5400000
                        for u, v in ((ev, y["ev"]), (early["ev"], x["ev"]))
                    )
                ):
                    continue
                ends = [self.closed.get((i, s)) for s in (a, "1000")]
                if any(
                    (
                        z is None
                        or z["end"] != y["ev"]["end"]
                        or z["end"] >= early["ev"]["at"]
                        or (z["known"] > early["ev"]["at"])
                        for z in ends
                    )
                ):
                    continue
                for mode in facts:
                    if ("1000", a) in matches[mode]:
                        facts[mode].append((x, y, [z["ep"] for z in ends]))
            sources[edge] = {n: [z[0]["ev"]["id"] for z in fs] for n, fs in facts.items()}
            for align, case in tsukushi_consecutive_actual_ticks_model_CASES:
                mode = "full" if align in ("full", "donor") else "auto"
                if (t, a) not in links["full" if align in ("full", "current") else "auto"]:
                    continue
                cache_key = (edge, tuple(sources[edge][mode]), case)
                if cache_key not in cache:
                    cache[cache_key] = {
                        s: tsukushi_consecutive_actual_ticks_model_roots(
                            node,
                            tsukushi_consecutive_actual_ticks_model_points(
                                node, early, facts[mode], t, a, j, case
                            ),
                            t,
                            a,
                        )
                        for j, s in enumerate(("research", "default"))
                    }
                data[align + "." + case][edge] = cache[cache_key]
        bids = {}
        bands = {}
        shared = {}
        for n, (align, case, policy, scope) in {
            "transfer_the_real_old_voice_on_two_actual_issue_days": ("full", "real", "overlap", "voice"),
            "reconcile_the_two_issue_days_at_both_ranks": ("full", "real", "overlap", "all"),
            "require_both_references_to_use_the_same_old_source_pairs": ("full", "real", "same", "all"),
            "match_both_automatic_day_frames": ("auto", "real", "overlap", "all"),
            "match_both_automatic_day_frames_for_the_voice": ("auto", "real", "overlap", "voice"),
            "match_both_automatic_day_frames_for_the_same_sources": ("auto", "real", "same", "all"),
            "recover_only_the_current_earlier_issue": ("current", "real", "overlap", "all"),
            "recover_only_the_donors_earlier_issue": ("donor", "real", "overlap", "all"),
            "reconcile_only_old_era_physical_ranks": ("full", "real", "overlap", "old"),
            "reconcile_only_new_era_numeric_ranks": ("full", "real", "overlap", "new_physical"),
            "use_only_the_research_coordinates": ("full", "real", "research", "all"),
            "use_only_the_default_coordinates": ("full", "real", "default", "all"),
            "require_the_same_side_without_overlapping_ranges": ("full", "real", "union", "all"),
            "omit_the_whole_event_deletions": ("full", "real", "center", "all"),
            "replace_the_old_target_by_its_earlier_research_quote": (
                "full",
                "target_research",
                "overlap",
                "all",
            ),
            "replace_the_old_target_by_its_earlier_default_quote": ("full", "target_default", "overlap", "all"),
            "replace_the_old_anchor_by_its_earlier_default_quote": ("full", "anchor_default", "overlap", "all"),
            "replace_both_old_finishes_by_their_earlier_research_quotes": (
                "full",
                "both_research",
                "overlap",
                "all",
            ),
        }.items():
            k = (align, case, policy)
            if k not in shared:
                shared[k] = tsukushi_consecutive_actual_ticks_model_price_bands(
                    data[align + "." + case], policy, base
                )
            bands[n] = tsukushi_consecutive_actual_ticks_model_scoped(ev["role"], shared[k], scope)
            bids[n] = tsukushi_consecutive_actual_ticks_model_project(q, bands[n])
        node.pop("prefix")
        if not any(
            (
                z["ev"]["origin"] == ev["origin"] and z["ev"]["at"] == ev["at"]
                for z in self.seen[ev["id"], ev["h"]]
            )
        ):
            self.seen[ev["id"], ev["h"]].append(node)
        if early and ev["archived"] and (ev["role"] == "1000"):
            self.donors[ev["id"], ev["h"]] = (early, node, links)
        return (
            bids,
            {
                "early": early["ev"]["origin"] if early else None,
                "early_at": early["ev"]["at"] if early else None,
                "linked": {k: sorted(("/".join(e) for e in xs)) for k, xs in links.items()},
                "sources": sources,
                "roots": data,
                "bands": bands,
            },
        )


class Core:
    def __init__(self):
        self.outer = replay_outer_quote_Replay()
        self.temporal = tsukushi_consecutive_actual_ticks_model_Stream()
        self.issued = {}

    def step(self, packet, sha, bindings):
        if ordinary_stream_digest(packet) != sha or set(packet) != set(reference_action_rule_d_ROOT_FIELDS) | {
            "research"
        }:
            raise ValueError("单起报输入与外部摘要不符")
        k = packet["key"]
        if k in self.issued:
            h, old, proof = self.issued[k]
            if (h, old) != (sha, tuple(bindings)):
                raise ValueError("同一笔起报重复提交了不同的原签绑定")
            return deepcopy(proof)
        q = packet | {"predictions": {reference_action_rule_d_i_GEOMETRY: packet["research"]}}
        now = q["physical"]
        outer = copy(self.outer)
        outer.seen = self.outer.seen.copy()
        temporal = copy(self.temporal)
        temporal.seen = defaultdict(list, self.temporal.seen)
        key = (now["id"], now["h"])
        temporal.seen[key] = list(self.temporal.seen.get(key, ()))
        temporal.closed = self.temporal.closed.copy()
        temporal.donors = self.temporal.donors.copy()
        minimal = replay_outer_quote_input_packet(q)
        base = outer.step(minimal, ordinary_stream_digest(minimal), bindings[:3])
        q["predictions"][reference_action_rule_d_BOARD] = base
        bids, why = temporal.step(q, bindings)
        if not (outer.tip == temporal.tip):
            raise ValueError("研究模型的历史、时间或榜序校验未通过")
        result = {
            "base": base,
            "direct": bids[reference_action_rule_d_day_VA],
            "auto": bids[reference_action_rule_d_day_KA],
            "full": bids[reference_action_rule_d_day_K],
            "temporal_evidence": ordinary_stream_digest(why),
        }
        self.outer = outer
        self.temporal = temporal
        self.issued[k] = (sha, tuple(bindings), deepcopy(result))
        return result


def native_repeat_rule_clamp(v):
    return min(1.0, max(0.0, v))


def executable_step_rule_populate(q, t, now, cache):
    inc = q["predictions"][executable_step_rule_d_INC][t]
    gap = now["default"][t] - inc
    sgn = 1 if gap > 0 else -1
    moves = {i: min(abs(gap), sgn * z[0]) for i, z in now["u"].get(t, {}).items() if sgn * z[0] > 1e-07}
    if abs(gap) <= 1e-07 or not moves:
        return ({}, {}, sgn, abs(gap))
    history = defaultdict(list)
    for pt in q["patients"]:
        rank = (
            t
            if q["role"] == pt["role"]
            else "1000"
            if (q["role"], t, pt["role"]) == ("1500", "1500", "1000")
            else None
        )
        if rank is None:
            continue
        same, b = cache[pt["id"], q["horizon"]]
        if not (
            same["origin"] == pt["origin"]
            and same["issue"] == pt["issue"] < pt["end"] < q["issue"]
            and (pt["known"] <= q["issue"])
        ):
            raise ValueError("研究模型的历史、时间或榜序校验未通过")
        start = b[rank]
        end = same["default"][rank]
        width = sgn * (end - start)
        if width <= 1e-07:
            continue
        y = pt["truth"][rank]
        for i, v in same["u"].get(rank, {}).items():
            if i not in moves or sgn * v[0] <= 1e-07:
                continue
            a = min(width, sgn * v[0])
            w = native_repeat_rule_clamp(sgn * (y - start) / a)
            w_end = native_repeat_rule_clamp(sgn * (y - (end - sgn * a)) / a)
            history[i].append((pt["id"], a / width, w, w_end))
    return ({i: seq for i, seq in history.items() if len(seq) >= 2}, moves, sgn, abs(gap))


def executable_step_rule_value(history, moves, skip=None):
    x = []
    y = []
    for i, seq in history.items():
        keep = [row for row in seq if row[0] != skip]
        if len(keep) >= 2:
            x.append(moves[i] * median((z[2] for z in keep)))
            y.append(moves[i] * median((z[3] for z in keep)))
    return [median(x), median(y)] if x else [0.0, 0.0]


def executable_step_rule_bracket(seq, target):
    bands = defaultdict(list)
    for j, x, w, v in seq:
        bands[x].append((w, v))
    xs = sorted(bands)
    if not xs[0] <= target <= xs[-1]:
        return None
    pos = bisect_left(xs, target)

    def med(x, axis):
        return median((z[axis] for z in bands[x]))

    if xs[pos] == target:
        return [med(target, ax) for ax in (0, 1)]
    a, b = xs[pos - 1 : pos + 1]
    weight = (target - a) / (b - a)
    return [(1 - weight) * med(a, ax) + weight * med(b, ax) for ax in (0, 1)]


def outside_range_policy_ordered(q, wish):
    tiers = sorted(wish, key=int)
    inc = q["predictions"][outside_range_policy_d_INC]
    dest = {t: max(q["current"][t], wish[t]) for t in tiers}
    step = 1.0
    for a, b in zip(tiers, tiers[1:]):
        if dest[a] < dest[b]:
            gap = inc[a] - inc[b]
            step = min(step, gap / (gap + dest[b] - dest[a]))
    if step == 1:
        return (dest, step)
    out = {t: inc[t] + step * (dest[t] - inc[t]) for t in tiers}
    for a, b in reversed(list(zip(tiers, tiers[1:]))):
        if out[a] < out[b]:
            if not (out[b] - out[a] < 1e-06):
                raise ValueError("研究模型的历史、时间或榜序校验未通过")
            out[a] = out[b]
    return (out, step)


# 在每一个可用的历史活动被单独剔除后重新检查 T1500。
def joint_quote(q, now, cache):
    inc = q["predictions"][executable_step_rule_d_INC]
    wishes = {n: inc.copy() for n in executable_step_rule_METHODS}
    trace = {"cells": {}, "steps": {}}
    for t in inc:
        history, moves, sgn, gap = executable_step_rule_populate(q, t, now, cache)
        if not history:
            continue
        normal = executable_step_rule_value(history, moves)
        loc = []
        sources = {}
        pool = set()
        for i, seq in history.items():
            ids = [z[0] for z in seq]
            pool.update(ids)
            u = moves[i]
            local = executable_step_rule_bracket(seq, u / gap)
            sources[str(i)] = {"ids": ids, "amplitude": u, "local": local}
            if local:
                loc.append([u * local[0], u * local[1]])
        l = [median((z[j] for z in loc)) for j in (0, 1)] if loc else [0.0, 0.0]
        drop = {str(i): executable_step_rule_value(history, moves, i) for i in sorted(pool)}
        jv = [min(normal[j], *(z[j] for z in drop.values())) for j in (0, 1)]
        steps = {
            executable_step_rule_A: normal[0],
            executable_step_rule_D: normal[1],
            executable_step_rule_L: l[0],
            executable_step_rule_LD: l[1],
            executable_step_rule_J: jv[0],
            executable_step_rule_JD: jv[1],
            executable_step_rule_FULL: median((moves[i] for i in history)),
            executable_step_rule_NULL: 0.0,
        }
        for n, w in steps.items():
            wishes[n][t] = inc[t] + sgn * w
        trace["cells"][t] = {"direction": sgn, "donors": sources, "deletions": drop, "increments": steps}
    out = {}
    for n, b in wishes.items():
        out[n], trace["steps"][n] = outside_range_policy_ordered(q, b)
    return (out, trace)


def new_releases(q, cat, seen, published):
    at = q["issue"]
    out = []
    for i in sorted(seen - published - {288}):
        z = cat.records[i]
        if i == q["event_id"] or z["end_at"] >= at or z["available_at"] > at:
            continue
        role = "1000" if z["era"] == "voice1000" else "1500"
        lab = cat.event(i)["tiers"].get(role, {}).get("label")
        if not lab or lab["quality"] != "post_end_final" or lab["time"] < z["end_at"]:
            continue
        available = lab.get("available_at", lab["time"])
        if max(lab["time"], available) > at:
            continue
        out.append(
            {
                "id": i,
                "role": role,
                "mode": z["event_type"],
                "start": z["start_at"],
                "end": z["end_at"],
                "object": z["object_sha256"],
                "stored": z["available_at"],
                "printed": lab["time"],
                "published": available,
                "ep": lab["ep"],
            }
        )
        published.add(i)
    return out


def old_source_influence_prices(q):
    design = single_origin_quote_select(q)
    if not design:
        return (design, [None, None])
    return (
        design,
        [
            single_origin_quote_proposal(q, design, board, j)
            for j, board in ((1, q["base"]), (2, q["refs"]["default"]))
        ],
    )


def old_source_influence_publish_pair(q, values):
    b = q["base"]
    lo, hi = sorted(values)
    refs = [b["1500"], q["seed"], *(x["1500"] for x in q["refs"].values())]
    bottom = max(b["2000"], q["current"]["1500"])
    top = b["1000"]
    left, right = (bottom, top)
    for v in (lo, hi):
        nearest = min((abs(v - x) for x in refs))
        left = max(left, v - nearest)
        right = min(right, v + nearest)
    if left > right + 1e-07:
        return b["1500"]
    proposed = min(hi, max(lo, b["1500"]))
    allowed = min(right, max(left, proposed))
    return min(top, max(bottom, allowed))


def old_source_influence_shape(design):
    if not design:
        return None
    _, own, other, peers = design
    return [list(own), sorted(other.items()), sorted((z["id"] for z in peers))]


def old_source_influence_study(q, posted):
    base, original = old_source_influence_prices(q)
    if not (
        base and None not in original and (old_source_influence_publish_pair(q, original) == posted["1500"])
    ):
        raise ValueError("研究模型的历史、时间或榜序校验未通过")
    zero = []
    for j in (1, 2):
        changed = []
        for z in q["prior"]:
            if z["role"] == "1000":
                v = z["ordinary"]
                z = z | {"ordinary": [*v[:3], v[j]]}
            changed.append(z)
        _, vs = old_source_influence_prices(q | {"prior": changed})
        zero.append(vs[j - 1])
    out = []
    for src in q["prior"]:
        if src["role"] != "1000":
            continue
        alt = q | {"prior": [z for z in q["prior"] if z["id"] != src["id"]]}
        sel, vs = old_source_influence_prices(alt)
        board, supported = issue(alt)
        out.append(
            {
                "removed": src["id"],
                "mode": src["mode"],
                "minutes": src["minutes"],
                "same_design": old_source_influence_shape(sel) == old_source_influence_shape(base),
                "remaining_in_cell": sum(
                    (
                        z["role"] == "1000" and (z["mode"], z["minutes"]) == (src["mode"], src["minutes"])
                        for z in alt["prior"]
                    )
                ),
                "proposals": vs,
                "supported": supported,
                "published": board["1500"],
            }
        )
    return {
        "proposals": original,
        "published": posted["1500"],
        "zero_error_proposals": zero,
        "zero_error_published": old_source_influence_publish_pair(q, zero),
        "deletions": out,
    }


def surviving_rule_retain(z, q, values):
    direction = (q > z) - (q < z)
    amt = max(0.0, min([abs(q - z), *(direction * (v - z) for v in values)]))
    return z + direction * amt


def survival(env, full, possible, parent):
    out = {n: parent.copy() for n in surviving_rule_METHODS}
    if env["role"] == "1500":
        if not (full["1500"] == parent["1500"]):
            raise ValueError("研究模型的历史、时间或榜序校验未通过")
    if not possible:
        return (out, {})
    influence = old_source_influence_study(env, full)
    cut = influence["deletions"]
    q = full["1500"]
    z = influence["zero_error_published"]
    if len(cut) < 2:
        return (out, {})

    def prices(seq):
        return [v["published"] if v["supported"] else z for v in seq]

    only = [v for v in cut if v["mode"] == env["mode"]]
    other = [v for v in cut if v["mode"] != env["mode"]]
    plan, _ = old_source_influence_prices(env)
    modes = {}
    for mode in sorted(plan[2]):
        smaller = env | {"prior": [v for v in env["prior"] if (v["role"], v["mode"]) != ("1000", mode)]}
        b, ok = issue(smaller)
        modes[mode] = b["1500"] if ok else None
    supported = len(modes) >= 2 and all((v is not None for v in modes.values()))
    wishes = {surviving_rule_I: surviving_rule_retain(z, q, prices(cut)), surviving_rule_Z: z}
    if only:
        wishes[surviving_rule_OWN] = surviving_rule_retain(z, q, prices(only))
    if other:
        wishes[surviving_rule_OTHER] = surviving_rule_retain(z, q, prices(other))
    if supported:
        wishes[surviving_rule_SHARED] = wishes[surviving_rule_I]
        wishes[surviving_rule_M] = surviving_rule_retain(z, q, modes.values())
        wishes[surviving_rule_B] = surviving_rule_retain(
            z, q, [wishes[surviving_rule_I], wishes[surviving_rule_M]]
        )
        wishes[surviving_rule_ZM] = z
        wishes[surviving_rule_HALF] = (z + q) / 2
    lo = max(env["current"]["1500"], parent["2000"])
    hi = parent["1000"]
    for n, y in wishes.items():
        out[n]["1500"] = min(hi, max(lo, y))
    return (
        out,
        {
            "influence": ordinary_stream_digest(influence),
            "zero": z,
            "full": q,
            "by_mode": modes,
            "shared": supported,
            "individual_range": [min(prices(cut)), max(prices(cut))],
            "own_sources": len(only),
            "other_sources": len(other),
            "wishes": wishes,
        },
    )


def joint_growth_geometry(env, plan):
    peers = plan[3]
    day = single_origin_quote_phase(env["frame"])
    target = []
    points = {s["id"]: [] for s in peers}
    ys = {s["id"]: [] for s in peers}
    for j, b in ((1, env["base"]), (2, env["refs"]["default"])):
        current = env["current"]
        target.append(log((b["1500"] - current["1500"]) / (b["1000"] - current["1000"])) - day)
        for s in peers:
            h = s["physical_quote"]
            v = s["ordinary"]
            prior = single_origin_quote_phase(s["frame"])
            points[s["id"]].append(log((v[j] - v[0]) / (h[j] - h[0])) - prior)
            ys[s["id"]].append(log((v[3] - v[0]) / (h[j] - h[0])) - prior)
    return (target, points, ys)


def inspect_joint_new_recipient_support_reconstruct(target, pts, weights):
    if min(weights) < -1e-10:
        return False
    return max((abs(sum((w * v[j] for w, v in zip(weights, pts))) - target[j]) for j in (0, 1))) <= 1e-10


def inspect_joint_new_recipient_support_simplexes(target, knots):
    out = []
    ids = list(knots)
    for i in ids:
        if inspect_joint_new_recipient_support_reconstruct(target, [knots[i]], [1.0]):
            out.append([[i], [1.0]])
    for i, j in combinations(ids, 2):
        a, b = (knots[i], knots[j])
        v = [b[k] - a[k] for k in (0, 1)]
        idx = max((0, 1), key=lambda k: abs(v[k]))
        if abs(v[idx]) <= 1e-10:
            continue
        w = (target[idx] - a[idx]) / v[idx]
        weights = [1.0 - w, w]
        if inspect_joint_new_recipient_support_reconstruct(target, [a, b], weights):
            out.append([[i, j], weights])
    for i, j, k in combinations(ids, 3):
        a, b, c = (knots[i], knots[j], knots[k])
        u, v = (b[0] - a[0], b[1] - a[1])
        s, t = (c[0] - a[0], c[1] - a[1])
        det = u * t - v * s
        if abs(det) <= 1e-10 * max(abs(u), abs(v), abs(s), abs(t), 1e-10):
            continue
        x, y = (target[0] - a[0], target[1] - a[1])
        beta = (x * t - y * s) / det
        gamma = (u * y - v * x) / det
        w = [1.0 - beta - gamma, beta, gamma]
        if inspect_joint_new_recipient_support_reconstruct(target, [a, b, c], w):
            out.append([[i, j, k], w])
    return out


def joint_growth_vertices(target, pts):
    ids = list(pts)
    unique = []
    for sub, ws in inspect_joint_new_recipient_support_simplexes(target, pts):
        sparse = {i: max(0.0, w) for i, w in zip(sub, ws)}
        total = sum(sparse.values())
        v = [sparse.get(i, 0.0) / total for i in ids]
        if not any((max((abs(a - b) for a, b in zip(v, other))) <= 1e-10 for other in unique)):
            unique.append(v)
    return unique


def joint_growth_mean_weights(vs):
    return [fmean(c) for c in zip(*vs)]


def joint_growth_stages(env, plan):
    full = [
        single_origin_quote_proposal(env, plan, b, j)
        for j, b in ((1, env["base"]), (2, env["refs"]["default"]))
    ]
    zero = []
    cuts = {}
    for j, b in ((1, env["base"]), (2, env["refs"]["default"])):
        replaced = [
            s | {"ordinary": [*s["ordinary"][:3], s["ordinary"][j]]} if s["role"] == "1000" else s
            for s in env["prior"]
        ]
        alt = env | {"prior": replaced}
        zero.append(single_origin_quote_proposal(alt, single_origin_quote_select(alt), b, j))
    for mode in sorted(plan[2]):
        alt = env | {"prior": [s for s in env["prior"] if (s["role"], s["mode"]) != ("1000", mode)]}
        other = single_origin_quote_select(alt)
        cuts[mode] = (
            None
            if not other
            else [
                single_origin_quote_proposal(alt, other, b, j)
                for j, b in ((1, env["base"]), (2, env["refs"]["default"]))
            ]
        )
    return (full, zero, cuts)


def joint_growth_axis_sets(x, points):
    vs = [[float(i == a) for i in range(len(points))] for a, v in enumerate(points) if abs(v - x) <= 1e-10]
    for a, b in combinations(range(len(points)), 2):
        u, v = (points[a], points[b])
        if abs(u - v) <= 1e-10 or not min(u, v) < x < max(u, v):
            continue
        t = (x - u) / (v - u)
        row = [0.0] * len(points)
        row[a] = 1.0 - t
        row[b] = t
        vs.append(row)
    if not (vs):
        raise ValueError("研究模型的历史、时间或榜序校验未通过")
    return joint_growth_mean_weights(vs)


def joint_growth_individual(j, x, pts, ys):
    bucket = {}
    for i in pts:
        bucket.setdefault(pts[i][j], []).append(ys[i][j])
    if x in bucket:
        return median(bucket[x])
    a = max((v for v in bucket if v < x))
    b = min((v for v in bucket if v > x))
    t = (x - a) / (b - a)
    return (1 - t) * median(bucket[a]) + t * median(bucket[b])


def joint_growth_repriced(env, base, stages_, independent, new, old=True):
    f, z, cuts = stages_
    v = env["current"]["1500"]
    scale = [exp(b - a) for a, b in zip(independent, new)]

    def issue(pair):
        values = [y if s == 1 else v + (y - v) * s for y, s in zip(pair, scale)]
        return old_source_influence_publish_pair(env, values)

    value = issue(f) if old else issue(z)
    if old and len(cuts) >= 2 and all((q is not None and None not in q for q in cuts.values())):
        value = surviving_rule_retain(issue(z), value, [issue(pair) for pair in cuts.values()])
    return min(base["1000"], max(base["2000"], v, value))


def joint_growth_predict(env, active, base):
    out = {n: base.copy() for n in joint_growth_METHODS}
    if not active:
        return (out, {})
    plan = single_origin_quote_select(env)
    target, pts, ys = joint_growth_geometry(env, plan)
    vs = joint_growth_vertices(target, pts)
    if not vs:
        return (out, {})
    ids = list(pts)
    cw = joint_growth_mean_weights(vs)
    dist = [0.0] * len(ids)
    marg = []
    inc = []
    stage = joint_growth_stages(env, plan)
    for j, x in enumerate(target):
        xs = [pts[i][j] for i in ids]
        span = max(xs) - min(xs)
        if span > 1e-10:
            dist = [z + ((a - x) / span) ** 2 for a, z in zip(xs, dist)]
        marg.append(joint_growth_axis_sets(x, xs))
        inc.append(joint_growth_individual(j, x, pts, ys))
    costs = [sum((w * x for w, x in zip(vs_, dist))) for vs_ in vs]
    best = min(costs)
    nw = joint_growth_mean_weights([ws for cost, ws in zip(costs, vs) if cost <= best + 1e-12])

    def outcomes(w1, w2):
        return [sum((a * ys[i][j] for a, i in zip(ws, ids))) for j, ws in enumerate((w1, w2))]

    def price(future, old=True):
        return joint_growth_repriced(env, base, stage, inc, future, old)

    center = outcomes(cw, cw)
    near = outcomes(nw, nw)
    individual_price = price(inc)
    if not (abs(individual_price - base["1500"]) <= 1e-06):
        raise ValueError("研究模型的历史、时间或榜序校验未通过")
    by_vertex = [price(outcomes(v, v)) for v in vs]
    z = base["1500"]
    prices = {
        joint_growth_C: price(center),
        joint_growth_N: price(near),
        joint_growth_A: min(by_vertex) if min(by_vertex) > z else max(by_vertex) if max(by_vertex) < z else z,
        joint_growth_MC: price(outcomes(*marg)),
        joint_growth_ZN: price(target),
        joint_growth_ZO: price(center, False),
        joint_growth_ONE: price([center[0], inc[1]]),
        joint_growth_TWO: price([inc[0], center[1]]),
    }
    for n, y in prices.items():
        out[n]["1500"] = y
    return (
        out,
        {
            "ids": ids,
            "target": target,
            "vertices": vs,
            "center": cw,
            "nearest": nw,
            "marginal": marg,
            "separate": inc,
            "old_stages": stage,
            "vertex_prices": by_vertex,
            "prices": prices,
        },
    )


def substitute_rule_stages(env, base, old, ind, future):
    full, zero, cuts = old
    cur = env["current"]["1500"]
    ref = [env["base"]["1500"], env["seed"], *(v["1500"] for v in env["refs"].values())]
    scalar = [exp(b - a) for a, b in zip(ind, future)]
    details = {}
    for tag, pair in (
        ("full", full),
        ("zero_old", zero),
        *[(key, val) for key, val in cuts.items() if val and None not in val],
    ):
        vals = [v if t == 1 else cur + (v - cur) * t for v, t in zip(pair, scalar)]
        margins = [min((abs(v - y) for y in ref)) for v in vals]
        left = max(env["base"]["2000"], cur, *(v - a for v, a in zip(vals, margins)))
        right = min(env["base"]["1000"], *(v + a for v, a in zip(vals, margins)))
        bid = old_source_influence_publish_pair(env, vals)
        details[tag] = {"feasible": left <= right + 1e-07, "price": bid, "pair": vals}
    raw = details["full"]["price"]
    if len(cuts) >= 2 and all((n in details for n in cuts)):
        raw = surviving_rule_retain(details["zero_old"]["price"], raw, [details[n]["price"] for n in cuts])
    return (min(base["1000"], max(raw, base["2000"], cur)), details)


def substitute_rule_confirm(base, observed, counter):
    s = (observed > base) - (observed < base)
    amt = max(0.0, min([abs(observed - base), *(s * (observed - y) for y in counter)]))
    return base + s * amt


def substitute_rule_consensus(base, values):
    if min(values) > base:
        return min(values)
    if max(values) < base:
        return max(values)
    return base


def formula(env, active, base):
    out = {n: base.copy() for n in substitute_rule_METHODS}
    _, info = joint_growth_predict(env, active, base)
    if not info:
        return (out, {})
    plan = single_origin_quote_select(env)
    target, points, y = joint_growth_geometry(env, plan)
    ids = info["ids"]
    peers = {z["id"]: z for z in plan[3]}
    null = []
    separate = []
    old = info["old_stages"]
    ind = info["separate"]
    for column in (1, 2):
        values = {}
        for i in ids:
            rec = peers[i]["ordinary"]
            f = log((rec[3] - rec[0]) / (rec[column] - rec[0]))
            values[i] = [a - f for a in y[i]]
        null.append(values)
        estimates = [joint_growth_individual(j, target[j], points, values) for j in (0, 1)]
        separate.append(substitute_rule_stages(env, base, old, ind, estimates)[0])
    b = base["1500"]
    tr = {}
    cases = [
        ("center", info["center"]),
        ("nearest", info["nearest"]),
        *((str(i), v) for i, v in enumerate(info["vertices"])),
    ]
    for kind, ws in cases:
        prices = []
        bands = []
        for src in (y, *null):
            fut = [sum((w * src[i][j] for w, i in zip(ws, ids))) for j in (0, 1)]
            val, s = substitute_rule_stages(env, base, old, ind, fut)
            prices.append(val)
            bands.append(s)
        a, u1, u2 = prices
        p1, p2 = separate
        paired = [b + u1 - p1, b + u2 - p2]
        tr[kind] = {
            "observed": a,
            "masked": [u1, u2],
            "confirmed": substitute_rule_confirm(b, a, [u1, u2]),
            "paired": substitute_rule_confirm(b, a, paired),
            "stages": bands,
        }
    vc = [tr[str(i)]["confirmed"] for i in range(len(info["vertices"]))]
    vd = [tr[str(i)]["paired"] for i in range(len(info["vertices"]))]
    ce = tr["center"]
    ne = tr["nearest"]
    a = ce["observed"]
    u1, u2 = ce["masked"]
    p1, p2 = separate
    wishes = {
        substitute_rule_C: ce["confirmed"],
        substitute_rule_D: ce["paired"],
        substitute_rule_NC: ne["confirmed"],
        substitute_rule_ND: ne["paired"],
        substitute_rule_VC: substitute_rule_consensus(b, vc),
        substitute_rule_VD: substitute_rule_consensus(b, vd),
        substitute_rule_C1: substitute_rule_confirm(b, a, [u1]),
        substitute_rule_C2: substitute_rule_confirm(b, a, [u2]),
        substitute_rule_D1: substitute_rule_confirm(b, a, [b + u1 - p1]),
        substitute_rule_D2: substitute_rule_confirm(b, a, [b + u2 - p2]),
    }
    for n, price in wishes.items():
        out[n]["1500"] = price
    return (
        out,
        {
            "weights": ordinary_stream_digest([info["center"], info["nearest"], info["vertices"]]),
            "separate_substitutes": separate,
            "cases": tr,
            "prices": wishes,
        },
    )


def choose_prefix(sources, issue):
    failures = {}
    for name in ("bestdori", "hhwx"):
        pts = [
            p for p in sources.get(name, []) if p["time"] <= issue and p.get("available_at", p["time"]) <= issue
        ]
        try:
            pts = normalize_points(pts)
        except ValueError as exc:
            failures[name] = {"invalid_visible_prefix": str(exc)}
            continue
        if len(pts) >= 2 and pts[-1]["ep"] > 0 and (issue - pts[-1]["time"] <= 3 * 3600000):
            return (pts, name)
        failures[name] = {"points": len(pts), "age_hours": (issue - pts[-1]["time"]) / 3600000 if pts else None}
    raise ValueError("no fresh prefix " + dumps(failures))


def legal(self, ids, q, closed_set):
    if len(ids) != len(set(ids)):
        raise ValueError("来源名单含重复活动")
    missing = sorted(set(ids) - self.records.keys())
    if missing:
        raise ValueError(f"缺少已核验的历史活动JSON {missing}")
    for i in ids:
        v = self.records[i]
        if i == q["event_id"] or v["end_at"] >= q["issue"] or v["available_at"] > q["issue"]:
            raise ValueError(f"历史活动在起报时不可用 CN{i}")
    if closed_set:
        known = {
            i
            for i, v in self.records.items()
            if i != q["event_id"] and v["end_at"] < q["issue"] and (v["available_at"] <= q["issue"])
        }
        if ids != sorted(known, key=lambda i: (self.records[i]["end_at"], i)):
            raise ValueError("包内历史活动或排列与可用赛历不一致")


def previous(self, i, remaining):
    e = self.event(i)
    start, end = (e["start_at"], e["end_at"])
    role = "1000" if e["era"] == "voice1000" else "1500"
    vals = {}
    available = max(end, e["available_at"])
    for channel, t in paths_tier_map(role).items():
        src = e["tiers"].get(t)
        w = public_frame_earlier_pair(src["points"], start, end, end - remaining) if src else None
        if not w:
            continue
        y = src["label"]
        if y["ep"] <= w["nodes"][-1][1]:
            continue
        vals[channel] = w | {
            "y": (y["ep"] - w["nodes"][-1][1]) / w["scale"],
            "final": y["ep"],
            "label_at": y["time"],
        }
        available = max(available, y["time"])
    if all((c in vals for c in ("500", "voice", "2000"))):
        return {
            "id": i,
            "duration": end - start,
            "role": role,
            "end": end,
            "available": available,
            "series": vals,
        }
    return None


def raw_board_synced(nodes, names, providers):
    if any((nodes.get(n) is None for n in names)):
        return False
    known = {providers.get(n) for n in names} - {None}
    return len(known) <= 1 and all(
        (
            max((nodes[n]["nodes"][k][0] for n in names)) - min((nodes[n]["nodes"][k][0] for n in names))
            <= 15000
            for k in (0, 1)
        )
    )


def physical_evidence(self, q, target, providers):
    if q["role"] != "1500" or target.get("2000") is None:
        return ([], [])
    rem = q["end"] - q["issue"]
    duration = round((q["end"] - q["start"]) / 60000)
    lower = []
    old = []
    ids = set(q["history_ids"])
    for i in q["history_ids"]:
        meta = self.catalog.records[i]
        if (
            meta["event_type"] != q["type"]
            or abs(round((meta["end_at"] - meta["start_at"]) / 60000) - duration) > 1441
        ):
            continue
        rec = self.closed_labels(i, q, ids)
        if not rec:
            continue
        frames, source = self.frame(i, rem)
        f = frames.get("2000")
        if not f:
            continue
        cur = f["nodes"][-1][1]
        values = [z["ep"] for z in rec["labels"].values()]
        if min(values) <= cur:
            continue
        scales = [(v - cur) / f["scale"] for v in values]
        lower.append({"id": i, "known": rec["known"], "scales": scales})
        if (
            meta["era"] != "voice1000"
            or not raw_board_synced(target, ("500", "1500", "2000"), providers)
            or (not raw_board_synced(frames, ("500", "1000", "2000"), source))
        ):
            continue
        headers = [t[str(i)] for t in (self.upper, self.voice)]
        if any((z["known"] > q["issue"] or z["end"] >= q["issue"] for z in headers)):
            continue
        if any((z["object"] != meta["object_sha256"] or z["role"] != "1000" for z in headers)):
            raise ValueError("旧普通语音活动身份不一致")
        e = self.catalog.event(i)
        k = {}
        for t in ("500", "1000", "2000"):
            lab = e["tiers"][t].get("label")
            if not lab or max(lab["time"], lab.get("available_at", lab["time"])) > q["issue"]:
                break
            k[t] = (lab["ep"] - frames[t]["nodes"][-1][1]) / frames[t]["scale"]
        if len(k) == 3 and min(k.values()) > 0:
            old.append(
                {
                    "id": i,
                    "known": max((z["known"] for z in headers)),
                    "u5": k["500"] / k["2000"],
                    "uv": k["1000"] / k["2000"],
                }
            )
    return (lower, old)


def frame(self, i, rem):
    e = self.catalog.event(i)
    tall = ("500", "1000", "2000") if e["era"] == "voice1000" else ("2000",)
    frames = {}
    sources = {}
    for t in tall:
        d = e["tiers"].get(t)
        if d:
            frames[t] = public_frame_earlier_pair(d["points"], e["start_at"], e["end_at"], e["end_at"] - rem)
            sources[t] = d.get("source", e.get("source"))
    return (frames, sources)


"""R203 历史输入。仅展开模型会访问的时窗和历史签价，所有来源均与当前场隔离。"""

HOUR = 3600000


@lru_cache(maxsize=1)
def load():
    packed = Path(__file__).with_name("history203.json.gz").read_bytes()
    if sha256(packed).hexdigest() != "53df33c4cfe6abe613513c645e72067c953c30d44c4f071101521be21d6bf3d6":
        raise ValueError("研究模型的历史文件摘要不符")
    raw = gzip.decompress(packed)
    if sha256(raw).hexdigest() != "618a94c0119918c0f4443db48ff5bc1184e04753092fd99c3a66e9bad618beba":
        raise ValueError("研究模型的历史内容摘要不符")
    bundle = json.loads(raw)
    for event in bundle["events"].values():
        for level in event["tiers"].values():
            level["points"] = points(level["points"])
    return bundle


def points(rows):
    return [{"time": t, "ep": v, "available_at": a} for t, v, a in rows]


# 所有历史读操作共享由本次可见名单限定的活动集合。
class Catalog:
    legal = legal
    previous = previous

    def __init__(self, bundle):
        self.bundle = bundle
        self.records = {int(i): meta for i, meta in bundle["index"]["records"].items()}
        self.allowed = set()

    def bind(self, q):
        self.legal(q["history_ids"], q, True)
        self.allowed = set(q["history_ids"])

    def event(self, i):
        if i not in self.allowed:
            raise ValueError("请求了本期或不可见的历史活动")
        return self.bundle["events"][str(i)]


class Bank:
    frame = frame
    physical_evidence = physical_evidence

    def __init__(self, bundle):
        self.catalog = Catalog(bundle)
        self.upper = bundle["index"]["upper_headers"]
        self.voice = bundle["index"]["voice_headers"]
        self.version = "R203-20261206"

    def closed_labels(self, i, q, ids):
        z = self.catalog.bundle["lower"].get(str(i))
        if (
            i in ids
            and i != q["event_id"]
            and z
            and z["known"] <= q["issue"]
            and z["end"] < q["issue"]
            and all(v["time"] <= q["issue"] for v in z["labels"].values())
        ):
            return z


class Prior:
    def __init__(self, bundle):
        self.bundle = bundle

    def cut(self, i, t, h, at, start):
        inputs = self.bundle["cuts"].get(f"{i}/{t}", {})
        options = {name: points(rows) for name, (_, rows) in inputs.items()}
        try:
            seq, name = choose_prefix(options, at)
        except ValueError:
            return None

        def point(clock):
            z = next(
                (
                    x
                    for x in reversed(seq)
                    if start <= x["time"] <= clock and x.get("available_at", x["time"]) <= clock
                ),
                None,
            )
            if z and clock - z["time"] <= 90 * 60000:
                return [z["time"], z["ep"], z.get("available_at", z["time"])]

        latest = point(at)
        if latest:
            return {
                "source": name,
                "sha": inputs[name][0],
                "nodes": [point(at - 48 * HOUR), point(at - 24 * HOUR), latest],
            }

    def earlier(self, q, bank):
        visible = bank.catalog.allowed
        groups = self.bundle["prior"][str(q["horizon"])]
        return [
            {
                int(i): z
                for i, z in group.items()
                if int(i) in visible and z.get("known", z.get("issue")) <= q["issue"]
            }
            for group in groups[:3]
        ]


def calibration(q, bank, bundle, overrides=None):
    rows = bundle["prior"][str(q["horizon"])][3]
    return [z for z in rows if z["id"] in bank.catalog.allowed and z["known"] <= q["issue"]]


def stock_for(q, bundle):
    # 只恢复旧场已签发且已结算的状态，绝不使用本期的归档报价。
    stream, core = Stream(), Core()
    stock, cache, seen, nodes = {}, {}, set(), {}
    for head, inc, price, native, node, links in bundle["archive"]:
        i, h = head["id"], head["h"]
        if i not in q["history_ids"] or not head["issue"] < head["end"] < q["issue"]:
            continue
        seen.add(i)
        key = i, h
        stock[key] = head
        stream.prices[key] = price
        cache[key] = (
            native | {"u": {t: {int(n): v for n, v in ds.items()} for t, ds in native["u"].items()}},
            inc,
        )
        if node:
            core.outer.past[h].append(node["ev"])
            nodes[key] = node | {"ids": set(node["ids"])}
            if links is not None:
                core.temporal.donors[key] = (
                    nodes[i, h + 24],
                    nodes[key],
                    {k: {tuple(v) for v in vs} for k, vs in links.items()},
                )
    return stream, stock, cache, seen, core
