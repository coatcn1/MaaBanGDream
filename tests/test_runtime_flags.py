from __future__ import annotations

import pytest

from agent.realtime import chart_repository
from agent.realtime.chart_repository import LocalChartRepository
from agent.realtime.runtime_flags import (
    DISABLE_REGIONAL_LEVEL_DRIFT_ARG,
    REGIONAL_LEVEL_DRIFT_TRIAL_ARG,
)

from agent.realtime import runtime_flags
from agent.realtime.profile_store import RealtimeProfileStore
from agent.realtime.runtime_flags import (
    COOPERATIVE_MEMBER_LOADING_GUARD_TRIAL_ARG,
    COOPERATIVE_MEMBER_LOADING_GUARD_TRIAL_ENV,
    DISABLE_NATIVE_TIMING_COMPENSATION_ARG,
    NATIVE_TIMING_TRIAL_ARG,
    configure_agent_runtime_flags,
    cooperative_member_loading_guard_enabled,
    native_timing_compensation_enabled,
)


@pytest.fixture(autouse=True)
def isolated_runtime_store(monkeypatch, tmp_path):
    monkeypatch.setattr(runtime_flags, "_visual_observe_only", False)
    monkeypatch.setattr(runtime_flags, "_visual_joint", False)
    monkeypatch.setattr(runtime_flags, "_visual_severe", False)
    monkeypatch.setattr(runtime_flags, "_adaptive_random_great", False)
    monkeypatch.setattr(runtime_flags, "_continuous_fast", False)
    monkeypatch.setattr(runtime_flags, "_feedback_priority", False)
    monkeypatch.setattr(runtime_flags, "_early_feedback", False)
    monkeypatch.setattr(runtime_flags, "_recovery_guard", False)
    monkeypatch.setattr(runtime_flags, "_native_timing_trial_enabled", runtime_flags._native_timing_trial_enabled)
    monkeypatch.setattr(chart_repository, "_regional_level_drift_trial_configured", None)
    monkeypatch.delenv(chart_repository.REGIONAL_LEVEL_DRIFT_TRIAL_ENV, raising=False)
    store = RealtimeProfileStore(tmp_path)
    monkeypatch.setattr(runtime_flags, "RealtimeProfileStore", lambda root: store)
    return store


@pytest.mark.parametrize("args,expected", [
    ([], False), (["--visual-joint-feedback"], True),
    (["--visual-joint-feedback", "--visual-observe-only"], False),
])
def test_joint_requires_explicit_opt_in_and_observation_wins(args, expected):
    assert configure_agent_runtime_flags(args)["visual_joint"] is expected
    assert runtime_flags.visual_joint_enabled() is expected
    configure_agent_runtime_flags([])
    assert not runtime_flags.visual_joint_enabled()


@pytest.mark.parametrize("args,expected", [
    ([], False), (["--visual-severe-recovery"], False), (["--visual-joint-feedback"], False),
    (["--visual-joint-feedback", "--visual-severe-recovery"], True),
    (["--visual-joint-feedback", "--visual-severe-recovery", "--visual-observe-only"], False),
])
def test_severe_requires_both_development_flags(args, expected):
    assert configure_agent_runtime_flags(args)["visual_severe"] is expected
    assert runtime_flags.visual_severe_enabled() is expected
    configure_agent_runtime_flags([])
    assert not runtime_flags.visual_severe_enabled()


def test_visual_observation_is_process_local_and_independent_of_timing(monkeypatch):
    monkeypatch.setenv("MAABANGDREAM_VISUAL_OBSERVE_ONLY", "1")
    assert configure_agent_runtime_flags([])["visual_observe_only"] is False
    flags = configure_agent_runtime_flags(
        ["--visual-observe-only", DISABLE_NATIVE_TIMING_COMPENSATION_ARG]
    )
    assert flags["visual_observe_only"] is True
    assert runtime_flags.visual_observe_only_enabled()
    assert not native_timing_compensation_enabled()
    configure_agent_runtime_flags([])
    assert not runtime_flags.visual_observe_only_enabled()


@pytest.mark.parametrize("great,fast", [(False, False), (True, False), (False, True), (True, True)])
def test_development_feedback_switches_are_independent(great, fast):
    args = ["--adaptive-random-great"] if great else []
    if fast:
        args.append("--continuous-fast-feedback")
    flags = configure_agent_runtime_flags(args)
    assert runtime_flags.adaptive_random_great_enabled() is flags["adaptive_random_great"] is great
    assert runtime_flags.continuous_fast_enabled() is flags["continuous_fast"] is fast
    configure_agent_runtime_flags([])
    assert not runtime_flags.adaptive_random_great_enabled()
    assert not runtime_flags.continuous_fast_enabled()
    assert not runtime_flags.feedback_priority_enabled()


def test_recovery_guard_requires_explicit_launch_flag():
    assert not runtime_flags.configure_agent_runtime_flags([])['recovery_guard']
    try:
        assert runtime_flags.configure_agent_runtime_flags(['--recovery-guard'])['recovery_guard']
        assert runtime_flags.recovery_guard_enabled()
    finally:
        runtime_flags.configure_agent_runtime_flags([])


def test_early_feedback_requires_explicit_agent_argument():
    assert not configure_agent_runtime_flags([])["early_feedback"]
    assert configure_agent_runtime_flags(["--early-feedback"])["early_feedback"]
    assert runtime_flags.early_feedback_enabled()
    configure_agent_runtime_flags(["--feedback-priority"])
    assert not runtime_flags.early_feedback_enabled()


def test_feedback_priority_is_opt_in_without_enabling_other_candidates():
    flags = configure_agent_runtime_flags(["--feedback-priority"])
    assert flags["feedback_priority"] is runtime_flags.feedback_priority_enabled() is True
    assert not (runtime_flags.adaptive_random_great_enabled() or runtime_flags.continuous_fast_enabled())
    configure_agent_runtime_flags([])
    assert not runtime_flags.feedback_priority_enabled()


def test_native_timing_trial_can_be_enabled_by_agent_argument(monkeypatch):
    monkeypatch.delenv("MAABANGDREAM_NATIVE_TIMING_TRIAL", raising=False)

    report = configure_agent_runtime_flags([NATIVE_TIMING_TRIAL_ARG])

    assert report["native_timing_compensation"] is True
    assert native_timing_compensation_enabled() is True


def test_native_timing_compensation_defaults_to_enabled(monkeypatch):
    monkeypatch.delenv("MAABANGDREAM_NATIVE_TIMING_TRIAL", raising=False)

    report = configure_agent_runtime_flags([])

    assert report["native_timing_compensation"] is True
    assert native_timing_compensation_enabled() is True


def test_native_timing_compensation_can_be_disabled_for_diagnosis(monkeypatch):
    monkeypatch.delenv("MAABANGDREAM_NATIVE_TIMING_TRIAL", raising=False)

    report = configure_agent_runtime_flags(
        [DISABLE_NATIVE_TIMING_COMPENSATION_ARG]
    )

    assert report["native_timing_compensation"] is False
    assert native_timing_compensation_enabled() is False


def test_cooperative_loading_guard_defaults_enabled_without_trial(monkeypatch):
    monkeypatch.delenv(COOPERATIVE_MEMBER_LOADING_GUARD_TRIAL_ENV, raising=False)
    report = configure_agent_runtime_flags([])
    assert report["cooperative_member_loading_guard_enabled"] is True
    assert report["deprecated_cooperative_member_loading_guard_trial_requested"] is False
    assert cooperative_member_loading_guard_enabled()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("argument", [False, True])
@pytest.mark.parametrize("environment", [False, True])
def test_deprecated_loading_guard_trial_never_overrides_persisted_value(
    monkeypatch, isolated_runtime_store, enabled, argument, environment,
):
    isolated_runtime_store.update_runtime_options({"cooperative_member_loading_guard_enabled": enabled})
    monkeypatch.setenv(COOPERATIVE_MEMBER_LOADING_GUARD_TRIAL_ENV, "1" if environment else "0")
    report = configure_agent_runtime_flags([COOPERATIVE_MEMBER_LOADING_GUARD_TRIAL_ARG] if argument else [])
    assert report["cooperative_member_loading_guard_enabled"] is enabled
    assert report["deprecated_cooperative_member_loading_guard_trial_requested"] is (argument or environment)
    assert "cooperative_member_loading_guard_trial" not in report
    assert cooperative_member_loading_guard_enabled() is enabled


def test_regional_level_drift_defaults_enabled_without_trial(tmp_path):
    report = configure_agent_runtime_flags([])
    assert report["regional_level_drift_trial"] is True
    assert LocalChartRepository(tmp_path).regional_level_drift_enabled is True
    assert LocalChartRepository(tmp_path, regional_level_drift_enabled=False).regional_level_drift_enabled is False


@pytest.mark.parametrize("environment,arguments,enabled", [
    ("0", [], False),
    ("1", [], True),
    ("0", [REGIONAL_LEVEL_DRIFT_TRIAL_ARG], True),
    ("1", [DISABLE_REGIONAL_LEVEL_DRIFT_ARG], False),
    ("1", [REGIONAL_LEVEL_DRIFT_TRIAL_ARG, DISABLE_REGIONAL_LEVEL_DRIFT_ARG], False),
])
def test_regional_level_drift_explicit_disable_and_legacy_enable(
    monkeypatch, tmp_path, environment, arguments, enabled,
):
    monkeypatch.setenv(chart_repository.REGIONAL_LEVEL_DRIFT_TRIAL_ENV, environment)
    report = configure_agent_runtime_flags(arguments)
    assert report["regional_level_drift_trial"] is enabled
    repository = LocalChartRepository(tmp_path)
    assert repository.regional_level_drift_enabled is enabled
    monkeypatch.setenv(chart_repository.REGIONAL_LEVEL_DRIFT_TRIAL_ENV, "0" if enabled else "1")
    assert LocalChartRepository(tmp_path).regional_level_drift_enabled is enabled
    assert repository.regional_level_drift_enabled is enabled


def test_release_template_enables_native_feedback_and_keeps_user_gates():
    import json
    from pathlib import Path

    from agent.realtime.task_opening_offset import opening_trial_enabled
    from scripts.check_release_package import validate_agent_arguments

    interface = json.loads((Path(__file__).parents[1] / "interface.json").read_text(encoding="utf-8"))
    assert not validate_agent_arguments(interface)
    args = interface["agent"]["child_args"]
    flags = configure_agent_runtime_flags(args[1:])
    for name in ("adaptive_random_great", "early_feedback", "recovery_guard", "feedback_priority",
                 "continuous_fast", "visual_joint", "visual_severe", "native_timing_compensation",
                 "regional_level_drift_trial"):
        assert flags[name], name
    for enabled, rehearsal, expected in [(True, False, True), (False, False, False), (True, True, False)]:
        assert opening_trial_enabled(native=True, rehearsal=rehearsal, params={},
                                     runtime_options={"native_life_feedback_enabled": enabled}) is expected
    for i in range(1, len(args)):
        assert validate_agent_arguments({"agent": {"child_args": args[:i] + args[i + 1:]}})
    assert validate_agent_arguments({"agent": {"child_args": [args[0]]}})
