from __future__ import annotations

import json

import pytest

from agent.profile_manager import handle_request
from agent.realtime.profile_store import RealtimeProfileStore
from tests.test_realtime_profile import SIGNATURE, payload


def test_runtime_options_does_not_enumerate_profile_files(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("lightweight runtime options operation enumerated profiles")
    monkeypatch.setattr(RealtimeProfileStore, "list_profiles", unexpected)
    result = handle_request({"operation": "runtime-options"}, root=tmp_path)
    assert result["runtime_options"]["bestdori_auto_update_enabled"] is True
    assert result["runtime_options"]["bestdori_auto_update_interval_hours"] == 24
    assert not (tmp_path / "selection.json").exists()


def test_live_boost_switch_roundtrip_preserves_false_and_target_when_other_setting_changes(tmp_path):
    initial = handle_request({"operation": "runtime-options"}, root=tmp_path)["runtime_options"]
    assert initial["live_boost_settings_enabled"] is True
    initial.update(live_boost_settings_enabled=False, live_boost_target=2)
    handle_request({"operation": "update-runtime-options", "runtime_options": initial}, root=tmp_path)
    restored = handle_request({"operation": "runtime-options"}, root=tmp_path)["runtime_options"]
    assert restored["live_boost_settings_enabled"] is False
    assert restored["live_boost_target"] == 2
    restored["skip_result_check"] = True
    handle_request({"operation": "update-runtime-options", "runtime_options": restored}, root=tmp_path)
    options = RealtimeProfileStore(tmp_path).runtime_options()
    assert options["live_boost_settings_enabled"] is False and options["live_boost_target"] == 2


@pytest.mark.parametrize("bad", [0, 1, "false", None])
def test_live_boost_switch_rejects_non_boolean_values_without_saving(tmp_path, bad):
    with pytest.raises(ValueError, match="live_boost_settings_enabled"):
        handle_request({"operation": "update-runtime-options", "runtime_options": {
            "live_boost_settings_enabled": bad,
        }}, root=tmp_path)
    assert not (tmp_path / "selection.json").exists()


def test_list_reports_automatic_selection_and_full_records(tmp_path):
    store = RealtimeProfileStore(tmp_path)
    profile = payload(difficulty="Expert", accepted=True)
    profile["rehearsals"] = [{"song_id": "song-1", "passed": True}]
    path = store.write(profile)

    result = handle_request(
        {"operation": "list", "difficulty": "Easy", "environment": SIGNATURE.to_mapping()},
        root=tmp_path,
    )

    assert result["selection"] == {"mode": "auto", "profile": path.name, "source_difficulty": "Expert"}
    assert result["profiles"][0]["rehearsals"][0]["song_id"] == "song-1"


def test_pin_unpin_and_update_round_trip(tmp_path):
    store = RealtimeProfileStore(tmp_path)
    path = store.write(payload(difficulty="Hard", accepted=True))

    pinned = handle_request(
        {"operation": "pin", "difficulty": "Easy", "profile": path.name}, root=tmp_path
    )
    assert pinned["pinned"]["Easy"] == path.name

    updated = handle_request(
        {
            "operation": "update-settings",
            "profile": path.name,
            "settings": {
                "target_fps": 60,
                "timing_offset_ms": -3,
                "frame_timeout_ms": 150,
                "playfield_timeout_ms": 1500,
            },
        },
        root=tmp_path,
    )
    assert updated["profile"]["accepted"] is False

    unpinned = handle_request(
        {"operation": "unpin", "difficulty": "Easy"}, root=tmp_path
    )
    assert "Easy" not in unpinned["pinned"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("target_fps", 14),
        ("target_fps", 241),
        ("timing_offset_ms", -251),
        ("timing_offset_ms", 251),
        ("frame_timeout_ms", 49),
        ("frame_timeout_ms", 5001),
        ("playfield_timeout_ms", 10001),
    ],
)
def test_update_rejects_out_of_range_settings(tmp_path, field, value):
    store = RealtimeProfileStore(tmp_path)
    path = store.write(payload(accepted=True))
    settings = {
        "target_fps": 60,
        "timing_offset_ms": 0,
        "frame_timeout_ms": 150,
        "playfield_timeout_ms": 1500,
    }
    settings[field] = value

    with pytest.raises(ValueError):
        handle_request(
            {"operation": "update-settings", "profile": path.name, "settings": settings},
            root=tmp_path,
        )

    assert store.load(path.name)["accepted"] is True


def test_update_rejects_playfield_timeout_below_frame_timeout(tmp_path):
    store = RealtimeProfileStore(tmp_path)
    path = store.write(payload(accepted=True))

    with pytest.raises(ValueError, match="playfield_timeout_ms"):
        handle_request(
            {
                "operation": "update-settings",
                "profile": path.name,
                "settings": {
                    "target_fps": 60,
                    "timing_offset_ms": 0,
                    "frame_timeout_ms": 500,
                    "playfield_timeout_ms": 499,
                },
            },
            root=tmp_path,
        )


@pytest.mark.parametrize("operation", ["pin", "update-settings"])
def test_manager_rejects_profile_path_traversal(tmp_path, operation):
    request = {"operation": operation, "difficulty": "Easy", "profile": "../secret.json"}
    if operation == "update-settings":
        request["settings"] = {
            "target_fps": 60,
            "timing_offset_ms": 0,
            "frame_timeout_ms": 150,
            "playfield_timeout_ms": 1500,
        }

    with pytest.raises(ValueError, match="profiles 目录"):
        handle_request(request, root=tmp_path)


def test_selection_state_is_written_atomically(tmp_path):
    store = RealtimeProfileStore(tmp_path)
    path = store.write(payload(difficulty="Expert", accepted=True))

    store.pin("Easy", path.name)

    state = json.loads((tmp_path / "selection.json").read_text(encoding="utf-8"))
    assert state == {
        "version": 1,
        "pinned": {"Easy": path.name},
        "runtime_options": {
            "skip_process_conflict_cleanup": False,
            "skip_result_check": False,
            "live_boost_settings_enabled": True,
            "live_boost_target": 3,
            "note_speed_settings_enabled": True,
            "chart_prediction_enabled": True,
            "chart_predict_presses": True,
            "high_resolution_enabled": False,
            "native_realtime_enabled": False,
            "native_life_feedback_enabled": False,
            "native_wait_jitter_filter_enabled": False,
            "native_random_great_enabled": False,
            "native_life_feedback_initial_step_ms": 45,
            "native_random_great_base_percent": 2.0,
            "native_random_great_level_start": 26,
            "native_random_great_per_level_percent": 1.0,
            "native_random_great_max_percent": 10.0,
            "native_random_great_offset_ms": 60,
            "cooperative_jitter_enabled": True,
            "cooperative_member_loading_guard_enabled": True,
            "bestdori_auto_update_enabled": True,
            "bestdori_auto_update_interval_hours": 24,
            "play_failure_retry_count": 1,
            "calibration_note_speeds": {
                "Easy": 2.0,
                "Normal": 2.0,
                "Hard": 2.0,
                "Expert": 5.0,
                "Special": 5.0,
            },
        },
    }
    assert not list(tmp_path.glob("*.tmp"))


def test_runtime_options_default_and_atomic_update_do_not_invalidate_profile(tmp_path):
    store = RealtimeProfileStore(tmp_path)
    path = store.write(payload(accepted=True))

    listed = handle_request(
        {"operation": "list", "difficulty": "Easy", "environment": SIGNATURE.to_mapping()},
        root=tmp_path,
    )
    assert listed["runtime_options"] == {
        "skip_process_conflict_cleanup": False,
        "skip_result_check": False,
        "live_boost_settings_enabled": True,
        "live_boost_target": 3,
        "note_speed_settings_enabled": True,
        "chart_prediction_enabled": True,
            "chart_predict_presses": True,
            "high_resolution_enabled": False,
            "native_realtime_enabled": False,
            "native_life_feedback_enabled": False,
            "native_wait_jitter_filter_enabled": False,
            "native_random_great_enabled": False,
            "native_life_feedback_initial_step_ms": 45,
            "native_random_great_base_percent": 2.0,
            "native_random_great_level_start": 26,
            "native_random_great_per_level_percent": 1.0,
            "native_random_great_max_percent": 10.0,
            "native_random_great_offset_ms": 60,
            "cooperative_jitter_enabled": True,
            "cooperative_member_loading_guard_enabled": True,
            "bestdori_auto_update_enabled": True,
            "bestdori_auto_update_interval_hours": 24,
            "play_failure_retry_count": 1,
            "calibration_note_speeds": {
            "Easy": 2.0,
            "Normal": 2.0,
            "Hard": 2.0,
            "Expert": 5.0,
            "Special": 5.0,
        },
    }

    result = handle_request(
        {
            "operation": "update-runtime-options",
            "runtime_options": {
                "native_life_feedback_initial_step_ms": 37,
                "calibration_note_speeds": {
                    "Easy": 1.5,
                    "Normal": 2.5,
                    "Hard": 3.5,
                    "Expert": 5.0,
                    "Special": 5.5,
                },
            },
        },
        root=tmp_path,
    )
    assert result["runtime_options"]["calibration_note_speeds"]["Hard"] == 3.5
    assert result["runtime_options"]["native_life_feedback_initial_step_ms"] == 37
    assert store.runtime_options()["native_life_feedback_initial_step_ms"] == 37
    assert store.load(path.name)["accepted"] is True
    assert not list(tmp_path.glob("*.tmp"))


def test_list_ignores_legacy_profile_visual_fields(tmp_path):
    store = RealtimeProfileStore(tmp_path)
    legacy_environment = SIGNATURE.to_mapping()
    legacy_environment.update({
        "note_skin_type": 7,
        "tap_effect": 5,
        "judgement_assist_effect": True,
    })
    store.write(payload(environment=legacy_environment, accepted=True))
    current_environment = SIGNATURE.to_mapping()

    result = handle_request(
        {
            "operation": "list",
            "difficulty": "Easy",
            "environment": current_environment,
        },
        root=tmp_path,
    )

    assert result["profiles"][0]["environment_match"] is True
    assert result["selection"]["profile"] == result["profiles"][0]["filename"]


def test_legacy_life_protection_options_are_dropped_on_write(tmp_path):
    result = handle_request(
        {
            "operation": "update-runtime-options",
            "runtime_options": {
                "life_safety_enabled": True,
                "life_exit_threshold": 200,
                "rehearsal_ignore_life_safety": False,
            },
        },
        root=tmp_path,
    )

    assert "life_safety_enabled" not in result["runtime_options"]
    assert "life_exit_threshold" not in result["runtime_options"]
    assert "rehearsal_ignore_life_safety" not in result["runtime_options"]


@pytest.mark.parametrize("skip_result_check", [0, 1, "false", None])
def test_runtime_options_reject_non_boolean_skip_result_check(
    tmp_path,
    skip_result_check,
):
    with pytest.raises(ValueError, match="skip_result_check"):
        handle_request(
            {
                "operation": "update-runtime-options",
                "runtime_options": {"skip_result_check": skip_result_check},
            },
            root=tmp_path,
        )


@pytest.mark.parametrize(
    ("difficulty", "expected"),
    [
        ("Easy", ("Easy", "Normal", "Hard", "Expert", "Special")),
        ("Normal", ("Normal", "Hard", "Expert", "Special")),
        ("Hard", ("Hard", "Expert", "Special")),
        ("Expert", ("Expert", "Special")),
        ("Special", ("Special", "Expert")),
    ],
)
def test_expert_and_special_share_the_high_difficulty_compatibility_tier(
    difficulty,
    expected,
):
    assert RealtimeProfileStore.compatible_difficulties(difficulty) == expected


def test_special_task_can_pin_expert_profile(tmp_path):
    store = RealtimeProfileStore(tmp_path)
    path = store.write(payload(difficulty="Expert", accepted=True))

    result = handle_request(
        {"operation": "pin", "difficulty": "Special", "profile": path.name},
        root=tmp_path,
    )

    assert result["pinned"]["Special"] == path.name


def test_special_auto_selection_prefers_exact_difficulty_before_expert(tmp_path):
    store = RealtimeProfileStore(tmp_path)
    expert = store.write(payload(difficulty="Expert", accepted=True))
    special = store.write(payload(difficulty="Special", accepted=True))

    result = handle_request(
        {
            "operation": "list",
            "difficulty": "Special",
            "environment": SIGNATURE.to_mapping(),
        },
        root=tmp_path,
    )

    assert result["selection"]["profile"] == special.name
    assert result["selection"]["profile"] != expert.name


@pytest.mark.parametrize("retry_count", [0, 1, 4, 99])
def test_runtime_options_accept_new_retry_limit(tmp_path, retry_count):
    handle_request({"operation": "update-runtime-options", "runtime_options": {
        "play_failure_retry_count": retry_count,
    }}, root=tmp_path)
    assert RealtimeProfileStore(tmp_path).runtime_options()["play_failure_retry_count"] == retry_count


@pytest.mark.parametrize("retry_count", [-1, 100, True, 1.5, "two"])
def test_runtime_options_reject_invalid_play_failure_retry_count(
    tmp_path,
    retry_count,
):
    with pytest.raises(ValueError, match="play_failure_retry_count"):
        handle_request(
            {
                "operation": "update-runtime-options",
                "runtime_options": {
                    "play_failure_retry_count": retry_count,
                },
            },
            root=tmp_path,
        )
