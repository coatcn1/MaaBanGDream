from __future__ import annotations

import sys

from maa.agent.agent_server import AgentServer
from maa.tasker import Tasker

from framework_logging import configure_framework_logging

from realtime.runtime_flags import (
    configure_agent_runtime_flags,
    native_wait_jitter_trial_enabled,
)

import common_recover  # noqa: F401 - registration happens at import time
import live_select  # noqa: F401 - registration happens at import time
import task_reporting  # noqa: F401 - registration happens at import time
import foreground_click  # noqa: F401 - registration happens at import time
import process_conflict_guard  # noqa: F401 - registration happens at import time
import manual_flow_recording  # noqa: F401 - registration happens at import time
import realtime.frame_observer  # noqa: F401 - registration happens at import time
import realtime.note_observer  # noqa: F401 - registration happens at import time
import realtime.profile_action  # noqa: F401 - registration happens at import time
import realtime.rehearsal_action  # noqa: F401 - registration happens at import time
import realtime.profile_play_action  # noqa: F401 - registration happens at import time
import realtime.continuous_live_action  # noqa: F401 - registration happens at import time
import realtime.formal_preflight  # noqa: F401 - registration happens at import time
import realtime.calibration_action  # noqa: F401 - registration happens at import time
import realtime.difficulty_action  # noqa: F401 - registration happens at import time
import realtime.stamina_task  # noqa: F401 - 注册任务独立的主页体力门禁
import realtime.runtime_options  # noqa: F401 - registration happens at import time
import realtime.performance_settings_action  # noqa: F401 - registration happens at import time
import realtime.game_effect_settings_action  # noqa: F401 - registration happens at import time
import realtime.random_song_action  # noqa: F401 - registration happens at import time
import realtime.cooperative_action  # noqa: F401 - registration happens at import time
import realtime.versus_action  # noqa: F401 - registration happens at import time
import realtime.medley_action  # noqa: F401 - registration happens at import time
import realtime.daily_free_gacha  # noqa: F401 - registration happens at import time
import realtime.exchange_shop  # noqa: F401 - 注册独立交换所抽箱任务


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Maa Agent socket id is required")
    runtime_flags = configure_agent_runtime_flags(sys.argv[1:-1])
    framework_logging_enabled = configure_framework_logging(Tasker)
    print(
        "Agent runtime flags: "
        "native_timing_compensation="
        f"{runtime_flags['native_timing_compensation']} "
        f"visual_observe_only={runtime_flags['visual_observe_only']} "
        f"visual_joint={runtime_flags['visual_joint']} "
        f"visual_severe={runtime_flags['visual_severe']} "
        f"adaptive_random_great={runtime_flags['adaptive_random_great']} "
        f"recovery_guard={runtime_flags['recovery_guard']} "
        f"early_feedback={runtime_flags['early_feedback']} "
        f"feedback_priority={runtime_flags['feedback_priority']} "
        f"continuous_fast={runtime_flags['continuous_fast']} "
        f"native_wait_jitter_trial={native_wait_jitter_trial_enabled()} "
        "regional_level_drift_enabled="
        f"{runtime_flags['regional_level_drift_trial']} "
        "cooperative_member_loading_guard_enabled="
        f"{runtime_flags['cooperative_member_loading_guard_enabled']} "
        "deprecated_cooperative_member_loading_guard_trial_ignored="
        f"{runtime_flags['deprecated_cooperative_member_loading_guard_trial_requested']} "
        f"maafw_file_logging_enabled={framework_logging_enabled}",
        flush=True,
    )
    AgentServer.start_up(sys.argv[-1])
    AgentServer.join()
    AgentServer.shut_down()


if __name__ == "__main__":
    main()
