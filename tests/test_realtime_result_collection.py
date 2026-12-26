from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from agent.realtime import profile_play_action
from agent.realtime.profile_play_action import (
    ResultCollectionStatus,
    collect_result,
)
from agent.realtime.result_navigation import ResultNavigationOutcome, ResultNavigationStatus
from agent.realtime.result_parser import CooperativeResultParser, LiveResult, ResultParser


@pytest.mark.parametrize("mode,size,expected", [
    ("formal", (1280, 720), ResultParser),
    ("formal", (1920, 1080), ResultParser),
    ("cooperative", (2560, 1440), CooperativeResultParser),
    ("versus", (1920, 1080), ResultParser),
    ("calibration-rehearsal", (1920, 1080), ResultParser),
    ("calibration-formal", (1280, 720), ResultParser),
])
def test_result_layout_and_digit_segmentation_follow_verified_display(mode, size, expected):
    calibration = mode.startswith("calibration-")
    settings = None if calibration else SimpleNamespace(environment=SimpleNamespace(resolution=size))
    params = {"calibration_resolution": list(size)} if calibration else {}
    parser = profile_play_action._result_parser_for_run(mode, settings, params)
    assert type(parser) is expected
    assert parser.high_resolution is (size != (1280, 720))


class Job:
    def __init__(self, value=None):
        self.value = value

    def wait(self):
        return self

    def get(self):
        return self.value


class Controller:
    def __init__(self):
        self.frames = [
            np.zeros((720, 1280, 3), dtype=np.uint8),
            np.ones((720, 1280, 3), dtype=np.uint8),
            np.ones((720, 1280, 3), dtype=np.uint8),
        ]
        self.backs = 0

    def post_screencap(self):
        return Job(self.frames.pop(0))

    def post_click_key(self, key):
        assert key == 4
        self.backs += 1
        return Job()


class Parser:
    def parse(self, image):
        if not image.any():
            raise ValueError("not result")
        return LiveResult(170, 42, 0, 0, 3, 33, 9, .8)


class Clock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_result_collection_checks_each_frame_without_blind_back_input():
    controller = Controller()
    clock = Clock()

    outcome = collect_result(
        controller,
        lambda: False,
        stability_interval_seconds=1,
        parser=Parser(),
        clock=clock.monotonic,
        sleeper=clock.sleep,
        judgement_details_template=None,
    )

    assert outcome.status is ResultCollectionStatus.STABLE
    assert outcome.result.fast == 33
    assert outcome.result.slow == 9
    assert outcome.image.any()
    assert controller.backs == 0


@pytest.mark.parametrize("cooperative_mode", [False, True])
def test_shared_result_collection_never_rechecks_completed_song_title(
    monkeypatch, cooperative_mode,
):
    """单人、挑战、校准、一键实时和协力共用的结算器只消费成绩页。"""
    image = np.zeros((720, 1280, 3), dtype=np.uint8)
    clock = Clock()
    events = []

    class CompletedController:
        def post_screencap(self):
            return Job(image)

        def post_click(self, x, y):
            assert (x, y) == profile_play_action.RESULT_ANIMATION_SKIP_POINT
            events.append("skip")
            return Job()

        def post_click_key(self, key):
            assert key == 4
            events.append("back")
            return Job()

    monkeypatch.setattr(
        profile_play_action, "_template_click_point",
        lambda _image, templates, *_args, **_kwargs: (
            (800, 300) if profile_play_action.JUDGEMENT_DETAILS_TEMPLATE in templates else None
        ),
    )
    monkeypatch.setattr(
        profile_play_action, "recognize_song_title",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("演奏完成后不应重新 OCR 歌曲标题")
        ),
    )
    result = LiveResult(100, 1, 0, 0, 0, 0, 1, .95)
    outcome = collect_result(
        CompletedController(), lambda: False,
        parser=type("CountsParser", (), {"parse": lambda _self, _image: result})(),
        expected_notes=101, robust_navigation=True,
        cooperative_mode=cooperative_mode,
        clock=clock.monotonic, sleeper=clock.sleep,
    )

    assert outcome.status is (
        ResultCollectionStatus.ADVANCED if cooperative_mode else ResultCollectionStatus.STABLE
    )
    if not cooperative_mode:
        assert outcome.result is result
    assert events[-3:] == ["skip", "back", "skip"]


def test_result_collection_backs_through_recognised_rank_page_before_details():
    template = cv2.imread(str(profile_play_action.RESULT_NEXT_TEMPLATE))
    rank_page = np.zeros((720, 1280, 3), dtype=np.uint8)
    height, width = template.shape[:2]
    rank_page[619:619 + height, 927:927 + width] = template
    details = np.ones((720, 1280, 3), dtype=np.uint8)
    frames = [rank_page, details, details]
    clicks = []
    backs = []
    foreground_checks = []

    class RankThenDetailsParser:
        def parse(self, image):
            if image is rank_page:
                # The static rank page can accidentally satisfy the fixed
                # digit crops and look stable.  Its recognised Next marker
                # must take priority over this impossible parse.
                return LiveResult(1888, 1170, 7048, 1481, 4111, 2888, 8888, .8)
            return LiveResult(170, 42, 0, 0, 3, 33, 9, .8)

    class RankThenDetailsController:
        def post_screencap(self):
            return Job(frames.pop(0))

        def post_click(self, x, y):
            clicks.append((x, y))
            return Job()

        def post_click_key(self, key):
            backs.append(key)
            return Job()

    clock = Clock()
    outcome = collect_result(
        RankThenDetailsController(),
        lambda: False,
        parser=RankThenDetailsParser(),
        clock=clock.monotonic,
        sleeper=clock.sleep,
        result_next_click_delay_seconds=0.0,
        before_input=lambda: foreground_checks.append(1),
        judgement_details_template=None,
    )

    assert outcome.status is ResultCollectionStatus.STABLE
    assert outcome.result is not None
    assert clicks == [profile_play_action.RESULT_ANIMATION_SKIP_POINT] * 2
    assert backs == [4]
    assert foreground_checks == [1, 1, 1]


def test_result_collection_rank_navigation_never_uses_coordinates():
    """A false Next-template match must be unable to open achievement list."""
    template = cv2.imread(str(profile_play_action.RESULT_NEXT_TEMPLATE))
    rank_page = np.zeros((720, 1280, 3), dtype=np.uint8)
    height, width = template.shape[:2]
    rank_page[619:619 + height, 927:927 + width] = template
    details = np.ones((720, 1280, 3), dtype=np.uint8)
    frames = [rank_page, details, details]
    backs = []

    class BackOnlyController:
        def post_screencap(self):
            return Job(frames.pop(0))

        def post_click(self, *_point):
            assert _point == profile_play_action.RESULT_ANIMATION_SKIP_POINT
            return Job()

        def post_click_key(self, key):
            backs.append(key)
            return Job()

    clock = Clock()
    outcome = collect_result(
        BackOnlyController(),
        lambda: False,
        parser=Parser(),
        clock=clock.monotonic,
        sleeper=clock.sleep,
        result_next_click_delay_seconds=0,
        stability_interval_seconds=0,
        judgement_details_template=None,
    )

    assert outcome.status is ResultCollectionStatus.STABLE
    assert backs == [4]


def test_judgement_details_identity_wins_over_false_rank_button_match():
    details_template = cv2.imread(
        str(profile_play_action.JUDGEMENT_DETAILS_TEMPLATE)
    )
    rank_template = cv2.imread(str(profile_play_action.RESULT_NEXT_TEMPLATE))
    details = np.zeros((720, 1280, 3), dtype=np.uint8)
    details_height, details_width = details_template.shape[:2]
    rank_height, rank_width = rank_template.shape[:2]
    details[270:270 + details_height, 760:760 + details_width] = (
        details_template
    )
    details[619:619 + rank_height, 927:927 + rank_width] = rank_template

    class DetailsWithFalseButtonController:
        def post_screencap(self):
            return Job(details.copy())

        def post_click(self, *_point):
            assert _point == profile_play_action.RESULT_ANIMATION_SKIP_POINT
            return Job()

        def post_click_key(self, _key):
            raise AssertionError("stable judgement details must not be left")

    class DetailsParser:
        def parse(self, _image):
            return LiveResult(350, 18, 1, 0, 1, 8, 11, .95)

    clock = Clock()
    outcome = collect_result(
        DetailsWithFalseButtonController(),
        lambda: False,
        parser=DetailsParser(),
        expected_notes=370,
        clock=clock.monotonic,
        sleeper=clock.sleep,
        stability_interval_seconds=0,
    )

    assert outcome.status is ResultCollectionStatus.STABLE
    assert outcome.page_state == "judgement-details"


def test_result_collection_waits_through_partial_judgement_marker_animation():
    """Do not Back out while the result labels are still animating in."""
    template = cv2.imread(
        str(profile_play_action.JUDGEMENT_DETAILS_TEMPLATE)
    )
    height, width = template.shape[:2]

    partial_template = template.copy()
    partial_template[round(height * .55):, :] = 255
    loading = np.zeros((720, 1280, 3), dtype=np.uint8)
    loading[270:270 + height, 760:760 + width] = partial_template
    ready = np.zeros((720, 1280, 3), dtype=np.uint8)
    ready[270:270 + height, 760:760 + width] = template

    class AnimatedDetailsController:
        def __init__(self):
            self.frames_seen = 0
            self.backs = []

        def post_screencap(self):
            self.frames_seen += 1
            if self.frames_seen <= 16:
                return Job(loading.copy())
            return Job(ready.copy())

        def post_click_key(self, key):
            self.backs.append(key)
            return Job()

    class AnimatedDetailsParser:
        def parse(self, image):
            if np.array_equal(image, loading):
                raise ValueError("judgement digits are still animating")
            return LiveResult(753, 19, 0, 0, 0, 18, 1, .98)

    controller = AnimatedDetailsController()
    clock = Clock()
    outcome = collect_result(
        controller,
        lambda: False,
        parser=AnimatedDetailsParser(),
        expected_notes=772,
        timeout_seconds=30,
        clock=clock.monotonic,
        sleeper=clock.sleep,
        stability_interval_seconds=1,
    )

    assert outcome.status is ResultCollectionStatus.STABLE
    assert outcome.page_state == "judgement-details"
    assert outcome.result is not None
    assert outcome.result.total == 772
    assert controller.backs == []


def test_result_collection_waits_for_result_transition_before_unknown_back():
    """The score page may stay marker-less while PGGBM counts load."""
    template = cv2.imread(
        str(profile_play_action.JUDGEMENT_DETAILS_TEMPLATE)
    )
    height, width = template.shape[:2]
    loading = np.zeros((720, 1280, 3), dtype=np.uint8)
    ready = np.zeros((720, 1280, 3), dtype=np.uint8)
    ready[270:270 + height, 760:760 + width] = template

    class ResultTransitionController:
        def __init__(self):
            self.frames_seen = 0
            self.backs = []

        def post_screencap(self):
            self.frames_seen += 1
            if self.frames_seen <= 16:
                return Job(loading.copy())
            return Job(ready.copy())

        def post_click_key(self, key):
            self.backs.append(key)
            return Job()

    class ResultTransitionParser:
        def parse(self, _image):
            return LiveResult(753, 19, 0, 0, 0, 18, 1, .98)

    controller = ResultTransitionController()
    clock = Clock()
    outcome = collect_result(
        controller,
        lambda: False,
        parser=ResultTransitionParser(),
        expected_notes=772,
        timeout_seconds=30,
        clock=clock.monotonic,
        sleeper=clock.sleep,
        stability_interval_seconds=1,
    )

    assert outcome.status is ResultCollectionStatus.STABLE
    assert outcome.page_state == "judgement-details"
    assert outcome.result is not None
    assert outcome.result.total == 772
    assert controller.backs == []


def test_result_collection_retries_rank_back_when_first_input_is_ignored():
    template = cv2.imread(str(profile_play_action.RESULT_NEXT_TEMPLATE))
    rank_page = np.zeros((720, 1280, 3), dtype=np.uint8)
    height, width = template.shape[:2]
    rank_page[619:619 + height, 927:927 + width] = template
    details = np.ones((720, 1280, 3), dtype=np.uint8)
    frames = [rank_page, rank_page, details, details]
    backs = []

    class RetryRankController:
        def post_screencap(self):
            return Job(frames.pop(0))

        def post_click(self, *_point):
            assert _point == profile_play_action.RESULT_ANIMATION_SKIP_POINT
            return Job()

        def post_click_key(self, key):
            backs.append(key)
            return Job()

    clock = Clock()
    outcome = collect_result(
        RetryRankController(),
        lambda: False,
        parser=Parser(),
        clock=clock.monotonic,
        sleeper=clock.sleep,
        result_next_click_delay_seconds=0,
        stability_interval_seconds=0,
        judgement_details_template=None,
    )

    assert outcome.status is ResultCollectionStatus.STABLE
    assert backs == [4, 4]


def test_result_collection_stops_without_back_input():
    controller = Controller()

    outcome = collect_result(controller, lambda: True, parser=Parser())

    assert outcome.status is ResultCollectionStatus.STOPPED
    assert controller.backs == 0


def test_result_collection_checks_foreground_before_recognised_input():
    template = cv2.imread(str(profile_play_action.RESULT_NEXT_TEMPLATE))
    rank_page = np.zeros((720, 1280, 3), dtype=np.uint8)
    height, width = template.shape[:2]
    rank_page[100:100 + height, 200:200 + width] = template

    class RankController:
        def post_screencap(self):
            return Job(rank_page)

        def post_click(self, *_point):
            raise AssertionError("foreground guard must run before click")

    controller = RankController()

    def reject_foreign_app():
        raise RuntimeError("foreign foreground")

    try:
        collect_result(
            controller, lambda: False, parser=Parser(),
            before_input=reject_foreign_app,
        )
    except RuntimeError as exc:
        assert "foreign foreground" in str(exc)
    else:
        raise AssertionError("foreground rejection must propagate")



class AnimatingController:
    """Result panel whose numbers count up across screenshots."""

    def __init__(self):
        self.frames = [
            np.full((720, 1280, 3), 1, dtype=np.uint8),
            np.full((720, 1280, 3), 2, dtype=np.uint8),
            np.full((720, 1280, 3), 3, dtype=np.uint8),
            np.full((720, 1280, 3), 3, dtype=np.uint8),
        ]
        self.backs = 0

    def post_screencap(self):
        return Job(self.frames.pop(0))

    def post_click_key(self, key):
        assert key == 4
        self.backs += 1
        return Job()


class AnimatingParser:
    COUNTS = {
        1: LiveResult(1, 0, 0, 0, 0, 1, 0, .9),
        2: LiveResult(120, 9, 0, 0, 1, 10, 2, .9),
        3: LiveResult(374, 24, 0, 0, 6, 23, 1, .9),
    }

    def parse(self, image):
        return self.COUNTS[int(image.flat[0])]


def test_result_collection_waits_for_count_up_animation_to_settle():
    controller = AnimatingController()
    clock = Clock()

    outcome = collect_result(
        controller,
        lambda: False,
        stability_interval_seconds=1,
        parser=AnimatingParser(),
        clock=clock.monotonic,
        sleeper=clock.sleep,
        judgement_details_template=None,
    )

    assert outcome.status is ResultCollectionStatus.STABLE
    assert outcome.result.perfect == 374
    assert outcome.result.miss == 6
    assert int(outcome.image.flat[0]) == 3
    # The panel is already visible, so settling must never press BACK.
    assert controller.backs == 0


def test_unknown_post_result_page_uses_bounded_back_recovery():
    clock = Clock()

    class NoResultController:
        def __init__(self):
            self.esc_times = []

        def post_screencap(self):
            return Job(np.zeros((720, 1280, 3), dtype=np.uint8))

        def post_click(self, *point):
            assert point == profile_play_action.RESULT_ANIMATION_SKIP_POINT
            return Job()

        def post_click_key(self, key):
            assert key == 4
            self.esc_times.append(clock.now)
            return Job()

    class NoResultParser:
        def parse(self, _image):
            raise ValueError("not result")

    controller = NoResultController()
    outcome = collect_result(
        controller,
        lambda: False,
        parser=NoResultParser(),
        clock=clock.monotonic,
        sleeper=clock.sleep,
        unknown_back_grace_seconds=2,
    )

    assert outcome.status is ResultCollectionStatus.BLOCKED
    assert outcome.page_state == "unknown"
    assert controller.esc_times == list(range(2, 14))


def test_result_collection_rejects_stable_impossible_total_against_chart():
    clock = Clock()
    frames = [
        np.full((720, 1280, 3), value, dtype=np.uint8)
        for value in (1, 1, 2, 2)
    ]

    class ExpectedCountController:
        def post_screencap(self):
            return Job(frames.pop(0))

    class ExpectedCountParser:
        def parse(self, image):
            if int(image.flat[0]) == 1:
                return LiveResult(200, 0, 0, 0, 0, 10, 5, .95)
            return LiveResult(320, 5, 0, 0, 1, 10, 5, .95)

    outcome = collect_result(
        ExpectedCountController(),
        lambda: False,
        parser=ExpectedCountParser(),
        expected_notes=326,
        clock=clock.monotonic,
        sleeper=clock.sleep,
        stability_interval_seconds=1,
        judgement_details_template=None,
    )
    assert outcome.status is ResultCollectionStatus.STABLE
    assert outcome.result.total == 326


@pytest.mark.parametrize("read_budget, elapsed", [(3.0, 48.0), (None, 180.0)])
def test_pggbm_numeric_budget_starts_after_navigation(monkeypatch, read_budget, elapsed):
    clock = Clock()
    page = np.ones((720, 1280, 3), dtype=np.uint8)
    parse_times = []

    def identify_after_loading(_controller, _stopping, _identify, *, timeout_seconds, **_kwargs):
        assert timeout_seconds == 180.0
        clock.sleep(45.0)
        return ResultNavigationOutcome(ResultNavigationStatus.IDENTIFIED, image=page, page_state="pggbm")

    class ResultController:
        def post_screencap(self):
            return Job(page)

    class InvalidCountsParser:
        def parse(self, image):
            assert image is page
            parse_times.append(clock.monotonic())
            return LiveResult(377, 1, 0, 0, 2, 0, 1)

    monkeypatch.setattr(profile_play_action, "navigate_result_pages", identify_after_loading)
    monkeypatch.setattr(
        profile_play_action, "_template_click_point",
        lambda _image, templates, *_args, **_kwargs: (
            (800, 300) if profile_play_action.JUDGEMENT_DETAILS_TEMPLATE in templates else None
        ),
    )
    outcome = collect_result(
        ResultController(), lambda: False, parser=InvalidCountsParser(), expected_notes=880,
        robust_navigation=True, timeout_seconds=180.0, pggbm_read_timeout_seconds=read_budget,
        clock=clock.monotonic, sleeper=clock.sleep,
    )

    assert outcome.status is ResultCollectionStatus.TIMED_OUT
    assert outcome.image is page and outcome.result is None
    assert outcome.page_state == "judgement-details-invalid"
    assert outcome.reason == "judgement total 380 does not match chart expected_notes 880"
    assert outcome.elapsed_seconds == pytest.approx(elapsed)
    assert parse_times[0] == 45.0
    if read_budget is not None:
        assert parse_times == [45.0, 46.0, 47.0]


def test_result_collection_uses_expected_total_resolver_before_rejecting():
    clock = Clock()
    frame = np.ones((720, 1280, 3), dtype=np.uint8)

    class ExpectedCountController:
        def post_screencap(self):
            return Job(frame)

    class ExpectedAwareParser:
        resolved_expected_notes = []

        def parse(self, _image):
            return LiveResult(574, 137, 18, 0, 71, 145, 20, .9)

        def resolve_expected_total(self, _image, *, expected_notes, fallback):
            self.resolved_expected_notes.append(expected_notes)
            assert fallback.total == 800
            return LiveResult(574, 137, 18, 10, 71, 145, 20, .9)

    parser = ExpectedAwareParser()
    outcome = collect_result(
        ExpectedCountController(),
        lambda: False,
        parser=parser,
        expected_notes=810,
        stability_interval_seconds=1,
        judgement_details_template=None,
        clock=clock.monotonic,
        sleeper=clock.sleep,
    )

    assert outcome.status is ResultCollectionStatus.STABLE
    assert outcome.result is not None
    assert outcome.result.bad == 10
    assert parser.resolved_expected_notes == [810, 810]


def test_result_collection_never_parses_without_judgement_page_identity():
    clock = Clock()
    rank_like_page = np.full((720, 1280, 3), 17, dtype=np.uint8)

    class RankLikeController:
        def post_screencap(self):
            return Job(rank_like_page)

    class MustNotParseRankPage:
        calls = 0

        def parse(self, _image):
            self.calls += 1
            return LiveResult(1888, 1170, 7048, 1481, 4111, 0, 0, .9)

    parser = MustNotParseRankPage()
    outcome = collect_result(
        RankLikeController(),
        lambda: False,
        parser=parser,
        timeout_seconds=2,
        slow_interval_seconds=1,
        medium_interval_seconds=1,
        clock=clock.monotonic,
        sleeper=clock.sleep,
    )

    assert outcome.status is ResultCollectionStatus.TIMED_OUT
    assert outcome.page_state == "result-loading"
    assert parser.calls == 0


def test_result_collection_parses_only_after_judgement_identity_matches():
    template = cv2.imread(
        str(profile_play_action.JUDGEMENT_DETAILS_TEMPLATE)
    )
    details = np.zeros((720, 1280, 3), dtype=np.uint8)
    height, width = template.shape[:2]
    details[270:270 + height, 760:760 + width] = template
    frames = [details, details]

    class DetailsController:
        def post_screencap(self):
            return Job(frames.pop(0))

    class DetailsParser:
        def parse(self, _image):
            return LiveResult(350, 18, 1, 0, 1, 8, 11, .95)

    clock = Clock()
    outcome = collect_result(
        DetailsController(),
        lambda: False,
        parser=DetailsParser(),
        expected_notes=370,
        stability_interval_seconds=1,
        clock=clock.monotonic,
        sleeper=clock.sleep,
    )

    assert outcome.status is ResultCollectionStatus.STABLE
    assert outcome.page_state == "judgement-details"
    assert outcome.result is not None
    assert outcome.result.total == 370


def test_cooperative_result_cycles_unknown_pages_until_pggbm():
    template = cv2.imread(
        str(profile_play_action.JUDGEMENT_DETAILS_TEMPLATE)
    )
    unknown = np.zeros((720, 1280, 3), dtype=np.uint8)
    pggbm = unknown.copy()
    height, width = template.shape[:2]
    pggbm[270:270 + height, 760:760 + width] = template
    frames = [unknown, unknown, pggbm]
    actions = []

    class CooperativeResultController:
        def post_screencap(self):
            actions.append(("capture", None))
            return Job(frames.pop(0))

        def post_click(self, x, y):
            actions.append(("click", (x, y)))
            return Job()

        def post_click_key(self, key):
            actions.append(("key", key))
            return Job()

    class ResultParserMustNotRun:
        def parse(self, _image):
            raise AssertionError(
                "the first cooperative result transition must not parse a page"
            )

    clock = Clock()
    outcome = collect_result(
        CooperativeResultController(),
        lambda: False,
        parser=ResultParserMustNotRun(),
        cooperative_mode=True,
        clock=clock.monotonic,
        sleeper=clock.sleep,
    )

    assert outcome.status is ResultCollectionStatus.ADVANCED
    assert outcome.page_state == "pggbm"
    skip_point = profile_play_action.COOPERATIVE_RESULT_ANIMATION_SKIP_POINT
    assert actions == [
        ("click", skip_point),
        ("capture", None),
        ("key", 4),
        ("click", skip_point),
        ("capture", None),
        ("key", 4),
        ("click", skip_point),
        ("capture", None),
        ("click", skip_point),
        ("key", 4),
        ("click", skip_point),
    ]


def test_cooperative_result_stop_before_entry_sends_no_input():
    class ControllerMustNotRun:
        def post_screencap(self):
            raise AssertionError("stopped collection must not capture")

        def post_click(self, *_point):
            raise AssertionError("stopped collection must not click")

        def post_click_key(self, _key):
            raise AssertionError("stopped collection must not press Back")

    outcome = collect_result(
        ControllerMustNotRun(),
        lambda: True,
        parser=Parser(),
        cooperative_mode=True,
    )

    assert outcome.status is ResultCollectionStatus.STOPPED


def test_single_result_uses_same_unknown_page_cycle_before_stable_pggbm():
    template = cv2.imread(
        str(profile_play_action.JUDGEMENT_DETAILS_TEMPLATE)
    )
    unknown = np.zeros((720, 1280, 3), dtype=np.uint8)
    pggbm = unknown.copy()
    height, width = template.shape[:2]
    pggbm[270:270 + height, 760:760 + width] = template
    frames = [unknown, pggbm, pggbm]
    actions = []

    class Controller:
        def post_screencap(self):
            actions.append(("capture", None))
            return Job(frames.pop(0))

        def post_click(self, x, y):
            actions.append(("click", (x, y)))
            return Job()

        def post_click_key(self, key):
            actions.append(("key", key))
            return Job()

    class DetailsParser:
        def parse(self, _image):
            return LiveResult(350, 18, 1, 0, 1, 8, 11, .95)

    clock = Clock()
    outcome = collect_result(
        Controller(),
        lambda: False,
        parser=DetailsParser(),
        expected_notes=370,
        robust_navigation=True,
        clock=clock.monotonic,
        sleeper=clock.sleep,
        stability_interval_seconds=1,
    )

    assert outcome.status is ResultCollectionStatus.STABLE
    assert outcome.page_state == "judgement-details"
    assert outcome.result is not None
    assert outcome.result.total == 370
    assert actions == [
        ("click", profile_play_action.RESULT_ANIMATION_SKIP_POINT),
        ("capture", None),
        ("key", 4),
        ("click", profile_play_action.RESULT_ANIMATION_SKIP_POINT),
        ("capture", None),
        ("capture", None),
        ("click", profile_play_action.RESULT_ANIMATION_SKIP_POINT),
        ("key", 4),
        ("click", profile_play_action.RESULT_ANIMATION_SKIP_POINT),
    ]


def test_reward_popup_that_does_not_disappear_is_technical_failure():
    template = cv2.imread(str(profile_play_action.REWARD_CONFIRM_TEMPLATE))
    reward = np.zeros((720, 1280, 3), dtype=np.uint8)
    height, width = template.shape[:2]
    reward[493:493 + height, 575:575 + width] = template
    backs = []

    class PersistentRewardController:
        def post_screencap(self):
            return Job(reward.copy())

        def post_click(self, *_point):
            assert _point == profile_play_action.RESULT_ANIMATION_SKIP_POINT
            return Job()

        def post_click_key(self, key):
            backs.append(key)
            return Job()

    class NoResultParser:
        def parse(self, _image):
            raise ValueError("not result")

    clock = Clock()
    outcome = collect_result(
        PersistentRewardController(),
        lambda: False,
        parser=NoResultParser(),
        reward_templates=(profile_play_action.REWARD_CONFIRM_TEMPLATE,),
        reward_dismiss_limit=1,
        reward_click_delay_seconds=0,
        clock=clock.monotonic,
        sleeper=clock.sleep,
    )
    assert outcome.status is ResultCollectionStatus.BLOCKED
    assert outcome.page_state == "reward-popup"
    assert "did not disappear" in outcome.reason
    assert backs == [4]


def test_consecutive_reward_popups_are_each_dismissed():
    confirm_template = cv2.imread(
        str(profile_play_action.REWARD_CONFIRM_TEMPLATE)
    )
    confirm_reward = np.zeros((720, 1280, 3), dtype=np.uint8)
    height, width = confirm_template.shape[:2]
    confirm_reward[493:493 + height, 575:575 + width] = confirm_template

    ok_template = cv2.imread(str(profile_play_action.REWARD_OK_TEMPLATE))
    ok_reward = np.zeros((720, 1280, 3), dtype=np.uint8)
    ok_height, ok_width = ok_template.shape[:2]
    ok_reward[568:568 + ok_height, 562:562 + ok_width] = ok_template

    details_template = cv2.imread(
        str(profile_play_action.JUDGEMENT_DETAILS_TEMPLATE)
    )
    details = np.zeros((720, 1280, 3), dtype=np.uint8)
    details_height, details_width = details_template.shape[:2]
    details[270:270 + details_height, 760:760 + details_width] = (
        details_template
    )
    backs = []

    class ConsecutiveRewardController:
        def post_screencap(self):
            if len(backs) == 0:
                image = confirm_reward
            elif len(backs) == 1:
                image = ok_reward
            else:
                image = details
            return Job(image.copy())

        def post_click(self, *_point):
            assert _point == profile_play_action.RESULT_ANIMATION_SKIP_POINT
            return Job()

        def post_click_key(self, key):
            backs.append(key)
            return Job()

    class DetailsParser:
        def parse(self, _image):
            return LiveResult(350, 18, 1, 0, 1, 8, 11, .95)

    clock = Clock()
    outcome = collect_result(
        ConsecutiveRewardController(),
        lambda: False,
        parser=DetailsParser(),
        reward_templates=(
            profile_play_action.REWARD_CONFIRM_TEMPLATE,
            profile_play_action.REWARD_OK_TEMPLATE,
        ),
        reward_dismiss_limit=3,
        reward_click_delay_seconds=0,
        expected_notes=370,
        stability_interval_seconds=1,
        clock=clock.monotonic,
        sleeper=clock.sleep,
    )

    assert outcome.status is ResultCollectionStatus.STABLE
    assert outcome.page_state == "judgement-details"
    assert backs == [4, 4]


def test_reward_like_button_outside_popup_region_is_never_clicked():
    reward_template = cv2.imread(
        str(profile_play_action.REWARD_CONFIRM_TEMPLATE)
    )
    rank_template = cv2.imread(str(profile_play_action.RESULT_NEXT_TEMPLATE))
    rank_page = np.zeros((720, 1280, 3), dtype=np.uint8)
    reward_height, reward_width = reward_template.shape[:2]
    rank_height, rank_width = rank_template.shape[:2]
    # A score-page achievement entry can resemble the generic "confirm"
    # button.  It is deliberately outside the central popup action region.
    rank_page[430:430 + reward_height, 140:140 + reward_width] = (
        reward_template
    )
    rank_page[619:619 + rank_height, 927:927 + rank_width] = rank_template
    details = np.ones((720, 1280, 3), dtype=np.uint8)
    frames = [rank_page, details, details]
    backs = []

    class RankWithRewardLikeButtonController:
        def post_screencap(self):
            return Job(frames.pop(0))

        def post_click(self, *_point):
            assert _point == profile_play_action.RESULT_ANIMATION_SKIP_POINT
            return Job()

        def post_click_key(self, key):
            backs.append(key)
            return Job()

    clock = Clock()
    outcome = collect_result(
        RankWithRewardLikeButtonController(),
        lambda: False,
        parser=Parser(),
        clock=clock.monotonic,
        sleeper=clock.sleep,
        result_next_click_delay_seconds=0,
        stability_interval_seconds=0,
        judgement_details_template=None,
    )

    assert outcome.status is ResultCollectionStatus.STABLE
    assert backs == [4]


def test_accidentally_opened_achievement_list_is_closed_and_recovered():
    close_template = cv2.imread(
        str(profile_play_action.ACHIEVEMENT_LIST_CLOSE_TEMPLATE)
    )
    achievement_list = np.zeros((720, 1280, 3), dtype=np.uint8)
    close_height, close_width = close_template.shape[:2]
    achievement_list[600:600 + close_height, 593:593 + close_width] = (
        close_template
    )

    rank_template = cv2.imread(str(profile_play_action.RESULT_NEXT_TEMPLATE))
    rank_page = np.zeros((720, 1280, 3), dtype=np.uint8)
    rank_height, rank_width = rank_template.shape[:2]
    rank_page[619:619 + rank_height, 927:927 + rank_width] = rank_template
    details = np.ones((720, 1280, 3), dtype=np.uint8)
    frames = [achievement_list, rank_page, details, details]
    backs = []

    class AchievementRecoveryController:
        def post_screencap(self):
            return Job(frames.pop(0))

        def post_click(self, *_point):
            assert _point == profile_play_action.RESULT_ANIMATION_SKIP_POINT
            return Job()

        def post_click_key(self, key):
            backs.append(key)
            return Job()

    clock = Clock()
    outcome = collect_result(
        AchievementRecoveryController(),
        lambda: False,
        parser=Parser(),
        clock=clock.monotonic,
        sleeper=clock.sleep,
        achievement_close_click_delay_seconds=0,
        result_next_click_delay_seconds=0,
        stability_interval_seconds=0,
        judgement_details_template=None,
    )

    assert outcome.status is ResultCollectionStatus.STABLE
    assert backs == [4, 4]


def test_activity_points_page_is_advanced_before_collecting_judgement_details():
    template = cv2.imread(
        str(profile_play_action.ACTIVITY_POINTS_TEMPLATE)
    )
    page = np.zeros((720, 1280, 3), dtype=np.uint8)
    height, width = template.shape[:2]
    page[375:375 + height, 838:838 + width] = template

    details_template = cv2.imread(
        str(profile_play_action.JUDGEMENT_DETAILS_TEMPLATE)
    )
    details = np.zeros((720, 1280, 3), dtype=np.uint8)
    details_height, details_width = details_template.shape[:2]
    details[270:270 + details_height, 760:760 + details_width] = (
        details_template
    )

    frames = [page, details, details]
    backs = []
    foreground_checks = []

    class ActivityPointsController:
        def post_screencap(self):
            return Job(frames.pop(0))

        def post_click(self, *_point):
            assert _point == profile_play_action.RESULT_ANIMATION_SKIP_POINT
            return Job()

        def post_click_key(self, key):
            backs.append(key)
            return Job()

    class DetailsParser:
        def parse(self, _image):
            return LiveResult(382, 17, 0, 0, 2, 9, 8, .95)

    clock = Clock()
    outcome = collect_result(
        ActivityPointsController(),
        lambda: False,
        parser=DetailsParser(),
        expected_notes=401,
        clock=clock.monotonic,
        sleeper=clock.sleep,
        activity_points_click_delay_seconds=0,
        stability_interval_seconds=0,
        before_input=lambda: foreground_checks.append(1),
    )

    assert outcome.status is ResultCollectionStatus.STABLE
    assert outcome.page_state == "judgement-details"
    assert outcome.result is not None
    assert outcome.result.total == 401
    assert outcome.elapsed_seconds == 0
    assert backs == [4]
    assert foreground_checks == [1, 1, 1]


def test_activity_points_page_retries_a_recognised_button_once_if_first_click_is_ignored():
    template = cv2.imread(
        str(profile_play_action.ACTIVITY_POINTS_TEMPLATE)
    )
    page = np.zeros((720, 1280, 3), dtype=np.uint8)
    height, width = template.shape[:2]
    page[375:375 + height, 838:838 + width] = template

    details_template = cv2.imread(
        str(profile_play_action.JUDGEMENT_DETAILS_TEMPLATE)
    )
    details = np.zeros((720, 1280, 3), dtype=np.uint8)
    details_height, details_width = details_template.shape[:2]
    details[270:270 + details_height, 760:760 + details_width] = (
        details_template
    )

    frames = [page, page, details, details]
    backs = []

    class RetryActivityPointsController:
        def post_screencap(self):
            return Job(frames.pop(0))

        def post_click(self, *_point):
            assert _point == profile_play_action.RESULT_ANIMATION_SKIP_POINT
            return Job()

        def post_click_key(self, key):
            backs.append(key)
            return Job()

    class DetailsParser:
        def parse(self, _image):
            return LiveResult(482, 7, 1, 0, 0, 2, 6, .95)

    clock = Clock()
    outcome = collect_result(
        RetryActivityPointsController(),
        lambda: False,
        parser=DetailsParser(),
        expected_notes=490,
        clock=clock.monotonic,
        sleeper=clock.sleep,
        activity_points_click_delay_seconds=0,
        stability_interval_seconds=0,
    )

    assert outcome.status is ResultCollectionStatus.STABLE
    assert backs == [4, 4]


def test_activity_points_page_that_does_not_disappear_is_technical_failure():
    template = cv2.imread(
        str(profile_play_action.ACTIVITY_POINTS_TEMPLATE)
    )
    page = np.zeros((720, 1280, 3), dtype=np.uint8)
    height, width = template.shape[:2]
    page[375:375 + height, 838:838 + width] = template
    backs = []

    class PersistentActivityPointsController:
        def post_screencap(self):
            return Job(page.copy())

        def post_click(self, *_point):
            assert _point == profile_play_action.RESULT_ANIMATION_SKIP_POINT
            return Job()

        def post_click_key(self, key):
            backs.append(key)
            return Job()

    clock = Clock()
    outcome = collect_result(
        PersistentActivityPointsController(),
        lambda: False,
        parser=Parser(),
        clock=clock.monotonic,
        sleeper=clock.sleep,
        activity_points_click_delay_seconds=0,
    )

    assert outcome.status is ResultCollectionStatus.BLOCKED
    assert outcome.page_state == "activity-points"
    assert "未消失" in outcome.reason
    assert backs == [4, 4]
