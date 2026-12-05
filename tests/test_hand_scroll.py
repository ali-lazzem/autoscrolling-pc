"""Tests for the pure gesture and scrolling logic (no camera required)."""

from __future__ import annotations

import math
import unittest

import hand_scroll as hs


def make_hand(extended: dict[str, bool], pinch: bool = False) -> list[hs.Point]:
    """Build a simple, upright 21-landmark hand for classification tests."""
    points: list[hs.Point] = [(0.0, 0.0, 0.0)] * 21
    points[hs.LM.WRIST] = (0.0, 0.0, 0.0)

    x_positions = {"index": -30.0, "middle": -10.0, "ring": 10.0, "pinky": 30.0}
    for name, mcp, pip, tip in hs.FINGERS:
        x = x_positions[name]
        points[mcp] = (x, -70.0, 0.0)
        points[pip] = (x, -100.0, 0.0)
        points[tip] = (x, -130.0 if extended[name] else -60.0, 0.0)

    points[hs.LM.MIDDLE_MCP] = (-10.0, -70.0, 0.0)
    if pinch:
        points[hs.LM.THUMB_TIP] = points[hs.LM.INDEX_TIP]
    else:
        points[hs.LM.THUMB_TIP] = (-90.0, -70.0, 0.0)
    return points


def rotate(points: list[hs.Point], degrees: float) -> list[hs.Point]:
    radians = math.radians(degrees)
    cos, sin = math.cos(radians), math.sin(radians)
    return [(x * cos - y * sin, x * sin + y * cos, z) for x, y, z in points]


FINGERS_DOWN = {"index": False, "middle": False, "ring": False, "pinky": False}
FINGERS_UP = {"index": True, "middle": True, "ring": True, "pinky": True}


class GestureTests(unittest.TestCase):
    def test_scroll_up(self) -> None:
        points = make_hand(
            {"index": True, "middle": True, "ring": False, "pinky": False}
        )
        self.assertIs(hs.classify_gesture(points), hs.Gesture.SCROLL_UP)

    def test_scroll_down(self) -> None:
        points = make_hand(
            {"index": True, "middle": False, "ring": False, "pinky": False}
        )
        self.assertIs(hs.classify_gesture(points), hs.Gesture.SCROLL_DOWN)

    def test_fist(self) -> None:
        self.assertIs(hs.classify_gesture(make_hand(FINGERS_DOWN)), hs.Gesture.FIST)

    def test_open_hand(self) -> None:
        self.assertIs(hs.classify_gesture(make_hand(FINGERS_UP)), hs.Gesture.OPEN_HAND)

    def test_pinch_keeps_scroll_direction(self) -> None:
        points = make_hand(
            {"index": True, "middle": False, "ring": False, "pinky": False},
            pinch=True,
        )
        self.assertIs(hs.classify_gesture(points), hs.Gesture.SCROLL_DOWN)

    def test_rotation_invariance(self) -> None:
        points = make_hand(
            {"index": True, "middle": True, "ring": False, "pinky": False}
        )
        for degrees in (45, 90, 180, 270):
            with self.subTest(degrees=degrees):
                self.assertIs(
                    hs.classify_gesture(rotate(points, degrees)),
                    hs.Gesture.SCROLL_UP,
                )


class PinchThrottleTests(unittest.TestCase):
    def test_touching_fingers_give_full_boost(self) -> None:
        points = make_hand(FINGERS_DOWN, pinch=True)
        self.assertAlmostEqual(hs.pinch_strength(points), 1.0)

    def test_separated_fingers_give_no_boost(self) -> None:
        points = make_hand(FINGERS_DOWN)
        self.assertEqual(hs.pinch_strength(points), 0.0)

    def test_distance_produces_a_smooth_throttle(self) -> None:
        points = make_hand(FINGERS_DOWN)
        index_tip = points[hs.LM.INDEX_TIP]
        points[hs.LM.THUMB_TIP] = (index_tip[0] - 28.0, index_tip[1], index_tip[2])
        strength = hs.pinch_strength(points)
        self.assertGreater(strength, 0.0)
        self.assertLess(strength, 1.0)

    def test_curled_pinch_can_keep_the_previous_direction(self) -> None:
        points = make_hand(FINGERS_DOWN)
        points[hs.LM.INDEX_TIP] = (-53.0, -119.3, 0.0)
        points[hs.LM.THUMB_TIP] = points[hs.LM.INDEX_TIP]
        raw = hs.classify_gesture(points)
        self.assertIs(raw, hs.Gesture.FIST)
        self.assertTrue(
            hs.pinch_keeps_direction(points, hs.pinch_strength(points), raw)
        )

    def test_open_fingers_pinch_keeps_the_previous_direction(self) -> None:
        points = make_hand(
            {"index": False, "middle": True, "ring": True, "pinky": True},
            pinch=True,
        )
        raw = hs.classify_gesture(points)
        self.assertIs(raw, hs.Gesture.NONE)
        self.assertTrue(
            hs.pinch_keeps_direction(points, hs.pinch_strength(points), raw)
        )

    def test_fist_does_not_keep_scrolling(self) -> None:
        points = make_hand(FINGERS_DOWN, pinch=True)
        raw = hs.classify_gesture(points)
        self.assertIs(raw, hs.Gesture.FIST)
        self.assertFalse(hs.pinch_keeps_direction(points, 1.0, raw))

    def test_separated_fingers_do_not_keep_scrolling(self) -> None:
        points = make_hand(FINGERS_DOWN)
        raw = hs.classify_gesture(points)
        self.assertFalse(
            hs.pinch_keeps_direction(points, hs.pinch_strength(points), raw)
        )


class StabilizerTests(unittest.TestCase):
    def test_debounce(self) -> None:
        stabilizer = hs.GestureStabilizer(debounce=3)
        now = 0.0
        for _ in range(2):
            now += 1 / 30
            self.assertIs(stabilizer.update(hs.Gesture.SCROLL_UP, now), hs.Gesture.NONE)
        now += 1 / 30
        self.assertIs(
            stabilizer.update(hs.Gesture.SCROLL_UP, now), hs.Gesture.SCROLL_UP
        )

    def test_short_dropout_is_bridged(self) -> None:
        stabilizer = hs.GestureStabilizer(debounce=1, lost_timeout=0.25)
        stabilizer.update(hs.Gesture.SCROLL_UP, 0.0)
        self.assertIs(stabilizer.update(None, 0.1), hs.Gesture.SCROLL_UP)
        self.assertIs(stabilizer.update(None, 0.5), hs.Gesture.NONE)


class RecordingBackend:
    name = "recording"

    def __init__(self) -> None:
        self.events: list[float] = []

    def scroll(self, notches: float) -> None:
        self.events.append(notches)

    def close(self) -> None:
        pass


class ScrollerTests(unittest.TestCase):
    def test_first_frame_nudges_immediately(self) -> None:
        backend = RecordingBackend()
        scroller = hs.SmoothScroller(backend, speed=18.0)
        scroller.update(hs.Gesture.SCROLL_UP, 1 / 30)
        self.assertEqual(len(backend.events), 1)
        self.assertGreater(backend.events[0], 0.0)
        self.assertLess(backend.events[0], 1.0)

    def test_holds_scroll_and_changes_direction(self) -> None:
        backend = RecordingBackend()
        scroller = hs.SmoothScroller(backend, speed=18.0, ramp_seconds=0.6)

        for _ in range(30):
            scroller.update(hs.Gesture.SCROLL_UP, 1 / 30)
        up_total = sum(backend.events)
        self.assertGreater(up_total, 5)

        backend.events.clear()
        scroller.update(hs.Gesture.SCROLL_DOWN, 1 / 30)
        self.assertEqual(len(backend.events), 1)
        self.assertLess(backend.events[0], 0.0)
        self.assertGreater(backend.events[0], -1.0)

        backend.events.clear()
        scroller.update(hs.Gesture.FIST, 1 / 30)
        scroller.update(hs.Gesture.SCROLL_UP, 1 / 30)
        self.assertEqual(len(backend.events), 1)
        self.assertGreater(backend.events[0], 0.0)
        self.assertLess(backend.events[0], 1.0)

    def test_invert(self) -> None:
        backend = RecordingBackend()
        scroller = hs.SmoothScroller(backend, speed=18.0, invert=True)
        for _ in range(30):
            scroller.update(hs.Gesture.SCROLL_UP, 1 / 30)
        self.assertLess(sum(backend.events), 0)

    def test_pinch_boost_is_smoother_and_faster(self) -> None:
        backend = RecordingBackend()
        scroller = hs.SmoothScroller(
            backend, speed=10.0, ramp_seconds=0.0, pinch_boost=3.0
        )

        for _ in range(30):
            scroller.update(hs.Gesture.SCROLL_UP, 1 / 30, pinch=0.0)
        base_total = sum(backend.events)
        self.assertAlmostEqual(scroller.boost_multiplier, 1.0)

        backend.events.clear()
        scroller.reset()
        for _ in range(30):
            scroller.update(hs.Gesture.SCROLL_UP, 1 / 30, pinch=1.0)
        boosted_total = sum(backend.events)

        self.assertGreater(boosted_total, base_total * 2.0)
        self.assertAlmostEqual(scroller.boost_multiplier, 3.0, places=2)


class UinputConversionTests(unittest.TestCase):
    def make_backend(self) -> hs.UinputScrollBackend:
        # Bypass __init__ so the test does not need /dev/uinput.
        backend = object.__new__(hs.UinputScrollBackend)
        backend._hi_res_remainder = 0.0  # type: ignore[attr-defined]
        backend.events = []  # type: ignore[attr-defined]

        def record(code_type: int, code: int, value: int) -> None:
            backend.events.append((code_type, code, value))

        backend._write_event = record  # type: ignore[method-assign]
        return backend

    def test_fractional_notches_become_hi_res_units(self) -> None:
        backend = self.make_backend()
        for _ in range(25):
            backend.scroll(0.05)  # 6 units per call

        hi_res = sum(
            value
            for _, code, value in backend.events
            if code == hs.UinputScrollBackend._REL_WHEEL_HI_RES
        )
        legacy = sum(
            value
            for _, code, value in backend.events
            if code == hs.UinputScrollBackend._REL_WHEEL
        )
        self.assertEqual(hi_res, 150)  # 1.25 notches
        self.assertEqual(legacy, 0)
        self.assertTrue(
            any(
                code_type == hs.UinputScrollBackend._EV_SYN
                for code_type, _, _ in backend.events
            )
        )

    def test_large_movement_is_split_into_notch_sized_events(self) -> None:
        backend = self.make_backend()
        backend.scroll(1.5)
        hi_res = [
            value
            for _, code, value in backend.events
            if code == hs.UinputScrollBackend._REL_WHEEL_HI_RES
        ]
        self.assertEqual(hi_res, [120, 60])


if __name__ == "__main__":
    unittest.main()
