#!/usr/bin/env python3
"""
hand_scroll.py - control scrolling with hand gestures over a webcam.

Gestures
    index finger only         scroll down
    index + middle fingers    scroll up
    thumb + index pinch       speed boost (while scrolling)
    fist / open hand          pause

The scroll speed ramps up while a gesture is held, so a short gesture nudges
and a long gesture moves faster. Bring your thumb and index finger together
while scrolling to speed up smoothly. The tool is designed to work on X11, Wayland
and the usual desktop platforms:

    * Linux  -> a virtual mouse via /dev/uinput (works on Wayland and X11)
    * others -> pyautogui

Press Ctrl+C to stop. With --preview, press q or Esc instead.

Examples
    python hand_scroll.py
    python hand_scroll.py --preview
    python hand_scroll.py --speed 24 --backend uinput
    python hand_scroll.py --backend none --preview   # dry run, no scrolling
"""

from __future__ import annotations

import argparse
import enum
import logging
import math
import os
import signal
import struct
import sys
import threading
import time
import urllib.request
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

# Some MediaPipe builds print C++ INFO/WARNING noise straight to stderr.
# These are the common log-level switches; they are harmless when unsupported.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

# OpenCV's bundled Qt build often ships without the Wayland platform plugin.
# If XWayland is available, let the preview use xcb instead of failing to open.
if (
    sys.platform.startswith("linux")
    and os.environ.get("DISPLAY")
    and (
        os.environ.get("WAYLAND_DISPLAY")
        or "wayland" in os.environ.get("QT_QPA_PLATFORM", "").lower()
    )
):
    os.environ["QT_QPA_PLATFORM"] = "xcb"

try:
    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
except ImportError as exc:  # pragma: no cover - depends on the environment
    sys.exit(
        f"Missing dependency: {exc.name}.\n"
        "Install the requirements with:\n"
        "    python -m pip install -r requirements.txt"
    )


LOG = logging.getLogger("hand_scroll")

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
WINDOW_NAME = "Hand Scroll  (q / esc to quit)"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Thumb-to-index distance, relative to the palm length, controls the pinch
# speed boost. At or below NEAR the boost is full; at or above OFF it is gone.
# The two values give a smooth ramp instead of a sudden jump in speed.
PINCH_NEAR_RATIO = 0.25
PINCH_OFF_RATIO = 0.55
PINCH_MAX_BOOST = 2.5
# Seconds for the pinch throttle to ease in or out.
PINCH_RAMP_SECONDS = 0.12
# A curled pinch has no direction of its own. If the thumb and index tips are
# this close shortly after scrolling, keep the previous direction and let the
# pinch accelerate it. This makes a normal "OK" pinch work even when the index
# finger curls away from the straight pose used to detect the direction.
PINCH_LATCH_STRENGTH = 0.9
PINCH_LATCH_SECONDS = 0.5
PINCH_LATCH_MIN_INDEX_ANGLE = 110.0


@dataclass(slots=True)
class Settings:
    camera: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    model: str | None = None
    backend: str = "auto"
    speed: float = 3.0
    ramp: float = 0.3
    pinch_boost: float = PINCH_MAX_BOOST
    debounce: int = 3
    invert: bool = False
    preview: bool = False
    mirror: bool = True
    max_seconds: float = 0.0
    no_download: bool = False
    detection_confidence: float = 0.6
    presence_confidence: float = 0.6
    tracking_confidence: float = 0.6


# ---------------------------------------------------------------------------
# Hand geometry
# ---------------------------------------------------------------------------


class LM(enum.IntEnum):
    """MediaPipe hand landmark indices."""

    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


# (mcp, pip, tip) for the four fingers we use to recognise gestures.
FINGERS: tuple[tuple[str, LM, LM, LM], ...] = (
    ("index", LM.INDEX_MCP, LM.INDEX_PIP, LM.INDEX_TIP),
    ("middle", LM.MIDDLE_MCP, LM.MIDDLE_PIP, LM.MIDDLE_TIP),
    ("ring", LM.RING_MCP, LM.RING_PIP, LM.RING_TIP),
    ("pinky", LM.PINKY_MCP, LM.PINKY_PIP, LM.PINKY_TIP),
)

# A finger is considered straight when the angle at its PIP joint is above
# this value (degrees). Using an angle instead of "tip above pip" makes the
# recogniser work no matter how the hand is rotated in front of the camera.
FINGER_STRAIGHT_ANGLE = 150.0

HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
)

# x/y are in pixels, z is scaled like x (useful for debugging / future use).
Point = tuple[float, float, float]


def _dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _angle(a: Point, vertex: Point, c: Point) -> float:
    """Angle ABC in degrees, at ``vertex``."""
    ax, ay = a[0] - vertex[0], a[1] - vertex[1]
    cx, cy = c[0] - vertex[0], c[1] - vertex[1]
    na = math.hypot(ax, ay)
    nc = math.hypot(cx, cy)
    if na < 1e-6 or nc < 1e-6:
        return 0.0
    cosine = (ax * cx + ay * cy) / (na * nc)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def _finger_straight(points: Sequence[Point], mcp: LM, pip: LM, tip: LM) -> bool:
    return _angle(points[mcp], points[pip], points[tip]) > FINGER_STRAIGHT_ANGLE


class Gesture(enum.Enum):
    NONE = "none"
    FIST = "fist"
    OPEN_HAND = "open hand"
    SCROLL_UP = "scroll up"
    SCROLL_DOWN = "scroll down"

    @property
    def is_scrolling(self) -> bool:
        return self in (Gesture.SCROLL_UP, Gesture.SCROLL_DOWN)


def pinch_strength(points: Sequence[Point]) -> float:
    """Return how tightly the thumb and index finger are pinched, from 0 to 1.

    The distance is normalised by the palm size, so it does not depend on how
    close the hand is to the camera. A closed pinch gives 1, fingers apart
    give 0, and values in between form a smooth throttle.
    """
    palm = max(_dist(points[LM.WRIST], points[LM.MIDDLE_MCP]), 1e-6)
    ratio = _dist(points[LM.THUMB_TIP], points[LM.INDEX_TIP]) / palm
    if ratio <= PINCH_NEAR_RATIO:
        return 1.0
    if ratio >= PINCH_OFF_RATIO:
        return 0.0
    span = PINCH_OFF_RATIO - PINCH_NEAR_RATIO
    return (PINCH_OFF_RATIO - ratio) / span


def index_finger_angle(points: Sequence[Point]) -> float:
    """Angle at the index PIP joint, in degrees (180 = fully straight)."""
    return _angle(points[LM.INDEX_MCP], points[LM.INDEX_PIP], points[LM.INDEX_TIP])


def pinch_keeps_direction(
    points: Sequence[Point], pinch: float, raw_gesture: Gesture
) -> bool:
    """Whether a pinch should inherit the scroll direction that was active.

    A pinch with some fingers still open has no direction of its own, so it is
    safe to keep the previous one. A fist can also bring the thumb towards the
    index finger, so that pose additionally has to look like a partly-curled
    index rather than tightly folded fingers.
    """
    if pinch < PINCH_LATCH_STRENGTH:
        return False
    if raw_gesture is Gesture.NONE:
        return True
    if raw_gesture is Gesture.FIST:
        return index_finger_angle(points) > PINCH_LATCH_MIN_INDEX_ANGLE
    return False


def classify_gesture(points: Sequence[Point]) -> Gesture:
    """Turn 21 hand landmarks into one of the supported gestures.

    The thumb is deliberately not used here: thumb-to-index distance is a
    separate speed throttle (see ``pinch_strength``), so pinching while the
    index finger is extended keeps the scroll direction and accelerates it.
    """
    extended = [
        _finger_straight(points, mcp, pip, tip) for _name, mcp, pip, tip in FINGERS
    ]
    count = sum(extended)

    if count == 0:
        return Gesture.FIST
    if count == 4:
        return Gesture.OPEN_HAND

    index, middle, ring, pinky = extended
    if index and middle and not ring and not pinky:
        return Gesture.SCROLL_UP
    if index and not middle and not ring and not pinky:
        return Gesture.SCROLL_DOWN
    return Gesture.NONE


# ---------------------------------------------------------------------------
# Gesture stabilisation
# ---------------------------------------------------------------------------


class GestureStabilizer:
    """Debounce noisy per-frame classifications.

    A new gesture has to be seen for ``debounce`` consecutive frames before it
    becomes active. Short detection dropouts (a hand briefly leaving the frame)
    are bridged for ``lost_timeout`` seconds so scrolling does not stutter.
    """

    def __init__(self, debounce: int = 3, lost_timeout: float = 0.25) -> None:
        self._debounce = max(1, debounce)
        self._lost_timeout = lost_timeout
        self.stable = Gesture.NONE
        self._candidate = Gesture.NONE
        self._count = 0
        self._last_seen = 0.0

    def update(self, gesture: Gesture | None, now: float) -> Gesture:
        if gesture is None:
            if (
                self.stable is not Gesture.NONE
                and now - self._last_seen > self._lost_timeout
            ):
                self.stable = Gesture.NONE
                self._candidate = Gesture.NONE
                self._count = 0
            return self.stable

        self._last_seen = now

        if gesture is self.stable:
            self._candidate = gesture
            self._count = 0
            return self.stable

        if gesture is self._candidate:
            self._count += 1
        else:
            self._candidate = gesture
            self._count = 1

        if self._count >= self._debounce:
            self.stable = gesture
            self._candidate = gesture
            self._count = 0

        return self.stable


# ---------------------------------------------------------------------------
# Scroll backends
# ---------------------------------------------------------------------------


class BackendError(RuntimeError):
    """Raised when a scroll backend cannot be started."""


class ScrollBackend(Protocol):
    name: str

    def scroll(self, notches: float) -> None:
        """Scroll by a fractional number of wheel notches."""
        ...

    def close(self) -> None: ...


class NullScrollBackend:
    """Dry-run backend: counts wheel notches instead of sending them."""

    name = "none"

    def __init__(self) -> None:
        self.total = 0.0

    def scroll(self, notches: float) -> None:
        self.total += notches

    def close(self) -> None:
        pass


class UinputScrollBackend:
    """Virtual mouse wheel through Linux /dev/uinput.

    This is the backend that works on both Wayland and X11, because the events
    are injected at kernel level instead of going through the X server.
    """

    name = "uinput"

    _EV_SYN = 0x00
    _EV_REL = 0x02
    _SYN_REPORT = 0x00
    _REL_WHEEL = 0x08
    _REL_WHEEL_HI_RES = 0x0B
    _HI_RES_PER_NOTCH = 120
    _BUS_USB = 0x03
    _UI_DEV_SETUP = 0x405C5503
    _UI_DEV_CREATE = 0x5501
    _UI_DEV_DESTROY = 0x5502
    _UI_SET_EVBIT = 0x40045564
    _UI_SET_RELBIT = 0x40045566

    def __init__(self, device_path: str = "/dev/uinput") -> None:
        if sys.platform != "linux":
            raise BackendError("the uinput backend is only available on Linux")

        import fcntl

        self._fcntl = fcntl
        self._fd: int | None = None
        self._hi_res_remainder = 0.0

        try:
            self._fd = os.open(device_path, os.O_WRONLY | os.O_NONBLOCK)
        except OSError as exc:
            raise BackendError(
                f"cannot open {device_path}: {exc.strerror}.\n"
                "Grant your user access to /dev/uinput, for example with this "
                "udev rule in /etc/udev/rules.d/60-uinput.rules:\n"
                '    KERNEL=="uinput", GROUP="input", MODE="0660", '
                'OPTIONS+="static_node=uinput"\n'
                "then run `sudo modprobe uinput`, add yourself to the input "
                "group and log in again. Running the script with sudo is not "
                "recommended."
            ) from exc

        try:
            self._setup_device(device_path)
        except Exception:
            os.close(self._fd)
            self._fd = None
            raise

    def _setup_device(self, device_path: str) -> None:
        fcntl = self._fcntl
        assert self._fd is not None

        fcntl.ioctl(self._fd, self._UI_SET_EVBIT, self._EV_SYN)
        fcntl.ioctl(self._fd, self._UI_SET_EVBIT, self._EV_REL)
        fcntl.ioctl(self._fd, self._UI_SET_RELBIT, self._REL_WHEEL)
        # Advertise high-resolution scrolling. libinput then forwards smooth
        # fractional wheel movement (120 units per notch) to the compositor.
        fcntl.ioctl(self._fd, self._UI_SET_RELBIT, self._REL_WHEEL_HI_RES)

        # struct uinput_setup { struct input_id id; char name[80]; __u32 ff; }
        setup = (
            struct.pack("HHHH", self._BUS_USB, 0x1209, 0x0001, 1)
            + b"hand-scroll".ljust(80, b"\0")
            + struct.pack("I", 0)
        )
        fcntl.ioctl(self._fd, self._UI_DEV_SETUP, setup)
        fcntl.ioctl(self._fd, self._UI_DEV_CREATE, 0)

        # Give userspace (libinput, the compositor) a moment to pick up the
        # freshly created device before the first wheel event is sent.
        time.sleep(0.2)
        LOG.debug("uinput wheel device created via %s", device_path)

    def _write_event(self, event_type: int, code: int, value: int) -> None:
        assert self._fd is not None
        now = time.time()
        seconds = int(now)
        micros = int((now - seconds) * 1_000_000)
        # struct input_event { struct timeval time; __u16 type; __u16 code;
        #                      __s32 value; }
        os.write(
            self._fd, struct.pack("llHHi", seconds, micros, event_type, code, value)
        )

    def scroll(self, notches: float) -> None:
        """Send a fractional wheel movement as high-resolution events.

        One traditional wheel notch is 120 units on ``REL_WHEEL_HI_RES``.
        Sending the fractional remainder every frame lets libinput and the
        compositor animate scrolling instead of jumping one notch at a time.
        We deliberately do not also emit legacy ``REL_WHEEL`` events: some
        libinput versions process both axes, which would scroll twice as fast.
        """
        if not notches:
            return

        self._hi_res_remainder += notches * self._HI_RES_PER_NOTCH
        units = int(self._hi_res_remainder)  # truncate towards zero
        if not units:
            return
        self._hi_res_remainder -= units

        # Keep each event to at most one notch, like a real high-resolution
        # wheel, and split larger movements over several events.
        while units:
            step = max(-self._HI_RES_PER_NOTCH, min(self._HI_RES_PER_NOTCH, units))
            self._write_event(self._EV_REL, self._REL_WHEEL_HI_RES, step)
            units -= step
        self._write_event(self._EV_SYN, self._SYN_REPORT, 0)

    def close(self) -> None:
        if self._fd is None:
            return
        try:
            self._fcntl.ioctl(self._fd, self._UI_DEV_DESTROY, 0)
        except OSError:
            pass
        finally:
            os.close(self._fd)
            self._fd = None


class PyAutoGUIScrollBackend:
    """Portable fallback for X11, macOS and Windows."""

    name = "pyautogui"

    def __init__(self) -> None:
        try:
            import pyautogui
        except (Exception, SystemExit) as exc:  # pyautogui can fail or exit at import
            raise BackendError(
                "pyautogui is not usable on this system.\n"
                "On Linux/Wayland use the uinput backend (default when "
                "/dev/uinput is accessible), or install pyautogui with "
                f"`python -m pip install pyautogui`. ({exc})"
            ) from exc

        self._gui = pyautogui
        self._gui.PAUSE = 0  # do not add pyautogui's default 100 ms per call
        self._remainder = 0.0
        try:
            self._gui.FAILSAFE = False
        except Exception as exc:  # noqa: BLE001 - defensive against pyautogui internals
            LOG.debug("Could not disable pyautogui FAILSAFE: %s", exc)

    def scroll(self, notches: float) -> None:
        # PyAutoGUI only accepts whole wheel clicks, so carry the fractional
        # part over to the next frame.
        self._remainder += notches
        clicks = int(self._remainder)
        if clicks:
            self._remainder -= clicks
            self._gui.scroll(clicks)

    def close(self) -> None:
        pass


def _is_wayland() -> bool:
    return bool(os.environ.get("WAYLAND_DISPLAY")) or (
        os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"
    )


def create_backend(choice: str) -> ScrollBackend:
    if choice == "none":
        LOG.info("Dry-run mode: wheel notches will not be sent")
        return NullScrollBackend()

    if choice == "uinput":
        backend = UinputScrollBackend()
        LOG.info("Using uinput backend")
        return backend

    if choice == "pyautogui":
        backend = PyAutoGUIScrollBackend()
        if _is_wayland():
            LOG.warning(
                "Wayland detected. pyautogui only reaches XWayland windows; "
                "enable /dev/uinput access and use the uinput backend to "
                "scroll native Wayland apps."
            )
        LOG.info("Using pyautogui backend")
        return backend

    if choice != "auto":
        raise ValueError(f"unknown backend: {choice}")

    # auto: prefer uinput on Linux because it works on both Wayland and X11.
    if sys.platform == "linux":
        try:
            backend = UinputScrollBackend()
            LOG.info("Using uinput backend")
            return backend
        except BackendError as exc:
            LOG.warning("uinput backend unavailable: %s", exc)

    try:
        backend = PyAutoGUIScrollBackend()
    except BackendError as exc:
        if sys.platform == "linux":
            raise BackendError(
                "No working scroll backend was found.\n"
                f"  uinput: unavailable (see the permission hint above)\n"
                f"  pyautogui: {exc}"
            ) from exc
        raise

    if _is_wayland():
        LOG.warning(
            "Wayland detected. pyautogui only reaches XWayland windows; "
            "enable /dev/uinput access to scroll native Wayland apps."
        )
    LOG.info("Using pyautogui backend")
    return backend


# ---------------------------------------------------------------------------
# Smooth scrolling
# ---------------------------------------------------------------------------


class SmoothScroller:
    """Convert a held gesture into a smooth, frame-rate independent scroll.

    ``speed`` is measured in wheel notches per second at full ramp. The actual
    rate starts at ``min_ramp`` of that and rises over ``ramp_seconds`` so a
    gesture feels controllable instead of jumping at full speed immediately.

    ``pinch`` is an optional 0..1 throttle from :func:`pinch_strength`. It
    smoothly multiplies the speed by up to ``pinch_boost``.

    The output is a fractional number of notches. Backends that support
    high-resolution scrolling (the Linux uinput backend) turn that into
    sub-notch wheel movement, which is what makes slow scrolling smooth.
    """

    def __init__(
        self,
        backend: ScrollBackend,
        speed: float = 5.0,
        ramp_seconds: float = 0.6,
        min_ramp: float = 0.1,
        invert: bool = False,
        nudge_notches: float = 0.1,
        max_notches_per_frame: float = 3.0,
        pinch_boost: float = PINCH_MAX_BOOST,
    ) -> None:
        self._backend = backend
        self._speed = max(0.1, speed)
        self._ramp = max(0.0, ramp_seconds)
        self._min_ramp = max(0.0, min(1.0, min_ramp))
        self._invert = invert
        self._nudge = max(0.0, nudge_notches)
        self._max_notches = max(0.0, max_notches_per_frame)
        self._pinch_boost = max(1.0, pinch_boost)
        self._held = 0.0
        self._direction = 0
        self._pending = 0.0
        self._boost = 0.0

    def reset(self) -> None:
        self._held = 0.0
        self._direction = 0
        self._pending = 0.0
        self._boost = 0.0

    def update(self, gesture: Gesture, dt: float, pinch: float = 0.0) -> float:
        """Feed the active gesture; returns the current speed in notches/s."""
        if not gesture.is_scrolling:
            self.reset()
            return 0.0

        # Smooth the throttle so the speed changes gently when the fingers
        # touch or separate, rather than jumping between two rates.
        target = min(1.0, max(0.0, pinch))
        if dt > 0.0:
            alpha = 1.0 - math.exp(-dt / PINCH_RAMP_SECONDS)
            self._boost += (target - self._boost) * alpha
        else:
            self._boost = target

        direction = 1 if gesture is Gesture.SCROLL_UP else -1
        if self._invert:
            direction = -direction

        if direction != self._direction:
            self._held = 0.0
            self._direction = direction
            # A small sub-notch nudge makes the gesture feel responsive
            # without the visible jump a full wheel click would cause.
            self._pending = direction * self._nudge

        self._held += dt
        ramp = (
            self._min_ramp + (1.0 - self._min_ramp) * min(1.0, self._held / self._ramp)
            if self._ramp > 0.0
            else 1.0
        )
        speed = self._speed * ramp * (1.0 + self._boost * (self._pinch_boost - 1.0))

        amount = self._pending + direction * speed * dt
        self._pending = 0.0
        if self._max_notches > 0.0:
            amount = max(-self._max_notches, min(self._max_notches, amount))
        if amount:
            self._backend.scroll(amount)
        return speed

    @property
    def boost_multiplier(self) -> float:
        """Current pinch speed multiplier (1.0 when not pinching)."""
        return 1.0 + self._boost * (self._pinch_boost - 1.0)


# ---------------------------------------------------------------------------
# Camera / MediaPipe
# ---------------------------------------------------------------------------


def default_model_path() -> Path:
    return Path(__file__).resolve().parent / "models" / "hand_landmarker.task"


def ensure_model(path: Path, allow_download: bool = True) -> Path:
    if path.is_file() and path.stat().st_size > 0:
        return path

    if not allow_download:
        raise RuntimeError(
            f"Hand landmark model not found at {path}.\n"
            f"Download it from:\n    {MODEL_URL}\n"
            "and pass its location with --model PATH."
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".part")
    LOG.info("Downloading hand landmark model (one time, about 8 MB)...")

    try:
        request = urllib.request.Request(
            MODEL_URL, headers={"User-Agent": "hand-scroll/2.0"}
        )
        with (
            urllib.request.urlopen(request, timeout=60) as response,
            temp.open("wb") as out,
        ):
            while True:
                chunk = response.read(256 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        if temp.stat().st_size < 100_000:
            raise RuntimeError("the downloaded file is unexpectedly small")
        temp.replace(path)
    except Exception as exc:
        temp.unlink(missing_ok=True)
        raise RuntimeError(
            "Could not download the MediaPipe hand landmark model.\n"
            f"  URL: {MODEL_URL}\n"
            "Download it manually and pass the file with --model PATH.\n"
            f"  Error: {exc}"
        ) from exc

    LOG.info("Model saved to %s", path)
    return path


def create_landmarker(model_path: Path, settings: Settings) -> vision.HandLandmarker:
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=settings.detection_confidence,
        min_hand_presence_confidence=settings.presence_confidence,
        min_tracking_confidence=settings.tracking_confidence,
    )
    try:
        return vision.HandLandmarker.create_from_options(options)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load the MediaPipe model at {model_path}: {exc}"
        ) from exc


def open_camera(settings: Settings) -> cv2.VideoCapture:
    if sys.platform == "win32":
        cap = cv2.VideoCapture(settings.camera, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(settings.camera)
    else:
        cap = cv2.VideoCapture(settings.camera)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera {settings.camera}.\n"
            "Check that the camera is connected, not used by another app, and "
            "that you have permission to access it. Try --camera 1 if you "
            "have more than one camera."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, settings.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, settings.height)
    if settings.fps > 0:
        cap.set(cv2.CAP_PROP_FPS, settings.fps)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # keep latency low
    except cv2.error as exc:
        LOG.debug("Could not set the camera buffer size: %s", exc)
    return cap


def detect_hand(
    frame: np.ndarray, landmarker: vision.HandLandmarker, timestamp_ms: int
) -> list[Point] | None:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect_for_video(image, timestamp_ms)

    if not result.hand_landmarks:
        return None

    height, width = frame.shape[:2]
    return [
        (landmark.x * width, landmark.y * height, landmark.z * width)
        for landmark in result.hand_landmarks[0]
    ]


# ---------------------------------------------------------------------------
# Preview / HUD
# ---------------------------------------------------------------------------


def _gesture_color(gesture: Gesture) -> tuple[int, int, int]:
    if gesture.is_scrolling:
        return (80, 220, 80)
    if gesture in (Gesture.FIST, Gesture.OPEN_HAND):
        return (80, 80, 240)
    return (190, 190, 190)


def _gesture_label(gesture: Gesture) -> str:
    labels = {
        Gesture.NONE: "no gesture",
        Gesture.FIST: "fist (paused)",
        Gesture.OPEN_HAND: "open hand (paused)",
        Gesture.SCROLL_UP: "scroll up",
        Gesture.SCROLL_DOWN: "scroll down",
    }
    return labels[gesture]


def draw_hand(frame: np.ndarray, points: Sequence[Point], gesture: Gesture) -> None:
    color = _gesture_color(gesture)
    height, width = frame.shape[:2]
    for start, end in HAND_CONNECTIONS:
        a = (int(points[start][0]), int(points[start][1]))
        b = (int(points[end][0]), int(points[end][1]))
        if all(0 <= v < width for v in (a[0], b[0])) and all(
            0 <= v < height for v in (a[1], b[1])
        ):
            cv2.line(frame, a, b, color, 2, cv2.LINE_AA)
    for index, point in enumerate(points):
        center = (int(point[0]), int(point[1]))
        radius = 4 if index in (4, 8, 12, 16, 20) else 3
        cv2.circle(frame, center, radius, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, center, radius, color, 1, cv2.LINE_AA)


def draw_hud(
    frame: np.ndarray,
    gesture: Gesture,
    speed: float,
    backend_name: str,
    fps: float,
    max_speed: float,
    boost: float = 1.0,
) -> None:
    color = _gesture_color(gesture)
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (450, 140), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    cv2.putText(
        frame,
        _gesture_label(gesture),
        (24, 44),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"{speed:5.1f} notches/s   |   {fps:4.1f} fps   |   {backend_name}",
        (24, 74),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (225, 225, 225),
        1,
        cv2.LINE_AA,
    )
    if boost > 1.05:
        cv2.putText(
            frame,
            f"pinch {boost:.1f}x",
            (330, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (60, 180, 255),
            2,
            cv2.LINE_AA,
        )

    bar_max = 380
    fill = 0 if max_speed <= 0 else int(min(1.0, speed / max_speed) * bar_max)
    cv2.rectangle(frame, (24, 90), (24 + bar_max, 102), (60, 60, 60), -1)
    if fill:
        cv2.rectangle(frame, (24, 90), (24 + fill, 102), color, -1)

    cv2.putText(
        frame,
        "Ctrl+C to stop  |  index=down, index+middle=up, pinch=faster, "
        "fist/open=pause",
        (24, 128),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (210, 210, 210),
        1,
        cv2.LINE_AA,
    )


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------


def run(settings: Settings) -> None:
    model_path = ensure_model(
        Path(settings.model).expanduser() if settings.model else default_model_path(),
        allow_download=not settings.no_download,
    )
    stack = ExitStack()
    try:
        cap = open_camera(settings)
        stack.callback(cap.release)
        landmarker = create_landmarker(model_path, settings)
        stack.callback(landmarker.close)
        backend = create_backend(settings.backend)
        stack.callback(backend.close)
    except BaseException:
        stack.close()
        raise

    stop = threading.Event()

    def request_stop(_signum: int, _frame: object) -> None:
        stop.set()

    previous_handlers: dict[int, object] = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            previous_handlers[sig] = signal.getsignal(sig)
            signal.signal(sig, request_stop)
        except (ValueError, OSError):
            pass

    stabilizer = GestureStabilizer(settings.debounce)
    scroller = SmoothScroller(
        backend,
        speed=settings.speed,
        ramp_seconds=settings.ramp,
        invert=settings.invert,
        pinch_boost=settings.pinch_boost,
    )
    last_scroll_gesture = Gesture.NONE
    last_scroll_time = 0.0

    preview = settings.preview
    frame_count = 0
    fps = 0.0
    fps_timer = time.perf_counter()
    last_frame_time = fps_timer
    last_timestamp_ms = 0
    started = fps_timer
    read_failures = 0

    LOG.info(
        "Running: camera=%s, %sx%s@%sfps, backend=%s, speed=%.1f notches/s, "
        "pinch boost=%.1fx",
        settings.camera,
        settings.width,
        settings.height,
        settings.fps,
        backend.name,
        settings.speed,
        settings.pinch_boost,
    )
    if not preview:
        LOG.info("Press Ctrl+C to stop.")

    try:
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                read_failures += 1
                if read_failures >= 10:
                    raise RuntimeError(
                        "The camera stopped returning frames. "
                        "Check the connection and try again."
                    )
                time.sleep(0.02)
                continue
            read_failures = 0

            now = time.perf_counter()
            dt = max(0.0, min(now - last_frame_time, 0.1))
            last_frame_time = now

            if settings.mirror:
                frame = cv2.flip(frame, 1)

            # MediaPipe's VIDEO mode requires strictly increasing timestamps.
            timestamp_ms = max(1, last_timestamp_ms + 1, int((now - started) * 1000))
            last_timestamp_ms = timestamp_ms

            points: list[Point] | None = None
            try:
                points = detect_hand(frame, landmarker, timestamp_ms)
            except Exception as exc:  # noqa: BLE001
                # One bad frame must not kill the app.
                LOG.debug("Hand detection failed on this frame: %s", exc)

            raw_gesture = classify_gesture(points) if points else None
            pinch = pinch_strength(points) if points else 0.0

            if raw_gesture is not None and raw_gesture.is_scrolling:
                last_scroll_gesture = raw_gesture
                last_scroll_time = now
            elif (
                points is not None
                and raw_gesture in (Gesture.NONE, Gesture.FIST)
                and last_scroll_gesture.is_scrolling
                and now - last_scroll_time <= PINCH_LATCH_SECONDS
                and pinch_keeps_direction(points, pinch, raw_gesture)
            ):
                # A curled pinch has no direction; keep the one already active.
                raw_gesture = last_scroll_gesture
                last_scroll_time = now

            gesture = stabilizer.update(raw_gesture, now)
            speed = scroller.update(gesture, dt, pinch)

            if preview:
                frame_count += 1
                if now - fps_timer >= 0.5:
                    fps = frame_count / (now - fps_timer)
                    frame_count = 0
                    fps_timer = now

                if points:
                    draw_hand(frame, points, gesture)
                draw_hud(
                    frame,
                    gesture,
                    speed,
                    backend.name,
                    fps,
                    settings.speed,
                    scroller.boost_multiplier,
                )
                try:
                    cv2.imshow(WINDOW_NAME, frame)
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error as exc:
                    LOG.warning(
                        "Preview is unavailable (%s); continuing without it.", exc
                    )
                    preview = False
                    try:
                        cv2.destroyAllWindows()
                    except cv2.error:
                        pass
                else:
                    if key in (27, ord("q")):
                        break

            if settings.max_seconds > 0 and now - started >= settings.max_seconds:
                LOG.info("Reached --max-seconds limit")
                break
    finally:
        for sig, handler in previous_handlers.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass
        stack.close()
        if preview:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Scroll with hand gestures: index = down, index + middle = up, "
            "thumb + index pinch = faster, fist/open hand = pause."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--width", type=int, default=640, help="Capture width")
    parser.add_argument("--height", type=int, default=480, help="Capture height")
    parser.add_argument("--fps", type=int, default=30, help="Requested capture FPS")
    parser.add_argument(
        "--model",
        help="Path to hand_landmarker.task (downloaded automatically if missing)",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Never download the model; fail if it is missing",
    )
    parser.add_argument(
        "--backend",
        choices=("auto", "uinput", "pyautogui", "none"),
        default="auto",
        help="Scroll output backend ('none' is a dry run)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=3.0,
        help="Full-ramp scroll speed in wheel notches per second",
    )
    parser.add_argument(
        "--ramp",
        type=float,
        default=1.2,
        help="Seconds for the speed to ramp up while a gesture is held",
    )
    parser.add_argument(
        "--pinch-boost",
        type=float,
        default=PINCH_MAX_BOOST,
        help="Speed multiplier when the thumb and index finger are pinched",
    )
    parser.add_argument(
        "--debounce",
        type=int,
        default=3,
        help="Frames a gesture must be stable before it takes effect",
    )
    parser.add_argument(
        "--invert",
        action="store_true",
        help="Swap the scroll up/down gestures",
    )
    parser.add_argument(
        "--preview",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Show the camera preview with overlays (q/Esc quits)",
    )
    parser.add_argument(
        "--mirror",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Mirror the camera image like a selfie view",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help="Stop automatically after this many seconds (0 = run forever)",
    )
    parser.add_argument(
        "--detection-confidence",
        type=float,
        default=0.6,
        help="Minimum hand detection confidence",
    )
    parser.add_argument(
        "--presence-confidence",
        type=float,
        default=0.6,
        help="Minimum hand presence confidence",
    )
    parser.add_argument(
        "--tracking-confidence",
        type=float,
        default=0.6,
        help="Minimum tracking confidence",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    parser.add_argument("--version", action="version", version="hand_scroll 2.0")

    args = parser.parse_args(argv)

    if args.width <= 0 or args.height <= 0:
        parser.error("--width and --height must be positive")
    if args.fps <= 0:
        parser.error("--fps must be positive")
    if args.camera < 0:
        parser.error("--camera must be zero or greater")
    if args.speed <= 0:
        parser.error("--speed must be positive")
    if args.ramp < 0:
        parser.error("--ramp cannot be negative")
    if args.debounce < 1:
        parser.error("--debounce must be at least 1")
    if args.max_seconds < 0:
        parser.error("--max-seconds cannot be negative")
    for name in ("detection_confidence", "presence_confidence", "tracking_confidence"):
        value = getattr(args, name)
        if not 0.0 <= value <= 1.0:
            parser.error(f"--{name.replace('_', '-')} must be between 0 and 1")

    return args


def configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    # MediaPipe/absl are very chatty at INFO level.
    for name in ("mediapipe", "absl", "tensorflow"):
        logging.getLogger(name).setLevel(logging.WARNING)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    values = vars(args).copy()
    values.pop("verbose", None)
    settings = Settings(**values)

    try:
        run(settings)
    except KeyboardInterrupt:
        LOG.info("Interrupted")
        return 130
    except (RuntimeError, BackendError) as exc:
        LOG.error("%s", exc)
        return 1
    except Exception:
        LOG.exception("Unexpected error")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
