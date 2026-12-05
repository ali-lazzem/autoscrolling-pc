# Hand Scroll

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey)

Control scrolling with hand gestures in front of a webcam. This is a modern
rewrite of two older MediaPipe experiments, built on the current MediaPipe
Tasks API with smooth, frame-rate-independent scrolling and a Linux `uinput`
backend that works on both **Wayland and X11**.

> Keep your hand roughly 40–80 cm from the camera. Fold the fingers you are not
> using so the gesture is clear.

## Gestures

| Gesture | Action |
| --- | --- |
| ☝️ Index finger only | Scroll down |
| ✌️ Index + middle finger | Scroll up |
| ✊ Fist | Pause |
| ✋ Open hand | Pause |
| 🤏 Thumb + index pinch | Speed boost while scrolling |

Hold a scroll gesture to accelerate. A quick gesture gives a small nudge; the
speed ramps up the longer you hold it. While scrolling, bring your thumb and
index finger close together to increase the speed smoothly (up to `2.5x` by
default); move them apart to slow back down. The index finger can stay pointing
or curl into a normal pinch—the scroll direction you already had is kept.

## Features

- Current **MediaPipe Tasks API** (`HandLandmarker`), not the deprecated
  `mp.solutions` API
- Gesture recognition based on finger **joint angles**, so hand rotation does
  not break detection
- **Smooth scrolling** with acceleration and frame-rate-independent output
- **Pinch speed boost**: thumb-to-index distance scales the speed smoothly
- **High-resolution wheel events** on Linux (120 units per notch), so slow
  scrolling glides in small steps instead of jumping a whole notch
- **Debounced gestures** to avoid flicker between poses
- **Wayland support** through a virtual mouse wheel created with `/dev/uinput`
- Automatic fallback to **PyAutoGUI** on X11, macOS and Windows
- Optional camera preview with a live gesture/speed HUD
- Bundled hand landmark model, so it works offline out of the box
- Unit tests for the gesture and scrolling logic

## Requirements

- Python **3.10+**
- A webcam
- Linux, macOS or Windows

## Installation

```bash
git clone https://github.com/<your-username>/scrolling-app.git
cd scrolling-app

python3 -m venv .venv
source .venv/bin/activate          # bash / zsh
# source .venv/bin/activate.fish   # fish shell

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If you prefer not to activate the environment:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python hand_scroll.py
```

## Usage

```bash
# Normal use
python hand_scroll.py

# Show the camera preview and recognized gesture
python hand_scroll.py --preview
```

Press `Ctrl+C` to stop. With `--preview`, press `q` or `Esc` to quit.

The hand landmark model is included at `models/hand_landmarker.task`. If it is
missing, the script downloads it automatically once.

### Options

| Option | Default | Description |
| --- | --- | --- |
| `--preview` | off | Show the camera feed and HUD |
| `--speed` | `5` | Full-ramp speed in wheel notches per second |
| `--ramp` | `0.6` | Seconds to reach full speed while holding a gesture |
| `--pinch-boost` | `2.5` | Speed multiplier at a full thumb + index pinch |
| `--debounce` | `3` | Frames a gesture must be stable before it activates |
| `--invert` | off | Swap the scroll up/down gestures |
| `--camera` | `0` | Camera index |
| `--backend` | `auto` | `auto`, `uinput`, `pyautogui` or `none` (dry run) |
| `--model` | bundled | Path to a custom `hand_landmarker.task` |
| `--max-seconds` | `0` | Stop after N seconds (0 = run forever) |

Run `python hand_scroll.py --help` for the complete list.

### Examples

```bash
# Dry run: detect gestures without sending scroll events
python hand_scroll.py --preview --backend none

# Slower, gentler scrolling
python hand_scroll.py --speed 3 --ramp 0.9

# Stronger pinch speed boost
python hand_scroll.py --pinch-boost 4

# Faster scrolling
python hand_scroll.py --speed 28

# More responsive, less debounce
python hand_scroll.py --ramp 0.3 --debounce 2

# Use a second camera
python hand_scroll.py --camera 1
```

## Linux / Wayland setup

On Linux the script uses a virtual mouse wheel through `/dev/uinput`. This is
what makes scrolling work in native Wayland applications as well as X11.

The virtual wheel advertises high-resolution scrolling (`REL_WHEEL_HI_RES`,
120 units per notch). libinput and the compositor turn that into sub-notch
movement, so even slow scrolling is smooth instead of stepping one notch at a
time.

If `/dev/uinput` is not accessible, the script falls back to `pyautogui`, which
only reaches XWayland windows on Wayland. To enable the Wayland backend:

```bash
sudo cp 60-uinput.rules /etc/udev/rules.d/60-uinput.rules
sudo modprobe uinput
sudo usermod -aG input "$USER"
```

Then log out and back in, or reboot, so the group change takes effect.

Do **not** run the script with `sudo`. It should be able to open `/dev/uinput`
as your normal user. Check the startup log for `Using uinput backend`.

You can also force a backend:

```bash
python hand_scroll.py --backend uinput
python hand_scroll.py --backend pyautogui
```

## How it works

1. Frames are captured with OpenCV at a modest resolution.
2. MediaPipe's `HandLandmarker` runs in video mode and returns 21 hand
   landmarks.
3. Each finger is classified as extended or folded from the angle at its PIP
   joint, which is independent of hand rotation.
4. A small debouncer requires a pose to be stable for a few frames.
5. The thumb-to-index distance becomes a 0..1 throttle. It is smoothed over
   about 0.1 s and multiplies the scroll speed by up to `--pinch-boost`, so
   pinching accelerates without a sudden jump.
6. The scroller converts the held gesture into fractional wheel notches over
   time, so scrolling is smooth and does not depend on the frame rate.
7. On Linux those fractions are written to a virtual `uinput` mouse wheel as
   high-resolution events (120 units per notch). The compositor/libinput turns
   them into smooth pixel scrolling; elsewhere PyAutoGUI sends whole clicks.

Short hand-detection dropouts are bridged for 0.25 seconds so scrolling does
not stutter.

## Tests

The gesture geometry, debouncing and scroll smoothing have unit tests that do
not need a camera:

```bash
python -m unittest discover -v
```

## Troubleshooting

**Camera does not open** — close other apps that use the webcam, check
permissions, and try another index with `--camera 1`.

**The preview window does not appear** — some Wayland/OpenCV combinations
cannot open a GUI window. The script continues without the preview; use it
without `--preview`. If XWayland is available, the script switches OpenCV to
the `xcb` Qt backend automatically.

**It scrolls while I am not gesturing** — make sure unused fingers are folded,
raise `--debounce`, or increase `--detection-confidence` (for example `0.7`).

**The page does not move on Wayland** — the script is probably using
`pyautogui`; enable `/dev/uinput` as described above and check for
`Using uinput backend` in the log. If it already says `uinput`, make sure your
compositor accepts virtual input devices (most do).

**Scrolling is still jumpy** — smooth scrolling depends on high-resolution wheel
support. Wayland and modern X11 (libinput) handle it; a few older X11 apps only
understand whole wheel clicks and will always step notch by notch. On those,
lower `--speed` reduces the jump size.

**macOS does nothing** — grant your terminal app Accessibility permission in
System Settings → Privacy & Security → Accessibility.

**The model download fails** — download it manually from the URL below and pass
the file with `--model`:

```text
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

```bash
python hand_scroll.py --model /path/to/hand_landmarker.task --no-download
```

## Project structure

```text
scrolling-app/
├── hand_scroll.py              # new main script
├── models/
│   └── hand_landmarker.task    # bundled MediaPipe model
├── tests/
│   ├── __init__.py
│   └── test_hand_scroll.py     # unit tests
├── 60-uinput.rules             # optional udev rule for Linux/Wayland
├── requirements.txt
├── README.md
├── .gitignore
├── scroll.py                   # original script (kept for reference)
└── top down side.py            # original script (kept for reference)
```

## Contributing

Issues and pull requests are welcome. Please run the unit tests before opening a
PR:

```bash
python -m unittest discover -v
```
