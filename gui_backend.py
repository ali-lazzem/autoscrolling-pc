#!/usr/bin/env python3
"""
GUI Backend for Hand Scroll - provides HTTP API and runs the hand tracking loop.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import signal
import sys
import threading
import time

import cv2
from dataclasses import dataclass, asdict
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from typing import Any, Optional
from urllib.parse import urlparse, parse_qs

# Ensure we can import hand_scroll
sys.path.insert(0, str(Path(__file__).parent))

from hand_scroll import (
    Settings, Gesture, GestureStabilizer, SmoothScroller,
    create_backend, open_camera, create_landmarker, ensure_model, default_model_path,
    detect_hand, classify_gesture, pinch_strength, pinch_keeps_direction,
    PINCH_LATCH_SECONDS, PINCH_LATCH_STRENGTH, PINCH_LATCH_MIN_INDEX_ANGLE,
    draw_hand, draw_hud, _gesture_color, _gesture_label, WINDOW_NAME,
    BackendError, NullScrollBackend, UinputScrollBackend, PyAutoGUIScrollBackend,
    LOG,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
)
for name in ("mediapipe", "absl", "tensorflow"):
    logging.getLogger(name).setLevel(logging.WARNING)

logger = logging.getLogger("hand_scroll_gui")


@dataclass
class GuiStatus:
    running: bool = False
    gesture: str = "NONE"
    speed: float = 0.0
    boost: float = 1.0
    fps: float = 0.0
    total_notches: float = 0.0
    backend: str = "auto"
    error: Optional[str] = None
    frame: Optional[str] = None  # base64 encoded JPEG


class HandScrollRunner:
    """Runs the hand tracking loop in a background thread."""

    def __init__(self):
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._settings: Optional[Settings] = None
        self._status = GuiStatus()
        self._status_lock = threading.Lock()
        self._cap = None
        self._landmarker = None
        self._scroll_backend = None
        self._frame_buffer: Optional[bytes] = None
        self._frame_lock = threading.Lock()

    def start(self, settings: Settings) -> tuple[bool, str]:
        with self._status_lock:
            if self._thread and self._thread.is_alive():
                return False, "Already running"

        self._settings = settings
        self._stop_event.clear()

        # Reset status
        with self._status_lock:
            self._status = GuiStatus(running=True, backend=settings.backend)

        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        return True, "Started"

    def stop(self) -> tuple[bool, str]:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=3.0)
        with self._status_lock:
            self._status.running = False
        return True, "Stopped"

    def get_status(self) -> GuiStatus:
        with self._status_lock:
            # Return a copy with latest frame
            status = GuiStatus(
                running=self._status.running,
                gesture=self._status.gesture,
                speed=self._status.speed,
                boost=self._status.boost,
                fps=self._status.fps,
                total_notches=self._status.total_notches,
                backend=self._status.backend,
                error=self._status.error,
                frame=self._status.frame,
            )
            return status

    def _update_status(self, **kwargs):
        with self._status_lock:
            for k, v in kwargs.items():
                setattr(self._status, k, v)

    def _run_loop(self):
        settings = self._settings
        if not settings:
            return

        stack = None
        try:
            # Setup model
            model_path = ensure_model(
                Path(settings.model).expanduser() if settings.model else default_model_path(),
                allow_download=not settings.no_download,
            )

            # Setup camera
            cap = open_camera(settings)
            self._cap = cap

            # Setup landmarker
            landmarker = create_landmarker(model_path, settings)
            self._landmarker = landmarker

            # Setup scroll backend
            backend = create_backend(settings.backend)
            self._scroll_backend = backend

            # Initialize tracking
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

            frame_count = 0
            fps = 0.0
            fps_timer = time.perf_counter()
            last_frame_time = fps_timer
            last_timestamp_ms = 0
            started = fps_timer
            read_failures = 0

            logger.info(
                "GUI Runner: camera=%s, %sx%s@%sfps, backend=%s, speed=%.1f",
                settings.camera, settings.width, settings.height, settings.fps,
                backend.name, settings.speed
            )

            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    read_failures += 1
                    if read_failures >= 10:
                        self._update_status(error="Camera stopped returning frames")
                        break
                    time.sleep(0.02)
                    continue
                read_failures = 0

                now = time.perf_counter()
                dt = max(0.0, min(now - last_frame_time, 0.1))
                last_frame_time = now

                if settings.mirror:
                    frame = cv2.flip(frame, 1)

                # MediaPipe timestamp
                timestamp_ms = max(1, last_timestamp_ms + 1, int((now - started) * 1000))
                last_timestamp_ms = timestamp_ms

                points = None
                try:
                    points = detect_hand(frame, landmarker, timestamp_ms)
                except Exception as exc:
                    logger.debug("Hand detection failed: %s", exc)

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
                    raw_gesture = last_scroll_gesture
                    last_scroll_time = now

                gesture = stabilizer.update(raw_gesture, now)
                speed = scroller.update(gesture, dt, pinch)

                # Update status
                self._update_status(
                    gesture=gesture.value.replace("_", " ").upper(),
                    speed=speed,
                    boost=scroller.boost_multiplier,
                    total_notches=getattr(backend, 'total', 0.0) if hasattr(backend, 'total') else 0.0,
                )

                # FPS calculation
                frame_count += 1
                if now - fps_timer >= 0.5:
                    fps = frame_count / (now - fps_timer)
                    frame_count = 0
                    fps_timer = now
                    self._update_status(fps=fps)

                # Preview frame encoding
                if settings.preview and points:
                    # Draw hand landmarks and HUD
                    draw_hand(frame, points, gesture)
                    draw_hud(frame, gesture, speed, backend.name, fps, settings.speed, scroller.boost_multiplier)

                    # Encode frame as JPEG
                    ret, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    if ret:
                        frame_b64 = base64.b64encode(buf).decode('ascii')
                        self._update_status(frame=f"data:image/jpeg;base64,{frame_b64}")

            logger.info("GUI Runner loop ended")

        except Exception as exc:
            logger.exception("GUI Runner error")
            self._update_status(error=str(exc), running=False)
        finally:
            # Cleanup
            if self._cap:
                self._cap.release()
            if self._landmarker:
                self._landmarker.close()
            if self._scroll_backend:
                self._scroll_backend.close()
            self._update_status(running=False)




class APIHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the GUI API."""

    runner: HandScrollRunner = None

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == '/health':
            self.send_json({"status": "ok", "backend": "auto"})
        elif path == '/status':
            status = self.runner.get_status()
            self.send_json(asdict(status))
        else:
            self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        content_length = int(self.headers.get('Content-Length', 0))
        body = self.rfile.read(content_length).decode('utf-8') if content_length else '{}'
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            data = {}

        if path == '/start':
            settings = Settings(**data)
            success, msg = self.runner.start(settings)
            self.send_json({"success": success, "message": msg})
        elif path == '/stop':
            success, msg = self.runner.stop()
            self.send_json({"success": success, "message": msg})
        elif path == '/test':
            backend_name = data.get('backend', 'auto')
            try:
                backend = create_backend(backend_name)
                backend.scroll(1.0)
                backend.close()
                self.send_json({"success": True, "message": f"{backend.name} backend works"})
            except Exception as exc:
                self.send_json({"success": False, "error": str(exc)})
        else:
            self.send_error(404)

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        self.end_headers()

    def send_json(self, data: dict):
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(json.dumps(data).encode('utf-8'))

    def log_message(self, format, *args):
        logger.debug("%s - %s", self.address_string(), format % args)


def run_server(host: str = 'localhost', port: int = 8765):
    """Run the HTTP server."""
    server = HTTPServer((host, port), APIHandler)
    APIHandler.runner = HandScrollRunner()
    logger.info("GUI API server running on http://%s:%d", host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        if APIHandler.runner:
            APIHandler.runner.stop()


def main():
    parser = argparse.ArgumentParser(description='Hand Scroll GUI Backend')
    parser.add_argument('--host', default='localhost', help='Host to bind to')
    parser.add_argument('--port', type=int, default=8765, help='Port to bind to')
    args = parser.parse_args()

    run_server(args.host, args.port)


if __name__ == '__main__':
    main()