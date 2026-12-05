#!/usr/bin/env python3
"""
Hand Scroll GUI Launcher - starts the backend server and opens the webview window.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import webview

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("hand_scroll_gui_launcher")


class GUILauncher:
    def __init__(self, host: str = 'localhost', port: int = 8765, width: int = 1200, height: int = 800):
        self.host = host
        self.port = port
        self.width = width
        self.height = height
        self.backend_process: subprocess.Popen | None = None
        self.backend_ready = threading.Event()
        self.shutdown_event = threading.Event()

    def start_backend(self) -> bool:
        """Start the backend HTTP server as a subprocess."""
        backend_script = Path(__file__).parent / 'gui_backend.py'
        if not backend_script.exists():
            logger.error("Backend script not found: %s", backend_script)
            return False

        # Use the same Python interpreter
        python_exe = sys.executable

        logger.info("Starting backend server on http://%s:%d", self.host, self.port)
        self.backend_process = subprocess.Popen(
            [python_exe, str(backend_script), '--host', self.host, '--port', str(self.port)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

        # Start a thread to read backend output
        threading.Thread(target=self._read_backend_output, daemon=True).start()

        # Wait for backend to be ready
        for _ in range(50):  # 5 seconds max
            if self._check_backend_health():
                logger.info("Backend is ready")
                self.backend_ready.set()
                return True
            time.sleep(0.1)

        logger.error("Backend failed to start within timeout")
        return False

    def _read_backend_output(self):
        """Read and log backend stdout/stderr."""
        if not self.backend_process or not self.backend_process.stdout:
            return
        for line in self.backend_process.stdout:
            if self.shutdown_event.is_set():
                break
            line = line.rstrip()
            if line:
                logger.debug("[backend] %s", line)

    def _check_backend_health(self) -> bool:
        """Check if backend health endpoint responds."""
        try:
            import urllib.request
            with urllib.request.urlopen(f'http://{self.host}:{self.port}/health', timeout=1) as resp:
                return resp.status == 200
        except Exception:
            return False

    def stop_backend(self):
        """Stop the backend process."""
        if self.backend_process:
            logger.info("Stopping backend...")
            self.shutdown_event.set()
            self.backend_process.terminate()
            try:
                self.backend_process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.backend_process.kill()
                self.backend_process.wait()
            logger.info("Backend stopped")

    def run(self):
        """Run the GUI application."""
        # Start backend
        if not self.start_backend():
            logger.error("Failed to start backend")
            return 1

        # Create webview window
        frontend_path = Path(__file__).parent / 'gui_frontend' / 'index.html'
        if not frontend_path.exists():
            logger.error("Frontend not found: %s", frontend_path)
            self.stop_backend()
            return 1

        logger.info("Opening GUI window...")
        window = webview.create_window(
            'Hand Scroll — Gesture Control',
            str(frontend_path),
            width=self.width,
            height=self.height,
            min_size=(900, 600),
            resizable=True,
        )

        # Handle window closing
        def on_closing():
            logger.info("Window closing, shutting down...")
            self.shutdown_event.set()
            # Stop backend via API
            try:
                import urllib.request
                req = urllib.request.Request(
                    f'http://{self.host}:{self.port}/stop',
                    method='POST',
                )
                urllib.request.urlopen(req, timeout=2)
            except Exception:
                pass
            self.stop_backend()

        window.events.closing += on_closing

        # Start webview (blocks until window closes)
        webview.start(debug=False)

        return 0


def main():
    parser = argparse.ArgumentParser(description='Hand Scroll GUI Launcher')
    parser.add_argument('--host', default='localhost', help='Backend host')
    parser.add_argument('--port', type=int, default=8765, help='Backend port')
    parser.add_argument('--width', type=int, default=1200, help='Window width')
    parser.add_argument('--height', type=int, default=800, help='Window height')
    args = parser.parse_args()

    launcher = GUILauncher(args.host, args.port, args.width, args.height)

    # Handle signals
    def signal_handler(signum, frame):
        logger.info("Signal received, shutting down...")
        launcher.shutdown_event.set()
        launcher.stop_backend()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    return launcher.run()


if __name__ == '__main__':
    sys.exit(main())