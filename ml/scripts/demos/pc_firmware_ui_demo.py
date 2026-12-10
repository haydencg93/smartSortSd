"""Desktop Smart Sort demo with the screens and feedback flow used by firmware.

Start the server first (``./run.sh`` from the project root), then:
    python ml/scripts/demos/pc_firmware_ui_demo.py

The PC has no firmware proximity sensor, so click the standby screen to begin
the camera preview and its three-second capture countdown.

Like the kiosk, each reviewed scan is saved through the server (photo to
/api/image, result to /api/transactions/finalize), so it appears on the
dashboard. Use --no-save to only show predictions.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import math
import os
from pathlib import Path
import socket
import sys
import time
from typing import Callable

ML_ROOT = Path(__file__).resolve().parents[2]
if str(ML_ROOT) not in sys.path:
    sys.path.insert(0, str(ML_ROOT))

import cv2
import numpy as np
import qrcode
from PIL import Image, ImageDraw, ImageFont
import requests

from scripts.prototypes import pc_proto_ml

WIDTH, HEIGHT = 480, 320
API_URL = os.environ.get("SMARTSORT_API_URL", pc_proto_ml.API_URL)


def _lan_dashboard_url() -> str:
    """Dashboard address on this laptop's network, so a phone can open the QR code."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            sock.connect(("10.255.255.255", 1))   # picks the LAN interface; sends nothing
            host = sock.getsockname()[0]
        except OSError:
            host = "localhost"
    return f"http://{host}:8501"


DASHBOARD_URL = os.environ.get("SMARTSORT_DASHBOARD_URL") or _lan_dashboard_url()
REQUEST_TIMEOUT_SECONDS = pc_proto_ml.REQUEST_TIMEOUT_SECONDS
COUNTDOWN_SECONDS = 3

IDLE = "idle"
SCAN = "scan"
ANALYZING = "analyzing"
RESULT = "result"
PICK_BIN = "pick_bin"
PICK_REASON = "pick_reason"
PICK_MATERIAL = "pick_material"
SPECIAL = "special"
MANUAL_REVIEW = "manual_review"
WIFI_ERROR = "wifi_error"
QR = "qr"

C_GREEN = (46, 107, 87)
C_MINT = (223, 243, 236)
C_BLUE = (46, 95, 168)
C_DARK = (63, 63, 63)
C_RUST = (139, 63, 42)
C_PEACH = (251, 229, 222)
C_GREY = (239, 235, 228)
C_WHITE = (255, 255, 255)
C_TEXT = (51, 68, 61)

MATERIAL_OPTIONS = (
    ("Aluminum Can", "aluminum_can"),
    ("Battery", "battery"),
    ("Cardboard", "cardboard"),
    ("Electronics", "electronics"),
    ("Glass", "glass"),
    ("Paper", "paper"),
    ("Plastic Container", "plastic_container"),
    ("Trash", "trash"),
)

_FONT_PATHS = (
    Path("/System/Library/Fonts/Supplemental/Arial.ttf"),   # macOS
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("C:/Windows/Fonts/segoeui.ttf"),
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
)


class ClassifierUnavailable(RuntimeError):
    """The classifier could not be contacted."""


# How the demo's screen choices map onto the server's transaction fields
# (the same values the kiosk firmware sends).
BIN_TO_CATEGORY = {"recycle": "recycling", "trash": "trash"}
REASON_TEXT = {
    "wrong_material": "Wrong material",
    "greasy_or_dirty": "Greasy or dirty",
    "item_not_shown": "Item not shown",
    "something_else": "Something else",
}


def save_scan(server_url: str, event: dict, result: dict | None, jpeg: bytes) -> str:
    """Save one reviewed scan like the kiosk does: photo first, then the result.

    Returns a short message for the terminal.
    """
    original = BIN_TO_CATEGORY.get(event["shown"])
    final = BIN_TO_CATEGORY.get(event["correct"])
    if original is None or final is None or result is None:
        # The kiosk logs only recycling/trash reviews; special disposal has no bin.
        return "not saved (special disposal is not a bin)"

    image_path = None
    if jpeg:
        upload = requests.post(f"{server_url}/api/image", data=jpeg,
                               headers={"Content-Type": "image/jpeg"}, timeout=10)
        if upload.status_code == 201:
            image_path = upload.json()["image_path"]

    review = {
        "original_category": original,
        "category": final,
        "material": result["material"],
        "changed_material": event["changed_material"],
        "confidence": result["confidence"],
        "latency_ms": result["latency_ms"],
        "feedback_reason": REASON_TEXT.get(event["reason"]),
        "image_path": image_path,
    }
    response = requests.post(f"{server_url}/api/transactions/finalize", json=review, timeout=10)
    response.raise_for_status()
    return f"saved transaction {response.json()['transaction_id']}"


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in _FONT_PATHS:
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


class FirmwareUIDemo:
    """Small, testable UI controller for the firmware-like desktop flow."""

    def __init__(
        self,
        *,
        api_url: str = API_URL,
        dashboard_url: str = DASHBOARD_URL,
        classifier: Callable[[bytes, str], dict] | None = None,
        executor=None,
        feedback_callback: Callable[[dict], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        save_url: str | None = None,
    ):
        self.api_url = api_url
        self.dashboard_url = dashboard_url
        self.classifier = classifier or self._classify
        self.executor = executor or ThreadPoolExecutor(max_workers=1)
        self._owns_executor = executor is None
        self.feedback_callback = feedback_callback
        self.clock = clock
        self.save_url = save_url          # server base URL; None = don't save scans
        self._saver: ThreadPoolExecutor | None = None
        self.last_jpeg = b""              # the photo sent to the classifier

        self.screen = IDLE
        self.deadline: float | None = None
        self.scan_started_at: float | None = None
        self.analysis_started_at: float | None = None
        self.future: Future | None = None
        self.result: dict | None = None
        self.current_bin = "recycle"
        self.corrected = False
        self.corrected_bin = "recycle"
        self.pick_bin_return_screen = RESULT
        self.item_name = "Unknown item"
        self.confidence = 0.0
        self.latency_ms = 0.0
        self.feedback_events: list[dict] = []
        self.error_message = ""
        self.countdown = COUNTDOWN_SECONDS
        self._qr_image = self._build_qr()
        self._fonts = {
            size: _font(size)
            for size in (14, 16, 18, 20, 22, 24, 28, 38, 48)
        }

    def _build_qr(self) -> Image.Image:
        code = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_L,
            box_size=4,
            border=4,
        )
        code.add_data(self.dashboard_url)
        code.make(fit=True)
        return code.make_image(fill_color="black", back_color="white").convert("RGB")

    def _classify(self, jpeg_data: bytes, api_url: str) -> dict:
        started = time.monotonic()
        try:
            response = requests.post(
                api_url,
                files={"file": ("item.jpg", jpeg_data, "image/jpeg")},
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
        except requests.exceptions.ConnectionError as exc:
            raise ClassifierUnavailable(str(exc)) from exc
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Classifier response must be a JSON object")

        classification = payload.get("classification")
        material = payload.get("material")
        confidence = payload.get("confidence")
        latency_ms = payload.get("latency_ms", (time.monotonic() - started) * 1000)
        if classification not in {
            "recycling", "landfill", "special_disposal", "manual_review"
        }:
            raise ValueError(f"Unknown classifier outcome: {classification!r}")
        if not isinstance(material, str) or not material:
            raise ValueError("Classifier response has no material label")
        if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                or not math.isfinite(confidence) or not 0 <= confidence <= 1):
            raise ValueError("Classifier confidence must be a finite value in [0, 1]")
        if (isinstance(latency_ms, bool) or not isinstance(latency_ms, (int, float))
                or not math.isfinite(latency_ms) or latency_ms < 0):
            raise ValueError("Classifier latency must be a finite non-negative value")
        return {
            "classification": classification,
            "material": material,
            "confidence": float(confidence),
            "latency_ms": float(latency_ms),
        }

    def _set_screen(self, screen: str, now: float, timeout: float | None = None):
        self.screen = screen
        self.deadline = now + timeout if timeout is not None else None

    def start_scan(self, now: float | None = None):
        now = self.clock() if now is None else now
        self.error_message = ""
        self.scan_started_at = now
        self.countdown = COUNTDOWN_SECONDS
        self._set_screen(SCAN, now)

    def _submit_classification(self, frame: np.ndarray, now: float):
        if frame is None or frame.size == 0:
            self.error_message = "Camera frame unavailable"
            self._set_screen(MANUAL_REVIEW, now, timeout=20)
            return

        height, width = frame.shape[:2]
        side = max(1, int(min(height, width) * 0.6))
        left, top = (width - side) // 2, (height - side) // 2
        crop = frame[top:top + side, left:left + side]
        resized = cv2.resize(crop, (224, 224))
        encoded, jpeg = cv2.imencode(".jpg", resized)
        if not encoded:
            self.error_message = "Could not encode the captured image"
            self._set_screen(MANUAL_REVIEW, now, timeout=20)
            return

        self.analysis_started_at = now
        self.last_jpeg = jpeg.tobytes()
        self.future = self.executor.submit(
            self.classifier, self.last_jpeg, self.api_url
        )
        self._set_screen(ANALYZING, now, timeout=30)

    def tick(self, frame: np.ndarray | None = None, now: float | None = None):
        now = self.clock() if now is None else now
        if self.screen == SCAN:
            started_at = self.scan_started_at if self.scan_started_at is not None else now
            elapsed = max(0.0, now - started_at)
            self.countdown = max(0, COUNTDOWN_SECONDS - int(elapsed))
            if frame is None:
                self.error_message = "Camera preview unavailable"
                self._set_screen(MANUAL_REVIEW, now, timeout=20)
            elif elapsed >= COUNTDOWN_SECONDS:
                self._submit_classification(frame, now)
        elif self.screen == ANALYZING:
            if self.future is not None and self.future.done():
                try:
                    self._show_classification(self.future.result(), now)
                except ClassifierUnavailable as exc:
                    self.error_message = str(exc)
                    self._set_screen(WIFI_ERROR, now)
                except (requests.exceptions.RequestException, ValueError, TypeError) as exc:
                    self.error_message = str(exc)
                    self._set_screen(MANUAL_REVIEW, now, timeout=20)
            elif self.deadline is not None and now >= self.deadline:
                self.error_message = "Classifier did not respond in time"
                self._set_screen(MANUAL_REVIEW, now, timeout=20)
        elif self.deadline is not None and now >= self.deadline:
            if self.screen in {RESULT, SPECIAL} and self.corrected:
                self._show_qr(now)
            elif self.screen == QR:
                self._set_screen(IDLE, now)
            else:
                self._set_screen(IDLE, now)

    def _show_classification(self, result: dict, now: float):
        classification = result["classification"]
        self.result = result
        self.item_name = result["material"]
        self.confidence = result["confidence"]
        self.latency_ms = result["latency_ms"]
        self.corrected = False
        if classification == "recycling":
            self.current_bin = "recycle"
            self._set_screen(RESULT, now, timeout=20)
        elif classification == "landfill":
            self.current_bin = "trash"
            self._set_screen(RESULT, now, timeout=20)
        elif classification == "special_disposal":
            self.current_bin = "special_disposal"
            self._set_screen(SPECIAL, now, timeout=20)
        else:
            self._set_screen(MANUAL_REVIEW, now, timeout=20)

    def _show_qr(self, now: float):
        self._set_screen(QR, now, timeout=5)

    def _record_feedback(self, correct_bin: str, reason: str, material: str | None = None):
        event = {
            "shown": self.current_bin,
            "correct": correct_bin,
            "reason": reason,
            "item": self.item_name,
            "changed_material": material,
        }
        self.feedback_events.append(event)
        if self.feedback_callback is not None:
            self.feedback_callback(event)
        elif self.save_url is None:
            print(f"[Feedback demo only; not uploaded] {event}")
        if self.save_url is not None:
            self._save_in_background(event)

    def _save_in_background(self, event: dict):
        """Upload without freezing the screen; a failure only prints a message."""
        if self._saver is None:
            self._saver = ThreadPoolExecutor(max_workers=1)
        result, jpeg = self.result, self.last_jpeg

        def save():
            try:
                print(f"[Dashboard] {save_scan(self.save_url, event, result, jpeg)}")
            except requests.exceptions.RequestException as exc:
                print(f"[Dashboard] not saved: {exc}")

        self._saver.submit(save)

    def handle_click(self, x: int, y: int, now: float | None = None):
        now = self.clock() if now is None else now
        if self.screen == IDLE:
            self.start_scan(now)
        elif self.screen == RESULT:
            if 30 <= x <= 230 and 250 <= y <= 310:
                self._record_feedback(self.current_bin, "none")
                self._show_qr(now)
            elif 250 <= x <= 450 and 250 <= y <= 310:
                self.pick_bin_return_screen = RESULT
                self._set_screen(PICK_BIN, now, timeout=20)
        elif self.screen == SPECIAL:
            if self.corrected:
                return
            if 30 <= x <= 230 and 250 <= y <= 310:
                self._record_feedback(self.current_bin, "none")
                self._show_qr(now)
            elif 250 <= x <= 450 and 250 <= y <= 310:
                self.pick_bin_return_screen = SPECIAL
                self._set_screen(PICK_BIN, now, timeout=20)
        elif self.screen == PICK_BIN:
            if 20 <= x <= 160 and 86 <= y <= 196:
                self.corrected_bin = "recycle"
                self._set_screen(PICK_REASON, now, timeout=20)
            elif 170 <= x <= 310 and 86 <= y <= 196:
                self.corrected_bin = "trash"
                self._set_screen(PICK_REASON, now, timeout=20)
            elif 320 <= x <= 460 and 86 <= y <= 196:
                self.corrected_bin = "special_disposal"
                self._set_screen(PICK_REASON, now, timeout=20)
            elif 155 <= x <= 325 and 226 <= y <= 282:
                self._set_screen(self.pick_bin_return_screen, now, timeout=20)
        elif self.screen == PICK_REASON:
            reason = None
            if 30 <= x <= 230 and 76 <= y <= 134:
                reason = "wrong_material"
            elif 250 <= x <= 450 and 76 <= y <= 134:
                reason = "greasy_or_dirty"
            elif 30 <= x <= 230 and 146 <= y <= 204:
                reason = "item_not_shown"
            elif 250 <= x <= 450 and 146 <= y <= 204:
                reason = "something_else"
            elif 155 <= x <= 325 and 230 <= y <= 286:
                reason = "none"
            if reason == "wrong_material":
                self._set_screen(PICK_MATERIAL, now, timeout=20)
            elif reason is not None:
                self._record_feedback(self.corrected_bin, reason)
                self._show_corrected_result(now)
        elif self.screen == PICK_MATERIAL:
            option_positions = (
                (30, 68), (250, 68), (30, 116), (250, 116),
                (30, 164), (250, 164), (30, 212), (250, 212),
            )
            for (left, top), (label, value) in zip(option_positions, MATERIAL_OPTIONS):
                if left <= x <= left + 200 and top <= y <= top + 42:
                    self._record_feedback(self.corrected_bin, "wrong_material", value)
                    self._show_corrected_result(now)
                    return
            if 155 <= x <= 325 and 265 <= y <= 310:
                self._set_screen(PICK_REASON, now, timeout=20)
        elif self.screen == MANUAL_REVIEW:
            if 140 <= x <= 340 and 263 <= y <= 309:
                self._set_screen(IDLE, now)
        elif self.screen == WIFI_ERROR:
            self._set_screen(IDLE, now)

    def _show_corrected_result(self, now: float):
        self.current_bin = self.corrected_bin
        self.corrected = True
        screen = SPECIAL if self.current_bin == "special_disposal" else RESULT
        self._set_screen(screen, now, timeout=3)

    def render(self, frame: np.ndarray | None = None, now: float | None = None) -> np.ndarray:
        now = self.clock() if now is None else now
        if self.screen == SCAN:
            canvas = self._render_scan(frame, now)
        else:
            canvas = Image.new("RGB", (WIDTH, HEIGHT), C_WHITE)
            draw = ImageDraw.Draw(canvas)
            renderers = {
                IDLE: self._render_idle,
                ANALYZING: self._render_analyzing,
                RESULT: self._render_result,
                PICK_BIN: self._render_pick_bin,
                PICK_REASON: self._render_pick_reason,
                PICK_MATERIAL: self._render_pick_material,
                SPECIAL: self._render_special,
                MANUAL_REVIEW: self._render_manual_review,
                WIFI_ERROR: self._render_wifi_error,
                QR: self._render_qr,
            }
            renderers[self.screen](draw, canvas, now)
        return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)

    def _text(self, draw, xy, text, size, color, anchor="mm", spacing=4, align="center"):
        draw.multiline_text(
            xy, text, font=self._fonts[size], fill=color, anchor=anchor,
            spacing=spacing, align=align,
        )

    def _header(self, draw, title: str, color=C_GREEN):
        draw.rectangle((0, 0, WIDTH, 56), fill=color)
        self._text(draw, (WIDTH // 2, 28), title, 20, C_WHITE)

    def _button(
        self, draw, rect, text, background, foreground,
        size=20, outline=None, radius=14,
    ):
        draw.rounded_rectangle(
            rect, radius=radius, fill=background,
            outline=outline, width=2 if outline else 1,
        )
        left, top, right, bottom = rect
        self._text(draw, ((left + right) // 2, (top + bottom) // 2), text, size, foreground)

    def _render_idle(self, draw, _canvas, _now):
        draw.rectangle((0, 0, WIDTH, HEIGHT), fill=C_MINT)
        draw.ellipse((200, 44, 280, 124), fill=C_GREEN)
        self._text(draw, (240, 84), "SS", 28, C_WHITE)
        self._text(draw, (240, 159), "Smart Sort", 28, C_GREEN)
        self._text(draw, (240, 202), "Step up to scan an item", 20, C_GREEN)
        draw.rounded_rectangle((140, 240, 340, 280), radius=20, outline=C_GREEN, width=2)
        self._text(draw, (240, 260), "Waiting for a user", 16, C_GREEN)

    def _render_scan(self, frame, now):
        if frame is None:
            canvas = Image.new("RGB", (WIDTH, HEIGHT), C_DARK)
            draw = ImageDraw.Draw(canvas)
            self._text(draw, (WIDTH // 2, HEIGHT // 2), "Starting camera...", 16, C_WHITE)
        else:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            canvas = Image.fromarray(rgb).resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)
            draw = ImageDraw.Draw(canvas)
            draw.rectangle((0, 0, WIDTH, 48), fill=C_DARK)
            self._text(draw, (WIDTH // 2, 24), "Hold your item steady", 20, C_WHITE)
        started_at = self.scan_started_at if self.scan_started_at is not None else now
        elapsed = max(0.0, now - started_at)
        remaining = max(0, COUNTDOWN_SECONDS - int(elapsed))
        if remaining:
            draw.ellipse((174, 94, 306, 226), fill=C_DARK, outline=C_WHITE, width=2)
            self._text(draw, (240, 160), str(remaining), 48, C_WHITE)
        return canvas

    def _render_analyzing(self, draw, _canvas, now):
        self._header(draw, "Checking your item...")
        draw.rounded_rectangle((90, 130, 390, 148), radius=9, fill=C_GREY)
        started_at = self.analysis_started_at if self.analysis_started_at is not None else now
        elapsed = max(0.0, now - started_at)
        progress = min(0.9, elapsed / 4.5 * 0.9)
        if progress > 0:
            draw.rounded_rectangle(
                (90, 130, 90 + int(300 * progress), 148), radius=9, fill=C_GREEN
            )
        self._text(draw, (WIDTH // 2, 177), "Usually under 5 seconds", 16, C_TEXT)

    def _render_result(self, draw, _canvas, _now):
        recycle = self.current_bin == "recycle"
        background = C_BLUE if recycle else C_DARK
        draw.rectangle((0, 0, WIDTH, HEIGHT), fill=background)
        self._text(draw, (WIDTH // 2, 40), "RECYCLE" if recycle else "TRASH", 48, C_WHITE)
        if recycle:
            draw.polygon(((30, 132), (80, 92), (80, 117), (150, 117), (150, 147),
                          (80, 147), (80, 172)), fill=C_WHITE)
            hint, hint_x = "Place in the\nblue bin", 350
        else:
            draw.polygon(((450, 132), (400, 92), (400, 117), (330, 117), (330, 147),
                          (400, 147), (400, 172)), fill=C_WHITE)
            hint, hint_x = "Place in the\nblack bin", 130
        self._text(draw, (hint_x, 132), hint, 28, C_WHITE)
        if recycle:
            self._text(draw, (WIDTH // 2, 184), "Food or grease? Put it in trash", 16, C_WHITE)
        detected = "Corrected by you" if self.corrected else f"Detected: {self.item_name}"
        self._text(draw, (WIDTH // 2, 205), detected, 16, (214, 228, 245))
        self._text(
            draw, (WIDTH // 2, 228),
            f"Confidence: {self.confidence * 100:.1f}%    Processing time: {self.latency_ms:.0f} ms",
            16, (214, 228, 245),
        )
        if self.corrected:
            draw.rounded_rectangle((30, 254, 450, 306), radius=14, fill=C_MINT)
            self._text(draw, (WIDTH // 2, 280), "Thanks for your feedback!", 16, C_GREEN)
        else:
            self._button(draw, (30, 250, 230, 310), "Looks right", C_WHITE, background, 20)
            self._button(draw, (250, 250, 450, 310), "That's wrong", C_PEACH, C_RUST, 20, C_RUST)

    def _render_pick_bin(self, draw, _canvas, _now):
        self._header(draw, "Which disposal is correct?", C_RUST)
        self._button(draw, (20, 86, 160, 196), "Recycle", C_BLUE, C_WHITE, 20)
        self._button(draw, (170, 86, 310, 196), "Trash", C_DARK, C_WHITE, 20)
        self._button(draw, (320, 86, 460, 196), "Other\ndisposal", C_RUST, C_WHITE, 18)
        self._button(draw, (155, 226, 325, 282), "Cancel", C_GREY, C_TEXT, 20, (189, 183, 171))

    def _render_pick_reason(self, draw, _canvas, _now):
        self._header(draw, "Why was it wrong? (optional)", C_RUST)
        options = (
            ("Wrong material", (30, 76, 230, 134)),
            ("Greasy or dirty", (250, 76, 450, 134)),
            ("Item not shown", (30, 146, 230, 204)),
            ("Something else", (250, 146, 450, 204)),
        )
        for label, rect in options:
            self._button(draw, rect, label, C_WHITE, C_RUST, 20, C_RUST)
        self._button(draw, (155, 230, 325, 286), "Skip", C_GREY, C_TEXT, 20, (189, 183, 171))

    def _render_pick_material(self, draw, _canvas, _now):
        self._header(draw, "What is the correct material?", C_RUST)
        positions = (
            (30, 68), (250, 68), (30, 116), (250, 116),
            (30, 164), (250, 164), (30, 212), (250, 212),
        )
        for (x, y), (label, _value) in zip(positions, MATERIAL_OPTIONS):
            self._button(draw, (x, y, x + 200, y + 42), label, C_WHITE, C_RUST, 16, C_RUST, 8)
        self._button(draw, (155, 265, 325, 310), "Cancel", C_GREY, C_TEXT, 16, (189, 183, 171), 8)

    def _render_special(self, draw, _canvas, _now):
        draw.rectangle((0, 0, WIDTH, HEIGHT), fill=C_RUST)
        self._text(draw, (WIDTH // 2, 40), "SPECIAL DISPOSAL", 38, C_WHITE)
        self._text(draw, (WIDTH // 2, 94), f"Detected: {self.item_name}", 20, C_WHITE)
        self._text(draw, (WIDTH // 2, 141), "Use an approved collection point.", 24, C_WHITE)
        self._text(draw, (WIDTH // 2, 183), "Do not place in recycling or trash.", 16, C_WHITE)
        self._text(draw, (WIDTH // 2, 225), self._metrics_text(), 14, C_WHITE)
        if self.corrected:
            draw.rounded_rectangle((30, 254, 450, 306), radius=14, fill=C_MINT)
            self._text(draw, (WIDTH // 2, 280), "Thanks for your feedback!", 16, C_GREEN)
        else:
            self._button(draw, (30, 250, 230, 310), "Looks right", C_WHITE, C_RUST, 20)
            self._button(draw, (250, 250, 450, 310), "That's wrong", C_PEACH, C_RUST, 20, C_WHITE)

    def _render_manual_review(self, draw, _canvas, _now):
        self._header(draw, "PLEASE ASK FOR HELP", C_RUST)
        draw.rounded_rectangle((40, 78, 440, 194), radius=16, fill=C_GREY, outline=C_RUST, width=2)
        self._text(draw, (240, 136), "We couldn't confidently\nidentify this item.", 28, C_RUST)
        self._text(draw, (240, 216), "Please don't place it yet.", 16, C_TEXT)
        self._text(draw, (240, 246), self._metrics_text(), 16, C_TEXT)
        self._button(draw, (140, 263, 340, 309), "Return to start", C_GREEN, C_WHITE, 20)

    def _render_wifi_error(self, draw, _canvas, _now):
        self._header(draw, "WI-FI CONNECTION LOST", C_RUST)
        draw.rounded_rectangle((40, 78, 440, 194), radius=16, fill=C_PEACH, outline=C_RUST, width=2)
        self._text(draw, (240, 136), "Unable to connect\nto the Wi-Fi.", 28, C_RUST)
        self._text(draw, (240, 226), "Please check that your WiFi is turned on\nand that Smart Sort is within range.", 16, C_TEXT)
        self._text(draw, (240, 278), "Click anywhere to retry.", 16, C_RUST)

    def _render_qr(self, draw, canvas, _now):
        self._header(draw, "SMART SORT DASHBOARD")
        qr = self._qr_image.resize((185, 185), Image.Resampling.NEAREST)
        canvas.paste(qr, ((WIDTH - 185) // 2, 65))
        self._text(draw, (WIDTH // 2, 278), "Scan to view Smart Sort data", 16, C_TEXT)

    def _metrics_text(self):
        return f"Confidence: {self.confidence * 100:.1f}%    Processing time: {self.latency_ms:.0f} ms"

    def close(self):
        if self._owns_executor:
            self.executor.shutdown(wait=False, cancel_futures=True)
        if self._saver is not None:
            self._saver.shutdown(wait=True)   # let the last save finish


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera device index")
    parser.add_argument("--api-url", default=API_URL, help="Smart Sort /classify URL")
    parser.add_argument("--dashboard-url", default=DASHBOARD_URL, help="URL encoded in the dashboard QR")
    parser.add_argument("--no-save", action="store_true",
                        help="show predictions only; don't save scans to the dashboard")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    camera = cv2.VideoCapture(args.camera)
    save_url = None if args.no_save else args.api_url.rsplit("/classify", 1)[0]
    demo = FirmwareUIDemo(api_url=args.api_url, dashboard_url=args.dashboard_url,
                          save_url=save_url)
    if not camera.isOpened():
        demo.error_message = f"Could not open camera {args.camera}"
        demo._set_screen(MANUAL_REVIEW, demo.clock(), timeout=20)

    window = "Smart Sort - Firmware UI Demo"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(window, lambda event, x, y, _flags, _param: (
        demo.handle_click(x, y) if event == cv2.EVENT_LBUTTONUP else None
    ))

    try:
        while True:
            frame = None
            if demo.screen == SCAN and camera.isOpened():
                ok, captured = camera.read()
                if ok:
                    frame = captured
            now = demo.clock()
            demo.tick(frame, now)
            cv2.imshow(window, demo.render(frame, now))
            key = cv2.waitKey(5) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" ") and demo.screen == IDLE:
                demo.start_scan(now)
    finally:
        camera.release()
        demo.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
