"""Smart Sort PC YOLO11n detector -> REAL nine-class MobileNetV2 FastAPI classifier.

YOLO11n detects COCO *objects* and gates the camera trigger; the separately running
ml/src/smartsort_ml/app.py classifies the cropped JPEG's *material*. These are distinct models.

Start server (terminal 1, from repository's ml directory):
    python -m uvicorn smartsort_ml.app:app --host 127.0.0.1 --port 8000
Run PC camera (terminal 2, from repository's firmware directory):
    python desktop/yolo11n_pc_test.py --source 0
Test a file without camera / YOLO:
    python desktop/yolo11n_pc_test.py --image C:\\path\\to\\item.jpg

Uploads are ON by default. Use --dry-run to exercise YOLO without contacting the API.
Press S for manual center-zone image classification (including objects YOLO misses),
F to classify the full frame, R to reset the trigger, Q to quit.

The host-only YOLO11n detector has 80 COCO categories and NO hand class. It cannot
recognize every physical item or guarantee that hands will be excluded. This script
is not ESP32-S3 firmware and must not actuate physical sorting hardware unattended.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, Future
import json
import math
import mimetypes
import os
from pathlib import Path
import sys
import time
from urllib.parse import urlsplit, urlunsplit


ALLOWED_DISPOSALS = frozenset({"recycling", "landfill", "special_disposal", "manual_review"})
EXPECTED_CLASSES = frozenset({
    "battery", "cardboard", "electronics", "glass", "light_bulb", "paper",
    "plastic_bag", "plastic_container", "trash",
})
DEFAULT_URL = os.getenv("SMARTSORT_API_URL", "http://127.0.0.1:8000/classify")


class ClassificationAPIError(RuntimeError):
    """Unreachable API, invalid API response, or model unavailable."""


def health_endpoint(api_url: str) -> str:
    """Build /health at the same origin and API prefix as /classify."""
    parts = urlsplit(api_url)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise ClassificationAPIError(f"Invalid --api-url: {api_url!r}")
    path = parts.path.rstrip("/")
    if not path.endswith("/classify"):
        raise ClassificationAPIError("--api-url must end with /classify")
    return urlunsplit((parts.scheme, parts.netloc, path[:-len("classify")] + "health", "", ""))


def check_api(client, api_url: str, timeout: float = 5.0) -> None:
    """Ensure the *model*, not merely the web server, is loaded."""
    url = health_endpoint(api_url)
    try:
        response = client.get(url, timeout=timeout)
        response.raise_for_status()
        data = response.json()
    except Exception as exc:
        raise ClassificationAPIError(f"Cannot reach Smart Sort /health at {url}: {exc}") from exc
    if not isinstance(data, dict) or data.get("status") != "ok" or data.get("model_loaded") is not True:
        raise ClassificationAPIError(f"Smart Sort API did not report model_loaded=true: {data!r}")


def validate_classification(data) -> dict:
    """Reject incorrect/missing API schema; never mistake a YOLO label for material."""
    if not isinstance(data, dict):
        raise ClassificationAPIError("/classify response must be a JSON object")
    material = data.get("material")
    disposal = data.get("classification")
    if not isinstance(material, str) or material not in EXPECTED_CLASSES:
        raise ClassificationAPIError(f"Unexpected material {material!r}; expected the nine-class model")
    if not isinstance(disposal, str) or disposal not in ALLOWED_DISPOSALS:
        raise ClassificationAPIError(f"Unexpected disposal route {disposal!r}")
    for key in ("confidence", "latency_ms"):
        value = data.get(key)
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
            raise ClassificationAPIError(f"Invalid {key}: {value!r}")
    if not 0 <= data["confidence"] <= 1 or data["latency_ms"] < 0:
        raise ClassificationAPIError("Confidence outside [0,1] or negative latency")
    return data


def classify_bytes(client, api_url: str, image_data: bytes,
                   filename: str = "item.jpg", mime: str = "image/jpeg",
                   timeout: float = 8.0) -> dict:
    """Actually POST image bytes to the real FastAPI /classify endpoint."""
    if not image_data:
        raise ClassificationAPIError("Cannot classify an empty image")
    try:
        response = client.post(
            api_url, files={"file": (filename, image_data, mime)}, timeout=timeout)
        response.raise_for_status()
        return validate_classification(response.json())
    except ClassificationAPIError:
        raise
    except Exception as exc:
        raise ClassificationAPIError(f"Smart Sort /classify request failed: {exc}") from exc


def crop_to_detection(frame, detection, pad: float = 0.08):
    """Crop an object from the SAME clean frame YOLO inspected (no bounding-box overlay)."""
    height, width = frame.shape[:2]
    x1 = max(0, math.floor((detection.x1 - pad) * width))
    y1 = max(0, math.floor((detection.y1 - pad) * height))
    x2 = min(width, math.ceil((detection.x2 + pad) * width))
    y2 = min(height, math.ceil((detection.y2 + pad) * height))
    if x1 >= x2 or y1 >= y2:
        raise ValueError("YOLO supplied an empty crop")
    return frame[y1:y2, x1:x2].copy()


def crop_to_zone(frame, zone):
    """Manual S-key capture of the center inspection region, independent of YOLO."""
    height, width = frame.shape[:2]
    left, top, right, bottom = zone
    x1, y1 = int(left * width), int(top * height)
    x2, y2 = max(x1 + 1, int(right * width)), max(y1 + 1, int(bottom * height))
    return frame[y1:y2, x1:x2].copy()


def format_result(data: dict) -> str:
    return (f"MobileNetV2: {data['material'].upper()} ({data['confidence']:.1%})"
            f" | UIowa disposal: {data['classification'].upper()}"
            f" | API inference: {data['latency_ms']:.1f} ms")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YOLO11n camera trigger + real Smart Sort nine-class ML API")
    parser.add_argument("--source", default="0", help="Webcam index (e.g. 0) or video path")
    parser.add_argument("--image", type=Path, help="Send a single existing photo directly to ML API; no YOLO/camera needed")
    parser.add_argument("--model", default="yolo11n.pt", help="Ultralytics YOLO object detector weights")
    parser.add_argument("--api-url", default=DEFAULT_URL, help="Running Smart Sort FastAPI /classify endpoint")
    parser.add_argument("--dry-run", action="store_true", help="YOLO preview only, disable all image uploads")
    parser.add_argument("--send", action="store_true", help="Compatibility option; sending is now the default")
    parser.add_argument("--check-api", action="store_true", help="Check loaded ML API and exit without opening the camera")
    parser.add_argument("--threshold", type=float, default=0.55, help="YOLO confidence threshold")
    parser.add_argument("--hold-ms", type=int, default=500, help="Stable eligible YOLO detection duration")
    parser.add_argument("--rearm-ms", type=int, default=1000, help="Time without YOLO object to allow another automatic scan")
    parser.add_argument("--min-area", type=float, default=0.02, help="Minimum bounding-box area as image fraction")
    parser.add_argument("--zone-width", type=float, default=0.60, help="Centered portion of image for automatic scanning")
    parser.add_argument("--api-timeout", type=float, default=8.0, help="Seconds to wait for ML API response")
    parser.add_argument("--save-crops", type=Path, help="Optional directory for saving JPEG images actually uploaded")
    return parser


def validate_args(parser, args):
    if args.dry_run and args.send:
        parser.error("--send and --dry-run conflict")
    if args.dry_run and (args.image or args.check_api):
        parser.error("--dry-run cannot be used with --image or --check-api")
    if not (0 < args.threshold <= 1) or not (0 < args.min_area < 1) or not (0 < args.zone_width <= 1):
        parser.error("threshold, min-area and zone-width must be in (0,1]")
    if args.hold_ms < 0 or args.rearm_ms < 0 or args.api_timeout <= 0:
        parser.error("durations must be nonnegative and API timeout positive")
    try:
        health_endpoint(args.api_url)
    except ClassificationAPIError as exc:
        parser.error(str(exc))


def run_single_image(args, requests_module) -> int:
    path = args.image.expanduser().resolve()
    if not path.is_file():
        raise ClassificationAPIError(f"Image does not exist: {path}")
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if not mime.startswith("image/"):
        raise ClassificationAPIError(f"Expected image file, got {path.name}")
    result = classify_bytes(requests_module, args.api_url, path.read_bytes(),
                            filename=path.name, mime=mime, timeout=args.api_timeout)
    print(format_result(result), flush=True)
    print("Exact API JSON:", json.dumps(result, indent=2), flush=True)
    return 0


def run_camera(args, requests_module) -> int:
    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as exc:
        raise ClassificationAPIError(
            f"Camera dependencies missing: {exc}. Install: python -m pip install ultralytics opencv-python requests") from exc
    from auto_scan import AutoScan, Detection, State

    half = args.zone_width / 2
    zone = (.5 - half, .5 - half, .5 + half, .5 + half)
    gate = AutoScan(confirm_ms=args.hold_ms, rearm_ms=args.rearm_ms,
                    threshold=args.threshold, min_area=args.min_area, zone=zone)
    detector = YOLO(args.model)
    src = int(args.source) if args.source.isdecimal() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise ClassificationAPIError(f"Cannot open webcam or video: {args.source!r}")

    print("YOLO11n detects possible objects; MobileNetV2 API classifies material.", flush=True)
    print("ML API uploads:", "DISABLED (--dry-run)" if args.dry_run else "ENABLED automatically", flush=True)
    print("Controls: S=scan center manually, F=scan full frame, R=reset trigger, Q=quit", flush=True)
    print("YOLO only recognizes 80 COCO categories; S or F works when it misses your waste item.", flush=True)
    print("Person class is excluded but hand/arm exclusion is NOT guaranteed.", flush=True)

    last_result = None
    last_error = None
    pending: Future | None = None
    scans = 0
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="smart-sort-api")

    def enqueue(crop, kind):
        nonlocal pending, scans, last_error
        if pending is not None:
            return
        if crop.size == 0:
            last_error = "Empty camera crop"
            return
        ok, encoded = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        if not ok:
            last_error = "Could not encode JPEG"
            return
        scans += 1
        image_bytes = encoded.tobytes()
        if args.save_crops is not None:
            args.save_crops.mkdir(parents=True, exist_ok=True)
            output = args.save_crops / f"scan_{int(time.time() * 1000)}_{scans:04d}.jpg"
            output.write_bytes(image_bytes)
            print("[CAPTURE] Saved exact camera crop:", output, flush=True)
        if args.dry_run:
            print(f"[DRY RUN] {kind}: would POST {len(image_bytes)} JPEG bytes to {args.api_url}", flush=True)
            if gate.state == State.CAPTURE_PENDING:
                gate.capture_finished()
            return
        print(f"[UPLOADING] {kind}: sending {len(image_bytes)} JPEG bytes to {args.api_url}", flush=True)
        last_error = None
        pending = worker.submit(classify_bytes, requests_module, args.api_url, image_bytes,
                                "item.jpg", "image/jpeg", args.api_timeout)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera disconnected or end of video.", flush=True)
                break
            raw_frame = frame.copy()  # Always send unmodified pixels, never overlay boxes or labels.
            h, w = raw_frame.shape[:2]

            if pending is not None and pending.done():
                try:
                    last_result = pending.result()
                    last_error = None
                    print("[CLASSIFIED]", format_result(last_result), flush=True)
                    print("[API JSON]", json.dumps(last_result, sort_keys=True), flush=True)
                except Exception as exc:
                    last_error = str(exc)
                    print("[API ERROR]", last_error, flush=True)
                finally:
                    pending = None
                    if gate.state == State.CAPTURE_PENDING:
                        gate.capture_finished()

            started = time.monotonic()
            outputs = detector.predict(raw_frame, imgsz=320, conf=args.threshold, verbose=False)
            if not outputs:
                raise RuntimeError("YOLO returned no results")
            output = outputs[0]
            infer_ms = (time.monotonic() - started) * 1000
            visible = raw_frame.copy()
            seen = []
            for box in output.boxes:
                class_id = int(box.cls.item())
                score = float(box.conf.item())
                x1, y1, x2, y2 = (float(x) for x in box.xyxy[0].tolist())
                seen.append(Detection(class_id, score, x1 / w, y1 / h, x2 / w, y2 / h))
                color = (0, 0, 255) if class_id == 0 else (0, 180, 0)
                cv2.rectangle(visible, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                label = output.names.get(class_id, str(class_id))
                cv2.putText(visible, f"YOLO: {label} {score:.2f}",
                            (int(x1), max(45, int(y1) - 4)), cv2.FONT_HERSHEY_SIMPLEX, .52, color, 2)

            if pending is None and gate.update(seen, int(time.monotonic() * 1000)):
                target = gate.target
                label = output.names.get(target.class_id, str(target.class_id))
                print(f"[YOLO TRIGGER] {label} at {target.confidence:.1%}; capturing for MobileNetV2", flush=True)
                try:
                    enqueue(crop_to_detection(raw_frame, target), f"automatic YOLO {label}")
                except Exception as exc:
                    last_error = str(exc)
                    print("[CAPTURE ERROR]", last_error, flush=True)
                    gate.capture_finished()

            zl, zt, zr, zb = zone
            cv2.rectangle(visible, (int(w * zl), int(h * zt)),
                          (int(w * zr), int(h * zb)), (0, 255, 255), 2)
            status = "UPLOADING" if pending is not None else gate.state.value
            rows = [
                f"Smart Sort | {status} | YOLO PC: {infer_ms:.0f} ms",
                "YOLO: object trigger | MobileNetV2: material classification",
                "S = classify center | F = full frame | R = reset | Q = quit",
            ]
            if last_result:
                rows.extend([f"ML MATERIAL: {last_result['material']} ({last_result['confidence']:.1%})",
                             f"UIowa DISPOSAL: {last_result['classification']}"])
            if last_error:
                rows.append("ML API ERROR: " + last_error[:80])
            for index, line in enumerate(rows):
                y = 25 + index * 26
                # Black shadow gives legibility against a real camera image.
                cv2.putText(visible, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, .58,
                            (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(visible, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, .58,
                            (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow("Smart Sort - YOLO11n to MobileNetV2", visible)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r"):
                if pending is None:
                    gate.reset()
                    print("[RESET] Detector trigger reset", flush=True)
            if key in (ord("s"), ord("f")):
                if pending is not None:
                    print("[BUSY] Waiting for current ML classification to finish", flush=True)
                else:
                    manual_crop = crop_to_zone(raw_frame, zone) if key == ord("s") else raw_frame.copy()
                    enqueue(manual_crop, "manual center" if key == ord("s") else "manual full frame")
                    # A manual scan of a YOLO-eligible object should not auto-repeat immediately.
                    if gate.state != State.WAIT_FOR_REMOVAL:
                        gate.state = State.CAPTURE_PENDING
                        if args.dry_run:
                            gate.capture_finished()
    finally:
        cap.release()
        cv2.destroyAllWindows()
        worker.shutdown(wait=True, cancel_futures=False)
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    if args.dry_run and args.save_crops:
        print("Note: --save-crops also works in --dry-run mode.", flush=True)
    try:
        import requests
    except ImportError as exc:
        parser.error(f"Missing requests package: {exc}. Install: python -m pip install requests")
    try:
        if not args.dry_run:
            check_api(requests, args.api_url, min(5.0, args.api_timeout))
            print("[CONNECTED] Smart Sort /health reports model_loaded=True at",
                  health_endpoint(args.api_url), flush=True)
        if args.check_api:
            return 0
        if args.image:
            return run_single_image(args, requests)
        return run_camera(args, requests)
    except (ClassificationAPIError, OSError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr, flush=True)
        if not args.dry_run:
            print("Start the API using: cd ml; python -m uvicorn smartsort_ml.app:app --host 127.0.0.1 --port 8000",
                  file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
