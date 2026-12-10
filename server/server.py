"""Smart Sort server: the one server the whole project runs on.

The ESP32 kiosk and the PC barcode prototype both talk to it. It classifies
photos with the ML model, saves results in Supabase, and tells the sorter
which way to send the item: recycling -> "left", trash -> "right".

Endpoints, in the order a camera scan uses them
-----------------------------------------------
GET  /health     Is the server up and is the model loaded? (checked at boot)
POST /classify   1. Photo (multipart field "file") -> disposal decision.
                    Runs the model in ml/src/smartsort_ml/app.py. Saves nothing, so it stays fast.
POST /api/image  2. Same photo as raw JPEG -> Supabase Storage. Returns image_path.
POST /api/transactions/finalize
                 3. The result after the user confirms or corrects it, plus
                    image_path -> one row in the `transactions` table.
POST /api/scan   Barcode prototype: the looked-up item -> `transactions`.

Start it from the project root with:  ./run.sh
Docs:  http://<this-pc>:8000/docs
"""

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from server.db import SupabaseRepo

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("smartsort")


# The ML team's classifier lives in the ml/src/smartsort_ml package. Putting
# ml/src on the path lets this server import it without installing it.
sys.path.append(str(Path(__file__).resolve().parents[1] / "ml" / "src"))
from smartsort_ml import app as ml  # noqa: E402

MAX_IMAGE_BYTES = 2_000_000      # reject photos larger than ~2 MB

# Which way the sorter moves each category. Change it here if the bins swap.
BIN_DIRECTION = {"recycling": "left", "trash": "right"}


@asynccontextmanager
async def lifespan(_: FastAPI):
    ml.load_model()   # load the model once, when the server starts
    yield


app = FastAPI(title="Smart Sort", lifespan=lifespan)

# The classifier keeps its own code in smartsort_ml/app.py; the server just exposes it.
app.add_api_route("/classify", ml.classify, methods=["POST"],
                  response_model=ml.ClassificationResponse)


def get_repo() -> SupabaseRepo:
    """Dependency so tests can replace the real database with a fake one."""
    return SupabaseRepo()


# ---------------------------------------------------------------- input shape
# Pydantic checks every request body; bad input becomes a 400 (see bad_input).


class Scan(BaseModel):
    """The JSON the barcode scanner sends to /api/scan."""

    barcode: str = Field(min_length=1, max_length=128)
    item_name: str | None = Field(default=None, max_length=512)
    material: str | None = Field(default=None, max_length=128)
    category: Literal["recycling", "trash"] | None = None   # None = couldn't decide
    latency_ms: float = Field(default=0, ge=0)

    @field_validator("barcode", "item_name", "material", "category", mode="before")
    @classmethod
    def clean(cls, value, info):
        """Trim spaces, '' -> None, lowercase material/category."""
        if not isinstance(value, str):
            return value
        value = value.strip()
        if info.field_name in ("material", "category"):
            value = value.lower()
        if info.field_name == "barcode":
            return value  # an empty barcode is rejected by min_length
        return value or None


# The buttons on the kiosk's "wrong material" screen (firmware/src/ui/ui.cpp,
# build_material). The model's own class names are accepted as well, which is
# what the laptop webcam demo sends.
KIOSK_MATERIALS = {"cardboard", "glass", "metal", "paper", "plastic", "rubber", "textile", "trash"}


class FinalizedReview(BaseModel):
    """The JSON the kiosk sends to /api/transactions/finalize after the user
    accepts or corrects a camera classification."""

    original_category: Literal["recycling", "trash"]   # what the model said
    category: Literal["recycling", "trash"]            # what the user confirmed
    confidence: float | None = Field(default=None, ge=0, le=1)
    latency_ms: float = Field(ge=0)
    feedback_provided: bool = False
    feedback_reason: str | None = Field(default=None, max_length=1000)
    image_path: str | None = None      # from /api/image; None if the upload failed
    material: str | None = None        # the model's material label
    # Set when the user picked "wrong material": one of KIOSK_MATERIALS or a
    # class the loaded model knows (checked in valid_material below).
    changed_material: str | None = None

    @field_validator("original_category", "category", "feedback_reason",
                     "changed_material", mode="before")
    @classmethod
    def clean(cls, value, info):
        """Trim spaces, '' -> None, lowercase everything except the free-text reason."""
        if not isinstance(value, str):
            return value
        value = value.strip()
        if info.field_name != "feedback_reason":
            value = value.lower()
        return value or None

    @field_validator("changed_material")
    @classmethod
    def valid_material(cls, value):
        allowed = KIOSK_MATERIALS | set(ml.MATERIAL_CLASSES)
        if value is not None and value not in allowed:
            raise ValueError(f"must be one of {sorted(allowed)}")
        return value


def error(status: int, message: str) -> JSONResponse:
    """Every error from this server looks like {"error": "message"}."""
    return JSONResponse(status_code=status, content={"error": message})


@app.exception_handler(RequestValidationError)
async def bad_input(_: Request, exc: RequestValidationError):
    first = exc.errors()[0]
    field = ".".join(str(part) for part in first["loc"] if part != "body")
    return error(400, f"{field}: {first['msg']}")


# ---------------------------------------------------------------- routes


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": ml.model is not None}


@app.post("/api/scan", status_code=201)
def receive_scan(scan: Scan, repo=Depends(get_repo)):
    """Barcode already looked up by the scanner: log it and say which way to sort."""
    status = "success" if scan.category else "retry"
    direction = BIN_DIRECTION.get(scan.category)  # None if there's no category

    try:
        transaction_id = repo.log_scan(scan, status, direction)
    except Exception:
        log.exception("Supabase write failed")
        return error(503, "database unavailable")

    return {"accepted": True, "status": status,
            "transaction_id": transaction_id, "bin_direction": direction}


@app.post("/api/transactions/finalize", status_code=201)
def finalize_transaction(
    review: FinalizedReview,
    repo=Depends(get_repo),
):
    """Save a camera transaction after the user completes their review."""

    # Determine the final sorting direction from the reviewed category.
    direction = BIN_DIRECTION.get(review.category)

    # A correction or feedback reason counts as feedback.
    feedback_provided = (
        review.feedback_provided
        or review.category != review.original_category
        or review.feedback_reason is not None
        or review.changed_material is not None
    )

    row = review.model_dump() | {"feedback_provided": feedback_provided,
                                 "bin_direction": direction}
    try:
        transaction = repo.save_camera_transaction(row)
    except Exception:
        log.exception("Camera transaction save failed")
        return error(503, "database unavailable")

    if not transaction:
        return error(503, "transaction could not be saved")

    return {
        "accepted": True,
        "transaction_id": transaction["id"],
        "original_category": review.original_category,
        "category": review.category,
        "feedback_provided": feedback_provided,
        "bin_direction": direction,
    }


@app.post("/api/image", status_code=201)
async def receive_image(request: Request, repo=Depends(get_repo)):
    """Camera sends raw JPEG bytes (Content-Type: image/jpeg).

    Returns the storage path; the kiosk passes it to /api/transactions/finalize
    so the transaction row links to its photo.
    """
    if request.headers.get("content-type", "").split(";")[0].strip() != "image/jpeg":
        return error(415, "content type must be image/jpeg")

    image = await request.body()
    if not image or len(image) > MAX_IMAGE_BYTES:
        return error(413, "image is empty or too large")

    try:
        path = await run_in_threadpool(repo.save_image, image)  # blocking upload
    except Exception:
        log.exception("Supabase upload failed")
        return error(503, "storage unavailable")

    return {"accepted": True, "image_path": path}
