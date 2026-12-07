"""Smart Sort image-classification API with configurable location-aware disposal rules.

GET /health and POST /classify retain their existing JSON response schemas.
Displayed material is a reporting category, not a guarantee an item is clean,
empty, safe to discard, or accepted by a campus collection program.

Location rules live in config/rules/uiowa.json.
Additional locations can later be added under its ``locations`` key. The model
classifier is independent of the location-specific disposal decision.

To run locally: python -m uvicorn smartsort_ml.app:app --host 127.0.0.1 --port 8000 --reload
"""
import io
import json
import logging
import math
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from .model_utils import build_model, make_tta_batch, select_class
from .setup_data import CLASSES as SUPPORTED_CLASSES
from PIL import Image, ImageOps
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

logger = logging.getLogger('smart-sort-api')
OLD_CLASSES = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
ML_ROOT = Path(__file__).resolve().parents[2]
MODEL_CANDIDATES = (
    ML_ROOT / 'artifacts' / 'models' / 'smart_sort_classifier' / 'smart_sort_classifier.pth',
    ML_ROOT / 'artifacts' / 'models' / 'mobilenetv2_combined' / 'smart_sort_mobilenetv2_combined.pth',
    ML_ROOT / 'artifacts' / 'models' / 'smart_sort_mobilenetv2_6class.pth',
)
DEFAULT_MODEL = next((str(path) for path in MODEL_CANDIDATES if path.is_file()),
                     str(MODEL_CANDIDATES[0]))
MODEL_PATH = os.getenv('SMARTSORT_MODEL_PATH', DEFAULT_MODEL)
DISPLAY_MAP = {
    'battery': 'Electronics', 'electronics': 'Electronics',
    'trash': 'Trash', 'cardboard': 'Cardboard',
    'glass': 'Glass', 'paper': 'Paper', 'plastic_container': 'Plastic Container',
    'aluminum_can': 'Aluminum Can',
    'metal': 'Other materials', 'plastic': 'Other materials',
    'metal_can': 'Other materials', 'rubber': 'Other materials',
}
RULES_PATH = Path(os.getenv('SMARTSORT_RULES_PATH', str(ML_ROOT / 'config' / 'rules' / 'uiowa.json')))
MATERIAL_CLASSES = OLD_CLASSES.copy()
VALID_DISPOSALS = {'recycling', 'landfill', 'special_disposal', 'manual_review'}
TEMPERATURE = 1.0
MANUAL_CHECK_LABEL = 'Other / Manual Check'


def load_location_rules(path=RULES_PATH, location=None):
    """Reject malformed and missing configurations; never silently fall back."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if data.get('schema_version') != 1 or not isinstance(data.get('locations'), dict):
        raise ValueError(f'Invalid rules schema: {path}')
    chosen = location or os.getenv('SMARTSORT_LOCATION') or data.get('default_location')
    locations = data['locations']
    if chosen not in locations:
        raise ValueError(f'Unknown location {chosen!r}; supported locations: {sorted(locations)}')
    entries = locations[chosen].get('rules')
    if not isinstance(entries, dict) or not entries:
        raise ValueError(f'No disposal rules for {chosen!r}')
    result = {}
    for label, entry in entries.items():
        if not isinstance(label, str) or not label or not isinstance(entry, dict):
            raise ValueError(f'Invalid rule entry: {label!r}')
        disposition = entry.get('disposal')
        if disposition not in VALID_DISPOSALS:
            raise ValueError(f'Invalid disposal {disposition!r} for {label!r}')
        result[label] = disposition
    return chosen, result


LOCATION, UIOWA_RULES = load_location_rules()
def build_preprocess(metadata):
    # Historical checkpoints without preprocessing metadata were trained with
    # a direct 224x224 resize. Preserve that behavior instead of changing the
    # preprocessing for the legacy compatibility path.
    if not isinstance(metadata, dict) or 'preprocess' not in metadata:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
        ])
    cfg = metadata.get('preprocess', {})
    image_size = int(cfg.get('image_size', 224))
    resize_size = int(cfg.get('resize_size', image_size + 32))
    mean = cfg.get('mean', [.485, .456, .406])
    std = cfg.get('std', [.229, .224, .225])
    interpolation_name = str(cfg.get('interpolation', 'bilinear')).lower()
    interpolation = {
        'bilinear': transforms.InterpolationMode.BILINEAR,
        'bicubic': transforms.InterpolationMode.BICUBIC,
        'nearest': transforms.InterpolationMode.NEAREST,
        'lanczos': transforms.InterpolationMode.LANCZOS,
    }.get(interpolation_name, transforms.InterpolationMode.BILINEAR)
    return transforms.Compose([
        transforms.Resize(resize_size, interpolation=interpolation),
        transforms.CenterCrop((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

preprocess = build_preprocess({})
MODEL_ARCHITECTURE = 'mobilenet_v2'
app = FastAPI(title='Smart Sort Classification API', version='1.3.0')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])
model = None


class ClassificationResponse(BaseModel):
    classification: str
    confidence: float
    material: str
    latency_ms: float


@app.on_event('startup')
def load_model():
    global model, MATERIAL_CLASSES, preprocess, MODEL_ARCHITECTURE, TEMPERATURE
    checkpoint = Path(MODEL_PATH)
    logger.info('Loading Smart Sort image classifier from %s for location %s', checkpoint, LOCATION)
    state = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if isinstance(state, dict) and 'model_state_dict' in state:
        state = state['model_state_dict']
    metadata_path = checkpoint.with_suffix('.classes.json')
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding='utf-8'))
        classes = metadata.get('classes') if isinstance(metadata, dict) else metadata
        MODEL_ARCHITECTURE = metadata.get('architecture', 'mobilenet_v2') if isinstance(metadata, dict) else 'mobilenet_v2'
    else:
        metadata = {}
        classes = OLD_CLASSES if state.get('classifier.1.weight') is not None and len(state['classifier.1.weight']) == len(OLD_CLASSES) else None
        MODEL_ARCHITECTURE = 'mobilenet_v2'
    if not isinstance(classes, list) or len(classes) < 2:
        raise ValueError(f'Missing or invalid model class metadata: {metadata_path}')
    has_calibration = isinstance(metadata, dict) and 'temperature' in metadata
    temperature = float(metadata['temperature']) if has_calibration else 1.0
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError(f'Invalid calibration temperature in model metadata: {metadata_path}')
    if not has_calibration:
        logger.warning('No fitted temperature in %s; using uncalibrated T=1.0', metadata_path)
    unsupported = set(classes) - (set(SUPPORTED_CLASSES) | set(OLD_CLASSES))
    if unsupported:
        raise ValueError(f'Model contains labels outside the active Smart Sort taxonomy: {sorted(unsupported)}')
    missing = set(classes) - set(UIOWA_RULES)
    if missing:
        raise ValueError(f'No {LOCATION} routing rules for internal model classes: {sorted(missing)}')
    m, _weights = build_model(MODEL_ARCHITECTURE, len(classes), pretrained=False)
    m.load_state_dict(state, strict=True)
    m.eval()
    preprocess = build_preprocess(metadata)
    MATERIAL_CLASSES = classes
    TEMPERATURE = temperature
    model = m
    logger.info('Loaded %s with %d internal classes and temperature %.4f',
                MODEL_ARCHITECTURE, len(classes), TEMPERATURE)

@app.get('/health')
def health_check():
    return {'status': 'ok', 'model_loaded': model is not None}

@app.post('/classify', response_model=ClassificationResponse)
async def classify(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail='Model not loaded yet.')
    if not file.content_type or not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail='Uploaded file must be an image.')
    started = time.perf_counter()
    try:
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(await file.read()))).convert('RGB')
    except Exception:
        raise HTTPException(status_code=400, detail='Could not decode image.')
    x = make_tta_batch(image, preprocess)
    with torch.inference_mode():
        probabilities = F.softmax(model(x) / TEMPERATURE, dim=1).mean(dim=0)
    material_internal, decision_confidence = select_class(probabilities, MATERIAL_CLASSES)
    if material_internal is None:
        material = MANUAL_CHECK_LABEL
        display_probability = decision_confidence
        disposition = 'manual_review'
    else:
        material = DISPLAY_MAP[material_internal]
        # Confidence follows the displayed reporting category while routing
        # retains the internal class-specific disposal rule.
        display_probability = sum(float(probabilities[i]) for i, label in enumerate(MATERIAL_CLASSES)
                                  if DISPLAY_MAP[label] == material)
        disposition = UIOWA_RULES[material_internal]
    # This opt-in guard does NOT solve high-confidence mistakes; it only prevents
    # close-call pairs from being routed automatically. Keep default behavior when
    # the variable is absent, and preserve the four-field response schema.
    margin = float(os.getenv('SMARTSORT_GLASS_PLASTIC_REVIEW_MARGIN', '0'))
    if not 0 <= margin <= 1:
        raise RuntimeError('SMARTSORT_GLASS_PLASTIC_REVIEW_MARGIN must be between 0 and 1')
    if (margin and material_internal in {'glass', 'plastic_container'}
            and {'glass', 'plastic_container'}.issubset(MATERIAL_CLASSES)):
        g = float(probabilities[MATERIAL_CLASSES.index('glass')])
        p = float(probabilities[MATERIAL_CLASSES.index('plastic_container')])
        if abs(g - p) < margin:
            disposition = 'manual_review'
    # Keep the optional stricter global threshold for deployments that configure it.
    threshold = float(os.getenv('SMARTSORT_MIN_CONFIDENCE', '0'))
    if not 0 <= threshold <= 1:
        raise RuntimeError('SMARTSORT_MIN_CONFIDENCE must be between 0 and 1')
    if float(probabilities.max()) < threshold:
        disposition = 'manual_review'
    return ClassificationResponse(classification=disposition,
                                  confidence=round(float(display_probability), 4), material=material,
                                  latency_ms=round((time.perf_counter()-started)*1000, 1))
