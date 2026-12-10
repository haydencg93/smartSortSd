# Smart Sort: Smart Recycling Assistant

Smart Sort is a low-cost kiosk that tells people which bin an item belongs in.
A user holds an item up to the device. A camera photographs it, an
image-classification model identifies the material, and location-specific
recycling rules turn that material into a clear instruction: **recycling**,
**landfill**, **special disposal** or **manual review**. Every result is logged
so recycling performance can be tracked on a dashboard.

The prototype is built for University of Iowa campus bins. The disposal rules
live in a configuration file, so other communities can be supported without
retraining the model.

**Project goals**

- Reduce contamination in recycling streams
- Explain *why* an item goes in a given bin, so users learn correct habits
- Protect privacy: the camera is active only when someone is within 24 inches
- Keep the prototype under $300 in hardware

---

## Contents

- [Final presentation](#final-presentation)
- [How it works](#how-it-works)
- [Information flow](#information-flow)
- [System architecture](#system-architecture)
- [Technology stack](#technology-stack)
- [Enclosure](#enclosure)
- [Repository layout](#repository-layout)
- [Getting started](#getting-started)
- [Laptop webcam demo](#laptop-webcam-demo)
- [Configuration](#configuration)
- [Server API](#server-api)
- [Machine-learning pipeline](#machine-learning-pipeline)
- [Testing](#testing)
- [Design considerations](#design-considerations)

---

## Final presentation

Smart Sort is the senior design project of Hayden Gamble, Jaley Grimm and
Kaeden Bogott. The slides from the final presentation are in
[`docs/presentation/SmartSort-Final-Presentation.pdf`](docs/presentation/SmartSort-Final-Presentation.pdf).

<a href="docs/presentation/SmartSort-Final-Presentation.pdf"><img src="docs/presentation/cover.jpg" alt="Title slide: &quot;Smart Sort&quot; Recycling Assistant" width="560"></a>

| Slides | Topic |
| --- | --- |
| 2–3 | The problem (a 2025 campus audit found 30.4% of what was in UI recycling bins was trash) and how Smart Sort addresses it |
| 4 | Privacy by design: the proximity-gated camera |
| 5 | Hardware design |
| 6–7 | The EfficientNet-B2 classifier and its test results (87.7% accuracy) |
| 8–10 | Server and Supabase database |
| 11–12 | Analytics dashboard |
| 13 | 3D-printed enclosure |
| 14 | Outcomes and future work |
| 15 | Live demo |

<details>
<summary>All 15 slides at a glance</summary>

![All 15 slides of the final presentation](docs/presentation/all-slides.jpg)

</details>

---

## How it works

```mermaid
flowchart LR
    U([User approaches]) --> P[Ultrasonic sensor<br/>detects user within 24 in]
    P --> C[ESP32-S3 camera<br/>captures JPEG]
    C -->|POST /classify| S[Smart Sort server]
    S --> M[Image classifier<br/>PyTorch]
    M --> R[Location rules<br/>ml/config/rules/uiowa.json]
    R -->|disposal decision| D[Touchscreen shows<br/>bin, confidence, reason]
    D --> F{User confirms<br/>or corrects}
    F -->|POST /api/image<br/>POST /api/transactions/finalize| DB[(Supabase<br/>Postgres + Storage)]
    DB --> DASH[Streamlit dashboard]
```

1. **Presence detection.** An ultrasonic distance sensor watches the space in
   front of the kiosk. The screen wakes and the camera starts only when a user
   is within 24 inches. This is the system's main privacy safeguard.
2. **Image capture.** After a short countdown, the ESP32-S3 captures a JPEG
   with its onboard camera and streams it to the server over Wi-Fi.
3. **Classification.** The server runs the image through a convolutional neural
   network (currently EfficientNet-B2) that predicts the item's material, such as
   cardboard, glass, plastic container or battery.
4. **Disposal decision.** The predicted material is looked up in the location's
   rules file. The model only answers "what is this?"; the rules answer "where
   does it go here?". Classes the model can't route safely (for example
   batteries or light bulbs) are sent to *special disposal* or *manual review*
   instead of a bin.
5. **Result and review.** The touchscreen shows the bin, the model's confidence
   and the response time. The user can accept the result or correct the
   category or material. Corrections are saved with the transaction as user
   feedback.
6. **Logging and analytics.** The photo is stored in Supabase Storage and the
   final, user-reviewed result is saved to the `transactions` table. A
   Streamlit dashboard shows volume, category split, input method, latency
   against the 5-second target, and retry rate. A QR code on the kiosk links to
   the dashboard.

**Barcode path.** A separate PC prototype (`prototypes/pc_proto_barcode.py`)
reads UPC/EAN barcodes with a webcam and looks the product up in Open Food
Facts and UPCitemdb. It reports the result to the same server through
`POST /api/scan`, so barcode and camera transactions appear side by side on
the dashboard.

---

## Information flow

The kiosk never connects to Supabase directly. It talks only to the Smart Sort
server on the laptop, and the server is the only component that holds the
Supabase secret key. Each camera scan makes three HTTP requests, in this order:

```mermaid
sequenceDiagram
    autonumber
    participant K as ESP32 kiosk
    participant S as Server (FastAPI :8000)
    participant M as Classifier (smartsort_ml/app.py)
    participant DB as Supabase
    participant D as Dashboard

    Note over K: User in camera zone,<br/>3 s countdown, capture JPEG
    K->>S: POST /classify (multipart JPEG)
    S->>M: run model, apply location rules
    M-->>S: classification, material, confidence
    S-->>K: 200 JSON (nothing saved yet)
    Note over K: Show recycle / trash /<br/>special disposal / manual review
    K->>S: POST /api/image (raw JPEG, background)
    S->>DB: upload to Storage bucket "captures",<br/>insert row in table "captures"
    S-->>K: 201 {image_path}
    Note over K: User confirms or corrects
    K->>S: POST /api/transactions/finalize (JSON + image_path)
    S->>DB: insert row in table "transactions"
    S-->>K: 201 {transaction_id, bin_direction}
    D->>DB: read "transactions" (refreshes every 10 s)
```

### Step by step

| # | From → to | Payload | What happens | Stored |
| --- | --- | --- | --- | --- |
| 1 | Kiosk → `POST /classify` | JPEG, multipart field `file` | The server runs the model in `ml/src/smartsort_ml/app.py` and looks the material up in `ml/config/rules/uiowa.json`. Replies `{"classification": "recycling", "material": "Cardboard", "confidence": 0.91, "latency_ms": 34.2}`. | Nothing, so the answer comes back as fast as possible |
| 2 | Kiosk → `POST /api/image` | Same JPEG, raw body, `Content-Type: image/jpeg` | Sent in the background as soon as step 1 succeeds. `db.save_image()` brightens the photo and uploads it. Replies `{"image_path": "2026/12/06/143012-123456.jpg"}`. | Storage bucket `captures` and table `captures` |
| 3 | Kiosk → `POST /api/transactions/finalize` | JSON: `original_category`, `category`, `material`, `changed_material`, `confidence`, `latency_ms`, `feedback_reason`, `image_path` | Sent when the user accepts or corrects the result. If the photo upload hasn't finished, the kiosk waits for it so the row links to its photo. The server sets `bin_direction` and `feedback_provided`. | Table `transactions` (`input_method = "image"`) |
| — | Dashboard → Supabase | — | `db.fetch_transactions()` pages through `transactions`. | — |
| — | Barcode prototype → `POST /api/scan` | JSON: `barcode`, `item_name`, `material`, `category`, `latency_ms` | The database function `log_scan` records the scan. | Tables `scanner_events` and `transactions` (if sorted) |

### Where each piece lives

| Step | Kiosk code (`firmware/src/app/demo_flow.cpp`) | Server code |
| --- | --- | --- |
| Countdown and capture | `demo_flow_start_scan()`, `step_analyze()` | — |
| 1. Classify | `classifier_task` → `classify_image()` | `/classify` → `smartsort_ml/app.py` `classify()` |
| Show result | `poll_classifier_result()` | — |
| 2. Upload photo | `image_upload_task` → `upload_image()` | `server.receive_image()` → `db.save_image()` |
| 3. Save review | `on_feedback()` → `save_review_task()` | `server.finalize_transaction()` → `db.save_camera_transaction()` |

### Design notes

- **Responsive screen.** All network calls run in FreeRTOS background tasks.
  Results come back through queues that the LVGL UI loop polls, so the
  touchscreen never freezes while waiting on Wi-Fi.
- **Stale results are dropped.** Each scan gets a new generation number. If the
  user walks away and a new scan starts, late replies from the old scan are
  ignored.
- **Answers don't depend on the database.** Classification needs only the
  server and the model. If Supabase is unavailable, steps 2 and 3 return
  `503`, but the user still gets an answer.
- **Unreviewed results aren't logged.** Special-disposal and manual-review
  screens have no confirm/correct step, so they upload a photo (step 2) but
  create no `transactions` row.
- **One address to configure.** Every kiosk request goes to `SERVER_HOST` and
  `SERVER_PORT` in `firmware/include/secrets.h`.

---

## System architecture

| Component | Location | Role |
| --- | --- | --- |
| Kiosk firmware | `firmware/` | Runs on the ESP32-S3: sensors, camera, touchscreen UI and Wi-Fi networking |
| Server | `server/` | One FastAPI service: serves classification, stores images and transactions |
| Classifier | `ml/src/smartsort_ml/app.py` | Model loading, preprocessing, inference and rule lookup, exposed by the server as `/classify` |
| Disposal rules | `ml/config/rules/uiowa.json` | Maps each material to a disposal decision, per location |
| Database | Supabase | `transactions`, `scanner_events` and `captures` tables, plus a private `captures` storage bucket |
| Dashboard | `app/dashboard.py` | Streamlit analytics over the `transactions` table |
| Barcode prototype | `prototypes/` | Webcam barcode scanner for packaged products |
| Training pipeline | `ml/`, `.github/workflows/` | Dataset preparation, cloud training on Kaggle, evaluation and benchmarks |
| Enclosure | `hardware/enclosure/` | 3D-printed housing, cover and wall plate that hold and mount the kiosk |

All access to Supabase goes through `server/db.py`. The secret key stays on the
server and is never shipped to the device.

---

## Technology stack

### Hardware

| Part | Details |
| --- | --- |
| Microcontroller | Waveshare ESP32-S3-Touch-LCD-3.5 (ESP32-S3R8, 16 MB flash, 8 MB OPI PSRAM) |
| Display | 3.5" 480×320 ST7796 LCD over SPI, FT6336 capacitive touch over I²C |
| Camera | Onboard camera module, JPEG capture through the ESP32 camera driver |
| Presence sensor | Ultrasonic distance sensor (trigger GPIO 9, echo GPIO 11) |
| Enclosure | 3D-printed housing, screw-on cover and French-cleat wall plate (see [Enclosure](#enclosure)) |

### Firmware (C++)

| Tool / library | Purpose |
| --- | --- |
| [PlatformIO](https://platformio.org/) | Build system, with targets for the board, a desktop simulator and native tests |
| Arduino framework for ESP32 (espressif32 6.13) | Wi-Fi, HTTP client, FreeRTOS tasks and queues |
| [LVGL 9.2](https://lvgl.io/) | Touchscreen user interface |
| GFX Library for Arduino 1.4.9 | ST7796 display driver |
| esp32-camera | Camera capture |
| cJSON | Parsing classifier responses |
| ricmoo/QRCode | QR code linking to the dashboard |
| SDL2 | Desktop simulator display |
| Unity | Native unit tests for the UI flow and proximity distance zones |

### Server and data (Python 3.10+)

| Package | Purpose |
| --- | --- |
| [FastAPI](https://fastapi.tiangolo.com/) + Uvicorn | HTTP API and ASGI server |
| Pydantic 2 | Request validation |
| python-multipart | Image uploads |
| [Supabase](https://supabase.com/) Python client | Postgres tables and object storage |
| python-dotenv | Loads settings from `.env` |
| Pillow | Image decoding and brightness correction before storage |

### Machine learning

| Package / service | Purpose |
| --- | --- |
| [PyTorch](https://pytorch.org/) + torchvision | Model training and inference |
| EfficientNet-B2 (ImageNet-pretrained) | Deployed classifier; the training code also compares MobileNetV2/V3, ResNet, RegNet, DenseNet, ConvNeXt and ShuffleNet |
| Kaggle Notebooks (GPU) | Cloud training runs |
| GitHub Actions | Starts Kaggle training runs and retrieves and validates the resulting models |
| Ultralytics YOLO11n + OpenCV | Experimental object detection for the desktop camera test |
| pandas, matplotlib, pytest | Evaluation, benchmark reports and tests |

### Dashboard

| Package | Purpose |
| --- | --- |
| [Streamlit](https://streamlit.io/) | Web dashboard |
| Altair | Charts |
| pandas, NumPy | Data shaping and metrics |

### Barcode prototype

| Package / service | Purpose |
| --- | --- |
| OpenCV | Webcam capture |
| pyzbar | UPC/EAN barcode decoding |
| Open Food Facts API, UPCitemdb API | Product lookup |

---

## Enclosure

The kiosk sits in a 3D-printed case made of three parts. The **housing** holds
the touchscreen board and has openings for the camera (top), the screen
(middle) and the two transducers of the ultrasonic sensor (bottom). The
**cover** closes the back with four M3 screws and carries a cleat that hooks
onto the **wall plate**, a French-cleat mount screwed to the wall. Open any
STL file on GitHub to rotate it in 3D.

| Housing, front | Housing, inside | Cover | Wall plate |
| :---: | :---: | :---: | :---: |
| ![Housing seen from the front](hardware/enclosure/renders/housing-front.png) | ![Inside of the housing, seen from the open back](hardware/enclosure/renders/housing-back.png) | ![Cover seen from the back, with the cleat](hardware/enclosure/renders/cover.png) | ![Wall plate](hardware/enclosure/renders/wall-plate.png) |

| Part | File | Size (W × H × D) | Filament |
| --- | --- | --- | --- |
| Housing | [`SmartSort_housing.stl`](hardware/enclosure/SmartSort_housing.stl) | 97 × 142 × 49 mm | 77 cm³ |
| Cover | [`SmartSort_cover.stl`](hardware/enclosure/SmartSort_cover.stl) | 97 × 142 × 9 mm | 44 cm³ |
| Wall plate | [`SmartSort_wall_plate.stl`](hardware/enclosure/SmartSort_wall_plate.stl) | 84 × 36 × 9 mm | 13 cm³ |

This is the second version of the case. Compared with the first, the housing
shrank from 110 × 200 × 60 mm to 97 × 142 × 49 mm, the latchless sliding cover
became a screw-on cover with a French-cleat mount, and a full set of parts
takes 134 cm³ of filament instead of 243 cm³, about 45% less.

The STL files are in millimetres and already in print orientation, with each
part lying flat. The case was sized from hand measurements of each component,
in [`hardware/enclosure/sketches/`](hardware/enclosure/sketches/) (all
dimensions in cm). To redraw the images above after changing an STL, run
`python hardware/enclosure/render_stl.py` (needs `pip install matplotlib`).

---

## Repository layout

```text
smartSortSd/
├── run.sh                 One command to start the server or the dashboard
├── requirements.txt       Python dependencies for the server, classifier and dashboard
├── .env.example           Template for Supabase settings
├── server/
│   ├── server.py          FastAPI app: /health, /classify, /api/*
│   └── db.py              Supabase data-access layer (the only module that talks to Supabase)
├── ml/
│   ├── src/smartsort_ml/  Python package
│   │   ├── app.py         Classifier: model loading, preprocessing, inference, rules
│   │   └── setup_data.py, train_data.py, model_utils.py, ...   Data preparation and training
│   ├── config/rules/uiowa.json   Location-specific disposal rules
│   ├── artifacts/models/  Model weights (.pth) with class order and metadata (.classes.json)
│   ├── reports/           Training, benchmark and test reports
│   ├── scripts/           Dataset download/backup, PC demos and prototypes
│   ├── cloud/             Kaggle packaging, training runner and model validation
│   ├── archive/legacy/    Older classifier and report code, kept for reference
│   └── tests/             ML unit, integration and benchmark tests
├── app/dashboard.py       Streamlit dashboard
├── firmware/              PlatformIO project for the ESP32-S3 kiosk
│   ├── include/           Headers, including secrets.example.h
│   ├── src/app/           Entry points and the scan → classify → review flow
│   ├── src/sensors/       Camera and ultrasonic sensor drivers
│   ├── src/ui/            LVGL screens
│   ├── src/board/         Display and touch drivers
│   └── test/              Native unit tests
├── hardware/enclosure/    3D-printed case: STL files, renders and measurement sketches
├── prototypes/            PC barcode scanner prototype
├── tests/                 Server, dashboard and Supabase tests
├── docs/                  Design considerations: requirements, standards, societal factors
│   └── presentation/      Final presentation slides (PDF) and preview images
└── .github/workflows/     Kaggle training and publishing workflows
```

---

## Getting started

### Prerequisites

- macOS or Linux with Python 3.10 or newer
- A Supabase project (optional; without it the server classifies but doesn't save results)
- [PlatformIO](https://platformio.org/install) to build the firmware
- The laptop and the kiosk on the same Wi-Fi network or phone hotspot

### 1. Start the server

```bash
./run.sh
```

The first run creates a virtual environment in `.venv`, installs
`requirements.txt` and creates `.env` from `.env.example`. The server then
listens on port 8000 and prints the lines the firmware needs:

```text
Put this in firmware/include/secrets.h:
  #define SERVER_HOST "192.168.1.42"
  #define SERVER_PORT 8000
```

Interactive API docs are at `http://<laptop-ip>:8000/docs`.

### 2. Start the dashboard (optional)

```bash
./run.sh dashboard
```

Open `http://localhost:8501`. In the sidebar, choose **Live database** for
Supabase data or **Sample data** to preview the charts without a database.

### 3. Flash the kiosk

```bash
cd firmware
cp include/secrets.example.h include/secrets.h   # first time only; fill in Wi-Fi and SERVER_HOST
pio run -e esp32s3 -t upload
pio device monitor -b 115200                      # optional: view logs
```

`secrets.h` is gitignored, so each developer keeps their own Wi-Fi details and
server address.

---

## Laptop webcam demo

`ml/scripts/demos/pc_firmware_ui_demo.py` shows the kiosk's screens in a
480×320 window and classifies live webcam frames. With the server running
(`./run.sh`):

```bash
pip install opencv-python "qrcode[pil]" requests
python ml/scripts/demos/pc_firmware_ui_demo.py
```

Click the window to start a scan and hold the item in the middle of the
frame. The demo crops the centre of the frame before classifying it. After
you confirm or correct the result, the photo and result are saved through the
server and the terminal prints `[Dashboard] saved transaction …`. Add
`--no-save` to show predictions only, or `--camera 1` to pick another webcam.
Press `q` to quit. The QR code on the final screen opens the dashboard on a
phone on the same network.

Like the kiosk, the demo saves only recycling and trash reviews; special
disposal and manual review results are shown but not saved.

---

## Configuration

### Server: `.env` (project root, never committed)

| Variable | Required | Description |
| --- | --- | --- |
| `SUPABASE_URL` | To save results | Your Supabase project URL |
| `SUPABASE_SECRET_KEY` | To save results | Server-side secret key |
| `SUPABASE_BUCKET` | No | Storage bucket for photos (default `captures`) |
| `SMARTSORT_MODEL_PATH` | No | Use a different model checkpoint |
| `SMARTSORT_LOCATION` | No | Use a different location in the rules file (default `uiowa`) |
| `SMARTSORT_MIN_CONFIDENCE` | No | Below this confidence (0–1), send the item to manual review. Off by default. |

### Firmware: `firmware/include/secrets.h` (never committed)

| Define | Description |
| --- | --- |
| `WIFI_SSID`, `WIFI_PASSWORD` | Network the kiosk joins |
| `SERVER_HOST` | IP address of the computer running `./run.sh` (never `127.0.0.1`) |
| `SERVER_PORT` | Server port, normally `8000` |

### Disposal rules: `ml/config/rules/uiowa.json`

Each location maps material classes to one of `recycling`, `landfill`,
`special_disposal` or `manual_review`. To support a new community, add a
location to this file and set `SMARTSORT_LOCATION`. You don't need to retrain
the model.

---

## Server API

| Method | Path | Caller | Description |
| --- | --- | --- | --- |
| `GET` | `/health` | Kiosk, developers | Returns `{"status": "ok", "model_loaded": true}` |
| `POST` | `/classify` | Kiosk | Multipart image in field `file`. Returns `classification`, `material`, `confidence` and `latency_ms`. |
| `POST` | `/api/image` | Kiosk | Raw JPEG body (max 2 MB). Stored in Supabase Storage; returns `image_path`. |
| `POST` | `/api/transactions/finalize` | Kiosk | The user-reviewed result, including any correction. Saves a transaction and returns the bin direction. |
| `POST` | `/api/scan` | Barcode prototype | Barcode lookup result. Logs the scan and returns the bin direction. |

Errors are returned as `{"error": "<message>"}` with an appropriate status code
(400 invalid input, 413 image too large, 503 database unavailable). Bin
directions are set in one place, `BIN_DIRECTION` in `server/server.py`:
recycling → left, trash → right.

---

## Machine-learning pipeline

1. **Data preparation** (`smartsort_ml/setup_data.py`, `smartsort_ml/split_policy.py`): imports
   public waste-image datasets into one raw-data directory, records each
   source's license, maps labels onto the Smart Sort classes, and builds
   train/validation/test splits that keep photos of the same original item
   together.
2. **Training** (`smartsort_ml/train_data.py`): fine-tunes an ImageNet-pretrained
   network. Training can run locally or on Kaggle GPUs, started from the
   *Smart Sort – Start Kaggle GPU Architecture Sweep* GitHub Actions workflow,
   which compares several architectures.
3. **Retrieval and validation** (`smartsort-kaggle-publish.yml`,
   `ml/cloud/validate_model.py`): checks whether the Kaggle run finished,
   downloads the checkpoint, validates it and archives it as a candidate for
   review.
4. **Evaluation** (`ml/tests/`): a held-out 450-image benchmark and unit tests
   produce accuracy, per-class results, confusion matrices and latency
   reports.

The deployed model is
`ml/artifacts/models/smart_sort_classifier/smart_sort_classifier.pth`
(override with `SMARTSORT_MODEL_PATH`). Its class order and preprocessing
settings are read from the matching `.classes.json` file.

---

## Testing

The project has five parts that can be tested separately, plus the full
kiosk-to-dashboard flow that joins them. Run every command below from the
**project root** (the `smartSortSd` folder) with the virtual environment
active: `source .venv/bin/activate` (`./run.sh` creates it on first use).
Commands that need another folder are wrapped in parentheses, like
`(cd ml && pytest tests/unit)`, so your terminal stays in the project root.

### At a glance

| Part | Command | Needs | What it proves |
| --- | --- | --- | --- |
| Server | `python -m unittest tests.test_server` | Nothing | Routes, validation, bin directions, and `/classify` with the real model |
| Database | `RUN_LIVE=1 python -m unittest tests.test_supabase` | Supabase keys in `.env` | Tables, private storage, scan logging, and the whole camera save flow against the real project |
| Dashboard | `python -m unittest tests.test_dashboard` | Nothing (add `RUN_LIVE=1` to also read Supabase) | The dashboard renders without errors on sample and live data |
| Barcode prototype | `pytest prototypes/tests` | `pip install opencv-python pyzbar pytest`, `brew install zbar` | Barcode decoding, product lookup, debounce and server reporting |
| ML | `(cd ml && pytest tests/unit)` | `pip install -r ml/requirements/tests.txt` | Data preparation, taxonomy, inference policy, Kaggle tooling |
| Firmware | `(cd firmware && pio run -e esp32s3)` | PlatformIO, and `firmware/include/secrets.h` (see [Firmware](#8-firmware)) | The kiosk firmware compiles for the board |

Tests marked `RUN_LIVE=1` use the real Supabase project. Every row and file
they create is tagged `TEST-…` and deleted when the test finishes. All other
tests use fakes and touch nothing outside your machine.

To run every Python check in one go:

```bash
RUN_LIVE=1 python -m unittest tests.test_server tests.test_supabase tests.test_dashboard
```

### 1. Server

```bash
python -m unittest tests.test_server
```

Runs in about two seconds with no database. The database is replaced by a fake,
so these tests check what the server *sends* to Supabase without connecting
to it. `ClassifyTests` loads the real model, so a broken or mismatched model
checkpoint fails here first.

### 2. Database (Supabase)

```bash
RUN_LIVE=1 python -m unittest tests.test_supabase -v
```

Reads the keys from `.env`. It checks that the three tables and the storage
bucket exist, that the bucket is private, that barcode scans write to
`scanner_events` and `transactions`, and that the kiosk's two save steps
(`/api/image`, then `/api/transactions/finalize`) produce one transaction
linked to its photo. Add `SUPABASE_PUBLISHABLE_KEY` to `.env` to also check
that the public key can't read or write anything.

### 3. Dashboard

```bash
python -m unittest tests.test_dashboard              # sample data only
RUN_LIVE=1 python -m unittest tests.test_dashboard   # plus the live database
```

These run the dashboard headlessly with Streamlit's test runner. To check it
by eye, run `./run.sh dashboard`, open `http://localhost:8501`, and switch the
sidebar's **Data source** between **Sample data** and **Live database**. Live
data is cached for 10 seconds; use **Refresh database** to reload sooner.

### 4. The full data flow, without the kiosk

You can send the kiosk's three requests yourself with `curl` and watch the
result reach the dashboard. Start the server (`./run.sh`) and the dashboard
(`./run.sh dashboard`) in two terminals, then in a third, using any photo of an
item saved as `item.jpg`:

```bash
# Is the server up, and is the model loaded?
curl http://localhost:8000/health

# Step 1: classify the photo. Nothing is saved.
curl -F "file=@item.jpg;type=image/jpeg" http://localhost:8000/classify

# Step 2: upload the photo. Copy the image_path it returns.
curl --data-binary @item.jpg -H "Content-Type: image/jpeg" http://localhost:8000/api/image

# Step 3: save the reviewed result, linked to the photo.
curl -X POST http://localhost:8000/api/transactions/finalize \
  -H "Content-Type: application/json" \
  -d '{"original_category": "recycling", "category": "recycling",
       "material": "Cardboard", "confidence": 0.91, "latency_ms": 850,
       "image_path": "PASTE_IMAGE_PATH_HERE"}'
```

Within 10 seconds the transaction appears on the dashboard under **Live
database**. To simulate a barcode scan instead:

```bash
curl -X POST http://localhost:8000/api/scan -H "Content-Type: application/json" \
  -d '{"barcode": "012345678905", "item_name": "Water bottle",
       "material": "plastic", "category": "recycling", "latency_ms": 120}'
```

These requests create **real rows**. Delete them afterwards in the Supabase
Table Editor (`transactions`, `captures`, `scanner_events`) and the `captures`
storage bucket. Every endpoint can also be tried from the browser at
`http://localhost:8000/docs`.

### 5. The full data flow, with the kiosk

1. Start the server with `./run.sh` and copy the `SERVER_HOST` line it prints
   into `firmware/include/secrets.h`, along with your Wi-Fi details.
2. Flash and watch the logs:
   ```bash
   (cd firmware && pio run -e esp32s3 -t upload)
   (cd firmware && pio device monitor -b 115200)
   ```
3. At boot the kiosk calls `/health`. Then walk up to it and hold an item in
   front of the camera. The serial log shows each stage in order:

   | Log prefix | Stage |
   | --- | --- |
   | `[App] Zone=… distance=…in` | Ultrasonic sensor sees you |
   | `[Flow] Starting 3-second camera countdown.` | Capture is about to happen |
   | `[API] Connecting to classifier…`, `[API] HTTP status: 200` | Step 1, `/classify` |
   | `[IMAGE] Stored image path: …` | Step 2, photo uploaded |
   | `[Database] Transaction saved: …` | Step 3, after you confirm or correct the result |

4. The server terminal logs each request, and the transaction appears on the
   dashboard. Scan the QR code on the idle screen to open the dashboard on a
   phone.

If the kiosk shows the Wi-Fi error screen or `[API] ERROR: Could not connect to
classifier.`, check that the laptop and kiosk are on the same network and that
`SERVER_HOST` is the laptop's current IP address (it changes between networks).

### 6. Barcode prototype

```bash
pip install opencv-python pyzbar pytest
brew install zbar             # system library pyzbar needs
pytest prototypes/tests       # automated tests, no camera needed
python prototypes/pc_proto_barcode.py   # live: hold a barcode up to the webcam
```

With the server running, each scan prints the product and posts it to
`/api/scan`. Set `SMARTSORT_SERVER_URL` if the server is on another computer.

### 7. ML

```bash
pip install -r ml/requirements/tests.txt
(cd ml && pytest tests/unit)
```

The unit tests use synthetic images and mocked network, camera and Kaggle
calls, so they check software behavior, not real-world accuracy. Accuracy is
measured by the 450-image benchmark in `ml/tests/benchmarks/smart_sort_450/`
(see its README).

Two desktop demos let you try the model with a laptop webcam while the server
is running. The kiosk-screen demo saves reviewed scans to the dashboard (see
[Laptop webcam demo](#laptop-webcam-demo)); the YOLO test saves nothing.

```bash
pip install opencv-python "qrcode[pil]" requests
python ml/scripts/demos/pc_firmware_ui_demo.py   # mirrors the kiosk screens; click to scan

pip install ultralytics
(cd firmware && python desktop/yolo11n_pc_test.py --source 0)   # YOLO object trigger
```

### 8. Firmware

The firmware reads your Wi-Fi details and the server address from
`firmware/include/secrets.h`. It is gitignored, so create your own copy once:

```bash
cp firmware/include/secrets.example.h firmware/include/secrets.h
# then edit it: WIFI_SSID, WIFI_PASSWORD, and SERVER_HOST (printed by ./run.sh)
```

The example values are enough to compile. Then:

```bash
(cd firmware && pio run -e esp32s3)             # compile for the board
(cd firmware && pio run -e esp32s3 -t upload)   # compile and flash over USB
```

Without `secrets.h` the build stops with `fatal error: secrets.h: No such file
or directory`.

### Known issues

- **Firmware desktop targets don't build.** `pio test -e test_native` (UI
  tests) and `pio run -e sim` (desktop simulator) fail with
  `'Arduino.h' file not found`. Since mid-November `src/ui/ui.cpp` uses the
  camera and ESP32 memory functions directly, which don't exist on a laptop.
  The board build is unaffected.
- **Kiosk correction buttons are out of date.** The "wrong material" buttons
  and the server's accepted list still use the old material names, not the
  model's current classes.

---

## Design considerations

Requirements (including C1.4 Privacy and C1.5 Cost), the standards the project
references (GS1, WCAG 2.2, FCC Part 15, ISO/IEC TS 4213, 12791 and 42119-2),
and the public-health, social, environmental, economic and global factors
behind the design are documented in
[docs/design-considerations.md](docs/design-considerations.md).

---

## ML dataset recovery and backup

The prepared training dataset is hosted privately on Kaggle. Teammates need Kaggle access to `haydengamble/smartsort-prepared` and an authenticated Kaggle CLI installation.

From the repository root in PowerShell, download and validate the prepared dataset with:

```powershell
python .\ml\scripts\data\download_kaggle_prepared.py
```

The script writes to the ignored `ml/data/kaggle_prepared/` directory, verifies the train/validation/test folders and aluminum-can class, and generates `source_index.csv` so samples can be filtered by source without changing the training folder layout. To choose another destination, pass `--destination`.

Before removing local archives or benchmark assets, copy and hash-verify the available ML data to a mounted external drive:

```powershell
python .\ml\scripts\data\backup_ml_datasets.py --destination E:\SmartSortBackup
```

The backup script creates the destination folder if needed, records missing optional paths in `backup_manifest.json`, and never moves or deletes the originals. Confirm the printed file count and backup manifest before cleanup. The prepared Kaggle dataset contains prepared images and provenance, not every original source archive.
