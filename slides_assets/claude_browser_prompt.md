I've attached our senior design presentation (.pptx) and a set of screenshots of our web dashboard. Please do three things:

1. **Audit** every slide against the project facts below. For each slide, list anything that's outdated, wrong, missing, or out of scope (e.g., features we planned but didn't build, old model names or numbers, old architecture).
2. **Edit** the deck so every slide is accurate to the current project. Keep our existing template, theme, fonts, colors, and slide order unless a change is needed for accuracy. Add slides only where something important is missing (the dashboard and the ML results most likely need their own slides).
3. **Insert the attached screenshots** where they showcase the dashboard (website). Suggested placement is at the end of this prompt.

Give me back:
- The edited **.pptx file**
- A short **change log**: slide number → what you changed and why

Rules:
- Use only the numbers and facts below. Don't invent figures (costs, percentages, user counts). If a slide needs a number I haven't given you, leave a clearly marked placeholder like **[TBD: cost]** and list it in the change log.
- The dashboard screenshots use **sample (generated) data**, not real usage. Any slide showing them should say "Dashboard shown with sample data" in a caption. Don't quote the sample numbers (600 transactions, 1.35 s average latency, 100% within SLA, etc.) as real results.
- The dashboard screenshots show "Held-out accuracy 81%". That's an outdated hardcoded value. The current model's test accuracy is **87.7%**. Use 87.7% in the slide text and add a small note next to the screenshot, or tell me in the change log so I can update the dashboard and retake it.
- Keep the text on each slide short (presentation style, not paragraphs). Put any extra detail in the speaker notes.

---

# PROJECT FACTS (source of truth, as of Dec 7, 2026)

## What Smart Sort is
**Smart Sort: Smart Recycling Assistant.** It's a low-cost kiosk that tells people which bin an item belongs in. A user holds an item up to the device. A camera photographs it, an image-classification model identifies the material, and location-specific recycling rules turn that material into one instruction: **recycling, landfill (trash), special disposal, or manual review**. Every reviewed result is logged to a database and shown on a web dashboard.

- Built for **University of Iowa public campus bins** (not Iowa City curbside, not lab waste).
- Disposal rules live in a config file (`uiowa.json`), so other communities can be supported **without retraining the model**.
- Team (from git history): Hayden Gamble, Jaley Grimm, Kaeden Bogott.

## Project goals
1. Reduce contamination in recycling streams
2. Explain *why* an item goes in a given bin (educational)
3. Protect privacy: the camera is active only when someone is close
4. Keep prototype hardware under $300
5. Location-specific rules, accessible UI, and an AI model evaluated with standard metrics while considering fairness and risk

## Requirements (IDs as used in the project)
| ID | Requirement | Status / evidence |
|---|---|---|
| C1.1 | Recommendation displayed within **5 seconds** | Dashboard tracks latency against a 5 s SLA. Model inference alone is about **97 ms** on a CPU (batch size 1). |
| C1.2 | Held-out test accuracy **≥ 75%** | **87.7%** test accuracy (met) |
| C1.4 | Privacy: camera/AI active only when a user is **within 24 inches** | Ultrasonic sensor zones: Welcome at ≤ 24 in, camera at **≤ 12 in** (stricter than required) |
| C1.5 | Prototype cost **≤ $300** | [TBD: final bill-of-materials total] |
| R1.1.6 | Track retry rate (unrecognized input) | Shown on the dashboard |

## How it works (user flow)
1. **Presence detection:** an ultrasonic sensor (HC-SR04 style) watches the space in front of the kiosk. **Standby** when nobody is near. **Welcome** when someone is ≤ 24 in away (the screen wakes). **Camera** zone at ≤ 12 in. Readings are debounced (350 ms), and a missed echo has a 1.5 s grace period.
2. **Capture:** 3-second on-screen countdown with a live preview, then the ESP32-S3 captures a JPEG.
3. **Classify:** the kiosk sends the image over Wi-Fi to the Smart Sort server (`POST /classify`). The server runs the model and applies the location's rules.
4. **Result:** the touchscreen shows **RECYCLE** ("Place in the blue bin") or **TRASH** ("Place in the black bin"), plus confidence and response time. Separate screens cover **Special disposal** and **Manual review**.
5. **Review:** the user confirms the result or corrects it (picks the right category/material and a reason). Corrections are saved as user feedback.
6. **Logging:** the photo is uploaded to Supabase Storage. The final, user-reviewed result is saved to the `transactions` table. The dashboard refreshes about every 10 s. **A QR code** on the kiosk opens the dashboard on a phone.

Kiosk screens (LVGL): Idle (with QR), Scan/countdown with preview, Analyzing, Result (Recycle/Trash), Pick category, Reason, Material correction, Special disposal, Manual review, QR/dashboard, Wi-Fi error.

## System architecture
```
ESP32-S3 kiosk  --Wi-Fi/HTTP-->  Smart Sort server (FastAPI, laptop, port 8000)
                                   |-- Classifier (PyTorch EfficientNet-B2) + rules (uiowa.json)
                                   |-- Supabase (Postgres tables + private photo storage)
                                         ^
                                         |-- Streamlit web dashboard reads "transactions"
Barcode PC prototype --POST /api/scan--> same server
```
- The kiosk **never talks to Supabase directly**. Only the server holds the database secret key (security point).
- Each camera scan makes **3 HTTP requests**: (1) `/classify` saves nothing, so the answer is fast. (2) `/api/image` uploads the photo in the background. (3) `/api/transactions/finalize` saves the reviewed result, linked to the photo.
- **Answers don't depend on the database:** if Supabase is down, the user still gets a result.
- Network calls run in **FreeRTOS background tasks**, so the touchscreen never freezes. Stale results from an abandoned scan are dropped.
- Special-disposal and manual-review results are **not** logged as transactions (they have no confirm step). Their photos are still uploaded.

Server API: `GET /health`, `POST /classify`, `POST /api/image` (JPEG, max 2 MB), `POST /api/transactions/finalize`, `POST /api/scan` (barcode). Bin directions: recycling → left, trash → right.

Database (Supabase): tables `transactions`, `captures`, `scanner_events`, plus a private `captures` storage bucket.

## Hardware
| Part | Details |
|---|---|
| Microcontroller + display | Waveshare **ESP32-S3-Touch-LCD-3.5** (ESP32-S3R8, 16 MB flash, 8 MB PSRAM) |
| Display | 3.5" 480×320 ST7796 LCD, FT6336 capacitive touch |
| Camera | Onboard camera module (OV2640), JPEG capture |
| Presence sensor | Ultrasonic distance sensor (GPIO 9 trigger / 11 echo) |
| Server | A laptop running the Python server on the same Wi-Fi/hotspot |

## Software / technology stack
- **Firmware (C++):** PlatformIO, Arduino-ESP32, FreeRTOS, **LVGL 9.2** UI, esp32-camera, cJSON, QR code library, Unity native tests.
- **Server (Python):** FastAPI + Uvicorn, Pydantic 2, Supabase client, Pillow (brightens photos before storage).
- **ML:** PyTorch + torchvision, **EfficientNet-B2** (ImageNet-pretrained, fine-tuned). Trained on **Kaggle GPUs**, launched and retrieved via **GitHub Actions**. pandas/matplotlib/pytest for evaluation. YOLO11n was tried experimentally for object detection on a desktop (not deployed).
- **Dashboard (website):** **Streamlit** + Altair charts + pandas.
- **Barcode prototype:** OpenCV + pyzbar (UPC/EAN, GS1), Open Food Facts and UPCitemdb product lookup. It reports to the same server, so barcode and camera scans appear together on the dashboard.

## Machine learning model (current, trained Dec 6, 2026)
- **Architecture:** EfficientNet-B2, 7.7M parameters, 288×288 input.
- **Model classes (8):** aluminum_can, battery, cardboard, electronics, glass, paper, plastic_container, trash. For reporting, battery is grouped with electronics into **7 reporting categories**: Cardboard, Electronics, Glass, Paper, Trash, Plastic Container, Aluminum Can.
- **Dataset:** **11,191 images** after cleaning, from multiple public datasets (TrashNet-derived "dataset-resized" [MIT], Litterati [CC0], RealWaste [CC BY-NC-SA 4.0], DSWD, Bangladeshi e-waste, clickData, and Roboflow TrashNet variants [CC BY 4.0]). Licenses are tracked per source. About 1,900 near-duplicates were removed. Splits are **60/20/20** train/val/test, keeping photos of the same item in the same split.
  - Images per class: trash 3,047 · paper 2,025 · glass 1,781 · electronics 1,675 · plastic container 1,339 · cardboard 875 · aluminum can 296 · battery 153
- **Architecture selection:** 6 architectures were screened for 8 epochs each, ranked by validation macro-F1:

| Model | Val macro-F1 | Val accuracy | CPU latency (ms) |
|---|---|---|---|
| MobileNetV2 | 0.805 | 82.1% | 34 |
| MobileNetV3-Large | 0.823 | 84.1% | 22 |
| EfficientNet-B0 | 0.816 | 83.8% | 42 |
| **EfficientNet-B2** | **0.849** | **86.2%** | 96 |
| RegNetX-400MF | 0.821 | 84.0% | 26 |
| ResNet50 | 0.850 | 86.4% | 122 |

  The top two (ResNet50, EfficientNet-B2) were fully trained. **EfficientNet-B2 won**: val macro-F1 0.869 vs 0.865, and it's faster (97 vs 113 ms) and about 3× smaller (7.7M vs 23.5M parameters). Full training ran for 40 epochs; the best epoch was 30 (early stopping, ReduceLROnPlateau). The test set was **not** used for selection.

- **Held-out test results (2,238 images):**
  - **Accuracy 87.7%** · Macro precision 0.849 · Macro recall 0.888 · **Macro F1 0.866** · Macro ROC-AUC 0.984

| Category | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| Electronics | 0.978 | 0.989 | 0.984 | 366 |
| Cardboard | 0.888 | 0.949 | 0.917 | 175 |
| Glass | 0.900 | 0.935 | 0.917 | 356 |
| Paper | 0.831 | 0.852 | 0.841 | 405 |
| Plastic Container | 0.821 | 0.858 | 0.839 | 268 |
| Trash | 0.887 | 0.783 | 0.832 | 609 |
| Aluminum Can | 0.641 | 0.847 | 0.730 | 59 |

  - Weakest: **Aluminum Can** (fewest training images) and **Trash** (most often confused with Paper and Plastic Container).
  - Confusion matrix (rows = actual, columns = predicted; order Cardboard, Electronics, Glass, Paper, Trash, Plastic Container, Aluminum Can):
    ```
    Cardboard     166   0   0   8   1   0   0
    Electronics     0 362   0   2   2   0   0
    Glass           0   5 333   2   6   9   1
    Paper          13   0   5 345  33   4   5
    Trash           7   3  17  54 477  36  15
    Plastic Cont.   1   0  15   1  14 230   7
    Aluminum Can    0   0   0   3   5   1  50
    ```
- An optional confidence threshold (`SMARTSORT_MIN_CONFIDENCE`) can send low-confidence items to manual review.
- A separate held-out **450-image benchmark** of real-world photos exists for evaluation (scripts in `ml/tests/benchmarks/smart_sort_450`).

## Disposal rules (University of Iowa, from UI Sustainability and EHS guidance)
How the model's 8 classes map to bins:
| Model class | Decision | Note |
|---|---|---|
| Paper | Recycling | clean and dry only |
| Cardboard | Recycling | flatten; clean and dry |
| Plastic container | Recycling | clean, dry, empty |
| Aluminum can | Recycling | clean, dry, empty |
| **Glass** | **Landfill** | UI campus bins **exclude glass** |
| Trash | Landfill | |
| Battery | Special disposal | chemistry can't be judged from a photo; EHS/approved collection |
| Electronics | Special disposal | UI Surplus / e-waste |

The rules file also covers many other items (cartons, foam, plastic film/bags, light bulbs, aerosol cans, sharps, medication, etc.) for future model classes. Ambiguous items route to **manual review** rather than guessing. Key idea: **the model answers "what is this?"; the rules answer "where does it go here?"**

## Web dashboard (Streamlit)
- Title: "Waste sorter dashboard". Subtitle: "Disposal recommendation activity for Iowa City". Green/earth-tone theme.
- **Sidebar:** Data source (Live database / Sample data), Refresh button, filters for date range, category, input method (barcode / image), and status (success / retry).
- **Summary cards:** Transactions, Recycling %, Trash %, Average latency (target ≤ 5 s), Within SLA %, Retry rate.
- **Tabs:**
  - **Overview:** items processed per day by category, total items by category, hourly volume.
  - **Input methods:** barcode vs. image share, status by method, method usage over time.
  - **Accuracy & latency:** held-out accuracy vs. the 75% target, median and P95 latency, count over SLA, average confidence by category, retry rate over time, confidence distribution, latency histogram with a 5 s SLA line, latency by method per day.
  - **Raw log:** filterable transaction table with CSV download.
- Opened from the kiosk's QR code. Live data refreshes about every 10 s.

## Testing
- **Server unit tests:** routes, validation, bin directions, and `/classify` with the real model. No database needed.
- **Live Supabase tests:** tables, private bucket, scan logging, and the full camera save flow (test rows are tagged and auto-deleted).
- **Dashboard tests:** headless render on sample and live data.
- **Barcode tests:** decoding, product lookup, debounce, server reporting.
- **ML unit tests:** data preparation, taxonomy, inference policy, Kaggle tooling.
- **Firmware:** builds for the board. Native Unity tests cover the UI flow and proximity zones.
- **End-to-end:** kiosk → server → Supabase → dashboard, verified through serial log stages.

## Demo options (for the live presentation)
- Full kiosk with camera + ultrasonic sensor.
- **SD-card demo build:** the kiosk reads photos from a microSD card instead of the camera; tap to scan. It uses the real classifier and saves to the dashboard.
- **Laptop webcam demo:** a PC window that mirrors the kiosk's 480×320 screens and uses the real server and dashboard.

## Standards referenced
GS1 (barcodes) · WCAG 2.2 (UI accessibility) · FCC Part 15 (RF emissions) · ISO/IEC TS 4213:2022 (ML classification performance) · ISO/IEC TS 12791:2024 (bias in classification) · ISO/IEC TS 42119-2:2025 (risk-based AI testing)

## Societal factors (short)
- **Public health/safety:** low-voltage electronics, proximity-gated camera, clear instructions
- **Social/cultural:** universal symbols, arrows, simple text; explains *why*
- **Environmental:** purer recycling streams, less landfill
- **Economic:** lower contamination costs and tipping fees; under-$300 prototype
- **Global:** location-specific rules file, so it adapts to other communities

## Current limitations (be honest on a "Challenges / Limitations" slide)
- A photo can't confirm an item is clean, dry, or empty, or tell battery chemistry, so rules add instructions and special disposal handling.
- Aluminum Can has few training images and the lowest F1 (0.73). Trash/Paper/Plastic confusion is the main error source.
- The kiosk's "wrong material" correction buttons still use older material names. Updating them to the model's current classes is pending.
- The desktop simulator and native UI test firmware targets currently don't build (the board build is fine).
- The server runs on a laptop on the same network; it isn't cloud-hosted.
- The SD-card demo and the ultrasonic sensor share GPIO pins, so the sensor must be unplugged for that build.

## Future work
Larger, more varied dataset (especially cans, trash, and plastics) · more material classes (cartons, foam, film, etc. already in the rules) · more locations beyond UI · multilingual UI · accessibility improvements · bin fill-level monitoring · cloud-hosted server · updated correction buttons driven by the server's class list

## Things that may be outdated in older versions of our slides (check for these specifically)
- Older model names (MobileNetV2 or YOLO as the deployed model) → now **EfficientNet-B2**
- Old accuracy numbers (e.g., 81%) → now **87.7% test accuracy, 0.866 macro-F1**
- Old material classes (e.g., metal, rubber, generic "plastic", Tetra Pak, cellulose acetate) → now the 8 classes above
- Glass shown as recyclable → **landfill** under UI campus rules
- Iowa City curbside rules → **University of Iowa public campus bins**
- Kiosk talking directly to the database → everything goes **through the server**
- Barcode scanning shown as a kiosk feature → it's a **separate PC prototype** reporting to the same server
- Raspberry Pi or other boards → **Waveshare ESP32-S3-Touch-LCD-3.5**

---

# ATTACHED SCREENSHOTS (dashboard with sample data)
| File | What it shows | Suggested slide |
|---|---|---|
| `01-dashboard-overview.png` | Full page: sidebar filters, 6 summary cards, Overview tab | Main "Web Dashboard" slide (hero image) |
| `05-tab-overview-charts.png` | Overview tab charts only (daily items by category, totals, hourly) | Dashboard detail slide |
| `02-input-methods.png` / `06-tab-input-methods-charts.png` | Barcode vs. image charts | Barcode + camera "two input methods" slide |
| `03-accuracy-latency.png` / `07-tab-accuracy-latency-charts.png` | Accuracy, latency, confidence and SLA charts (tall image; crop as needed) | Requirements/verification slide for C1.1 (5 s) and C1.2 (75%) |
| `04-raw-log.png` / `08-tab-raw-log-table.png` | Transaction log table | Data logging / database slide |

The 01–04 images are full-window captures (16:10). The 05–08 images are just the tab content, for tighter crops. Put a caption on each: "Smart Sort dashboard (sample data)".
