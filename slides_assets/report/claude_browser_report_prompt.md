Please write our **senior design final report** as a Word document (.docx), following the report skeleton below exactly (same section order and headings). I've attached:

- **Our Final Project Proposal** (if attached). Use it for the Introduction and for the "planned vs. delivered" comparison in Project Outcome, Constraints, and Standards. If something in the proposal conflicts with the project facts below, the facts below are what we actually built. Call out the difference as a deviation.
- **Our presentation slides** (if attached), for consistency of wording and figures.
- **Figures** (PNG files, listed at the end of this prompt): commit-history chart, kiosk screen images, dashboard screenshots. Insert them where indicated, with numbered captions ("Figure N: …").
- `commit-log.txt`: our full commit history. Use it for Appendix A.

## How to write it
- Audience: our senior design instructors and evaluators. Formal, third person or "the team", past tense for work done. Clear and specific, not padded.
- **Use only the facts in this prompt and the attached files.** Don't invent numbers, survey results, costs, meeting schedules, or test outcomes. Where we must supply information, insert a highlighted placeholder like **[TEAM TO FILL: bill-of-materials cost]** and list every placeholder in a table at the very end of your reply (not in the document) so we can fill them in.
- **Be candid.** The skeleton asks for a critical assessment. Report failures and partial results plainly (they're listed below).
- **No source code listings** in the Design Documentation section (the skeleton forbids it). Use diagrams, flowcharts, tables, and pseudocode instead.
- Draw the block diagram, the flowcharts, and the wiring diagram as clean, legible figures: native Word shapes or rendered images, not ASCII art. If you can't draw a figure well, insert a placeholder box with a precise description of what it should show.
- Include a title page (title, team names, date placeholder), a table of contents, and numbered sections.

---

# REPORT SKELETON (follow this structure)

**Title page:** "Smart Sort" Recycling Assistant · Smart Sort · Hayden Gamble, Jaley Grimm, and Kaeden Bogott · [Date]

1. **Introduction:** brief recap / project rationale from the Final Project Proposal.
2. **Project Outcome**
   - Critical assessment of overall success against the proposal's objectives and requirements/constraints
   - Significant deviations from requirements, constraints, and deliverables, with reasons
   - Project management process/skills used; was project management helpful?
   - Factors that contributed to less-than-complete success
   - Snapshot of commit history/statistics by team member (GitHub)
3. **Design Documentation**
   - 3.1 Design Concept: initial concept from the proposal and how it evolved
   - 3.2 Design Solution: does the design meet all needs and specifications?
   - 3.3 Analysis: alternatives considered and how they were evaluated; tradeoffs; analysis of possible solutions before choosing the best
   - 3.4 Constraints: constraints and how the design meets them; any unmet and why; new constraints found and how they were met
   - 3.5 Standards: relevant standards; any not conformed to and why; new standards used
   - 3.6 Architecture: block diagram + explanation; hardware schematic(s) + parts list + circuit description; software flowcharts/pseudocode + overview
   - 3.7 UI/UX: pictures of all user interfaces with explanations; physical aspects (enclosure, connectors); UI/UX testing and research
   - 3.8 Maintenance: enhancements, extensions, improvements; candid assessment of limitations. Must include our notes: **a smaller enclosure (the 3D-printed box has wasted space inside), better-quality hardware, and a custom PCB with soldered parts instead of jumper wires**
4. **Test Report:** a table of objective tests, each with the requirement addressed, pass criteria, measured value (if a measurement), and PASS/FAIL. Followed by a **requirements traceability matrix**.
5. **Appendices:** User Manual (short), commit log, links to source code (packaged separately), and anything lengthy.

---

# PROJECT FACTS (source of truth, verified against the code repository on Dec 7, 2026)

## 1. What Smart Sort is
Smart Sort is a low-cost kiosk that tells people which bin an item belongs in. A user holds an item up to the device. A camera photographs it, an image-classification neural network identifies the material, and location-specific recycling rules turn that material into one instruction: **Recycling, Landfill (trash), Special disposal, or Manual review ("please ask for help")**. The kiosk explains the result. The user confirms or corrects it, and every reviewed result is logged to a cloud database and shown on a web dashboard (reachable by scanning a QR code on the kiosk).

- Built for **University of Iowa public campus recycling/landfill stations**, not Iowa City curbside and not laboratory waste. The proposal-era documents said "Iowa City recycling rules". The scope was narrowed to UI campus bins because those are the bins the kiosk would sit next to and their rules are published by UI Sustainability and UI EHS.
- Rules live in a configuration file (`ml/config/rules/uiowa.json`). Supporting another community means adding a location to that file, **with no model retraining**.
- Repository: **github.com/haydencg93/smartSortSd** (branches: `main`, `hayden`, `jaley`, `kaeden`).

**Problem / rationale (for the Introduction):** contamination in recycling streams (non-recyclables in recycling bins) causes whole loads to be rejected and sent to landfill. That raises costs for waste handlers (tipping fees) and wastes recyclable material. People often don't know local rules, which vary by location. Smart Sort gives an immediate, item-specific, location-specific answer, explains *why*, and collects data on what is being thrown away.

**Project goals (from our design-considerations document):**
1. Improve recycling accuracy
2. Reduce recycling-stream contamination
3. Educate users about proper disposal
4. Protect user privacy
5. Provide location-specific recycling information
6. Keep the interface accessible and easy to use
7. Keep prototype cost under $300
8. Evaluate the AI using established classification metrics
9. Consider fairness and risk in AI classification
10. Build a prototype adaptable to other communities

## 2. Team roles (from commit history)
- **Hayden Gamble:** machine learning: dataset preparation, model training and selection, Kaggle cloud training via GitHub Actions, evaluation and benchmarks, ML tests, disposal-rules integration, PC demo of the kiosk UI. Also early barcode prototype and firmware bug fixes.
- **Jaley Grimm:** kiosk firmware: ESP32-S3 camera capture and on-screen preview, ultrasonic proximity sensor, Wi-Fi/hotspot connectivity, kiosk ↔ server communication, LVGL touchscreen screens (result, special disposal, manual review, Wi-Fi error, QR, material correction), loading-time fixes.
- **Kaeden Bogott:** server and data: FastAPI server, Supabase database and storage integration, Streamlit web dashboard, consolidating everything into one server, project README and testing guide, server/dashboard/database tests.

## 3. Commit history statistics (for Project Outcome; insert `commit-history-by-member.png`)
Period: **Sep 10 – Dec 7, 2026**. **99 total commits** across branches main/hayden/jaley/kaeden.

| Member | Commits (excl. merges) | Merge commits | Lines added* | Lines deleted* |
|---|---|---|---|---|
| Hayden Gamble | 52 | 11 | 23,429 | 6,032 |
| Jaley Grimm | 17 | 3 | 4,921 | 1,537 |
| Kaeden Bogott | 10 | 6 | 3,624 | 2,167 |

*Code and documentation files only (.py .cpp .h .ini .yml .sh .toml .md .txt), excluding datasets, model weights, generated reports, and archived code.

Commits per month (excl. merges): Sep: Hayden 3, Kaeden 2 · Oct: Hayden 16, Kaeden 3 · Nov: Hayden 22, Jaley 12, Kaeden 1 · Dec: Hayden 11, Jaley 5, Kaeden 4.
Note in the text that commit counts reflect commit habits (some members commit in small steps, others in large batches), not effort.

## 4. Project timeline (how the design evolved; use for Design Concept and Project Outcome)
| Date (2026) | Milestone |
|---|---|
| Sep 10 | Initial commit: PC **barcode-scanner prototype**, first **MobileNetV2 6-class** image model, mock Streamlit dashboard |
| Sep 14–28 | Barcode API fixes; PC prototype made autonomous (no key press); first dashboard skeleton |
| Oct 15 | Server rewritten from Python's standard-library HTTP server to **FastAPI + Uvicorn** |
| Oct 24 | ML test suite, functional verification report, reproducible 100-image benchmark |
| Nov 3–4 | **UIowa disposal rules** added; **GitHub Actions → Kaggle GPU** cloud training pipeline; 11-class model |
| Nov 10 | Retrained on a 9,103-image dataset; **firmware project started** (PlatformIO) |
| Nov 14 | Camera working with on-screen preview; auto-capture; Wi-Fi via phone hotspot; kiosk reaches server `/health`; special-disposal and manual-review screens; first end-to-end classification from the kiosk |
| Nov 17–19 | Confidence and latency shown on result screens; Wi-Fi error screen; proximity and camera bug fixes |
| Dec 1 | Reduced to a 7-class model |
| Dec 3 | Dashboard connected to the **Supabase** live database; cartons removed from the model; full fine-tuning |
| Dec 5 | QR-code screen, material-correction screen, loading-time improvements |
| Dec 6 | Final model: **EfficientNet-B2, 8 classes (aluminum cans added), 11,191 images**, temperature calibration and test-time augmentation; consolidated into **one server**; ML directory reorganized; PC kiosk demo |
| Dec 7 | Testing guide, dashboard tests, live camera-flow test; firmware UI bug fixes; microSD-card demo build (photos from SD card instead of camera) |

## 5. Requirements and constraints (IDs as used in the project)
| ID | Requirement | Result |
|---|---|---|
| C1.1 | Disposal recommendation displayed within **5 s** | Server `/classify` latency median **0.81 s**, p95 **1.48 s**, max **4.71 s** (30 requests, Apple M1 laptop CPU, localhost; excludes Wi-Fi). **PASS**, but the worst case is close to the limit (see 10). End-to-end time on the kiosk over Wi-Fi: **[TEAM TO FILL: measured kiosk end-to-end time]** |
| C1.2 | Held-out test accuracy **≥ 75%** | **87.7%** on 2,238 held-out test images. **PASS** |
| C1.4 | Privacy: camera and AI only active when a user is **within 24 in** | Ultrasonic zones: screen wakes at ≤ 24 in; camera/capture zone at **≤ 12 in** (stricter than required). Logic implemented and unit-tested. Physical tape-measure verification: **[TEAM TO FILL]** |
| C1.5 | Prototype cost **≤ $300** | **[TEAM TO FILL: BOM total]** (parts list in 3.6) |
| R1.1.6 | Track retry/unrecognized-input rate | Tracked as "Retry rate" on the dashboard. **PASS** |
| (implicit) | Explain *why* an item goes where it does | Result screens show the material detected, confidence, and guidance (e.g., "Food or grease? Put it in trash"). Rules file stores an instruction and a source URL per material |
| (implicit) | Location-specific rules | `uiowa.json` with a location selector (`SMARTSORT_LOCATION`). Only UI campus is populated |

**New constraints discovered during the project (not in the proposal):**
- **On-device compute:** the ESP32-S3 (8 MB PSRAM) can't run a modern CNN at useful accuracy, so inference moved to a **laptop server**. The kiosk only captures and displays.
- **Memory:** camera frames and JPEGs live in PSRAM. Images are capped at **2 MB** on upload. Capture is SVGA 800×600 JPEG.
- **Network:** the kiosk needs Wi-Fi with a simple password (WPA2-PSK). The team used a **phone hotspot**. Campus enterprise Wi-Fi (eduroam-style login) wasn't used. The laptop's IP changes between networks and must be set in the firmware's `secrets.h`.
- **GPIO conflicts:** the board's microSD slot shares GPIO 9/10/11 with the ultrasonic sensor, so the SD-card demo build requires unplugging the sensor.
- **What a photo can't tell you:** a photo can't confirm an item is clean, empty, or dry, or what chemistry a battery is. These cases get instructions or are routed to special disposal / manual review instead of a bin.
- **Campus rules:** UI campus bins **exclude glass** (glass goes to landfill), which differs from many curbside programs.
- **Dataset licensing:** public datasets have mixed licenses (MIT, CC0, CC BY 4.0, CC BY-NC-SA 4.0). Licenses are tracked per source. The non-commercial license on RealWaste limits commercial use of the trained model.
- **Security:** database secret keys can't ship on the device, so the kiosk never talks to the database directly. Only the server holds the key.

## 6. Design concept → final design (for 3.1)
- **Initial concept (proposal era):** a smart recycling assistant combining **AI image classification, proximity sensing, barcode identification, and location-aware rules**, with a dashboard. Early prototypes ran on a PC: a webcam barcode scanner (UPC/EAN lookup through Open Food Facts and UPCitemdb) and a MobileNetV2 6-class image classifier.
- **How it evolved:**
  - **Barcode** stayed a **separate PC prototype** that reports to the same server (so barcode and camera scans appear together on the dashboard). It wasn't built into the kiosk. Image classification works on any item, including unpackaged ones, while barcodes only cover packaged products in lookup databases.
  - **Model:** MobileNetV2 6-class → 11-class → 7-class → **EfficientNet-B2 8-class**. Classes were consolidated to those with enough clean training data and a clear campus-bin mapping. Older labels (metal, rubber, generic plastic, Tetra Pak/carton, cellulose acetate) were retired.
  - **Object detection (YOLO11n)** was tried on a desktop as a trigger/cropper but not deployed. The proximity sensor plus whole-image classification was simpler and fit the hardware.
  - **Server:** a standard-library HTTP server → FastAPI. Separate classifier and data services → **one server** handling classification, image storage, and transaction logging.
  - **Dashboard:** mock Streamlit page → live Supabase-backed Streamlit dashboard with filters and four tabs.
  - **User feedback loop** added: users confirm or correct each result, and corrections are saved, a basis for future retraining.
  - **Rules scope:** Iowa City → University of Iowa campus bins.

## 7. Final system architecture (for 3.6)
**Block diagram content** (draw this):
```
[User] → (distance) → [Ultrasonic sensor HC-SR04] → GPIO → [ESP32-S3 board: LVGL touchscreen UI, OV2640 camera, Wi-Fi]
[ESP32-S3] ⇄ HTTP over Wi-Fi (phone hotspot) ⇄ [Laptop: Smart Sort server (FastAPI, port 8000)]
      Server contains: [Image classifier: PyTorch EfficientNet-B2] → [Rules engine: uiowa.json]
[Server] → HTTPS → [Supabase cloud: Postgres tables (transactions, captures, scanner_events) + private photo storage bucket]
[Streamlit web dashboard] ← reads ← [Supabase];  [User's phone] → scans QR on kiosk → [Dashboard]
[PC barcode prototype (webcam + pyzbar + product APIs)] → POST /api/scan → [Server]
```
**How a scan flows (3 HTTP requests per camera scan):**
1. `POST /classify` (JPEG): the server runs the model and applies the rules, then returns `{classification, material, confidence, latency_ms}`. **Nothing is saved**, so the answer is as fast as possible.
2. `POST /api/image` (same JPEG, sent in the background): the server brightens the photo and stores it in Supabase Storage, then returns `image_path`.
3. `POST /api/transactions/finalize`: sent after the user confirms or corrects. It saves the reviewed result linked to the photo, and the server returns the bin direction.

Design properties to mention: answers don't depend on the database (if Supabase is down, the user still gets a result, and only saving fails with HTTP 503). All network calls run in **FreeRTOS background tasks** with queues, so the touchscreen never freezes. Stale replies from an abandoned scan are discarded (generation counter). Special-disposal and manual-review outcomes aren't logged as transactions on the kiosk (photo only).

**Server API:** `GET /health` · `POST /classify` · `POST /api/image` (max 2 MB) · `POST /api/transactions/finalize` · `POST /api/scan` (barcode). Errors: 400 invalid input, 413 too large, 503 database unavailable. Interactive OpenAPI docs at `/docs`.

### Hardware (for the schematic and parts list)
| Component | Part | Interface / pins | Notes |
|---|---|---|---|
| Main board | **Waveshare ESP32-S3-Touch-LCD-3.5** (ESP32-S3R8, 16 MB flash, 8 MB OPI PSRAM) | USB-C power and programming | Integrates the MCU, display, touch, camera connector, microSD slot, and I/O expander |
| Display | 3.5" 480×320 **ST7796** LCD (on board) | SPI: MOSI GPIO 1, MISO GPIO 2, SCLK GPIO 5, DC GPIO 3, backlight GPIO 6; reset via I/O expander | |
| Touch | **FT6336** capacitive touch (on board) | I²C: SDA GPIO 8, SCL GPIO 7, address 0x38 | |
| I/O expander | TCA9554-type (on board) | I²C address 0x20 | Drives LCD reset |
| Camera | **OV2640** module (board's camera connector) | XCLK GPIO 38 (20 MHz); data D0–D7 = GPIO 45, 47, 48, 46, 42, 40, 39, 21; VSYNC 17, HREF 18, PCLK 41; SCCB on the shared I²C bus | JPEG capture, SVGA 800×600 |
| Presence sensor | **HC-SR04 ultrasonic** distance sensor | TRIG GPIO 9, ECHO GPIO 11, VCC, GND | Polled every 200 ms; 12 ms echo timeout. Echo-line voltage handling (direct or divider): **[TEAM TO FILL: how echo is level-shifted to 3.3 V, if at all]** |
| microSD | On-board slot (demo build only) | SD_MMC 1-bit: CLK GPIO 11, CMD GPIO 10, D0 GPIO 9 | Conflicts with the sensor pins |
| Enclosure | 3D-printed box | | **[TEAM TO FILL: material, dimensions, print details, mounting of sensor/camera/screen, photos]** |
| Server | Laptop (Apple M1 used for latency tests) | Wi-Fi | |
| Wiring | Jumper wires (no custom PCB) | | |

Parts list costs: **[TEAM TO FILL: price and source of each part, and the total vs. the $300 limit]**.
There's no custom PCB, so the "schematic" is a wiring diagram of the sensor to the board header plus a block-level diagram of the board's on-board peripherals with the GPIOs above. Describe operation: the ESP32 pulses TRIG for 10 µs, measures the ECHO high time, and converts it to inches. The camera streams parallel 8-bit data into PSRAM through the ESP32 camera driver. The LCD is driven over SPI. Touch is read over I²C.

### Firmware (for flowcharts; no code)
- Built with PlatformIO, Arduino-ESP32, FreeRTOS, **LVGL 9.2**. Build targets: `esp32s3` (normal), `esp32s3_sd_demo` (photos from microSD), `sim` (desktop SDL simulator), and `test_native` (unit tests).
- **Proximity state machine:** zones **STANDBY** (> 24 in or no echo) → **WELCOME** (≤ 24 in, screen wakes) → **CAMERA** (≤ 12 in). Hysteresis: leaving WELCOME needs ≥ 26 in. Zone changes must be stable for **350 ms** (debounce). A missing echo keeps the current zone for a **1.5 s grace period** before dropping to standby. Valid range 0–160 in.
- **Kiosk flow:** Idle (QR shown) → user enters camera zone → Scan screen with live preview and **3-second countdown** → capture JPEG → Analyzing ("Checking your item… usually under 5 seconds") → background task POSTs `/classify` → result:
  - recycling → **RECYCLE** screen (blue, left arrow, "Place in the blue bin")
  - landfill → **TRASH** screen (dark, right arrow, "Place in the black bin")
  - special_disposal → **SPECIAL DISPOSAL** screen ("Use an approved collection point")
  - manual_review → **PLEASE ASK FOR HELP** screen
  - network failure → **Wi-Fi error** screen
- Photo upload runs in the background as soon as classification succeeds. User taps **Looks right** or **That's wrong**. If wrong: pick the correct disposal (Recycle / Trash / Other), an optional reason (Wrong material / Greasy or dirty / Item not shown / Something else), and the correct material. Then a "Thanks for your feedback" screen. The kiosk waits for the photo upload, then POSTs `/api/transactions/finalize`. A QR screen links to the dashboard, then the kiosk returns to Idle.
- Firmware resource use (normal build): RAM 15.7% (51 KB of 320 KB), Flash 19.8% (1.30 MB of 6.55 MB).

### Machine learning (for Design Solution and Analysis)
- **Final model:** EfficientNet-B2 (ImageNet-pretrained, fine-tuned), 7.7M parameters, 288×288 input. Inference averages **3 views** (original, mirrored, center-zoomed: test-time augmentation) with **temperature-calibrated** probabilities. An optional minimum-confidence threshold can route uncertain items to manual review.
- **Classes (8):** aluminum_can, battery, cardboard, electronics, glass, paper, plastic_container, trash. For reporting, battery is grouped with electronics, giving **7 categories**.
- **Dataset:** **11,191 images** from public datasets (TrashNet-derived "dataset-resized" [MIT], Litterati [CC0], RealWaste [CC BY-NC-SA 4.0], DSWD, Bangladeshi e-waste, clickData, Roboflow TrashNet variants [CC BY 4.0]). Licenses are tracked per source. About 1,900 near-duplicates were removed. **60/20/20** train/validation/test split, keeping photos of the same physical item in the same split (prevents leakage). Images per class: trash 3,047 · paper 2,025 · glass 1,781 · electronics 1,675 · plastic container 1,339 · cardboard 875 · aluminum can 296 · battery 153.
- **Training:** cloud GPUs on **Kaggle**, launched by a **GitHub Actions** workflow. A second workflow retrieves, validates, and archives the model. 25–50 epochs with early stopping (patience 10) and ReduceLROnPlateau. The selected run trained 40 epochs, with the best at epoch 30.
- **Architecture selection (alternatives evaluated):** 6 architectures screened for 8 epochs each. Selection rule: highest validation macro-F1, then validation accuracy, then lower CPU latency. **The test set was not used for selection.**

| Architecture | Val macro-F1 | Val accuracy | CPU latency (ms, batch 1) |
|---|---|---|---|
| MobileNetV2 | 0.805 | 82.1% | 34 |
| MobileNetV3-Large | 0.823 | 84.1% | 22 |
| EfficientNet-B0 | 0.816 | 83.8% | 42 |
| **EfficientNet-B2** | **0.849** | **86.2%** | 96 |
| RegNetX-400MF | 0.821 | 84.0% | 26 |
| ResNet50 | 0.850 | 86.4% | 122 |

  Finalists fully trained: **EfficientNet-B2** (val macro-F1 0.869, 88.2%, 97 ms, 7.7M params) vs **ResNet50** (0.865, 87.7%, 113 ms, 23.5M params). EfficientNet-B2 won on accuracy, speed, and size. Tradeoff: MobileNetV3 is about 4× faster but about 4 points less accurate. Since inference runs on a laptop and the limit is 5 s, accuracy was prioritized.
- **Held-out test results (2,238 images):** accuracy **87.7%**, macro precision 0.849, macro recall 0.888, **macro F1 0.866**, macro ROC-AUC 0.984, macro mAP 0.924.

| Category | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| Electronics | 0.978 | 0.989 | 0.984 | 366 |
| Cardboard | 0.888 | 0.949 | 0.917 | 175 |
| Glass | 0.900 | 0.935 | 0.917 | 356 |
| Paper | 0.831 | 0.852 | 0.841 | 405 |
| Plastic Container | 0.821 | 0.858 | 0.839 | 268 |
| Trash | 0.887 | 0.783 | 0.832 | 609 |
| Aluminum Can | 0.641 | 0.847 | 0.730 | 59 |

  Confusion matrix (rows = actual, columns = predicted, order: Cardboard, Electronics, Glass, Paper, Trash, Plastic Container, Aluminum Can). Render it as a table or heatmap figure:
  ```
  Cardboard     166   0   0   8   1   0   0
  Electronics     0 362   0   2   2   0   0
  Glass           0   5 333   2   6   9   1
  Paper          13   0   5 345  33   4   5
  Trash           7   3  17  54 477  36  15
  Plastic Cont.   1   0  15   1  14 230   7
  Aluminum Can    0   0   0   3   5   1  50
  ```
  Key errors: Trash misread as Paper (54) and Plastic Container (36). Aluminum Can has the lowest precision (fewest training images). **Fairness/bias (ISO/IEC TS 12791):** performance differs by category. The under-represented classes (aluminum can, battery) are weakest, and those differences are reported per class above.
- **Risk-based design (ISO/IEC TS 42119-2):** the costliest errors are hazardous items (batteries, electronics) put in ordinary bins, and contaminating recycling. Mitigations: battery/electronics → special disposal, ambiguous items → manual review, glass → landfill per campus rule, "food or grease → trash" warning on recycling results, user correction step, and an optional low-confidence → manual review threshold.

### Disposal rules (University of Iowa)
| Model class | Decision | Guidance shown/stored |
|---|---|---|
| Paper | Recycling | clean, dry paper only |
| Cardboard | Recycling | flatten; clean and dry |
| Plastic container | Recycling | clean, dry, empty containers only |
| Aluminum can | Recycling | clean, dry, empty |
| Glass | **Landfill** | glass excluded from campus recycling |
| Trash | Landfill | |
| Battery | Special disposal | chemistry can't be judged from a photo; UI EHS/approved collection |
| Electronics | Special disposal | UI Surplus / e-waste |

Sources: UI Sustainability recycling poster and "What bin" page; UI EHS hazardous materials and universal waste pages. The rules file also pre-defines about 30 other items (cartons, foam, plastic film/bags, light bulbs, aerosol cans, sharps, medication, etc.) for future classes. **Principle: the model answers "what is this?"; the rules answer "where does it go here?"**

### Server and data
FastAPI + Uvicorn + Pydantic 2 (validation), Pillow (brightness correction before storage), Supabase Python client. Configuration via `.env`. Bin directions are set in one place: recycling → left, trash → right.

### Web dashboard
Streamlit + Altair. Sidebar: data source (Live database / Sample data), refresh, filters (date range, category, input method, status). Six summary cards: Transactions, Recycling %, Trash %, Average latency (target ≤ 5 s), Within SLA %, Retry rate. Tabs: **Overview** (daily items by category, totals, hourly volume) · **Input methods** (barcode vs. image) · **Accuracy & latency** (held-out accuracy vs. 75% target, median/P95 latency, over-SLA count, confidence by category, retry trend, confidence and latency histograms) · **Raw log** (filterable table, CSV download). Live data refreshes every 10 s.

## 8. UI/UX (for 3.7)
- **Kiosk UI design choices (WCAG 2.2-informed):** large high-contrast text, and every decision encoded **three ways (color + word + arrow)** so it never relies on color alone (helps color-blind users and language barriers). Big touch targets. Short plain-language instructions. Result screens explain the decision (material detected, confidence, guidance such as "Food or grease? Put it in trash"). Users can correct mistakes. Privacy: the camera works only at close range.
- **Kiosk screen figures:** the attached `k01`–`k13` images are rendered by our **PC demo**, which mirrors the kiosk's 480×320 screens (same layout, text, and flow; values shown are illustrative). Caption them as "Kiosk screen (rendered by the PC demo)". The scan screen shows the live camera preview behind the countdown on the real device; in the render it's blank. Add **[TEAM TO FILL: photos of the physical kiosk and the real screens]**.
- **Dashboard figures:** captured with the dashboard's **Sample data** mode. Caption them "(sample data)" and don't quote the sample numbers as real results. Note: the dashboard's "Held-out accuracy 81%" card is an outdated hardcoded value. The current model is **87.7%**. Mention this in a caption or footnote.
- **Physical design:** 3D-printed enclosure housing the board/screen, with the ultrasonic sensor and camera facing the user. **[TEAM TO FILL: enclosure photos, dimensions, connectors (USB-C power), placement of sensor and camera, mounting]**. Known issue to state: the box is larger than necessary (wasted internal space).
- **UI/UX testing:** **[TEAM TO FILL: any demo or survey results: number of participants, tasks, findings, changes made.]** If none was done formally, say so candidly and describe informal testing during demos plus what a proper survey would measure (task success, time to decision, correct-bin rate, SUS score).

## 9. Standards (for 3.5)
From the proposal / design document:
- **GS1 barcode standards (UPC/EAN):** used by the barcode prototype (pyzbar decoding, product lookup). Not built into the kiosk.
- **WCAG 2.2:** guided the kiosk and dashboard UI (contrast, readable text, not color-only, simple navigation). No formal WCAG audit performed.
- **FCC Part 15:** the design uses a commercially produced ESP32-S3 board with an integrated Wi-Fi radio. The team didn't modify the RF section and didn't perform emissions testing. State the board's FCC status only if known: **[TEAM TO FILL]**.
- **ISO/IEC TS 4213:2022:** ML classification performance assessment: accuracy, precision, recall, F1, confusion matrix, ROC-AUC, reported on a held-out test set not used for selection.
- **ISO/IEC TS 12791:2024:** bias in classification: per-class performance analysis, class imbalance identified, licenses/provenance tracked.
- **ISO/IEC TS 42119-2:2025:** risk-based AI testing: high-risk misclassifications identified and mitigated by routing rules. Tests include rule-mapping tests (37) and inference-policy tests.

New standards/protocols used that weren't in the proposal: **IEEE 802.11 Wi-Fi (WPA2)**, **HTTP/REST with JSON (RFC 8259)** and **multipart/form-data (RFC 7578)**, **OpenAPI** (auto-generated API docs), **JPEG (ISO/IEC 10918)**, **QR code (ISO/IEC 18004)**, **I²C and SPI** buses, **TLS/HTTPS** to Supabase.

## 10. Test results (for the Test Report; these are real results)
All tests below were run on **Dec 7, 2026** on the team's development laptop (Apple M1) unless noted.

| # | Test | Requirement | Pass criterion | Result | Outcome |
|---|---|---|---|---|---|
| T1 | Held-out model accuracy on 2,238 test images | C1.2 | ≥ 75% | **87.7%** (macro F1 0.866) | PASS |
| T2 | Server classification latency: 30× `POST /classify`, 800×600 JPEG, localhost | C1.1 | ≤ 5 s each | median 0.81 s, p95 1.48 s, max 4.71 s | PASS (worst case near limit) |
| T3 | Kiosk end-to-end time (capture → result on screen over Wi-Fi) | C1.1 | ≤ 5 s | **[TEAM TO FILL]** | **[TEAM TO FILL]** |
| T4 | Proximity zones: camera only activates within range | C1.4 | Welcome ≤ 24 in, camera ≤ 12 in, standby beyond 26 in | Logic implemented as specified; native unit test exists (`test_distance_zones`). Physical measurement: **[TEAM TO FILL]** | **[TEAM TO FILL]** |
| T5 | Prototype cost | C1.5 | ≤ $300 | **[TEAM TO FILL]** | **[TEAM TO FILL]** |
| T6 | Server unit tests (routes, validation, bin directions, `/classify` with the real model) | system | all pass | 11 / 11 passed | PASS |
| T7 | Disposal-rule mapping tests (UIowa rules) | goal 5, risk | all pass | 37 / 37 passed | PASS |
| T8 | ML unit tests (data prep, taxonomy, inference policy, cloud tooling, PC demo) | C1.2 support | all pass | 117 passed, 1 skipped | PASS |
| T9 | Dashboard renders headlessly with sample data | R1.1.6, dashboard | no errors | 1 passed (live-DB variant skipped: needs credentials) | PASS |
| T10 | Firmware compiles for the board (normal and SD-demo builds) | system | build succeeds | both succeeded; RAM 15.7%, Flash 19.8% | PASS |
| T11 | Live database tests (tables exist, bucket private, barcode logging, camera save flow links photo → transaction) | data logging | all pass | **[TEAM TO FILL: run `RUN_LIVE=1 python -m unittest tests.test_supabase`]** | **[TEAM TO FILL]** |
| T12 | Barcode prototype tests | GS1 | all pass | Not verified: the test machine lacked the zbar system library (tests errored at import, not on assertions) | NOT RUN |
| T13 | Firmware native unit tests / desktop simulator | UI flow | build and pass | Targets currently don't compile (UI code now calls ESP32-only camera/memory functions) | FAIL (known issue) |
| T14 | End-to-end: kiosk scan → server → Supabase → dashboard shows the transaction | system | transaction appears with photo | Procedure documented and performed during development; record date and outcome: **[TEAM TO FILL]** | **[TEAM TO FILL]** |

**Requirements traceability matrix:** build one mapping each requirement (C1.1, C1.2, C1.4, C1.5, R1.1.6, explanations, location rules, privacy, data logging/dashboard, accessibility) → the design element that satisfies it (e.g., C1.4 → HC-SR04 + zone state machine; C1.1 → server-side inference, background tasks, save-after-display; C1.2 → EfficientNet-B2 selection pipeline) → test ID(s) above → status.

## 11. Outcome assessment inputs (for Project Outcome)
**Met:** accuracy target (87.7% vs 75%); latency target on the server; privacy-gated camera (stricter than required); full working pipeline kiosk → server → database → dashboard; location-configurable rules; user feedback loop; reproducible cloud training pipeline; automated tests across server, ML, dashboard, and firmware build.

**Partial / not met (be candid):**
- Barcode identification stayed a **separate PC prototype**, not integrated into the kiosk.
- Only **one location** (UI campus) is populated in the rules file.
- The kiosk's "wrong material" correction buttons still use **older material names**, so they don't match the model's current classes. A fix is planned: the server will send the class list.
- Firmware **desktop simulator and native UI tests don't build** (the board build is fine).
- The **server runs on a laptop** on the same network, not a hosted cloud service. The laptop's IP must be configured in the firmware.
- **Aluminum Can** accuracy is weakest (F1 0.73), and Trash/Paper/Plastic confusion is the main error source.
- Worst-case server latency (4.7 s) is close to the 5 s limit on a laptop CPU.
- The dashboard's displayed held-out accuracy (81%) is outdated relative to the final model (87.7%).
- No formal UI usability study or survey (unless the team fills one in), no FCC emissions testing, no formal WCAG audit.
- Hardware is a dev board with jumper wires in an oversized 3D-printed box, with no custom PCB.

**Contributing factors:** the hardware and firmware started relatively late (firmware began Nov 10, about 2 months into the semester), leaving limited time for enclosure refinement and integration. Model classes changed several times as datasets were cleaned (6 → 11 → 7 → 8 classes), which kept the kiosk's correction options in flux. Dataset scarcity for some classes. ESP32 memory and pin limits. Network setup friction (hotspot, changing IPs). **[TEAM TO FILL: any other factors such as part delays, scheduling, scope changes]**

**Project management (describe what we actually used):** GitHub with a branch per member (hayden, jaley, kaeden) merged into main (20 merge commits); division of work by subsystem (ML / firmware / server-dashboard); GitHub Actions automating cloud training on Kaggle; a single README documenting setup, architecture, API, and a step-by-step testing guide; automated test suites; config files and secrets kept out of git. **[TEAM TO FILL: meeting cadence, task tracking tool (e.g., Trello/Jira/GitHub Issues), advisor check-ins, Gantt/timeline vs. actual, whether PM was helpful and why.]**

## 12. Maintenance / future work (for 3.8)
Hardware: **smaller enclosure** (current 3D print has wasted internal space); **better-quality hardware** (higher-resolution camera with better low-light behavior, more reliable distance sensor); **custom PCB with soldered connections** instead of jumper wires; proper power design; bin-mounted form factor; optional bin fill-level sensing.
Software/ML: more and more varied training data, especially aluminum cans, batteries, trash vs. paper vs. plastic; more classes (cartons, foam, film, etc. already defined in the rules file); retrain from user corrections; correction buttons driven by the server's class list; host the server in the cloud (no laptop, no IP setup); more locations in the rules file; integrate barcode scanning into the kiosk; multilingual UI; accessibility improvements (audio prompts); fix the simulator/native test builds; update the dashboard's accuracy card automatically from the latest evaluation.
Limitations (state candidly): a photo can't verify clean/empty/dry or battery chemistry; single-location rules; laptop dependency; network dependency (Wi-Fi required for any answer); dataset license restrictions (RealWaste CC BY-NC-SA → non-commercial).

## 13. Appendices
- **A. Commit log:** from the attached `commit-log.txt` (99 commits).
- **B. User manual (short):** For a user: walk up, hold the item about 12 in from the camera, wait for the 3-second countdown, read the result, tap Looks right or That's wrong, scan the QR to see the dashboard. For an operator: start the server with `./run.sh` on a laptop on the same Wi-Fi/hotspot, put the printed `SERVER_HOST` IP into `firmware/include/secrets.h` with the Wi-Fi name/password, flash with `pio run -e esp32s3 -t upload`, start the dashboard with `./run.sh dashboard` (http://localhost:8501). Troubleshooting: "Wi-Fi connection lost" screen → check the hotspot and IP. "Camera preview unavailable" → check the camera, or the SD card in the demo build.
- **C. Source code:** packaged separately (link to the GitHub repository).
- **D. ML training report / metrics workbook:** reference as separate files (`ml/reports/training/smart_sort_classifier/`).

---

# ATTACHED FIGURES
| File | Use in section | Caption idea |
|---|---|---|
| `commit-history-by-member.png` | 2 (commit statistics) | GitHub commit history by team member |
| `k01-idle.png` | 3.7 | Idle screen: waiting for a user |
| `k02-scan-countdown.png` | 3.7 | Scan screen: 3-second countdown (live preview on the device) |
| `k03-analyzing.png` | 3.7 | Analyzing screen |
| `k04-result-recycle.png` | 3.7 | Recycle result: color + text + arrow, confidence and processing time |
| `k05-result-trash.png` | 3.7 | Trash result |
| `k06-pick-correct-bin.png`, `k07-pick-reason.png`, `k08-pick-material.png` | 3.7 | User correction flow (disposal → reason → material) |
| `k09-result-corrected.png` | 3.7 | Result after a user correction |
| `k10-special-disposal.png` | 3.7 | Special disposal (batteries, electronics) |
| `k11-manual-review.png` | 3.7 | Manual review: low-confidence or ambiguous item |
| `k12-qr-dashboard.png` | 3.7 | QR code linking to the dashboard |
| `k13-wifi-error.png` | 3.7 | Wi-Fi error screen |
| `01-dashboard-overview.png` | 3.7 | Web dashboard overview (sample data) |
| `06-tab-input-methods-charts.png` | 3.7 | Input methods tab (sample data) |
| `07-tab-accuracy-latency-charts.png` | 3.7 or 4 | Accuracy & latency tab (sample data; accuracy card outdated) |
| `08-tab-raw-log-table.png` | 3.7 | Transaction log (sample data) |

In your reply, after the document, give me: (1) the placeholder table (every **[TEAM TO FILL]** item and where it appears) and (2) any place where the attached proposal contradicted these facts.
