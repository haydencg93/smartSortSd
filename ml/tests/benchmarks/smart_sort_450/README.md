# Smart Sort — 450-image independent benchmark (nine classes)

This directory is the current 450-image benchmark. It does not overwrite your old 100-image
benchmark, your ML model, training set, or GitHub Actions publication safeguards.
It evaluates the *actual* `ml/artifacts/models/mobilenetv2_combined/smart_sort_mobilenetv2_combined.pth` model using
at least **50 independently obtained, human-reviewed images per class** (450 total minimum).
The code also permits >50 per class and >450 total, while rejecting an incomplete class.

## Dataset choice

**Best evidence of real deployment performance:** collect 50+ photographs of each
material with the *actual Smart Sort camera or a comparable camera*, with varying
lighting, angles, backgrounds, users/holders, item sizes, and contamination.
Record a real source name per image. Include distinct physical items—not just
50 nearly identical consecutive frames of one item.

Nine required classes (exact spelling):

- `battery`, `cardboard`, `electronics`, `glass`, `light_bulb`, `paper`,
  `plastic_bag`, `plastic_container`, `trash`.

Public images may supplement independently collected photos **only after human
review and provenance checks**. There is no verified public dataset that
perfectly supplies these exact nine Smart Sort categories and is guaranteed
not to overlap your MIT TrashNet, Litterati, CLICK, E-Waste, TrashNet++, and
DWSD training sources.

Two public starting points to inspect, not automatically trust:

- [4w4kt/waste-dataset-image](https://huggingface.co/datasets/4w4kt/waste-dataset-image):
  contains batteries, e-waste, glass, bulbs and other waste, but groups
  cardboard with paper and bags with containers; aggregation of older datasets
  makes origin-level overlap checks essential.
- [TACO](https://huggingface.co/datasets/pictograph/taco): can contribute
  independently reviewed bags, bottles, containers, glass, paper, but has only
  **two battery annotations** and does not cover all nine classes well.

**Never use prepared train/val images, Kaggle's validation set, source archives
that contributed training images, or resized/augmented versions of those images.**
The software checks exact hashes and visual near-duplicates, but no automated
filter can prove all object/session/source-level independence.

## Setup (Windows PowerShell)

The installation archive contains this directory at:
`ml/tests/benchmarks/smart_sort_450/`.

```powershell
$repo = 'C:\Users\hayde\Documents\GitHub\smartSortSd'
$suite = "$repo\ml\tests\benchmarks\smart_sort_450"
$raw = 'D:\smartSortData\raw_data'
$heldout = 'D:\smartSortData\heldout_450'

# First: exercise synthetic unit tests without downloading any data or training.
python -m pip install pytest pillow
python -m pytest -q "$suite\test_rules.py"

# Create nine folders OUTSIDE your repo and training dataset.
$classes = @(
  'battery', 'cardboard', 'electronics', 'glass', 'light_bulb',
  'paper', 'plastic_bag', 'plastic_container', 'trash'
)
foreach ($c in $classes) {
    New-Item -ItemType Directory -Force -Path "$heldout\images\$c" | Out-Null
}
```

Put **50 or more independent photographs** in each of those folders. The
script does **not** download images or claim existing training images are new.

```powershell
# Creates a REVIEW-REQUIRED manifest; will NOT certify labels automatically.
python "$suite\prepare_neoavara.py" `
    --images "$heldout\images" `
    --manifest "$heldout\manifest.csv" `
    --source-dataset 'independent-camera-collection-2026'

# Optional policy suggestions into a SEPARATE CSV; not verified ground truth.
python "$suite\autofill_manifest.py" `
    --manifest "$heldout\manifest.csv" `
    --rules "$repo\ml\config\rules\uiowa.json"
```

### Mandatory manual label review

Open `D:\smartSortData\heldout_450\manifest.csv` in a CSV editor. Inspect **each
photo** and verify its material, item type, and University of Iowa campus
sorting route. For each row, fill in:

- `expected_material`: the actual nine-class material (verified against image)
- `expected_bin`: `recycling`, `landfill`, `special_disposal`, or `manual_review`
- `reviewed`: `yes` only after a real human review (never `auto`)
- `reviewer`: person's name or stable review identifier
- `rule_source`: actual campus rule/policy or case-specific review reference
- `notes`: the particular item's details and any special disposal constraints
- `source_dataset`: truthful image collection/source identity (edit per row if mixed)

Do **not** change `sha256` unless you actually replace the image and then
recreate a new manifest. This binds the review to exact photo bytes. The
`suggested_bin_DO_NOT_COPY_BLINDLY` column in the optional suggestions file is
*not* item-level ground truth; do not copy it blindly to `expected_bin`.
A blanket policy for a material may be inappropriate for damaged batteries,
contaminated paper, glassware, etc. Select `manual_review` when the correct
route cannot safely be established from the available item information.

## Check overlap against every one of the 9,103 prepared images

This step reads, hashes, and indexes both training and validation image folders;
it **does not modify either dataset**.

```powershell
python "$suite\hash_training.py" `
    --train "$raw\train" `
    --val "$raw\val" `
    --output "$heldout\training_hash_index.csv"
```

The output index contains SHA256 checksums and 64-bit perceptual dHashes.
The benchmark rejects exact byte overlaps and flags photos whose visual hash
is within a Hamming distance of 4 (default) of a train/val photo. This can
produce false alarms for visually simple objects. Investigate any flagged
comparison; never disable it merely to raise a score. Repeated captures of
the same physical object, source-level leakage, and transformed images can
still evade these checks, so review acquisition provenance as well.

## Validate before running inference

```powershell
python "$suite\benchmark.py" `
    --manifest "$heldout\manifest.csv" `
    --images "$heldout\images" `
    --checkpoint "$repo\ml\artifacts\models\mobilenetv2_combined\smart_sort_mobilenetv2_combined.pth" `
    --rules "$repo\ml\config\rules\uiowa.json" `
    --training-index "$heldout\training_hash_index.csv" `
    --output "$repo\ml\reports\benchmarks\smart_sort_450\validation" `
    --validate-only
```

An incomplete manifest, a single class with <50 reviewed images, a source
matching a known training source, an exact or suspicious near-duplicate, or
incorrect model class metadata causes an explicit error. There is no
`--skip-review` override. The `--validate-only` step does not run inference
or write results.

## Run the actual trained nine-class checkpoint

```powershell
python "$suite\benchmark.py" `
    --manifest "$heldout\manifest.csv" `
    --images "$heldout\images" `
    --checkpoint "$repo\ml\artifacts\models\mobilenetv2_combined\smart_sort_mobilenetv2_combined.pth" `
    --rules "$repo\ml\config\rules\uiowa.json" `
    --training-index "$heldout\training_hash_index.csv" `
    --output "$repo\ml\reports\benchmarks\smart_sort_450\official" `
    --device cpu

Start-Process "$repo\ml\reports\benchmarks\smart_sort_450\official\SmartSort_450_Image_Report.html"
```

The output folder must be empty or absent. This prevents accidental
replacement of benchmark evidence. Results include `results.csv`,
`summary.json`, **`per_class_accuracy.csv`**, and a filterable HTML report
with **nine material-specific cards** and a full per-class table. Each card
shows the actual number of correctly classified and incorrectly classified
images (for example `43 / 50 correct` and `7 / 50 incorrect`), plus both
percentages (`86.0%` correct and `14.0%` incorrect), a green/red breakdown
bar, and **material accuracy** (correct / images tested, equivalent to recall
for that actual class). Correctness here means the *material classification*,
not the disposal decision. The report separately shows the number and rate
with correct UIowa disposal routing and the number and rate with **both**
material and disposal correct. It also includes a nine-class confusion matrix,
precision, recall, F1, confidence, and latency. When a class has more than
50 test photos, the denominator is that class's *actual* image count, not
forced to 50.
The test uses the same MobileNetV2 architecture, resizing, normalization,
and output-class sidecar as `ml/src/smartsort_ml/app.py`.

For regenerating the upgraded HTML report **and per-class CSV** from
*saved measured results*, not inference (including outputs created with the
previous 450-image benchmark version):

```powershell
python "$suite\generate_report_from_csv.py" `
    --results "$heldout\results_450" `
    --images "$heldout\images"
```

For an honestly pending dashboard (before real images exist):

```powershell
python "$suite\create_pending_dashboard.py" `
    --output "$heldout\SmartSort_450_Image_Report_PENDING.html"
```

## Files

| File | Function |
|---|---|
| `benchmark.py` | Strict nine-class benchmark, validation, inference and HTML report |
| `prepare_neoavara.py` | Legacy filename retained; now builds a pending manifest from independent nine-class folders, **does not download NeoAivara** |
| `autofill_manifest.py` | Optional nonauthoritative policy suggestions to a separate CSV |
| `hash_training.py` | SHA256 + perceptual hash index for BOTH train and validation data |
| `generate_report_from_csv.py` | Rebuild HTML without new inference |
| `create_pending_dashboard.py` | Pending HTML without fabricated measurements |
| `test_rules.py` | Synthetic automated unit/regression tests, including per-class correct/incorrect totals and percentages |

`benchmark_backup.py` and `benchmark_before_openmp_fix.py` remain unchanged
in your pre-existing 100-image folder; they are historical copies, not part of
this new benchmark. Do not copy old 100-image reports over this new report.

## Honest interpretation

Synthetic pytest fixture results do **not** count toward the 450 real images.
The new benchmark requires a human-reviewed independent test corpus. No
percentage is known until you collect the photos and run this benchmark.
Even a clean 450-photo benchmark is not a complete safety certification or
proof of reliable unseen-image performance; review per-class errors,
calibration, contamination and unknown-item cases before unattended use.
