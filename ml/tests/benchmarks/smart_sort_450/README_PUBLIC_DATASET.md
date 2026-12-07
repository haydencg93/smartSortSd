# Smart Sort: found public datasets for the 450-image benchmark

This **downloader** retrieves actual public image candidates on your Windows PC.
The ZIP containing this script intentionally contains **no copyrighted dataset photos**.
The photos are downloaded under `ml/data/benchmarks/smart_sort_450/heldout_450/images/` when you run it with internet access.

## The three real public sources

| Smart Sort target | Downloaded from | Public description |
|---|---|---|
| battery | https://huggingface.co/datasets/4w4kt/waste-dataset-image | `battery waste` |
| electronics | https://huggingface.co/datasets/4w4kt/waste-dataset-image | `E-waste` |
| light_bulb | https://huggingface.co/datasets/4w4kt/waste-dataset-image | `light bulbs` |
| glass | https://huggingface.co/datasets/4w4kt/waste-dataset-image | `glass waste` |
| cardboard | https://huggingface.co/datasets/steveharianto/waste-garbage-management-dataset | `cardboard` |
| paper | https://huggingface.co/datasets/steveharianto/waste-garbage-management-dataset | `paper` |
| trash | https://huggingface.co/datasets/steveharianto/waste-garbage-management-dataset | `trash` |
| plastic_bag | https://github.com/nikhilvenkatkumsetty/TrashBox-testandvalid and https://github.com/nikhilvenkatkumsetty/TrashBox | `Plastic / Bags` subclass |
| plastic_container | https://github.com/nikhilvenkatkumsetty/TrashBox-testandvalid and https://github.com/nikhilvenkatkumsetty/TrashBox | `Plastic / Containers` subclass |

Why multiple datasets? No verified single source cleanly labels all **nine** targets. Broad labels `plastic waste` and `paper waste` cannot safely be split into your narrower plastic-bag/container and cardboard/paper classes. We only use explicitly named categories and subcategories. Some source images can be ambiguous and **all** should be manually checked before a final accuracy claim.

## Install and download, from your existing C: folder

Open PowerShell in:

`C:\Users\hayde\Documents\GitHub\smartSortSd\ml\tests\benchmarks\smart_sort_450`

```powershell
python -m pip install -U pillow pytest
python .\download_public_450.py --out ..\..\..\data\benchmarks\smart_sort_450\heldout_450 --per-class 50
```

FIXED DOWNLOAD PATH: The downloader now uses Hugging Face Dataset Viewer `/rows` metadata pages to locate matching images. It does NOT call `load_dataset(..., streaming=True)` or shuffle a 1,000-image buffer, which could perform hundreds of HTTP image requests before any progress. Only selected class images are downloaded. TrashBox is still sourced from its subclass folders using the GitHub tree API. It starts with the `test` split for `4w4kt`, then uses `train` if needed; both are **external data**, not automatically guaranteed to be independent of your Smart Sort sources. It uses the public Garbage V2 `train` split and TrashBox test/validation subclass where possible.

The downloader never alters the `.pth`, API, training scripts, or GitHub workflows. It will **not** overwrite any existing reviewed manifest. Interrupted downloads can be resumed: it records accepted files as it goes in `heldout_450/public_sources.csv`. If a dataset's files are missing or access is blocked, it reports which class still has fewer than 50; it **never pretends** the set is complete.

With success you will have:

```
heldout_450/
  images/
    battery/              50 photos
    cardboard/            50 photos
    electronics/          50 photos
    glass/                50 photos
    light_bulb/           50 photos
    paper/                50 photos
    plastic_bag/          50 photos
    plastic_container/    50 photos
    trash/                50 photos
  public_sources.csv       provenance: image, source dataset, split, source label and SHA256
  manifest.csv             450 rows, REVIEWED=PENDING, no made-up UIowa bin label
```

**These are real source-provided image-label candidates, not independently validated test ground truth.** Review and correct every candidate's material label. If a candidate is not appropriate, remove it *before* creating a finalized reviewed manifest and replace it with another independently labeled source photo. Preserve its provenance.

### Exclude images from your model's training and validation data

If you've already created `heldout_450/training_hash_index.csv`, run:

```powershell
python .\download_public_450.py --out ..\..\..\data\benchmarks\smart_sort_450\heldout_450 --training-index ..\..\..\data\benchmarks\smart_sort_450\heldout_450\training_hash_index.csv
```

For a **fresh** download, the training index filters exact and dHash-near-duplicate candidates before selection. If you already downloaded without an index, the full 450-image benchmark's `read_manifest()` still rejects overlapping images after review. Use the existing `hash_training.py` to build an index of your true prepared training **and validation** folders (wherever those currently live). The benchmark requires this index.

### Why no immediate HTML accuracy report?

The image downloader does not run the MobileNetV2 model. Your existing benchmark deliberately requires a human-reviewed image label and item-level University of Iowa disposal decision. The unreviewed manifest is marked `pending` so it **cannot silently produce misleading accuracy**. After review and train/val overlap screening, run the existing `benchmark.py`, and it will generate the nine-class report with correct/incorrect percentages per class.

For **unit tests only** (no network/data/model required):

```powershell
python -m pytest -q .\test_rules.py .\test_download_public_450.py
```

These tests validate code and synthetic fixtures, **not** the quality of the real downloaded photos. No local real-image download was possible during ZIP creation because the execution environment cannot fetch external datasets. Therefore, actual availability, download size, and accepted class counts must be confirmed by running on your connected PC.

### Dataset licenses and redistribution

Original dataset images were assembled or scraped from several sources. You are responsible for checking each source's license and attribution before redistributing images. This ZIP includes only original source code and source references; it does not repackage photographs. The root `.gitignore` excludes local images under `ml/data/`; generated reports are kept separately under `ml/reports/`.


## November 26 fix: Hugging Face stream gets stuck at “Resolving data files: 19762/19762”

Old behavior: the streaming `datasets.load_dataset` loader had to open large numbers
of individual JPG files to populate a 1,000-sample shuffle buffer, making the
program seem frozen. Seeing `KeyboardInterrupt` means Ctrl+C stopped that work;
it does not indicate that the classifier failed.

Updated behavior: `download_public_450.py` calls the official Dataset Viewer
`/rows` endpoint for 100 rows of metadata at a time. It retrieves the JPG only
when the row's mapped material class still needs more images. It never downloads
the entire 19,762-file Garbage V2 dataset just to take 150 examples.

Replace only `download_public_450.py` and its regression test. Run it again
from the same suite folder and same `heldout_450` directory. Previously accepted
images are recorded in `public_sources.csv` and are resumed without overwrites.
No need to delete `.cache`, your prior images, or your model checkpoint.

```powershell
cd "C:\Users\hayde\Documents\GitHub\smartSortSd\ml\tests\benchmarks\smart_sort_450"
python -m pytest -q .\test_download_public_450.py
python .\download_public_450.py --out ..\..\..\data\benchmarks\smart_sort_450\heldout_450 --per-class 50
```

If HTTP 429 or 403 occurs, Hugging Face may be rate-limiting anonymous image
requests. Optionally set a token for that terminal using `$env:HF_TOKEN =
"YOUR_TOKEN"` (do not print/share it). The downloader also uses unauthenticated
public GitHub endpoints for the TrashBox image list.

**Important:** The code and network request structure were tested using mocked
responses. Real Hugging Face/GitHub downloads cannot run from this build
container; public dataset availability and final 450-image counts are not
claimed as verified. As before, downloaded data is candidate data pending
human label review and cross-source duplicate checks.
