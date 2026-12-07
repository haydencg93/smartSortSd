# Smart Sort ML

This directory contains the installable Python package, command-line tools,
datasets, model artifacts, benchmark tests, and generated reports for Smart
Sort's ML workflow.

## Layout

- `src/smartsort_ml/` — application, data preparation, training, inference,
  evaluation, and report-export modules.
- `scripts/` — dataset utilities and hardware/desktop prototypes.
- `config/rules/` — location-specific disposal rules.
- `data/` — local datasets and downloaded benchmark images. This directory is
  intentionally ignored by Git; use the private Kaggle dataset or an approved
  private share for team access.
- `artifacts/models/` — checkpoints and their class/metric sidecars.
- `reports/` — training outputs, benchmark outputs, and future test reports.
- `tests/unit/`, `tests/integration/`, and `tests/benchmarks/` — existing tests
  grouped by scope, including offline tests for data ingestion, API contracts,
  and desktop prototype behavior.
- `cloud/` — Kaggle kernel generation, publishing, and upload assets.
- `archive/legacy/` — retained older implementations and report utilities that
  are not part of the current workflow.

## Install and run

From this directory, install the package and test dependencies:

```powershell
Set-Location 'C:\Users\hayde\Documents\GitHub\smartSortSd\ml'
python -m pip install -e ".[test]"
python -m pytest
```

Tests use synthetic images and mocked network, camera, and cloud boundaries;
they verify software behavior but do not establish camera compatibility,
real-world model accuracy, or successful live Kaggle execution.

Start the API in one PowerShell terminal:

```powershell
Set-Location 'C:\Users\hayde\Documents\GitHub\smartSortSd\ml'
python -m uvicorn smartsort_ml.app:app --host 127.0.0.1 --port 8000
```

In a second terminal, start the classic background-difference PC prototype
(requires a working camera):

```powershell
Set-Location 'C:\Users\hayde\Documents\GitHub\smartSortSd\ml'
python -m pip install -e ".[pc-prototype]"
python .\scripts\prototypes\pc_proto_ml.py
```

For the YOLO-based desktop prototype instead, install its optional dependency
extra and run the wrapper with a camera index or other supported source:

```powershell
Set-Location 'C:\Users\hayde\Documents\GitHub\smartSortSd\ml'
python -m pip install -e ".[pc-prototype-yolo]"
python .\scripts\prototypes\pc_proto_ml_yolo.py --source 0
```

The API must be running before either prototype can submit classifications.
Use `--help` with the YOLO wrapper to see its supported options.

To run the new desktop demo that mirrors the firmware's 480x320 screens and
feedback flow, install the same `pc-prototype` extra, start the API as above,
and launch this from another terminal. Click the standby screen to scan; press
`q` or Escape to exit.

```powershell
Set-Location 'C:\Users\hayde\Documents\GitHub\smartSortSd\ml'
python -m pip install -e ".[pc-prototype]"
python .\scripts\demos\pc_firmware_ui_demo.py
```

The PC demo uses a click in place of the firmware proximity sensor. Feedback
choices are shown and printed locally; this demo does not upload feedback to
the firmware database.

Download the prepared Kaggle dataset with `python scripts/data/download_kaggle_prepared.py`.
The default destination is `data/kaggle_prepared/`. Back up local ML datasets
without moving or deleting originals with
`python scripts/data/backup_ml_datasets.py --destination E:/SmartSortBackup`.

The strict 450-image benchmark lives in
`tests/benchmarks/smart_sort_450/`. Its downloaded images belong under
`data/benchmarks/smart_sort_450/heldout_450/`; generated evaluation reports
belong under `reports/benchmarks/smart_sort_450/`.

Training reports and test-evidence outputs are kept under `reports/training/`
and `reports/testing/`, respectively. The older test-report scripts depended
on a removed `ss_testing` package and are retained under `archive/legacy/`;
no replacement test or report-generation behavior was added here.

## Data and model provenance

Local training data and downloaded images may contain third-party material.
Check the source manifests and license terms before sharing or publishing them.
Keep model checkpoints with their matching `.classes.json` and `.metrics.json`
sidecars.
