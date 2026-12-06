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
  grouped by scope. Test behavior was not expanded as part of this reorganization.
- `cloud/` — Kaggle kernel generation, publishing, and upload assets.
- `archive/legacy/` — retained older implementations and report utilities that
  are not part of the current workflow.

## Install and run

From this directory, install the package and its current test dependencies:

```powershell
python -m pip install -e ".[test]"
python -m pytest
```

Full test collection requires the project dependencies to be installed; the
current environment is missing PyTorch. There is also a pre-existing test
collection failure: `tests/unit/test_prune_legacy_prepared_bundle.py` imports a
module that is not present in this checkout. Neither issue was repaired as
part of this organization-only change.

Run the API from this directory:

```powershell
python -m uvicorn smartsort_ml.app:app --host 127.0.0.1 --port 8000
```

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
