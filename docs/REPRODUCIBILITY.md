# Reproducibility

## Environment used for the reported results
Python 3.13 on Linux (a cloud workspace with 2 CPU cores), with the exact versions in `requirements.txt`. The versions installed when the model was frozen are stored in
`artifacts/frozen_config.json`. Windows wheels exist for every pinned package, but **the project was not executed on the student's Windows computer by the AI assistant**.
Seed: 42 everywhere.

scikit-learn is pinned to 1.9.1 because 1.10 deprecates the parameter `C` of `LogisticRegression`.

## Commands (PowerShell, from the project folder)

| Goal | Command | Time here |
|---|---|---|
| Install | `py -3.13 -m venv .venv` then `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` | a few minutes |
| Add the dataset | `.\.venv\Scripts\python.exe scripts\setup_data.py --source "<folder>"` | seconds |
| Tests | `.\.venv\Scripts\python.exe -m pytest` | about 1 minute |
| Rebuild all development results | `.\.venv\Scripts\python.exe scripts\reproduce.py` | about 1 hour |
| Same without the grid search | `.\.venv\Scripts\python.exe scripts\reproduce.py --quick` | about 45 minutes |
| One experiment | `.\.venv\Scripts\python.exe -m experiments.exp1_scaling` | 1-15 minutes |
| Start the app | `.\.venv\Scripts\python.exe -m streamlit run app.py` | seconds |

`scripts/reproduce.py` never touches the 2017 data. It overwrites the files in `reports/results/` and appends to `reports/experiment_log.csv`. Use `git restore reports` to
return to the submitted results.

## The final test
`python -m src.final_evaluation --confirm-one-time-evaluation` runs once. It writes `reports/results/final_test/EVALUATION_LOCK.json` before reading any 2017 row and
refuses to run while that file exists. Do not delete the lock. To check the submitted numbers without evaluating again, recompute them from the saved predictions:
`python -m pytest tests/test_results_consistency.py`.

## What can differ on another computer
- Running times.
- The last decimals of model scores. The threshold lies halfway between two scores, so decisions should not change because of rounding.
- We do not claim bit-for-bit identical files on different machines.
