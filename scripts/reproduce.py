"""Rebuild all development results. This script never evaluates the 2017 test data.

    python scripts/reproduce.py                    everything (tuning, experiments, figures)
    python scripts/reproduce.py --quick            skip the hyperparameter search, reuse best_params.json
    python scripts/reproduce.py --only-reference   only the similar-bookings file that the app needs
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

STEPS = ["src.splitting", "src.audit", "src.eda", "src.tuning", "src.select_model", "experiments.knn_verification",
         "experiments.exp3_tuning", "experiments.exp4_threshold", "experiments.interpretation",
         "experiments.exp5_robustness", "experiments.exp1_scaling", "experiments.exp2_features"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--only-reference", action="store_true")
    options = parser.parse_args()
    if not options.only_reference:
        for step in STEPS:
            if options.quick and step == "src.tuning":
                continue
            start = time.perf_counter()
            print(f"--- {step}", flush=True)
            subprocess.run([sys.executable, "-m", step], cwd=ROOT, check=True)
            print(f"    finished in {time.perf_counter() - start:.0f} s", flush=True)
    from src.freeze import build_training_reference
    build_training_reference()
    print("artifacts/training_reference.joblib is ready. The final test was not touched.")
