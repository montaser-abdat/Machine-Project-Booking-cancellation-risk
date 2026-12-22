"""Copy the Hotel Booking Demand CSV into data/raw and verify its fingerprint."""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import config                                   # noqa: E402
from src.data_loading import file_sha256                 # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="folder or CSV file you downloaded")
    source = parser.parse_args().source
    source = source / config.RAW_FILE_NAME if source.is_dir() else source
    if file_sha256(source) != config.RAW_SHA256:
        sys.exit("This file is not the version used in the project (SHA-256 differs).")
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, config.RAW_DIR / config.RAW_FILE_NAME)
    print("Dataset copied to data/raw and verified.")
