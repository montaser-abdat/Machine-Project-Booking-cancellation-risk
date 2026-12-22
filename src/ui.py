"""Shared pieces of the Streamlit interface. No statistics are written here by hand."""
import json

import pandas as pd
import streamlit as st

from src import config
from src.freeze import FINAL_LOCK
from src.prediction import ArtifactError, load_bundle

CSS = """
<style>
.block-container {max-width: 1120px; padding-top: 2.6rem; padding-bottom: 4rem;}
[data-testid="stTable"] {overflow-x: auto;}
[data-testid="stTable"] table {font-size: .86rem; font-variant-numeric: tabular-nums;}
[data-testid="stTable"] th {font-weight: 600; white-space: normal; vertical-align: bottom;}
[data-testid="stTable"] td, [data-testid="stTable"] th {padding: .42rem .5rem;}
.stButton button[kind="primary"] {background: #1f5e63; border-color: #1f5e63;}
.stButton button[kind="primary"]:hover {background: #184b4f; border-color: #184b4f;}
.stButton button[kind="tertiary"] {color: #1f5e63; text-decoration: underline; text-underline-offset: 3px;}
[data-testid="stImage"] img {background: #fff; border: 1px solid #d9d4c8; padding: 10px; border-radius: 4px;}
.verdict {border-radius: 4px; padding: 1.1rem 1.3rem; margin-bottom: 1rem; border: 1px solid;}
.verdict h3 {margin: 0 0 .3rem 0; padding: 0; font-size: 1.35rem;}
.verdict p {margin: 0;}
.verdict.review {background: #f8ebe8; border-color: #cf9a92; color: #6e2820;}
.verdict.watch {background: #fbf3e0; border-color: #d9bd80; color: #63460b;}
.verdict.clear {background: #e9f3ec; border-color: #9dc3a9; color: #1f5232;}
.scale {margin: 2.2rem 0 1.9rem 0; position: relative; height: 26px; display: flex; gap: 2px;}
.scale .seg {height: 100%;}
.scale .mark {position: absolute; top: -7px; bottom: -7px; width: 3px; background: #1d2b36; transform: translateX(-50%);}
.scale .label {position: absolute; font-size: .8rem; white-space: nowrap; transform: translateX(-50%);}
.scale .above {top: -30px; font-weight: 650;}
.scale .below {bottom: -28px; color: #5c6b76;}
.scale .tick {position: absolute; top: 0; bottom: -7px; width: 0; border-left: 2px dashed #6e2820;}
</style>
"""


def result(name: str) -> pd.DataFrame:
    """Read one saved result table. A missing file is reported, never replaced by sample data."""
    path = config.RESULTS / name
    if not path.exists():
        st.error(f"The result file `{name}` is missing. Run `python scripts/reproduce.py` to create it.")
        st.stop()
    return pd.read_csv(path)


def result_json(name: str) -> dict:
    path = config.RESULTS / name
    if not path.exists():
        st.error(f"The result file `{name}` is missing. Run `python scripts/reproduce.py` to create it.")
        st.stop()
    return json.loads(path.read_text())


def figure(name: str, caption: str):
    path = config.FIGURES / f"{name}.png"
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.error(f"The figure `{name}.png` is missing. Run `python scripts/reproduce.py` to create it.")


@st.cache_resource(show_spinner="Loading the saved model...")
def bundle():
    return load_bundle()


def bundle_or_stop():
    try:
        return bundle()
    except ArtifactError as error:
        st.error(str(error))
        st.stop()


def final_test_done() -> bool:
    return FINAL_LOCK.exists() and json.loads(FINAL_LOCK.read_text()).get("status") == "completed"


def percent(value: float) -> str:
    return f"{value:.0%}"


def table(frame: pd.DataFrame, formats: dict | None = None):
    """Read-only table: numbers formatted, None shown as 'not available'."""
    shown = frame.copy()
    for column, pattern in (formats or {}).items():
        if column not in shown:
            continue
        shown[column] = [("not available" if pd.isna(v) else pattern.format(v)) for v in shown[column]]
    st.table(shown, hide_index=True, border="horizontal")
