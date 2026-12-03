"""Shared session state for the EDC app.

Why not just give widgets a `key` and read them back?  Streamlit deletes a widget's
session_state entry when that widget is not rendered on a run - i.e. as soon as you
switch pages. So the app keeps ONE canonical, non-widget copy of every value
(`st.session_state.inputs`, `.opt`, `.rec`) and widgets only mirror it:

  * widgets are created with `value=<canonical>` and a key that includes a version number
  * every widget's on_change writes its value back into the canonical dict
  * loading new values (optimizer -> Page 1, Reset) overwrites the canonical dict and bumps
    the version, which creates fresh widgets that show the new values
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

import ml_engine as ml

ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"

ABOUT_PAGE = "about.py"
PREDICT_PAGE = "predict.py"
RECOMMEND_PAGE = "recommend.py"


@st.cache_resource(show_spinner="Loading models...")
def engine() -> ml.EDCEngine:
    return ml.EDCEngine(ARTIFACT_DIR)


def bounds() -> dict[str, tuple[float, float]]:
    return engine().bounds


def default_inputs() -> dict:
    """Centre of the training design, with stage values snapped to a feasible layout."""
    b = bounds()
    d = {f: (lo + hi) / 2 for f, (lo, hi) in b.items()}
    d["Total Number of Stages"] = round(d["Total Number of Stages"])
    d["Solvent Feed Stage"] = round(d["Solvent Feed Stage"])
    d["Main Feed Stage"] = round((d["Solvent Feed Stage"] + d["Total Number of Stages"]) / 2)
    return {f: (int(v) if f in ml.INTEGER_FEATURES else float(v)) for f, v in d.items()}


def init() -> None:
    ss = st.session_state
    ss.setdefault("inputs", default_inputs())      # Page 1 canonical inputs
    ss.setdefault("inputs_ver", 0)                 # bump to rebuild Page 1 widgets
    ss.setdefault("inputs_source", None)           # None | "optimizer"
    ss.setdefault("opt", {                         # Page 2 canonical controls
        "Total Number of Stages": default_inputs()["Total Number of Stages"],
        "Feed Composition": round(default_inputs()["Feed Composition"], 3),
        "purity_priority": 0.5,
        "min_recovery": 0.95,
        "max_solvent_loss": 0.01,
        "thorough": False,
    })
    ss.setdefault("rec", None)                     # last recommend_inputs() result
    ss.setdefault("rec_request", None)             # controls that produced `rec`


def sync(store: str, field: str, widget_key: str):
    """on_change callback: copy a widget value into a canonical dict."""
    def _cb():
        st.session_state[store][field] = st.session_state[widget_key]
    return _cb


def load_into_predictor(values: dict, source: str | None) -> None:
    st.session_state.inputs = {f: (int(round(values[f])) if f in ml.INTEGER_FEATURES
                                   else float(values[f])) for f in ml.FEATURES}
    st.session_state.inputs_source = source
    st.session_state.inputs_ver += 1
