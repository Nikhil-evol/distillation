"""
ml_engine.py - Training + inference engine for an Extractive Distillation Column (EDC)
surrogate model built on the Aspen dataset `aspen_edc_14000_dataset.xlsx`.

Public API (all work on a lazily loaded, cached engine)
-------------------------------------------------------
    train(data_path, artifact_dir)                    -> metrics dict
    predict_outputs(input_dict)                       -> {output: value}
    recommend_inputs(total_stages, feed_composition, ...) -> recommendation dict
    get_neighborhood_sensitivity(base_inputs, param_name, num_points=25) -> curves dict

CLI
---
    python ml_engine.py train --data aspen_edc_14000_dataset.xlsx --out artifacts
    python ml_engine.py demo  --out artifacts

Inputs/outputs use friendly names (the ones the UI shows); dataset columns are mapped
in COLUMN_MAP so the rest of the code never touches raw Aspen column names.
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

log = logging.getLogger("edc.ml_engine")

# --------------------------------------------------------------------------------------
# 1. Schema
# --------------------------------------------------------------------------------------
# friendly name -> dataset column
INPUT_COLUMNS: dict[str, str] = {
    "Total Number of Stages": "Total_Stages",
    "Main Feed Stage": "Main_Feed_Stage",
    "Solvent Feed Stage": "Solvent_Feed_Stage",
    "Solvent-to-Feed Ratio": "Solvent_To_Feed_Ratio",
    "Reflux Ratio": "Reflux_Ratio",
    "Distillate Rate": "Distillate_Rate_kghr",
    "Solvent Feed Temperature": "Solvent_Feed_Temp_C",
    "Operating Pressure": "Operating_Pressure_bar",
    "Feed Composition": "Feed_Ethanol_MassFrac",
    "Feed Flow Rate": "Feed_Flow_Rate_kghr",
}
OUTPUT_COLUMNS: dict[str, str] = {
    "Distillate Purity": "Distillate_Purity",
    "Bottoms Purity": "Bottoms_Purity",
    "Solvent Loss": "Solvent_Loss_kghr",
    "Reboiler Duty": "Reboiler_Duty",
    "Condenser Duty": "Condenser_Duty",
    "Specific Energy Consumption": "Specific_Energy_Consumption",
}
UNITS = {
    "Distillate Rate": "kg/h", "Feed Flow Rate": "kg/h", "Solvent Feed Temperature": "°C",
    "Operating Pressure": "bar", "Feed Composition": "ethanol mass frac",
    "Solvent Loss": "kg/h", "Reboiler Duty": "dataset units", "Condenser Duty": "dataset units",
    "Specific Energy Consumption": "dataset units",
}
FEATURES = list(INPUT_COLUMNS)            # fixed feature order used everywhere
TARGETS = list(OUTPUT_COLUMNS)
INTEGER_FEATURES = {"Total Number of Stages", "Main Feed Stage", "Solvent Feed Stage"}
FIXED_BY_USER = ("Total Number of Stages", "Feed Composition")
OPTIMIZED = [f for f in FEATURES if f not in FIXED_BY_USER]   # the 8 searched inputs

# Target transforms: trees fit the transformed target, metrics are in original units.
#   purities live in [0, 1] and pile up near 1 -> logit spreads 0.99 / 0.999 / 0.9999 apart
#   solvent loss is >87% ~0 with a long tail     -> log1p
TARGET_TRANSFORM = {
    "Distillate Purity": "logit", "Bottoms Purity": "logit", "Solvent Loss": "log1p",
}
_EPS = 1e-6

SEED = 42


def _fwd(name: str, y: np.ndarray) -> np.ndarray:
    t = TARGET_TRANSFORM.get(name)
    if t == "logit":
        y = np.clip(y, _EPS, 1 - _EPS)
        return np.log(y / (1 - y))
    if t == "log1p":
        return np.log1p(np.clip(y, 0, None))
    return y


def _inv(name: str, z: np.ndarray) -> np.ndarray:
    t = TARGET_TRANSFORM.get(name)
    if t == "logit":
        return 1.0 / (1.0 + np.exp(-z))
    if t == "log1p":
        return np.clip(np.expm1(z), 0, None)
    return z


def add_derived_features(X: pd.DataFrame) -> pd.DataFrame:
    """Physically meaningful ratios computed ONLY from the 10 inputs (no leakage).
    The key one is the distillate 'cut' D / (F * x_EtOH): above ~1 the column must push
    water/solvent overhead, which is what drives purity loss in this dataset."""
    X = X.copy()
    F, xF = X["Feed Flow Rate"], X["Feed Composition"]
    X["D_over_F"] = X["Distillate Rate"] / F
    X["Distillate Cut"] = X["Distillate Rate"] / (F * xF)
    X["Solvent Flow"] = X["Solvent-to-Feed Ratio"] * F
    X["Boilup Proxy"] = (X["Reflux Ratio"] + 1) * X["Distillate Rate"]
    X["Stripping Stages"] = X["Total Number of Stages"] - X["Main Feed Stage"]
    X["Extractive Stages"] = X["Main Feed Stage"] - X["Solvent Feed Stage"]
    return X


# --------------------------------------------------------------------------------------
# 2. Cleaning
# --------------------------------------------------------------------------------------
@dataclass
class CleaningReport:
    rows_in: int = 0
    rows_out: int = 0
    dropped: dict[str, int] = field(default_factory=dict)
    target_missing: dict[str, int] = field(default_factory=dict)
    stage_checks: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def load_dataset(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_excel(path) if path.suffix.lower() in {".xlsx", ".xls"} else pd.read_csv(path)
    missing = [c for c in [*INPUT_COLUMNS.values(), *OUTPUT_COLUMNS.values()] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    return df


def clean_dataset(raw: pd.DataFrame, min_distillate_purity: float = 0.5
                  ) -> tuple[pd.DataFrame, CleaningReport]:
    """Returns a frame with friendly column names (10 inputs + 6 outputs).

    Inputs must be complete; outputs may be NaN (each target model trains on the rows
    where *that* target exists, so 1.4k rows with missing energy data still teach the
    purity/solvent-loss models)."""
    rep = CleaningReport(rows_in=len(raw))
    df = raw.copy()

    if "Status" in df.columns:
        bad = ~df["Status"].astype(str).str.strip().str.lower().eq("converged")
        rep.dropped["non_converged_status"] = int(bad.sum())
        df = df[~bad]

    cols = {**{v: k for k, v in INPUT_COLUMNS.items()}, **{v: k for k, v in OUTPUT_COLUMNS.items()}}
    df = df[list(cols)].rename(columns=cols)

    # non-numeric -> NaN, +-inf -> NaN
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)

    bad_in = df[FEATURES].isna().any(axis=1)
    rep.dropped["missing_or_nonnumeric_input"] = int(bad_in.sum())
    df = df[~bad_in]

    df = df.drop_duplicates()
    rep.dropped["duplicates"] = rep.rows_in - rep.dropped["non_converged_status"] - \
        rep.dropped["missing_or_nonnumeric_input"] - len(df)

    # Stage ordering. Checked BEFORE dropping so the report says what the data supports.
    N, MF, SF = df["Total Number of Stages"], df["Main Feed Stage"], df["Solvent Feed Stage"]
    rep.stage_checks = {
        "solvent_stage_lt_main_feed_stage": float((SF < MF).mean()),
        "main_feed_stage_le_total_stages": float((MF <= N).mean()),
        "main_feed_stage_lt_total_stages": float((MF < N).mean()),
        "solvent_stage_ge_1": float((SF >= 1).mean()),
    }
    if rep.stage_checks["solvent_stage_lt_main_feed_stage"] < 0.5:
        rep.notes.append("WARNING: data mostly has solvent stage >= main feed stage; "
                         "the configured constraint direction may be wrong.")
    stage_ok = (SF >= 1) & (SF < MF) & (MF <= N)
    # integer stages
    stage_ok &= np.isclose(N, N.round()) & np.isclose(MF, MF.round()) & np.isclose(SF, SF.round())
    rep.dropped["stage_constraint_violation"] = int((~stage_ok).sum())
    df = df[stage_ok]

    # Physical range checks on outputs: out-of-range values become NaN (not row drops)
    for t in ("Distillate Purity", "Bottoms Purity"):
        bad = (df[t] < 0) | (df[t] > 1)
        df.loc[bad, t] = np.nan
    for t in ("Solvent Loss", "Reboiler Duty", "Condenser Duty", "Specific Energy Consumption"):
        df.loc[df[t] < 0, t] = np.nan

    # Collapsed-column outliers: a handful of runs report distillate purity ~1e-8..0.35
    # at otherwise ordinary conditions; they are Aspen artefacts, not physics.
    collapsed = df["Distillate Purity"] < min_distillate_purity
    rep.dropped["collapsed_purity_outliers"] = int(collapsed.sum())
    df = df[~collapsed]

    rep.target_missing = {t: int(df[t].isna().sum()) for t in TARGETS}
    rep.rows_out = len(df)
    return df.reset_index(drop=True), rep


def log_dataset_stats(df: pd.DataFrame, rep: CleaningReport) -> None:
    log.info("Rows in: %d  rows out: %d", rep.rows_in, rep.rows_out)
    log.info("Dropped: %s", rep.dropped)
    log.info("Stage checks (fraction of rows satisfying): %s", rep.stage_checks)
    log.info("Missing target values (trained per-target on available rows): %s", rep.target_missing)
    for n in rep.notes:
        log.warning(n)
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        log.info("\n%s", df.describe().T[["mean", "std", "min", "max"]].to_string())


# --------------------------------------------------------------------------------------
# 3. Models
# --------------------------------------------------------------------------------------
def _candidate_models() -> dict[str, Any]:
    """Model families compared per target. Imported lazily so inference does not need
    every library installed - only the families that actually won."""
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

    models: dict[str, Any] = {}
    try:
        import lightgbm as lgb
        models["LightGBM"] = lambda: lgb.LGBMRegressor(
            n_estimators=1500, learning_rate=0.03, num_leaves=63, min_child_samples=10,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED, verbose=-1)
    except ImportError:
        log.warning("lightgbm not installed - skipping")
    try:
        import xgboost as xgb
        models["XGBoost"] = lambda: xgb.XGBRegressor(
            n_estimators=1500, learning_rate=0.03, max_depth=8, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=2, tree_method="hist", random_state=SEED,
            n_jobs=-1)
    except ImportError:
        log.warning("xgboost not installed - skipping")
    models["RandomForest"] = lambda: RandomForestRegressor(
        n_estimators=300, min_samples_leaf=2, max_features=0.6, n_jobs=-1, random_state=SEED)
    models["GradientBoosting"] = lambda: HistGradientBoostingRegressor(
        max_iter=1500, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=10,
        l2_regularization=1e-3, random_state=SEED)
    return models


SPEED_PREFERENCE = ["LightGBM", "XGBoost", "GradientBoosting", "RandomForest"]


def _metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    return {"R2": float(r2_score(y, p)), "MAE": float(mean_absolute_error(y, p)),
            "RMSE": float(np.sqrt(mean_squared_error(y, p)))}


def train(data_path: str | Path, artifact_dir: str | Path = "artifacts",
          test_size: float = 0.15, val_size: float = 0.15,
          r2_tolerance: float = 0.005) -> dict:
    """Clean -> split (train/val/test) -> for each target compare families on VAL,
    report all families on TEST, refit winner on train+val, save artifacts.

    Winner = the FASTEST/SMALLEST family (order in SPEED_PREFERENCE) whose val R2 is within
    `r2_tolerance` of the best: a 40 MB random forest that beats LightGBM by 0.002 R2 is
    not worth the load time and optimizer latency in a web app."""
    from sklearn.model_selection import train_test_split

    t0 = time.time()
    artifact_dir = Path(artifact_dir)
    (artifact_dir / "models").mkdir(parents=True, exist_ok=True)

    df, rep = clean_dataset(load_dataset(data_path))
    log_dataset_stats(df, rep)

    # Single split shared by all targets so the comparison is apples to apples.
    idx = np.arange(len(df))
    tr_val, te = train_test_split(idx, test_size=test_size, random_state=SEED)
    tr, va = train_test_split(tr_val, test_size=val_size / (1 - test_size), random_state=SEED)
    X = add_derived_features(df[FEATURES])
    model_features = list(X.columns)

    families = _candidate_models()
    comparison: dict[str, dict] = {}
    chosen: dict[str, dict] = {}

    for target in TARGETS:
        y = df[target].to_numpy()
        ok = ~np.isnan(y)
        itr, iva, ite = tr[ok[tr]], va[ok[va]], te[ok[te]]
        comparison[target] = {}
        for name, make in families.items():
            m = make()
            m.fit(X.iloc[itr], _fwd(target, y[itr]))
            pv = _inv(target, m.predict(X.iloc[iva]))
            pt = _inv(target, m.predict(X.iloc[ite]))
            val_r2 = _metrics(y[iva], pv)["R2"]
            comparison[target][name] = {"val_R2": val_r2, "test": _metrics(y[ite], pt)}
            log.info("%-28s %-16s val R2=%.4f  test R2=%.4f MAE=%.4g RMSE=%.4g",
                     target, name, val_r2, *comparison[target][name]["test"].values())
        best_val = max(v["val_R2"] for v in comparison[target].values())
        best_name = next(n for n in SPEED_PREFERENCE if n in comparison[target]
                         and comparison[target][n]["val_R2"] >= best_val - r2_tolerance)
        # refit winner on train+val
        final = families[best_name]()
        itv = np.concatenate([itr, iva])
        final.fit(X.iloc[itv], _fwd(target, y[itv]))
        fname = f"models/{target.replace(' ', '_').lower()}.joblib"
        joblib.dump(final, artifact_dir / fname, compress=3)
        chosen[target] = {"model": best_name, "file": fname,
                          "transform": TARGET_TRANSFORM.get(target, "none"),
                          "n_train_rows": int(len(itv)),
                          "test_metrics": comparison[target][best_name]["test"]}

    # Reliability model: 1.4k rows (all "Converged") came back with NO energy results.
    # They cluster at distillate cut > ~1.1. We learn P(energy results missing) and the
    # optimizer treats high-probability regions as unreliable / off-limits.
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    flag = df["Reboiler Duty"].isna().to_numpy().astype(int)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=SEED)
    clf.fit(X.iloc[np.concatenate([tr, va])], flag[np.concatenate([tr, va])])
    auc = float(roc_auc_score(flag[te], clf.predict_proba(X.iloc[te])[:, 1]))
    joblib.dump(clf, artifact_dir / "models/reliability.joblib", compress=3)
    log.info("Reliability classifier (energy-missing) test AUC=%.4f", auc)

    meta = {
        "created_unix": time.time(),
        "data_file": Path(data_path).name,
        "feature_order": FEATURES,
        "model_feature_order": model_features,
        "targets": TARGETS,
        "column_map": {"inputs": INPUT_COLUMNS, "outputs": OUTPUT_COLUMNS},
        "units": UNITS,
        "integer_features": sorted(INTEGER_FEATURES),
        "bounds": _learn_bounds(df),
        "stage_rules": _learn_stage_rules(df, rep),
        "output_ranges": {t: [float(df[t].quantile(0.01)), float(df[t].quantile(0.99))]
                          for t in TARGETS},
        "chosen_models": chosen,
        "selection_rule": f"fastest of {SPEED_PREFERENCE} within {r2_tolerance} val R2 of best",
        "model_comparison": comparison,
        "reliability_model": {"file": "models/reliability.joblib", "test_AUC": auc,
                              "meaning": "P(Aspen returned no energy results)"},
        "cleaning_report": rep.__dict__,
        "split": {"train": int(len(tr)), "val": int(len(va)), "test": int(len(te)), "seed": SEED},
        "train_seconds": round(time.time() - t0, 1),
    }
    with open(artifact_dir / "metadata.json", "w") as fh:
        json.dump(meta, fh, indent=2, default=float)
    log.info("Saved artifacts to %s in %.1fs", artifact_dir, time.time() - t0)
    _ENGINE_CACHE.pop(str(artifact_dir.resolve()), None)
    return meta


def _learn_bounds(df: pd.DataFrame) -> dict[str, list[float]]:
    """Box bounds = range spanned by the Aspen design (the model is only trusted inside it)."""
    return {f: [float(df[f].min()), float(df[f].max())] for f in FEATURES}


def _learn_stage_rules(df: pd.DataFrame, rep: CleaningReport) -> dict:
    N, MF, SF = df["Total Number of Stages"], df["Main Feed Stage"], df["Solvent Feed Stage"]
    return {
        "direction": "Solvent Feed Stage < Main Feed Stage <= Total Number of Stages "
                     "(stages counted from the top; solvent enters above the main feed)",
        "observed_fraction_satisfying": rep.stage_checks,
        "min_main_minus_solvent": int((MF - SF).min()),   # extractive-section size
        "min_total_minus_main": int((N - MF).min()),      # stripping-section size
    }


# --------------------------------------------------------------------------------------
# 4. Inference engine
# --------------------------------------------------------------------------------------
class EDCEngine:
    def __init__(self, artifact_dir: str | Path = "artifacts"):
        self.dir = Path(artifact_dir)
        with open(self.dir / "metadata.json") as fh:
            self.meta = json.load(fh)
        self.models = {t: joblib.load(self.dir / c["file"])
                       for t, c in self.meta["chosen_models"].items()}
        self.reliability = joblib.load(self.dir / self.meta["reliability_model"]["file"])
        self.bounds = {k: tuple(v) for k, v in self.meta["bounds"].items()}
        self.rules = self.meta["stage_rules"]

    # ---- validation ----------------------------------------------------------------
    def _frame(self, rows: list[dict] | pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame(rows) if not isinstance(rows, pd.DataFrame) else rows.copy()
        missing = [f for f in FEATURES if f not in df.columns]
        if missing:
            raise ValueError(f"Missing inputs: {missing}")
        df = df[FEATURES].apply(pd.to_numeric, errors="coerce").astype(float)
        if not np.isfinite(df.to_numpy()).all():
            raise ValueError("All inputs must be finite numbers")
        return df

    def stage_valid(self, df: pd.DataFrame) -> np.ndarray:
        N, MF, SF = (df[c].to_numpy() for c in
                     ("Total Number of Stages", "Main Feed Stage", "Solvent Feed Stage"))
        return ((SF >= 1) & (MF - SF >= self.rules["min_main_minus_solvent"])
                & (N - MF >= self.rules["min_total_minus_main"]))

    def out_of_bounds(self, row: dict) -> list[str]:
        return [f for f in FEATURES
                if not (self.bounds[f][0] - 1e-9 <= row[f] <= self.bounds[f][1] + 1e-9)]

    # ---- prediction ----------------------------------------------------------------
    def predict_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        X = add_derived_features(df[FEATURES])[self.meta["model_feature_order"]]
        out = pd.DataFrame(index=df.index)
        for t in TARGETS:
            out[t] = _inv(t, self.models[t].predict(X))
        out["Reliability Risk"] = self.reliability.predict_proba(X)[:, 1]
        # ethanol recovery to distillate, derived from inputs + predicted purity
        out["Ethanol Recovery"] = (df["Distillate Rate"] * out["Distillate Purity"]
                                   / (df["Feed Flow Rate"] * df["Feed Composition"]))
        return out

    def predict_outputs(self, input_dict: dict) -> dict:
        df = self._frame([input_dict])
        pred = self.predict_frame(df).iloc[0]
        res = {t: float(pred[t]) for t in TARGETS}
        res["_diagnostics"] = {
            "ethanol_recovery": float(pred["Ethanol Recovery"]),
            "reliability_risk": float(pred["Reliability Risk"]),
            "stage_constraints_ok": bool(self.stage_valid(df)[0]),
            "out_of_training_bounds": self.out_of_bounds(df.iloc[0].to_dict()),
        }
        return res

    # ---- inverse optimisation --------------------------------------------------------
    def _sample(self, n: int, total_stages: int, feed_comp: float, fixed: dict,
                rng: np.random.Generator) -> pd.DataFrame:
        """Latin-hypercube style sampling of the free inputs, stage-feasible by construction."""
        r = self.rules
        cols: dict[str, np.ndarray] = {}
        for f in OPTIMIZED:
            if f in fixed:
                cols[f] = np.full(n, float(fixed[f]))
                continue
            lo, hi = self.bounds[f]
            u = (rng.permutation(n) + rng.random(n)) / n
            cols[f] = lo + u * (hi - lo)
        # integer, feasible stages: SF first, then MF in [SF+gap, N-gap2] ∩ bounds
        if "Solvent Feed Stage" not in fixed:
            lo, hi = self.bounds["Solvent Feed Stage"]
            cols["Solvent Feed Stage"] = rng.integers(int(lo), int(hi) + 1, n).astype(float)
        if "Main Feed Stage" not in fixed:
            mf_lo = np.maximum(cols["Solvent Feed Stage"] + r["min_main_minus_solvent"],
                               self.bounds["Main Feed Stage"][0])
            mf_hi = np.minimum(total_stages - r["min_total_minus_main"],
                               self.bounds["Main Feed Stage"][1])
            mf_hi = np.maximum(mf_hi, mf_lo)
            cols["Main Feed Stage"] = np.floor(mf_lo + rng.random(n) * (mf_hi - mf_lo + 1))
        df = pd.DataFrame(cols)
        df["Total Number of Stages"] = float(total_stages)
        df["Feed Composition"] = float(feed_comp)
        return df[FEATURES]

    def _perturb(self, base: pd.DataFrame, n_each: int, scale: float, total_stages: int,
                 fixed: dict, rng: np.random.Generator) -> pd.DataFrame:
        reps = base.loc[base.index.repeat(n_each)].reset_index(drop=True)
        for f in OPTIMIZED:
            if f in fixed:
                continue
            lo, hi = self.bounds[f]
            step = rng.normal(0, scale * (hi - lo), len(reps))
            if f in INTEGER_FEATURES:
                step = np.round(step * 3)
            reps[f] = np.clip(reps[f] + step, lo, hi)
        reps["Main Feed Stage"] = np.minimum(reps["Main Feed Stage"],
                                             total_stages - self.rules["min_total_minus_main"])
        return reps

    def _score(self, X: pd.DataFrame, P: pd.DataFrame, w_purity: float, w_duty: float,
               c: dict) -> pd.DataFrame:
        pr = self.meta["output_ranges"]["Distillate Purity"]
        dr = self.meta["output_ranges"]["Reboiler Duty"]
        S = P.copy()
        # normalised to [0,1] over the 1st-99th percentile of the training data
        S["purity_score"] = ((P["Distillate Purity"] - pr[0]) / (pr[1] - pr[0])).clip(0, 1.2)
        S["duty_score"] = ((dr[1] - P["Reboiler Duty"]) / (dr[1] - dr[0])).clip(-0.2, 1.2)
        S["objective"] = (w_purity * S["purity_score"] + w_duty * S["duty_score"]) / (w_purity + w_duty)
        viol = []
        S["feasible"] = self.stage_valid(X)
        checks = {
            "min_recovery": P["Ethanol Recovery"] >= c["min_recovery"],
            "max_solvent_loss": P["Solvent Loss"] <= c["max_solvent_loss"],
            "max_reliability_risk": P["Reliability Risk"] <= c["max_reliability_risk"],
            "min_purity": P["Distillate Purity"] >= c["min_purity"],
        }
        for k, ok in checks.items():
            S["feasible"] &= ok.to_numpy()
            viol.append(np.where(ok, "", k))
        S["violations"] = [",".join(v for v in vs if v) for vs in zip(*viol)]
        return S

    def recommend_inputs(self, total_stages: int, feed_composition: float, *,
                         w_purity: float = 0.5, w_duty: float = 0.5,
                         min_recovery: float = 0.95, max_solvent_loss: float = 0.01,
                         max_reliability_risk: float = 0.2, min_purity: float = 0.0,
                         fixed_inputs: dict | None = None, n_samples: int = 20000,
                         n_refine_rounds: int = 3, top_k: int = 10, seed: int = SEED) -> dict:
        """Global sample -> local refinement -> pick max normalised objective among feasible.

        objective = (w_p * purity_score + w_d * duty_score) / (w_p + w_d), where
            purity_score = (purity - p1) / (p99 - p1)       (higher purity -> higher)
            duty_score   = (Q99 - Q) / (Q99 - Q1)           (lower duty   -> higher)
        p1/p99, Q1/Q99 are training-data percentiles, stored in metadata.

        Constraints (all configurable): stage ordering; ethanol recovery >= min_recovery
        (otherwise the trivial answer is 'draw almost no distillate'); solvent loss cap;
        reliability risk cap (stay out of the region where Aspen gave no energy results).
        `fixed_inputs` pins any of the 8 free inputs (e.g. a plant's fixed Feed Flow Rate).
        """
        fixed = dict(fixed_inputs or {})
        bad = [k for k in fixed if k not in OPTIMIZED]
        if bad:
            raise ValueError(f"fixed_inputs can only contain {OPTIMIZED}; got {bad}")
        warnings = []
        for name, v in (("Total Number of Stages", total_stages), ("Feed Composition", feed_composition)):
            lo, hi = self.bounds[name]
            if not lo <= v <= hi:
                warnings.append(f"{name}={v} outside training range [{lo}, {hi}] - extrapolating")
        cons = dict(min_recovery=min_recovery, max_solvent_loss=max_solvent_loss,
                    max_reliability_risk=max_reliability_risk, min_purity=min_purity)
        rng = np.random.default_rng(seed)

        X = self._sample(n_samples, total_stages, feed_composition, fixed, rng)
        S = self._score(X, self.predict_frame(X), w_purity, w_duty, cons)
        scale = 0.05
        for _ in range(n_refine_rounds):
            elite_idx = S[S.feasible].nlargest(50, "objective").index
            if len(elite_idx) == 0:
                elite_idx = S.nlargest(50, "objective").index
            Xn = self._perturb(X.loc[elite_idx], 40, scale, total_stages, fixed, rng)
            Sn = self._score(Xn, self.predict_frame(Xn), w_purity, w_duty, cons)
            X = pd.concat([X, Xn], ignore_index=True)
            S = pd.concat([S, Sn], ignore_index=True)
            scale /= 2
        X[list(INTEGER_FEATURES)] = X[list(INTEGER_FEATURES)].round()
        X = X.drop_duplicates()
        S = S.loc[X.index]

        feas = S[S.feasible]
        if feas.empty:
            warnings.append("No candidate met every constraint; returning best infeasible "
                            "candidates - relax min_recovery / max_solvent_loss / risk.")
            feas = S
        ranked = feas.sort_values("objective", ascending=False)

        def pack(i) -> dict:
            row = X.loc[i]
            return {
                "inputs": {f: (int(row[f]) if f in INTEGER_FEATURES else float(row[f])) for f in FEATURES},
                "outputs": {t: float(S.at[i, t]) for t in TARGETS},
                "score_breakdown": {
                    "purity_score": float(S.at[i, "purity_score"]),
                    "duty_score": float(S.at[i, "duty_score"]),
                    "objective": float(S.at[i, "objective"]),
                    "ethanol_recovery": float(S.at[i, "Ethanol Recovery"]),
                    "reliability_risk": float(S.at[i, "Reliability Risk"]),
                    "violations": S.at[i, "violations"],
                },
            }

        best = ranked.index[0]
        # Pareto front (max purity, min duty) over feasible candidates
        pareto_idx = _pareto_front(feas["Distillate Purity"].to_numpy(),
                                   feas["Reboiler Duty"].to_numpy())
        pareto = feas.iloc[pareto_idx].sort_values("Reboiler Duty")
        # thin the front to <= top_k evenly spaced points for display
        if len(pareto) > top_k:
            pareto = pareto.iloc[np.linspace(0, len(pareto) - 1, top_k).round().astype(int)]
        rec = pack(best)
        return {
            "recommended_inputs": rec["inputs"],
            "predicted_outputs": rec["outputs"],
            "score_breakdown": rec["score_breakdown"],
            "alternatives": [pack(i) for i in ranked.index[1:top_k + 1]],
            "pareto_front": [pack(i) for i in pareto.index],
            "objective_definition": {
                "formula": "(w_purity*purity_score + w_duty*duty_score)/(w_purity+w_duty)",
                "w_purity": w_purity, "w_duty": w_duty,
                "purity_range_p1_p99": self.meta["output_ranges"]["Distillate Purity"],
                "duty_range_p1_p99": self.meta["output_ranges"]["Reboiler Duty"],
                "constraints": cons, "fixed_inputs": fixed,
            },
            "search_stats": {"evaluated": int(len(S)), "feasible": int(S.feasible.sum())},
            "warnings": warnings,
        }

    # ---- local sensitivity -------------------------------------------------------------
    def get_neighborhood_sensitivity(self, base_inputs: dict, param_name: str,
                                     num_points: int = 25, rel_width: float = 0.15) -> dict:
        """Sweep `param_name` over base ± rel_width * (training range), clipped to bounds,
        holding the other 9 inputs fixed. Integer stage parameters sweep integer values."""
        if param_name not in FEATURES:
            raise ValueError(f"param_name must be one of {FEATURES}")
        base = self._frame([base_inputs]).iloc[0]
        lo, hi = self.bounds[param_name]
        half = rel_width * (hi - lo)
        a, b = max(lo, base[param_name] - half), min(hi, base[param_name] + half)
        if param_name in INTEGER_FEATURES:
            grid = np.arange(np.floor(a), np.ceil(b) + 1)
        else:
            grid = np.unique(np.append(np.linspace(a, b, num_points), base[param_name]))
        X = pd.DataFrame([base.to_dict()] * len(grid))
        X[param_name] = grid
        P = self.predict_frame(X)
        valid = self.stage_valid(X)
        return {
            "param_name": param_name,
            "base_value": float(base[param_name]),
            "values": grid.tolist(),
            "Distillate Purity": P["Distillate Purity"].tolist(),
            "Reboiler Duty": P["Reboiler Duty"].tolist(),
            "Ethanol Recovery": P["Ethanol Recovery"].tolist(),
            "stage_valid": valid.tolist(),
            "base_prediction": {t: float(v) for t, v in
                                self.predict_frame(self._frame([base.to_dict()])).iloc[0][
                                    ["Distillate Purity", "Reboiler Duty"]].items()},
        }


def _pareto_front(purity: np.ndarray, duty: np.ndarray) -> np.ndarray:
    """Indices of non-dominated points for (maximise purity, minimise duty). O(n log n)."""
    order = np.lexsort((-purity, duty))          # duty asc, then purity desc
    front, best_p = [], -np.inf
    for i in order:
        if purity[i] > best_p:
            front.append(i)
            best_p = purity[i]
    return np.array(front, dtype=int)


# --------------------------------------------------------------------------------------
# 5. Module-level convenience API (cached engine -> fast repeated calls from a web app)
# --------------------------------------------------------------------------------------
DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
_ENGINE_CACHE: dict[str, EDCEngine] = {}


def get_engine(artifact_dir: str | Path = DEFAULT_ARTIFACT_DIR) -> EDCEngine:
    key = str(Path(artifact_dir).resolve())
    if key not in _ENGINE_CACHE:
        _ENGINE_CACHE[key] = EDCEngine(artifact_dir)
    return _ENGINE_CACHE[key]


def predict_outputs(input_dict: dict, artifact_dir: str | Path = DEFAULT_ARTIFACT_DIR) -> dict:
    return get_engine(artifact_dir).predict_outputs(input_dict)


def recommend_inputs(total_stages: int, feed_composition: float,
                     artifact_dir: str | Path = DEFAULT_ARTIFACT_DIR, **kwargs) -> dict:
    return get_engine(artifact_dir).recommend_inputs(total_stages, feed_composition, **kwargs)


def get_neighborhood_sensitivity(base_inputs: dict, param_name: str, num_points: int = 25,
                                 artifact_dir: str | Path = DEFAULT_ARTIFACT_DIR, **kwargs) -> dict:
    return get_engine(artifact_dir).get_neighborhood_sensitivity(
        base_inputs, param_name, num_points, **kwargs)


# --------------------------------------------------------------------------------------
# 6. CLI
# --------------------------------------------------------------------------------------
def _demo(artifact_dir: Path) -> None:
    t = time.time()
    rec = recommend_inputs(36, 0.915, artifact_dir=artifact_dir)
    print(f"\nrecommend_inputs(36, 0.915) in {time.time() - t:.2f}s")
    print(json.dumps({k: rec[k] for k in ("recommended_inputs", "predicted_outputs",
                                          "score_breakdown", "search_stats", "warnings")}, indent=2))
    print("Pareto front (purity, reboiler duty):")
    for p in rec["pareto_front"]:
        print(f"  {p['outputs']['Distillate Purity']:.5f}  {p['outputs']['Reboiler Duty']:.0f}")
    for param in ("Reflux Ratio", "Distillate Rate", "Main Feed Stage"):
        s = get_neighborhood_sensitivity(rec["recommended_inputs"], param, artifact_dir=artifact_dir)
        print(f"\nSensitivity: {param} (base {s['base_value']:.3f})")
        for v, p, q, ok in zip(s["values"], s["Distillate Purity"], s["Reboiler Duty"], s["stage_valid"]):
            mark = " <- base" if np.isclose(v, s["base_value"]) else ""
            print(f"  {v:9.3f}  purity={p:.5f}  duty={q:9.0f}{'' if ok else '  (stage-invalid)'}{mark}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "demo"])
    ap.add_argument("--data", default="aspen_edc_14000_dataset.xlsx")
    ap.add_argument("--out", default=str(DEFAULT_ARTIFACT_DIR))
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if a.cmd == "train":
        train(a.data, a.out)
    else:
        _demo(Path(a.out))
