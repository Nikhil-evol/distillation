"""Page 0 - About the project, the separation problem, the dataset and the team."""
from pathlib import Path

import pandas as pd
import streamlit as st

import ml_engine as ml
import state

eng = state.engine()
meta = eng.meta
b = eng.bounds
rep = meta["cleaning_report"]

st.title("Extractive Distillation Column: ML Surrogate & Optimizer")

st.markdown(
    """
<div style="padding:1rem 1.25rem;border-radius:0.6rem;border:1px solid rgba(128,128,128,0.35);
            margin-bottom:1rem">
<div style="font-size:0.85rem;opacity:0.75;text-transform:uppercase;letter-spacing:0.06em">
Group project</div>
<div style="font-size:1.15rem;color:#66FF00;font-weight:600;margin:0.25rem 0 0.5rem 0">
Nikhil Kumar &nbsp;·&nbsp; Divyansh Agarwal &nbsp;·&nbsp; Himanshu Kumar</div>
<div style="font-size:0.95rem;">Under the mentorship of
<b style="font-size:1.15rem;color: #FF0000">Professor Mohammad Siraj Alam</b></div>
</div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------------------
st.header("1. The problem: an azeotropic mixture")
c1, c2 = st.columns([3, 2])
with c1:
    st.markdown(
        """
Ethanol and water form a **minimum-boiling azeotrope**: at atmospheric pressure, a mixture of
about **95.6 wt% ethanol (≈89 mol%)** boils at about **78.2 °C**. That is lower than either pure
component, and the vapour has the same composition as the liquid. Ordinary distillation can
therefore approach the azeotrope but can never cross it. A conventional column cannot produce
ethanol purer than about 95.6 wt%.

The feed in this project is ethanol-rich, with **{lo:.1%} to {hi:.1%} ethanol by mass**, which is
just below the azeotrope. Getting fuel-grade or anhydrous ethanol from it needs a different
separation technique.
""".format(lo=b["Feed Composition"][0], hi=b["Feed Composition"][1])
    )
with c2:
    st.info(
        "**Why it matters:** anhydrous ethanol (≥ 99.5 wt%) is required for fuel blending, "
        "pharmaceuticals and many solvents. Breaking the azeotrope is one of the most "
        "energy-intensive steps in bioethanol production."
    )

st.header("2. The solution: extractive distillation")
st.markdown(
    """
In an **extractive distillation column (EDC)**, a high-boiling **solvent (entrainer)** is fed
near the top of the column, **above the main feed**. As it flows down, it interacts more strongly
with water than with ethanol. This changes the relative volatility and "breaks" the azeotrope:

* **Distillate (top):** high-purity ethanol.
* **Bottoms:** water plus the solvent. The solvent is normally recovered in a second column and
  recycled.
* The section between the solvent feed and the main feed is the **extractive section**. Below the
  main feed is the **stripping section**.

The trade-off this app explores: more reflux, more solvent or more stages raise ethanol purity,
but they also raise the **reboiler duty**, which is the column's main energy cost.

*The dataset does not name the solvent. Typical choices for ethanol-water are ethylene glycol or
glycerol, but the models here only use the solvent's flow, temperature and feed stage, not its
identity.*
"""
)

# ---------------------------------------------------------------------------------------
st.header("3. What this project does")
st.markdown(
    """
Running a rigorous Aspen simulation for every design question is slow. This project replaces
it with a **machine-learning surrogate** trained on thousands of Aspen runs. The surrogate answers
in milliseconds:

| Page | What it does |
|---|---|
| **Predict Column Outputs** | Enter all 10 column inputs and instantly get the 6 predicted outputs. |
| **Recommend & Verify Inputs** | Enter only the number of stages and the feed composition. An optimizer searches the other 8 inputs to **maximise distillate purity and minimise reboiler duty**, shows the trade-off (Pareto front), and plots how each input affects the result around the recommendation. One click sends the recommendation to the Predict page. |
"""
)

# ---------------------------------------------------------------------------------------
st.header("4. The dataset")
n_rows = rep["rows_in"]
k1, k2, k3, k4 = st.columns(4)
k1.metric("Aspen simulations", f"{n_rows:,}")
k2.metric("Input variables", len(ml.FEATURES))
k3.metric("Output variables", len(ml.TARGETS))
k4.metric("Rows used after cleaning", f"{rep['rows_out']:,}")

ci, co = st.columns(2)
with ci:
    st.subheader("Inputs (design & operating variables)")
    st.dataframe(pd.DataFrame({
        "Input": ml.FEATURES,
        "Unit": [ml.UNITS.get(f, "–") for f in ml.FEATURES],
        "Range in data": [f"{int(b[f][0])} – {int(b[f][1])}" if f in ml.INTEGER_FEATURES
                          else f"{b[f][0]:.3g} – {b[f][1]:.3g}" for f in ml.FEATURES],
    }), hide_index=True, use_container_width=True)
with co:
    st.subheader("Outputs (column performance)")
    cm = meta["chosen_models"]
    st.dataframe(pd.DataFrame({
        "Output": ml.TARGETS,
        "Unit": [ml.UNITS.get(t, "fraction") for t in ml.TARGETS],
        "Model used": [cm[t]["model"] for t in ml.TARGETS],
        "Test R²": [round(cm[t]["test_metrics"]["R2"], 3) for t in ml.TARGETS],
    }), hide_index=True, use_container_width=True)
    st.caption("R² measured on 15% of the simulations that were held out from training. "
               "Energy outputs are predicted very accurately (R² ≈ 0.98–0.99). Purities are "
               "harder (≈ 0.73–0.74), and solvent loss is the hardest (≈ 0.46).")

st.subheader("Data quality and cleaning")
miss = rep["target_missing"].get("Reboiler Duty", 0)
st.markdown(
    f"""
* All {n_rows:,} runs are marked *Converged*. Stage ordering (**solvent feed stage < main feed
  stage < total stages**) holds in every row.
* **{rep['dropped'].get('collapsed_purity_outliers', 0)} runs** reported a near-zero distillate
  purity under ordinary conditions. They were treated as simulation artefacts and removed.
* **{miss:,} runs** returned no energy results (reboiler duty, condenser duty, specific energy).
  They are still used to train the purity and solvent-loss models. Almost all of them have a
  distillate rate well above the ethanol entering in the feed, so the app flags that region as
  a **simulation-failure risk** and the optimizer avoids it.
* The solvent flow rate in the data always equals solvent-to-feed ratio × feed flow, so it is
  treated as derived rather than as an extra input.
"""
)

st.subheader("How the models were built")
st.markdown(
    """
For each output, four tree-ensemble models were compared: **LightGBM, XGBoost, Random Forest and
Gradient Boosting**. The data was split 70 / 15 / 15 into training, validation and test sets.
Each output keeps the fastest model that is within 0.005 R² of the best. Purities are modelled in
logit space so that values like 0.99 and 0.999 are kept apart. Physically meaningful ratios
(distillate cut, boil-up, section lengths) are computed from the 10 inputs to help the models.
"""
)

img = Path(__file__).resolve().parents[1] / "range_analysis" / "recommendation_range_map.png"
if img.exists():
    with st.expander("Where the optimizer is most reliable"):
        st.image(str(img), use_container_width=True)
        st.caption("Most trustworthy window: 28–34 stages with feed composition 0.91–0.95 "
                   "(orange boxes).")

st.divider()
st.caption("Group project by Nikhil Kumar, Divyansh Agarwal and Himanshu Kumar · "
           "Mentor: Professor Mohammad Siraj Alam")
