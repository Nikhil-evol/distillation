"""Page 2 - inverse optimiser + local verification plots."""
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import ml_engine as ml
import state

ss = st.session_state
eng = state.engine()
b = state.bounds()
opt = ss.opt

st.title("Recommend & Verify Inputs")
st.caption("Give the column size and feed composition. The optimizer searches the other 8 "
           "inputs within the training ranges to maximise distillate purity and minimise "
           "reboiler duty.")

# ---- controls (mirrored into ss.opt so they survive page switches) -------------------
c1, c2, c3 = st.columns([1, 1, 2])
lo, hi = b["Total Number of Stages"]
c1.number_input("Total Number of Stages", int(lo), int(hi), int(opt["Total Number of Stages"]),
                step=1, key="opt_N", on_change=state.sync("opt", "Total Number of Stages", "opt_N"))
lo, hi = b["Feed Composition"]
c2.number_input("Feed Composition (ethanol mass frac)", float(lo), float(hi),
                float(opt["Feed Composition"]), step=0.001, format="%.4f", key="opt_xF",
                on_change=state.sync("opt", "Feed Composition", "opt_xF"))
c3.slider("Trade-off: energy saving ← → purity priority", 0.0, 1.0,
          float(opt["purity_priority"]), 0.05, key="opt_w",
          on_change=state.sync("opt", "purity_priority", "opt_w"),
          help="Weight on the purity score. 0.5 weights purity and reboiler-duty savings "
               "equally (both normalised to 0-1 over the training data).")

with st.expander("Constraints and search settings"):
    a1, a2, a3 = st.columns(3)
    a1.number_input("Minimum ethanol recovery", 0.5, 1.0, float(opt["min_recovery"]), 0.01,
                    key="opt_rec", on_change=state.sync("opt", "min_recovery", "opt_rec"),
                    help="Without this floor the optimizer would draw almost no distillate.")
    a2.number_input("Max solvent loss (kg/h)", 0.0, 10.0, float(opt["max_solvent_loss"]), 0.01,
                    key="opt_sl", on_change=state.sync("opt", "max_solvent_loss", "opt_sl"))
    a3.toggle("Thorough search (slower)", bool(opt["thorough"]), key="opt_th",
              on_change=state.sync("opt", "thorough", "opt_th"))


@st.cache_data(show_spinner=False, max_entries=32)
def run_recommendation(req_json: str) -> dict:
    r = json.loads(req_json)
    return state.engine().recommend_inputs(
        r["Total Number of Stages"], r["Feed Composition"],
        w_purity=r["purity_priority"], w_duty=1 - r["purity_priority"],
        min_recovery=r["min_recovery"], max_solvent_loss=r["max_solvent_loss"],
        n_samples=40000 if r["thorough"] else 12000)


if st.button("Recommend inputs", type="primary"):
    req = dict(opt)
    with st.spinner("Searching ~20,000 candidate operating points..."):
        ss.rec = run_recommendation(json.dumps(req, sort_keys=True))
    ss.rec_request = req

rec = ss.rec
if rec is None:
    st.info("Set the stages and feed composition, then click **Recommend inputs**.")
    st.stop()

if ss.rec_request != opt:
    st.warning("Settings changed since this recommendation was made. "
               "Click **Recommend inputs** to update it.")

for w in rec["warnings"]:
    st.warning(w)

# ---- result ---------------------------------------------------------------------------
ri, po, sb = rec["recommended_inputs"], rec["predicted_outputs"], rec["score_breakdown"]

st.button("➡️  Send Recommended Inputs to Page 1", type="primary", use_container_width=True,
          key="send_btn",
          on_click=lambda: state.load_into_predictor(ri, "optimizer"))
# switch after the callback has written the state
if st.session_state.get("send_btn"):
    st.switch_page(state.PREDICT_PAGE)

left, right = st.columns(2)
with left:
    st.subheader("Recommended inputs")
    df_in = pd.DataFrame({
        "Input": ml.FEATURES,
        "Value": [f"{ri[f]}" if f in ml.INTEGER_FEATURES else f"{ri[f]:.4g}" for f in ml.FEATURES],
        "Training range": [f"{b[f][0]:.4g} - {b[f][1]:.4g}" for f in ml.FEATURES],
        "Source": ["you" if f in ml.FIXED_BY_USER else "optimizer" for f in ml.FEATURES],
    })
    st.dataframe(df_in, hide_index=True, use_container_width=True)
    at_edge = [f for f in ml.OPTIMIZED
               if f not in ml.INTEGER_FEATURES
               and min(ri[f] - b[f][0], b[f][1] - ri[f]) < 0.02 * (b[f][1] - b[f][0])]
    if at_edge:
        st.caption("At the edge of the training range: " + ", ".join(at_edge)
                   + ". The true optimum may lie outside the simulated design.")
with right:
    st.subheader("Predicted outputs")
    st.dataframe(pd.DataFrame({"Output": ml.TARGETS,
                               "Predicted": [f"{po[t]:.5g}" for t in ml.TARGETS]}),
                 hide_index=True, use_container_width=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Objective", f"{sb['objective']:.3f}")
    m2.metric("Purity score", f"{sb['purity_score']:.3f}")
    m3.metric("Duty score", f"{sb['duty_score']:.3f}")
    st.caption(f"Objective = {opt['purity_priority']:.2f}·purity score + "
               f"{1 - opt['purity_priority']:.2f}·duty score. Ethanol recovery "
               f"{sb['ethanol_recovery']:.3f}. Searched {rec['search_stats']['evaluated']:,} "
               f"points, {rec['search_stats']['feasible']:,} met all constraints.")

# ---- Pareto front -----------------------------------------------------------------------
st.subheader("Trade-off: purity vs reboiler duty")
pf = rec["pareto_front"]
alts = rec["alternatives"]
fig = go.Figure()
fig.add_scatter(x=[a["outputs"]["Reboiler Duty"] for a in alts],
                y=[a["outputs"]["Distillate Purity"] for a in alts],
                mode="markers", name="Top alternatives", marker=dict(color="#9aa5b1", size=8))
fig.add_scatter(x=[p["outputs"]["Reboiler Duty"] for p in pf],
                y=[p["outputs"]["Distillate Purity"] for p in pf],
                mode="lines+markers", name="Pareto front", line=dict(color="#2f6fdf"))
fig.add_scatter(x=[po["Reboiler Duty"]], y=[po["Distillate Purity"]], mode="markers",
                name="Recommended", marker=dict(color="#e4572e", size=16, symbol="star"))
fig.update_layout(height=360, xaxis_title="Reboiler Duty", yaxis_title="Distillate Purity",
                  margin=dict(t=20, b=40), legend=dict(orientation="h", y=1.08))
st.plotly_chart(fig, use_container_width=True)

# ---- neighbourhood verification -----------------------------------------------------------
st.subheader("Local verification around the recommendation")
st.caption("Each plot varies one input around its recommended value (±15% of its training "
           "range), holding the other nine fixed. The red line marks the recommended value.")
DEFAULT_PARAMS = ["Reflux Ratio", "Solvent-to-Feed Ratio", "Distillate Rate",
                  "Main Feed Stage", "Solvent Feed Stage", "Operating Pressure"]
params = st.multiselect("Inputs to vary", ml.OPTIMIZED, default=DEFAULT_PARAMS, key="sens_params")


@st.cache_data(show_spinner=False, max_entries=256)
def sensitivity(base_json: str, param: str) -> dict:
    return state.engine().get_neighborhood_sensitivity(json.loads(base_json), param, 25)


base_json = json.dumps(ri, sort_keys=True)
for row_start in range(0, len(params), 2):
    cols = st.columns(2)
    for col, p in zip(cols, params[row_start:row_start + 2]):
        s = sensitivity(base_json, p)
        x = s["values"]
        f = make_subplots(specs=[[{"secondary_y": True}]])
        f.add_scatter(x=x, y=s["Distillate Purity"], name="Distillate Purity",
                      mode="lines+markers", line=dict(color="#2f6fdf"), marker=dict(size=4),
                      secondary_y=False)
        f.add_scatter(x=x, y=s["Reboiler Duty"], name="Reboiler Duty", mode="lines+markers",
                      line=dict(color="#d99a00"), marker=dict(size=4), secondary_y=True)
        bp = s["base_prediction"]
        f.add_scatter(x=[s["base_value"]], y=[bp["Distillate Purity"]], mode="markers",
                      marker=dict(color="#e4572e", size=13, symbol="star"),
                      name="Recommended", showlegend=False, secondary_y=False)
        f.add_scatter(x=[s["base_value"]], y=[bp["Reboiler Duty"]], mode="markers",
                      marker=dict(color="#e4572e", size=11, symbol="diamond"),
                      name="Recommended", showlegend=False, secondary_y=True)
        f.add_vline(x=s["base_value"], line=dict(color="#e4572e", dash="dash"))
        bad = [v for v, ok in zip(x, s["stage_valid"]) if not ok]
        for v in bad:
            f.add_vrect(x0=v - 0.5, x1=v + 0.5, fillcolor="grey", opacity=0.15, line_width=0)
        f.update_layout(title=dict(text=p, x=0.01), height=300, margin=dict(t=40, b=30),
                        legend=dict(orientation="h", y=-0.2))
        f.update_yaxes(title_text="Purity", secondary_y=False, color="#2f6fdf")
        f.update_yaxes(title_text="Duty", secondary_y=True, color="#d99a00")
        col.plotly_chart(f, use_container_width=True, key=f"sens_{p}")
