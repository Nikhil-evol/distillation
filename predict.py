"""Page 1 - predict column outputs from operating inputs."""
import streamlit as st

import ml_engine as ml
import state

ss = st.session_state
inputs = ss.inputs
bounds = state.bounds()

st.title("Predict Column Outputs")
st.caption("Enter operating conditions within the training ranges to predict column "
           "performance.")
if ss.inputs_source == "optimizer":
    st.info("Recommended inputs were loaded from the optimizer. You can adjust them below.")

cols = st.columns(2)
for i, feature in enumerate(ml.FEATURES):
    lo, hi = bounds[feature]
    key = f"predict_{i}_{ss.inputs_ver}"
    unit = ml.UNITS.get(feature)
    label = f"{feature} ({unit})" if unit else feature
    with cols[i % 2]:
        if feature in ml.INTEGER_FEATURES:
            st.number_input(
                label,
                min_value=int(lo),
                max_value=int(hi),
                value=int(inputs[feature]),
                step=1,
                key=key,
                on_change=state.sync("inputs", feature, key),
            )
        else:
            st.number_input(
                label,
                min_value=float(lo),
                max_value=float(hi),
                value=float(inputs[feature]),
                step=max((hi - lo) / 100, 1e-6),
                format="%.5f",
                key=key,
                on_change=state.sync("inputs", feature, key),
            )

prediction = state.engine().predict_outputs(inputs)
diagnostics = prediction["_diagnostics"]

st.subheader("Predicted outputs")
output_cols = st.columns(3)
for i, target in enumerate(ml.TARGETS):
    unit = ml.UNITS.get(target)
    label = f"{target} ({unit})" if unit else target
    output_cols[i % 3].metric(label, f"{prediction[target]:.5g}")

d1, d2, d3 = st.columns(3)
d1.metric("Ethanol recovery", f"{diagnostics['ethanol_recovery']:.1%}")
d2.metric("Reliability risk", f"{diagnostics['reliability_risk']:.1%}")
if diagnostics["stage_constraints_ok"]:
    d3.success("Stage constraints satisfied")
else:
    d3.warning("Stage locations violate the observed section-size constraints")

if diagnostics["out_of_training_bounds"]:
    st.warning("Inputs outside training bounds: "
               + ", ".join(diagnostics["out_of_training_bounds"]))
