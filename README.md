# EDC ML engine

    pip install pandas numpy scikit-learn lightgbm xgboost joblib openpyxl streamlit plotly
    python ml_engine.py train --data aspen_edc_14000_dataset.xlsx --out artifacts   # ~2.5 min
    python ml_engine.py demo --out artifacts

    streamlit run app.py

    from ml_engine import predict_outputs, recommend_inputs, get_neighborhood_sensitivity
    rec = recommend_inputs(36, 0.915, w_purity=0.5, w_duty=0.5, min_recovery=0.95)
    curve = get_neighborhood_sensitivity(rec["recommended_inputs"], "Reflux Ratio")

`artifacts/metadata.json` holds feature order, bounds, stage rules, chosen model per output,
full model comparison, cleaning report and objective normalisation ranges. The engine is cached
after first load, so a web backend pays load time once.

## Design choices
- **Column mapping**: dataset columns are mapped once (INPUT_COLUMNS/OUTPUT_COLUMNS). `Solvent_Flow_Rate_kghr`
  is exactly S/F x F in every row, so it is a derived quantity, not an 11th input. `Run_ID`/`Status` are ignored
  (all rows are "Converged").
- **Stage constraint**: the data confirms Solvent Feed Stage < Main Feed Stage < Total Stages in 100% of rows
  (top-down numbering). The optimizer also respects the observed minimum section sizes (main - solvent >= 4,
  total - main >= 3).
- **Cleaning**: 2 rows with distillate purity < 0.5 (1e-8 to 0.35 at ordinary conditions) were dropped as Aspen
  artefacts. 1,391 rows have no energy outputs; they are kept for the purity/solvent-loss models, and a small
  classifier learns where they occur (test AUC 0.985, almost all at distillate cut D/(F*xF) > 1.1). The optimizer
  avoids that region (`max_reliability_risk`).
- **Per-output models**: each output gets its own model (separate transforms and winners). Purities are trained
  in logit space, solvent loss in log1p space, metrics reported in original units. Selection is on a validation
  split; the fastest family within 0.005 val R2 of the best wins, then is refit on train+val.
- **Derived features** (distillate cut, D/F, solvent flow, boilup proxy, section sizes) are computed from the
  10 inputs only, so the API still takes exactly 10 inputs.
- **Optimizer**: Latin-hypercube sampling (20k, stage-feasible by construction) + 3 rounds of elite local
  refinement. Objective = weighted mean of purity_score and duty_score, each normalised by training-data
  1st-99th percentiles; every candidate returns its score breakdown, plus a Pareto front. An ethanol-recovery
  floor (default 0.95) is essential: without it the trivial "best" answer is to draw almost no distillate.
  `fixed_inputs` pins any of the 8 free inputs (e.g. a plant's real feed flow).
- **Sensitivity**: sweeps +/-15% of the training range around the base value (integers for stages), clipped to
  bounds, with recovery and stage-validity flags so the UI can grey out invalid points.
