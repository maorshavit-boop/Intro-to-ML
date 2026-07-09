# Bug / Quality Audit — MLProject.ipynb (Group 15)

## Context
The user asked for a full audit of the final-project notebook (binary classification, predict `is_delayed`, metric = AUC) to catch anything that could **lower the grade**: data leakage, broken ML process, missing phases, wrong implementations, and weak/incorrect markdown. Three independent read-only audits (leakage / process-&-phases / code-&-markdown) were run and every factual claim was checked against the two CSVs. This file is the consolidated report plus a recommended remediation plan.

**Headline:** the notebook is structurally complete — all 5 phases present, runs top-to-bottom, AUC/stratification/CV used correctly, runtime well under 1 h. The EDA numbers are all factually accurate. The issues below are the grade risks, ranked.

---

## Findings (ranked by grade impact)

### HIGH-1 — No hyperparameter tuning anywhere
- **Where:** cells 28–30 (`p3-train-code`, `p3-results-md`).
- **Problem:** the brief says to *"address the choice of hyper-parameters,"* but hyperparameters are **hardcoded and defended in prose only** — no `GridSearchCV`, `RandomizedSearchCV`, or validation curves. The only experiment (cell 31) is a *feature* dilemma and is commented out.
- **Fix:** add a small `GridSearchCV`/`RandomizedSearchCV` (`scoring='roc_auc'`, `cv=StratifiedKFold`) over a few values for RF (`max_depth`, `min_samples_leaf`) and/or MLP (`alpha`, `hidden_layer_sizes`) — or validation curves — so the chosen values are shown to be justified, not asserted.

### HIGH-2 — Categorical cleaning is inconsistent and not in the pipeline (train/test mismatch + phantom categories)
- **Where:** cell 6 (`azgw_u05mPDI`).
- **Problem (verified in data):** the CSVs contain **trailing-space variants** (`'REGION_031 '`, `'AA '`, `'9E '`): ~507–510 rows/col in train, ~75/col in test.
  - Cell 6 does `.str.strip().str.upper()` on **only** `source_region` and `logistics_provider`, **in-place during EDA** — not inside `engineer_features`/the pipeline.
  - `destination_region` is **never stripped** → in training it fragments into ~2× categories (507 rows in phantom whitespace categories).
  - The **test set is never cleaned** → stripped-in-train values don't match unstripped test values, which then fall into the OHE "infrequent" bucket. It doesn't crash (masked by `min_frequency=0.02`) but dilutes real signal.
  - `.str.upper()` is **dead code** (values already uppercase).
- **Fix:** put a single `.str.strip()` for **all** categorical columns (`source_region`, `destination_region`, `logistics_provider`) **inside `engineer_features`**, so train and test are cleaned identically; drop the `.upper()`; remove the in-place mutation from cell 6.

### MED-3 — `internal_timestamp_a` / `internal_timestamp_b` are realized (post-outcome) times → target leakage
- **Where:** cell 25 (`ox1OFXIdDxni`), listed in `numeric_features`.
- **Problem (verified):** these are **actual** clock times, not schedule. `internal_timestamp_b − scheduled_arrival_time` has corr **0.58** with the target and thresholding at 30 min reproduces `is_delayed` **~91%** of the time (b = realized arrival, a = realized dispatch). Keeping realized-outcome fields as predictors is target leakage in principle. *Mitigation:* `scheduled_arrival_time` is dropped, so the model can't form the delta directly, and raw `internal_timestamp_b` alone is only ~0.10 corr — so practical impact on the ~0.998 AUC is small (that AUC is driven by the `expected_*` fields, already acknowledged in the cell-30 "Critical Reflection").
- **Fix (decision needed):** drop both from `numeric_features` and add to `features_to_drop` (cleanest, near-zero AUC cost), **or** keep them with an explicit documented caveat. This also resolves the cyclical-time inconsistency (LOW-7).

### MED-4 — Q6 imputes on the full dataset *before* the split → leaks into validation and every CV fold
- **Where:** cell 16 (`QcQ67oG0cETG`): `for col in anon_numeric: train_df[col] = train_df[col].fillna(train_df[col].median())`.
- **Problem:** mutates `train_df` in place using the **global** median (all 51,056 rows) before the split in cell 24; `engineer_features` copies it into `X`, which feeds both `train_test_split` and `cv.split(X, y)`. So validation/fold-holdout rows were imputed with statistics that saw them, and the pipeline's per-fold `SimpleImputer` becomes a **no-op** for those 5 columns. Directly contradicts the notebook's own anti-leakage statement (cell 26). Effect is small (weak features, median), but it is real leakage.
- **Fix:** don't mutate; compute the Q6 correlation on a temporary copy (`tmp = train_df[anon_numeric+['is_delayed']].fillna(...)` or just rely on `.corr()` pairwise-NaN handling). Let the pipeline impute.

### LOW-5 — `transfer_id` factual error / code-markdown contradiction
- **Where:** cell 18 (`f_M2s08wl91P`) + cell 19 markdown (`8oqSfTFil-EH`).
- **Problem:** the **training file has no `transfer_id`** (it's only in test). Yet cell 18 hardcodes `print("transfer_id | ...")` and cell 19 claims it *"must be explicitly removed"* — it is never in train and never in `features_to_drop`.
- **Fix:** reword: `transfer_id` exists only in the test set, is used solely to build the submission, and is dropped implicitly by the `ColumnTransformer` column selector.

### LOW-6 — Final model choice is hardcoded within CV noise
- **Where:** cell 43: `final_model_name = 'Random Forest'`.
- **Problem:** all four models sit at ~0.998 AUC, CV std ~0.001 — the RF-vs-rest margin is within noise, and the choice isn't derived from `cv_summary`.
- **Fix:** select via `pd.DataFrame(cv_summary).T['CV mean AUC'].idxmax()` and add one sentence noting the margin is within CV std (parsimony would also justify Logistic Regression).

### LOW-7 — Cyclical-time inconsistency (only if timestamps are kept)
- `internal_timestamp_a/b` (HHMM 0–2359) are fed as raw linear numerics while the notebook argues raw HHMM "causes mathematical distortion." Resolved automatically if MED-3 drops them; otherwise add a one-line justification.

### LOW-8 — Hardcoded evaluation metrics in prose
- **Where:** cell 38 markdown ("recall 98.7%, 19 of 1,429 missed, precision 84.7%").
- **Problem:** baked from one run; if the notebook is re-run and drifts, the prose silently disagrees with the confusion matrix (cell 34).
- **Fix:** generate these numbers programmatically (f-string from the confusion matrix) or add a note that they reflect the committed run.

### POLISH-9 — Markdown spelling/grammar (costs presentation marks)
- Cell 11 (Q3): "Obvisiously → Obviously", "antisipated → anticipated", "resault → result", "beggining → beginning", "affect → effect".
- Cell 15 (Q5): "expectedprevious → expected previous", "delaysand → delays and", add space before dash.
- Cell 7 (Q1): "REGION_017 is → are", "Providers B6 exhibits → Provider B6 exhibits".
- Cell 9 (Q2): "bottle neck → bottleneck".
- Cell 30: dash spacing.

### POLISH-10 — Minor
- Cell 8 (Q2): `plt.xticks(range(6, 20))` shows an empty hour 6 → use `range(7, 20)`.
- `transfer_id` survives into `X_test` but is safely ignored by the `ColumnTransformer` — add a one-line comment.
- Duplicate imports (`roc_auc_score`, `clone`) in cell 0 and again in cell 31 — harmless.

---

## What is CORRECT (no action)
- All five phases present and in the right order; runs top-to-bottom with no use-before-definition.
- Split-before-fit for the main pipeline; test only `transform`-ed; CV re-fits preprocessing inside each fold.
- AUC + stratification used correctly; confusion-matrix threshold explained; overfitting shown with numbers.
- **Every cited EDA number verified accurate** (class balance 86/14, corrs 0.598/0.635/0.668, region/provider names & rates, facility→region mapping, airline-code/speed reasoning).
- `is_delayed` never in features; dropped columns never re-introduced; `expected_*` leakage already acknowledged in cell 30.

---

## Confirmed remediation plan (user decisions)
User chose: **leakage + correctness fixes**, **drop `internal_timestamp_a/b`**, **add a small GridSearchCV (HIGH-1, implement it)**. Typos/xticks folded in since they are trivial and re-running regenerates everything anyway.

**Reporting rule (user request):** whenever a fix changes report content, update `Submission_group_15_report_DRAFT.md` (and regenerate the `.docx`) and `hyperparameters_explained.md/.docx`, and **mark every changed passage inline with a bold `**[UPDATE]**` tag** next to the new text so the edits are obvious at a glance.

1. **MED-4 (leakage):** delete the in-place imputation loop in cell 16; compute the Q6 correlation on a temporary copy so `train_df` is not mutated.
2. **HIGH-2 (correctness):** add `.str.strip()` for `source_region`, `destination_region`, `logistics_provider` **inside `engineer_features`** (cell 24) so train+test are cleaned identically; remove the in-place `.str.strip().str.upper()` from cell 6 (drop the dead `.upper()`). Keep the region/provider columns available for the EDA plots.
3. **MED-3 (leakage):** remove `internal_timestamp_a`, `internal_timestamp_b` from `numeric_features` (cell 25) and add them to `features_to_drop` (cell 24). Update the **Q6 answer markdown** (cell 17) and the **Part 2 answers** (cell 26) so they no longer claim these are kept — reframe as suspected realized-outcome (leakage) fields we exclude. (Resolves LOW-7 too.)
4. **HIGH-1 (brief compliance):** add one compact `GridSearchCV` (`scoring='roc_auc'`, `StratifiedKFold`) — e.g. Random Forest over `max_depth` × `min_samples_leaf` (small grid) — with a short markdown reading the best params; keep runtime modest.
5. **LOW-5 (contradiction):** reword cell 18/19 `transfer_id` claims (exists only in test; used for submission; implicitly dropped by the column selector). Remove the misleading hardcoded print.
6. **LOW-6:** derive `final_model_name` from `cv_summary` (`idxmax`) + one sentence noting the margin is within CV std.
7. **LOW-8 + POLISH-9/10:** make the cell-38 confusion-matrix metrics programmatic (or note they reflect the committed run); fix `range(6,20)→range(7,20)`; fix the Q3/Q5/Q1/Q2 typos.

## Report / document updates (each marked with `**[UPDATE]**`)
After the notebook is fixed and re-run, propagate to the report and mark the changed text:
- **Feature count** 77 → ~75 (timestamps dropped). `**[UPDATE]**`
- **Exploration/anonymous-features** passage that said `internal_timestamp_a` is "kept" → now excluded as a suspected realized-outcome (leakage) field. `**[UPDATE]**`
- **Part 3 hyper-parameters** → add a sentence describing the `GridSearchCV` and the selected params. `**[UPDATE]**` (also in `hyperparameters_explained.md/.docx`).
- **Any AUC / confusion-matrix numbers** that shift after the re-run. `**[UPDATE]**`
- Regenerate the English `.docx` and `hyperparameters_explained.docx` from the updated markdown; regenerate affected appendix figures (A1 correlation bar loses the timestamp entries; A8/A9/A10 numbers may shift slightly).

## Verification after fixes
- Re-execute the notebook end-to-end (`nbconvert --execute`): confirm **0 warnings/errors**, all AUC/CV tables + GridSearch output populate, and `Submission_group_15.csv` has **7,555 rows with the real `transfer_id`s**.
- Confirm the design matrix dropped from 77 → ~75 columns (timestamps out) and AUC is still high (expected, since `expected_*` dominate).
- Confirm every report/doc passage touched carries a visible `**[UPDATE]**` marker.
