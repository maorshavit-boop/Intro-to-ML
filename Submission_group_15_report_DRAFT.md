# Predicting Logistics-Transfer Delays — Final Project Report (DRAFT)

**Course:** Introduction to Machine Learning, 2026 — Dr. Amichai Painsky
**Group 15**

| Submitter | ID |
|---|---|
| _<Name 1>_ | _<ID 1>_ |
| _<Name 2>_ | _<ID 2>_ |

> _Cover page — fill in names/IDs. The report below is ≤ 5 pages excluding this cover; all figures are in the Appendix and referenced from the text._

---

## 1. Executive Summary

We built an end-to-end binary classifier that predicts whether a regional logistics transfer will arrive **more than 30 minutes late** (`is_delayed`). Working from ~51k training transfers, we explored the data, engineered and cleaned the features, trained four models (Logistic Regression, Decision Tree, Random Forest, MLP), and evaluated them with the project's **AUC** metric. All models reach a very high AUC (~0.99) because a handful of planning-stage delay estimates carry an extremely strong signal. We selected **Random Forest** as the final model — the best cross-validated AUC and the most stable across folds — refit it on all labeled data, and produced probability predictions for the test set in `Submission_group_15.csv`.

## 2. Data, Target & Global Assumptions

The data describes transfers between logistics facilities, with planning times, route attributes, several "expected delay" estimates, a logistics provider, anonymized region/facility/timestamp fields, and the target `is_delayed` (1 = delayed > 30 min). The classes are **imbalanced: ~86% on-time / ~14% delayed** (Appendix, Fig. A1), which shaped several later decisions.

**Global assumptions:**
- **Air freight:** the speeds, distances and strong weather sensitivity suggest cargo moves by air; we treat the domain accordingly.
- **Operating window 07:00–19:00:** all observed dispatch times fall in 700–1959 (HHMM), so we treat this as the daily operating window.
- **`expected_*` fields are legitimate predictors, not leakage:** they are described as estimates "generated from operational planning systems and historical information," i.e. known *before* the transfer, and they are present in the test set.
- **`transfer_id` = 1-based test row order:** the test file has no id column, and `submission_example.csv` numbers rows `1, 2, 3, …`.

## 3. Part 1 — Exploration

We profiled distributions and each feature's relationship to the target (Appendix Figs. A1–A6). Key findings:

- **Geography & provider matter (Fig. A2):** delay probability ranges from ~7% in the best regions to >25% in the worst (e.g. REGION_029), and varies sharply by provider. These are strong categorical signals.
- **Time of day matters (Fig. A3):** delay probability rises toward the **18:00–19:00** window — a plausible end-of-day congestion effect — and is lowest in the early morning. This motivated a time-of-day feature.
- **Dispatch delay drives arrival delay (Fig. A4):** `expected_dispatch_delay_minutes` correlates **0.60** with the target; severe dispatch delays almost guarantee a late arrival — time lost at the source is rarely recovered in transit.
- **Route distance is irrelevant (Fig. A5):** correlation ~0.006; long and short routes are delayed at the same rate (built-in slack).
- **Delays co-move (Fig. A6):** the strongest inter-feature correlations are dispatch↔provider (0.67) and dispatch↔previous-transfer (0.64) delays — late departures rarely happen in isolation.
- **Anonymous features:** `internal_timestamp_a` (0.245) and `internal_metric_a` (0.219) carry a moderate signal and are kept; the timestamps turn out to be HHMM times (range 0–2359).
- **Weak features:** `internal_operational_score`, `route_distance_miles`, `scheduled_travel_time_minutes` are near-zero linearly; `transfer_id` is a non-predictive identifier.

## 4. Part 2 — Pre-processing

**Order (and why):** Feature engineering → **train/validation split** → imputation → scaling/encoding. We split (stratified 80/20) **before** fitting any statistics so that imputation medians, scaler IQRs and encoder categories are learned on training data only — preventing **data leakage**.

**Feature engineering.** We added `total_expected_delay` (sum of all six expected-delay fields — a single strong aggregate) and binned dispatch time into a categorical **`dispatch_time_of_day`** (Morning/Noon/Afternoon/Evening) rather than feeding raw HHMM integers, which are cyclical and would mislead the models.

**Features dropped (assumptions):**
- `operation_date` — the data spans only one week (2024-04-01…07), so a date feature cannot generalize and risks temporal over-fitting.
- `source_facility` / `destination_facility` — **redundant with region** (each facility maps to ~2 regions; ~40 values each). We keep the region features and avoid doubling the geographic one-hot columns.
- raw `scheduled_dispatch_time` (replaced by the bins) and `scheduled_arrival_time` (cyclical; largely captured by dispatch + expected delays).

**Outliers (Fig. A7):** the `expected_*` fields are heavily right-skewed; a meaningful share lie beyond 1.5×IQR. These are **genuine high-risk transfers, not errors**, so we **keep** them and instead use **`RobustScaler`** (median/IQR), which prevents extreme values from dominating the scale-sensitive models (Logistic Regression, MLP) without discarding signal.

**Missing values:** numeric → **median** (robust to skew); categorical → **most-frequent**. Missingness reaches ~16% (`internal_metric_a`).

**Categorical variables:** **One-Hot Encoding** (not label/ordinal — the categories have no natural order, and integer codes would inject a fake magnitude that linear/distance models misread). We set `handle_unknown='infrequent_if_exist'` so unseen test categories don't crash the pipeline.

**Dimensionality:** OHE inflates the column count, so `min_frequency=0.02` groups rare regions/providers into one "infrequent" column. Final design matrix: **77 features**. The fitted pipeline is applied unchanged to the test set.

## 5. Part 3 — Models & Hyper-parameters

Per the brief we ran one baseline (**Logistic Regression**) plus three advanced models (**Decision Tree, Random Forest, MLP**). We deliberately **skipped SVM**: a kernel SVC scales ~O(n²–n³) and would breach the one-hour runtime limit (especially inside cross-validation). `class_weight='balanced'` counters the imbalance wherever supported; `random_state=42` everywhere for reproducibility. Hyper-parameters were stated explicitly (full rationale in the accompanying hyper-parameter document); the key choices:

- **Logistic Regression** — `C=1.0` (balanced L2), `solver='lbfgs'`, `max_iter=1000` (ensures convergence).
- **Decision Tree** — `max_depth=6`, `min_samples_leaf=50` (the main over-fitting controls).
- **Random Forest** — `n_estimators=300`, `max_depth=12`, `min_samples_leaf=20`, `max_features='sqrt'` (de-correlates trees).
- **MLP** — `hidden_layer_sizes=(64,32)`, `relu`, `alpha=1e-3` (L2), `early_stopping=True` (over-fitting guards).

**Validation AUC:** MLP 0.9989, Random Forest 0.998, Logistic Regression 0.9972, Decision Tree 0.9949. The very high scores confirm Part 1: the `expected_*` fields make the classes almost separable, so even the linear baseline is excellent.

> _Dilemma:_ we also tested extra time features (linear minutes, cyclical sin/cos) and an `expected_average_speed_mph` feature. They changed AUC by ≤ 0.0005 (within split noise) and were **not adopted** — kept as a labeled experiment in the notebook, as the brief requests.

## 6. Part 4 — Evaluation

**Confusion matrix (Random Forest, validation, threshold 0.5 — Fig. A8):** TN 8528 / FP 255 / FN **19** / TP 1410 → **recall 98.7%, precision 84.7%, F1 0.91**. The model catches almost every delay; its errors are mostly cheap false alarms rather than costly missed delays — the desirable profile. We note that in production the threshold could be tuned to trade precision for even higher recall; AUC (used for selection) is threshold-free.

**5-Fold Stratified Cross-Validation with per-fold ROC (Fig. A9):** preprocessing is re-fit inside each fold (no leakage). For every model the five fold-curves overlap in the top-left corner and the **CV standard deviation is ~0.001** — performance is stable, not an artifact of one split. Ranking matches Part 3.

**Over-fitting:** the **Train–Validation AUC gap is ≈ 0** for all models (Fig. A10). None over-fits — a direct consequence of the regularization we built in (depth/leaf limits, `max_features`, L2 `alpha`, early stopping). Had a gap appeared, we would have strengthened regularization, added data, or reduced dimensionality.

## 7. Part 5 — Prediction

We chose **Random Forest** as the final model (top CV AUC, lowest variance, robust to scale/outliers). Since model selection was complete, we **refit it on all labeled data** via a fresh cloned pipeline (preprocessing also re-fit on the full set, no leakage) so the final model learns from every available row, then predicted `P(is_delayed=1)` for the 7,555 test transfers → `Submission_group_15.csv` (`transfer_id, predict_prob`). Because the model uses `class_weight='balanced'`, the probabilities are rank-correct but not calibrated to the 14% base rate — irrelevant for AUC, which depends only on ranking.

## 8. Conclusion

The problem turned out to be **highly predictable**: planning-stage delay estimates — chiefly `expected_dispatch_delay_minutes`, `expected_previous_transfer_delay_minutes`, and our `total_expected_delay` aggregate — almost determine the outcome, so all four models reach ~0.99 AUC with negligible over-fitting. Geography, provider and time-of-day add secondary signal; route distance adds essentially none. **Random Forest** was selected for its best, most stable cross-validated performance. The main judgment calls were: handling the 86/14 imbalance (stratification + `class_weight` + AUC), keeping informative outliers while scaling robustly, dropping redundant/non-generalizable fields (facilities, single-week date), and resisting the temptation to add time/speed features that did not help. The result is a simple, fast, well-generalizing pipeline that flags ~99% of significant delays on held-out data.

---

## Appendix — Figures (all also produced in the notebook)

- **Fig. A1** — Target distribution (class imbalance 86/14) + top linear correlations with the target.
- **Fig. A2** — Delay probability by source region and by logistics provider.
- **Fig. A3** — Delay probability by scheduled dispatch hour.
- **Fig. A4** — Arrival-delay probability by dispatch-delay bucket.
- **Fig. A5** — Route-distance distribution by delay status.
- **Fig. A6** — Correlation heatmap among the expected-delay types.
- **Fig. A7** — Outlier boxplots + 1.5×IQR table for the key numeric features.
- **Fig. A8** — Confusion matrix, Random Forest (validation).
- **Fig. A9** — 5-Fold ROC curves per model.
- **Fig. A10** — Train vs Validation AUC by model.
