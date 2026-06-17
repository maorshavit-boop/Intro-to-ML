# Hyper-parameter Choices — Explained (for the final report)

This document explains every hyper-parameter we set for the models in Part 3, what it
*means*, and *why* we chose the specific value. As required by the brief, we list parameters
explicitly **even when they equal the library default**.

Two settings are shared by all (tree/linear) models and explained once here:

- **`random_state=42`** — fixes the random seed so the train/validation split, the bootstrap
  sampling in Random Forest, and the weight initialisation in the MLP are **reproducible**. Any
  fixed integer works; the value itself is irrelevant — it only guarantees identical results on
  re-runs (important because the brief requires the notebook to run reproducibly).
- **`class_weight='balanced'`** (LogReg, Decision Tree, Random Forest) — the target is imbalanced
  (~86% on-time / 14% delayed). "balanced" automatically re-weights each class **inversely to its
  frequency** (weight ≈ n_samples / (n_classes · class_count)), so the rare *delayed* class
  contributes as much to the loss as the majority class. Without it the models could reach high
  accuracy by almost always predicting "on-time" while ignoring the cases we actually care about.
  *(The `MLPClassifier` has no `class_weight` parameter; we rely on AUC — a ranking metric that is
  inherently robust to imbalance — for selection.)*

---

## 1. Logistic Regression (baseline)

| Hyper-parameter | Value | Meaning & why this value |
|---|---|---|
| `C` | `1.0` | Inverse of the L2 regularisation strength. **Smaller C = stronger** regularisation (weights pushed toward 0); larger C = weaker. `1.0` is a neutral, balanced default that regularises enough to avoid over-fitting without crippling the fit — appropriate here because the scaled features are well-behaved and the model already generalises (train ≈ validation AUC). |
| `penalty` | `l2` (default) | The regularisation type. L2 ("ridge") shrinks all coefficients smoothly and handles correlated features (we have several correlated `expected_*` delays) more gracefully than L1. |
| `solver` | `lbfgs` | The optimisation algorithm. `lbfgs` is a quasi-Newton method that is fast and memory-efficient for this dataset size and supports L2 — a standard choice for medium-sized dense problems. |
| `max_iter` | `1000` | Maximum optimisation iterations. The default (100) can stop **before convergence** on scaled data and emit a warning; raising it to 1000 guarantees the solver converges to a stable solution. |
| `class_weight` | `balanced` | See shared section above. |

**Why Logistic Regression at all:** it is the fast, fully interpretable linear **baseline** required by
the brief (one of KNN / LogReg). It sets the reference AUC the more flexible models must beat.

---

## 2. Decision Tree

| Hyper-parameter | Value | Meaning & why this value |
|---|---|---|
| `criterion` | `gini` (default) | The split-quality measure. Gini impurity is the standard, slightly cheaper than entropy and gives near-identical trees in practice. |
| `max_depth` | `6` | The maximum number of split levels. This is the **main over-fitting control** for a single tree: an unbounded tree grows until leaves are pure and memorises noise. Depth 6 (≤ 64 leaves) is deep enough to capture the dominant `expected_*` interactions but shallow enough to generalise — confirmed by the ~0 train-validation gap. |
| `min_samples_leaf` | `50` | Every leaf must hold ≥ 50 training rows. This **smooths** the predictions and blocks tiny, noise-driven leaves; with ~41k training rows, 50 is a small but effective floor. |
| `class_weight` | `balanced` | See shared section above. |

---

## 3. Random Forest

| Hyper-parameter | Value | Meaning & why this value |
|---|---|---|
| `n_estimators` | `300` | Number of trees averaged. More trees → lower variance and a more stable probability estimate, with **diminishing returns** and higher cost. 300 is comfortably on the plateau (AUC stops improving well before this) while keeping training within the runtime budget. |
| `max_depth` | `12` | Per-tree depth cap. Forest trees can be deeper than a lone tree because **averaging** cancels their individual variance; 12 lets each tree model richer interactions while bagging prevents over-fitting. |
| `min_samples_leaf` | `20` | Minimum rows per leaf — a lighter constraint than the single tree's 50, again because averaging across 300 trees already controls variance. |
| `max_features` | `'sqrt'` | Number of features considered at each split = √(n_features). This is the key trick that **de-correlates** the trees: each split sees a random feature subset, so the trees make different errors and their average is stronger. `'sqrt'` is the standard, well-tested choice for classification. |
| `n_jobs` | `-1` | Use **all CPU cores** to train trees in parallel. Pure speed setting; no effect on results. |
| `class_weight` | `balanced` | See shared section above. |

**Why Random Forest is our recommended final model:** highest cross-validated AUC, the most stable
across folds (lowest CV std), and robust to feature scaling and outliers.

---

## 4. Multi-Layer Perceptron — MLP (ANN)

| Hyper-parameter | Value | Meaning & why this value |
|---|---|---|
| `hidden_layer_sizes` | `(64, 32)` | Two hidden layers with 64 then 32 neurons. A **funnel** shape: the first layer learns a broad set of feature combinations, the second compresses them toward the decision. Two modest layers are enough for this tabular problem; more/larger layers add parameters and over-fitting risk for no gain here. |
| `activation` | `relu` | The non-linearity. ReLU (max(0, x)) is the modern default — cheap, and avoids the vanishing-gradient problem of sigmoid/tanh, so the network trains faster and deeper. |
| `alpha` | `1e-3` | **L2 weight-decay** strength (regularisation). Penalises large weights to prevent over-fitting. `1e-3` is slightly above the default `1e-4`, giving a bit more regularisation — sensible since a neural net is the most flexible (highest-variance) model we use. |
| `learning_rate_init` | `1e-3` | Initial step size for the Adam optimiser. `1e-3` is Adam's well-established sweet spot: large enough to train quickly, small enough to stay stable. |
| `max_iter` | `300` | Maximum training epochs. A ceiling so a hard problem can't run forever; in practice early stopping (below) ends training sooner. |
| `early_stopping` | `True` | Holds out 10% of training data as an internal validation set and **stops training when its score stops improving**. This is the MLP's primary over-fitting guard and also saves time. |
| `n_iter_no_change` | `10` | Patience for early stopping: stop only after **10** consecutive epochs with no improvement, so we don't quit on a temporary plateau. |
| `solver` | `adam` (default) | Adaptive-moment optimiser; the default and the best general-purpose choice for medium datasets like ours. |

---

## 5. Pre-processing choices (Part 2) that act like hyper-parameters

| Setting | Value | Why |
|---|---|---|
| Numeric imputation | `median` | Robust to the heavy right-skew/outliers in the `expected_*` delays (mean would be dragged up). |
| Categorical imputation | `most_frequent` | A category has no "median"; the mode is the natural fill. |
| Scaler | `RobustScaler` | Centres on the median and scales by the IQR, so genuine extreme delays don't dominate the scale-sensitive models (LogReg, MLP). |
| `OneHotEncoder(min_frequency=0.02)` | groups rare categories | Categories appearing in <2% of rows are merged into one "infrequent" column, controlling dimensionality (curse of dimensionality) while keeping the major regions/providers. |
| `handle_unknown='infrequent_if_exist'` | route unseen → infrequent | Categories present in the test set but not in training are sent to the infrequent bucket instead of crashing the pipeline. |
| Train/validation split | `test_size=0.2`, `stratify=y` | An 80/20 hold-out; stratification keeps the 14% delayed rate in both parts so AUC is measured on a representative validation set. |
| Cross-validation | `StratifiedKFold(5, shuffle=True)` | 5 folds balances bias/variance of the estimate; stratified so every fold preserves the class ratio. |
