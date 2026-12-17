# SVM Kernels and Neural Networks (Backpropagation) on Banknote Authentication

**Assignment 7** – comparing Linear, Polynomial and RBF Support Vector Machines
with a two-hidden-layer Multilayer Perceptron (MLP) trained by backpropagation,
using the UCI Banknote Authentication dataset.

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Dataset](#2-dataset)
3. [Project Structure](#3-project-structure)
4. [Installation](#4-installation)
5. [How to Run](#5-how-to-run)
6. [Pipeline Walkthrough](#6-pipeline-walkthrough)
7. [Module Reference](#7-module-reference)
8. [Models and Hyperparameter Grids](#8-models-and-hyperparameter-grids)
9. [Evaluation Metrics](#9-evaluation-metrics)
10. [Generated Outputs](#10-generated-outputs)
11. [Design Decisions](#11-design-decisions)
12. [Team Contributions](#12-team-contributions)
13. [Troubleshooting](#13-troubleshooting)

---

## 1. Project Overview

The goal is to decide whether a banknote is **authentic** or **forged** from four
numeric features extracted from banknote images. Four classifiers are tuned and
compared fairly:

| Model name | Algorithm |
|---|---|
| `SVM-Linear` | Support Vector Classifier, linear kernel |
| `SVM-Polynomial` | Support Vector Classifier, polynomial kernel |
| `SVM-RBF` | Support Vector Classifier, radial basis function kernel |
| `MLP-Backpropagation` | Feed-forward neural network with two hidden layers |

Fairness is enforced by design:

- one stratified train/test split shared by every model;
- feature scaling happens **inside** each pipeline, so it is fitted only on the
  training portion of every cross-validation fold (no data leakage);
- every model is tuned with the same stratified 5-fold cross-validation and the
  same scoring metric (F1 for the *Fake* class);
- every tuned model is finally scored on the same untouched test set.

---

## 2. Dataset

**Source:** UCI Banknote Authentication (`data_banknote_authentication.txt`)

The file has **no header row**. Each line is comma-separated:

| Column | Name | Description |
|---|---|---|
| 1 | `Variance` | Variance of the wavelet-transformed image |
| 2 | `Skewness` | Skewness of the wavelet-transformed image |
| 3 | `Curtosis` | Curtosis of the wavelet-transformed image |
| 4 | `Entropy` | Entropy of the image |
| 5 | `Class` | Target: **0 = Authentic**, **1 = Fake / forged** |

Place the file at `data/data_banknote_authentication.txt`. The loader validates
the column count, numeric values, missing values and that the labels are exactly
`{0, 1}`.

---

## 3. Project Structure

```
svmandmlp/
│
├── data/
│   └── data_banknote_authentication.txt   # input dataset (you provide this)
│
├── outputs/                               # created/filled automatically
│   ├── eda/                               # EDA figures and PCA projection
│   ├── models/                            # tuning results, MLP loss curve
│   └── evaluation/                        # metrics, reports, plots, predictions
│
├── src/
│   ├── __init__.py                        # package marker
│   ├── config.py                          # constants, paths, theme, warnings
│   ├── data_loader.py                     # load + validate dataset
│   ├── eda.py                             # exploratory data analysis
│   ├── preprocessing.py                   # train/test split + scaling pipeline
│   ├── svm_models.py                      # Linear / Poly / RBF SVM definitions
│   ├── mlp_model.py                       # MLP definition + convergence analysis
│   ├── model_training.py                  # cross-validated hyperparameter tuning
│   ├── evaluation.py                      # test-set metrics and predictions
│   └── visualizations.py                  # model plots and PCA projection
│
├── main.py                                # entry point – runs the whole pipeline
├── requirements.txt                       # Python dependencies
└── README.md                              # this file
```

---

## 4. Installation

Requires **Python 3.9+**.

```bash
# (optional) create and activate a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# install dependencies
pip install -r requirements.txt
```

Dependencies: `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`.

---

## 5. How to Run

1. Copy `data_banknote_authentication.txt` into the `data/` folder.
2. From the project root (the folder containing `main.py`) run:

```bash
python main.py
```

The program prints each stage to the console, opens the figures as it goes
(close each window to continue) and saves everything under `outputs/`.

**Headless / server run** (no windows, figures are still saved):

```bash
MPLBACKEND=Agg python main.py          # Windows PowerShell: $env:MPLBACKEND="Agg"; python main.py
```

> Hyperparameter tuning (especially the polynomial SVM and the MLP) is the
> slowest stage. It uses all CPU cores (`n_jobs=-1`).

---

## 6. Pipeline Walkthrough

`main.py` executes these steps in order:

| Step | Action | Module |
|---|---|---|
| 1 | Load and validate the dataset | `data_loader.py` |
| 2 | Exploratory data analysis (console summary + 3 figures) | `eda.py` |
| 3 | Stratified train/test split (75 % / 25 %) | `preprocessing.py` |
| 4 | Tune 3 SVMs + MLP with stratified 5-fold CV (scoring = F1) | `model_training.py` (grids from `svm_models.py`, `mlp_model.py`) |
| 5 | Evaluate every tuned model on the untouched test set | `evaluation.py` |
| 6 | Confusion matrices, ROC curves, metric comparison bars | `visualizations.py` |
| 7 | MLP architecture report and convergence analysis | `mlp_model.py` |
| 8 | 2-D PCA projection of the training data (visualisation only) | `visualizations.py` |
| 9 | Save per-model test-set predictions | `evaluation.py` |
| 10 | Print final summary (best model by test F1) and list output files | `main.py` |

### Data flow between modules

```
data_loader.load_dataset ──► DataFrame ──► eda.perform_eda
                                   │
                                   ▼
                    preprocessing.prepare_data
                                   │  X_train, X_test, y_train, y_test
                                   ▼
 svm_models.create_svm_searches ┐
 mlp_model.create_mlp_search    ┴─► model_training.tune_models(X_train, y_train)
                                   │  fitted_models (dict of GridSearchCV)
                                   ▼
        evaluation.evaluate_models  ──►  metrics_df
        visualizations.plot_*       ──►  figures
        mlp_model.analyze_mlp       ──►  MLP report + loss curve
        evaluation.save_test_predictions ──► CSV
```

---

## 7. Module Reference

### `src/config.py`
Single source of truth for settings; every other module imports from here.

- `RANDOM_STATE = 42`, `TEST_SIZE = 0.25`, `CV_FOLDS = 5`
- Paths: `BASE_DIR`, `DATA_PATH`, `OUTPUT_DIR`, `EDA_DIR`, `MODELS_DIR`,
  `EVALUATION_DIR` (output folders are created automatically on import)
- Schema: `FEATURE_NAMES`, `TARGET_NAME`, `CLASS_NAMES`
- Global behaviour: keeps warnings visible except `ConvergenceWarning` (which is
  captured and counted during tuning) and sets the seaborn plotting theme.

### `src/data_loader.py`
- `load_dataset(file_path)` – reads the headerless file, assigns column names,
  converts to numeric, and raises a clear `FileNotFoundError` / `ValueError` if
  the file is missing, has the wrong number of columns, contains missing or
  non-numeric values, or the target labels are not exactly `{0, 1}`.

### `src/preprocessing.py`
- `prepare_data(data)` – separates features/target, performs a **stratified**
  train/test split, prints the sizes and class distributions of both sets and
  returns `X_train, X_test, y_train, y_test`.
- `build_pipeline(classifier)` – wraps any classifier in a scikit-learn
  `Pipeline` with a `StandardScaler` step named `scaler` and the classifier step
  named `classifier`. Used by both the SVM and MLP modules.

### `src/eda.py`
- `perform_eda(data)` – prints shape, first rows, data types, descriptive
  statistics, missing values, duplicate count and class distribution, then saves
  three figures: class distribution, feature distributions by class (histograms
  with KDE) and a correlation heatmap.

### `src/svm_models.py`
- `create_svm_searches()` – returns `{name: (pipeline, parameter_grid)}` for
  `SVM-Linear`, `SVM-Polynomial` and `SVM-RBF` (grids in section 8).

### `src/mlp_model.py`
- `create_mlp_search()` – returns the `MLP-Backpropagation` pipeline and grid.
  The MLP uses early stopping (10 % internal validation, patience 30), up to
  2000 iterations and a tolerance of `1e-4`.
- `analyze_mlp(fitted_models)` – prints the selected hyperparameters and the
  architecture (input, two hidden layers, output, activation, optimiser,
  iterations, final loss, early-stopping info), plots the training-loss curve,
  reports whether the loss decreased and whether the iteration limit was
  reached, and saves the loss values to CSV.

### `src/model_training.py`
- `create_model_searches()` – merges the SVM and MLP search definitions.
- `tune_models(X_train, y_train)` – runs `GridSearchCV` (stratified 5-fold,
  shuffled, `scoring="f1"`, `refit=True`, `return_train_score=True`) for each
  model, records the number of convergence warnings, prints the best CV F1 and
  parameters, saves a summary table and returns
  `(fitted_models, tuning_results)`.

### `src/evaluation.py`
- `get_positive_class_scores(model, X)` – continuous scores for the *Fake* class
  (`decision_function` for SVMs, `predict_proba` for the MLP), with a check that
  class 1 is oriented correctly.
- `evaluate_models(fitted_models, X_test, y_test)` – computes the metrics in
  section 9 for every model, prints per-model results and classification
  reports, saves the metrics table (sorted by F1) and a text file of
  classification reports, and returns `(metrics_df, predictions, scores)`.
- `save_test_predictions(fitted_models, X_test, y_test)` – saves actual labels
  and every model's predictions for the test rows.

### `src/visualizations.py`
- `plot_confusion_matrices(...)` – 2×2 grid, one confusion matrix per model.
- `plot_roc_curves(...)` – ROC curves of all models with AUC and a random-
  classifier baseline.
- `plot_metric_comparison(metrics_df)` – grouped bar chart of all metrics.
- `plot_pca_visualization(X_train, y_train)` – 2-D PCA scatter of the scaled
  training data. PCA is for **visualisation only**; models still use all four
  original features.

### `main.py`
Imports every stage, runs them in the order of section 6, prints the final
summary (best model, F1, accuracy, fake-banknote recall, ROC-AUC) and lists all
generated files.

---

## 8. Models and Hyperparameter Grids

All models are tuned by exhaustive grid search with 5-fold stratified CV,
maximising F1 of the *Fake* class.

**SVM-Linear** – 4 combinations

| Parameter | Values |
|---|---|
| `C` | 0.1, 1, 10, 100 |

**SVM-Polynomial** – 24 combinations

| Parameter | Values |
|---|---|
| `C` | 0.1, 1, 10 |
| `degree` | 2, 3 |
| `gamma` | `scale`, `auto` |
| `coef0` | 0.0, 1.0 |

**SVM-RBF** – 20 combinations

| Parameter | Values |
|---|---|
| `C` | 0.1, 1, 10, 100 |
| `gamma` | `scale`, `auto`, 0.01, 0.1, 1 |

**MLP-Backpropagation** – 36 combinations

| Parameter | Values |
|---|---|
| `hidden_layer_sizes` | (32, 16), (64, 32), (50, 25) |
| `activation` | `relu`, `tanh` |
| `alpha` (L2 penalty) | 0.0001, 0.001, 0.01 |
| `learning_rate_init` | 0.001, 0.01 |

Fixed MLP settings: `max_iter=2000`, `early_stopping=True`,
`validation_fraction=0.1`, `n_iter_no_change=30`, `tol=1e-4`,
`random_state=42`.

---

## 9. Evaluation Metrics

All metrics are computed on the held-out test set, treating **Fake (1)** as the
positive class.

| Metric | Meaning |
|---|---|
| Accuracy | Share of all banknotes classified correctly |
| Precision (Fake) | Of notes flagged fake, how many really are fake |
| Recall (Fake) | Of all fake notes, how many were caught |
| F1-score (Fake) | Harmonic mean of precision and recall (primary ranking metric) |
| ROC-AUC | Ranking quality across all decision thresholds |
| Balanced Accuracy | Mean recall over both classes |

The best model in the final summary is the one with the highest test F1-score.

---

## 10. Generated Outputs

All files are written under `outputs/` and are overwritten on every run.

### `outputs/eda/`
| File | Description |
|---|---|
| `01_class_distribution.png` | Count of authentic vs fake notes |
| `02_feature_distributions.png` | Per-feature histograms/KDE split by class |
| `03_correlation_heatmap.png` | Correlation between features and target |
| `08_pca_visualization.png` | 2-D PCA projection of the training data |

### `outputs/models/`
| File | Description |
|---|---|
| `hyperparameter_tuning_results.csv` | Best CV F1, best parameters and convergence-warning count per model |
| `07_mlp_convergence_curve.png` | MLP training-loss curve |
| `mlp_training_loss.csv` | Loss value per iteration |

### `outputs/evaluation/`
| File | Description |
|---|---|
| `model_performance_metrics.csv` | Test metrics for all models, sorted by F1 |
| `classification_reports.txt` | Full per-class report for each model |
| `04_confusion_matrices.png` | Confusion matrices of all models |
| `05_roc_curve_comparison.png` | ROC curves and AUC comparison |
| `06_metric_comparison.png` | Bar chart of all metrics |
| `test_set_predictions.csv` | Actual vs predicted labels for every test row |

---

## 11. Design Decisions

- **No data leakage.** The `StandardScaler` lives inside each `Pipeline`, so
  during cross-validation it is fitted on training folds only. The test set is
  touched exactly once, at the final evaluation.
- **Stratification everywhere.** Both the train/test split and the CV folds keep
  the authentic/fake ratio, which gives stable estimates.
- **F1 as the tuning metric.** It balances missed forgeries (recall) against
  false alarms (precision) for the positive *Fake* class.
- **Reproducibility.** A single `RANDOM_STATE = 42` seeds the split, CV
  shuffling and the MLP.
- **Convergence warnings are counted, not hidden.** They are suppressed on the
  console but captured during tuning and reported per model.
- **PCA only for visualisation.** It is never used to build model inputs.
- **Modular layout.** Each concern lives in one module with a small, documented
  interface, so team members can work and test independently.

---

## 12. Team Contributions

| Member | Load | Files | Responsibility |
|---|---|---|---|
| **M1** | Large | `src/evaluation.py`, `src/visualizations.py`, `src/svm_models.py` | Linear/Polynomial/RBF SVM pipelines and grids; test-set metrics, classification reports and saved predictions; confusion-matrix, ROC, metric-comparison and PCA plots |
| **M2** | Large | `src/mlp_model.py`, `src/model_training.py`, `src/__init__.py` | MLP pipeline, grid and architecture/convergence analysis; cross-validated tuning of all models with convergence-warning tracking; package setup |
| **M3** | Small | `src/data_loader.py`, `src/preprocessing.py` | Dataset loading and validation; stratified split and leakage-safe scaling pipeline builder |
| **M4** | Small | `src/eda.py`, `src/config.py` | Exploratory data analysis and figures; project-wide constants, paths, class names, warning filters and plot theme |
| **M5** | Small | `main.py`, `README.md` (and `requirements.txt`) | Pipeline orchestration, final summary and output listing; project documentation and dependency list |

### Interfaces between members

| Producer | Provides | Consumer |
|---|---|---|
| M4 `config.py` | Constants, paths, schema | all members |
| M3 `data_loader.py` | `load_dataset()` → DataFrame | M4 (`eda.py`), M3 (`preprocessing.py`), M5 (`main.py`) |
| M3 `preprocessing.py` | `prepare_data()`, `build_pipeline()` | M5 (`main.py`), M1 (`svm_models.py`), M2 (`mlp_model.py`) |
| M1 `svm_models.py` | `create_svm_searches()` | M2 (`model_training.py`) |
| M2 `mlp_model.py` | `create_mlp_search()`, `analyze_mlp()` | M2 (`model_training.py`), M5 (`main.py`) |
| M2 `model_training.py` | `tune_models()` → `fitted_models` | M1 (`evaluation.py`, `visualizations.py`), M5 (`main.py`) |
| M1 `evaluation.py` | `evaluate_models()`, `get_positive_class_scores()` | M1 (`visualizations.py`), M5 (`main.py`) |

---

## 13. Troubleshooting

| Problem | Fix |
|---|---|
| `FileNotFoundError: Dataset not found` | Put `data_banknote_authentication.txt` in `data/` or change `DATA_PATH` in `src/config.py` |
| `ModuleNotFoundError: No module named 'src'` | Run `python main.py` from the project root, not from inside `src/` |
| Figures block the program | Close each figure window, or run with `MPLBACKEND=Agg` |
| Tuning takes long | Expected for the polynomial SVM and MLP; shrink the grids in `svm_models.py` / `mlp_model.py` for a quick test |
| `ValueError` about labels or missing values | The data file is malformed; check it matches the format in section 2 |