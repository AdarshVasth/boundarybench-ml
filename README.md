# BoundaryBench ML

An interactive local ML playground for **random Fourier features and nonlinear classification**. Compare a linear logistic classifier, the same logistic classifier after an explicit random RBF feature map, and an RBF-kernel support-vector classifier. Move a query point, inspect all three decisions, and compare their sampled decision regions with held-out points.

Uses actual trained scikit-learn classifiers on original generated geometric data. No account, API key, paid inference, external dataset or downloaded pretrained weights are required. Internet is needed to install dependencies; training and inference then run locally.

## Run locally

Tested on Python 3.12.16, Linux. Python 3.12 is recommended; other versions and platforms were not verified.

```bash
git clone https://github.com/AdarshVasth/boundarybench-ml.git
cd boundarybench-ml
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
python -m pip install -r requirements-tested.txt
python -m streamlit run app.py
```

Open the localhost URL printed by Streamlit. Select **Boundary to inspect**, then move **Query x** and **Query y**. The table reports all three model predictions; the region plot follows the selected model. The plot on the right displays held-out ground-truth labels. Download the evaluation audit from the expander.

```bash
python evaluate.py      # reproduce the committed data and results
python -m pytest -q    # model, mathematical, leakage and interface checks
python -m pip check
```

`requirements-tested.txt` is the exact tested environment, including transitive packages; `requirements.txt` supplies top-level ranges for a fresh resolver. scikit-learn >=1.10 is needed for the current LogisticRegression alpha API. The app retrains and caches small models in memory, binds to loopback and disables telemetry. It loads no pickle or external model file.

## Architecture

- `model.py`: original arc generator, input checks, train-only standardization, random Fourier mapping, three classifiers, evaluation and decision mesh.
- `app.py`: query controls, model selector, class table, decision-region/ground-truth plots and audit download.
- `evaluate.py`: deterministic CSV/JSON export.
- `tests/`: mathematical checks, fit-boundary spies, reproducibility, metric audits, invalid input and Streamlit interaction.
- `data/`: complete training points, held-out predictions, summary and protocol JSON.
- `docs/`: student learning guide and validation record.

### Models and feature map

One StandardScaler fits **training points only**. All three classifiers receive coordinates standardized with this same fitted scaler:

| Model | Representation | Training configuration |
|---|---|---|
| Linear logistic | Two standardized coordinates | LogisticRegression(alpha=1, solver='lbfgs', max_iter=1000) |
| Fourier logistic | 128 explicit random Fourier features | Same logistic configuration |
| RBF SVC | RBF kernel on standardized coordinates | SVC(C=1, gamma=1, kernel='rbf') |

`RBFSampler(gamma=1, n_components=128, random_state=29)` samples fixed random projection weights and phase offsets. For a standardized input z its feature map is:

```
phi(z) = sqrt(2 / 128) * cos(z @ W + b)
```

Dot products of these features approximate `exp(-gamma * ||z_i-z_j||²)`. The random feature map is **sampled, not learned from labels**; the logistic weights on its output are learned from the training labels. With explicit fixed gamma, fitting RBFSampler establishes dimensions and random weights, not a data-adaptive representation. It is fitted only on the training pipeline and never refitted on test data or query/grid points.

The comparison between linear and Fourier logistic isolates a change in representation while keeping the logistic configuration fixed. RBF SVC is an additional kernel reference: its hinge-loss objective and regularization convention differ, so Fourier logistic is not an approximation to this exact fitted SVC classifier. No probability calibration is performed; the interface displays class decisions only. Deprecated SVC probability settings and LogisticRegression C are not passed.

## Original data and fixed protocol

Each example is a point on one of two noisy interleaving arcs, with a fictional class label 0 or 1. These coordinates have no physical sensor or personal meaning. The generator alternates labels, samples an independent angle uniformly from [0, pi), and sets:

- Class 0: `(cos(angle), sin(angle))`.
- Class 1: `(1 - cos(angle), 0.5 - sin(angle))`.
- Independent Gaussian noise with standard deviation 0.16 is added to both coordinates, then the rows are shuffled.

Training uses **500 points, seed 29**; a separate generator call supplies **300 test points, seed 10029**. IDs include their seed and original row position; they are never model features. Both sets are balanced. No test fitting, parameter selection, dimension search or threshold tuning occurs. All parameters were fixed for this demonstration; there is no validation-based hyperparameter search.

### Measured results

| Model | Test accuracy | Balanced accuracy | Class-1 F1 | Mistakes / 300 |
|---|---:|---:|---:|---:|
| Linear logistic | 87.67% | 87.67% | 0.877076 | 37 |
| Fourier logistic | 98.00% | 98.00% | 0.979866 | 6 |
| RBF SVC | 98.33% | 98.33% | 0.983165 | 5 |

Balanced accuracy averages recall across the two true classes; it equals accuracy here because their test counts are equal. Class-1 F1 summarizes precision and recall for label 1, not an average over both labels. Full precision is recorded in `data/metrics.json` and all test predictions in `data/test_audit.csv`.

A separate approximation diagnostic compares the exact RBF matrix with `phi @ phi.T` on the **first 80 test points after the generator shuffle**, using the already fitted scaler/map. The mean absolute error over all 6,320 ordered off-diagonal entries is **0.05961041671814132**. Diagonal entries are excluded. This is a kernel-entry approximation error, not classification error, prediction confidence or a maximum-error guarantee. The same diagnostic points are not used for tuning.

## Limits and rights

- The curved synthetic geometry deliberately favors nonlinear methods. One fixed train/test split does not establish performance on any real application.
- Fourier approximation depends on the random seed, gamma, scaling and feature count. More features need not improve every finite-sample classification result.
- No timings, memory benchmarks or scalability experiments were performed. This project makes no claim that Fourier logistic is faster or smaller than SVC in the tested setting.
- The 40×40 mesh samples predicted classes; it is not a continuous contour. Regions outside the observed arcs are unsupported extrapolation, even when predictions look smooth.
- No uncertainty intervals, cross-validation, calibration, real sensor evaluation, deployment or manual cross-browser audit is claimed.
- Original code and generated points are MIT licensed; dependencies retain their own licenses. No external images, recordings, private files, credentials or proprietary samples are bundled.

Read [the learning guide](docs/LEARNING_GUIDE.md) for a one-hour study plan and [validation](docs/VALIDATION.md) for the checks actually run.

## Current official APIs

Checked on **12 December 2026**:

- [RBFSampler](https://scikit-learn.org/stable/modules/generated/sklearn.kernel_approximation.RBFSampler.html): explicit random RBF feature maps, gamma, component count and reproducible random state.
- [LogisticRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html): current alpha regularization and classifier fitting.
- [SVC](https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html): RBF kernel, gamma, C and class predictions.
