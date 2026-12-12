# Validation — 12 December 2026

Executed locally on Python 3.12.16 (Linux), scikit-learn 1.10.0, numpy 2.5.5, pandas 3.1.2, Streamlit 1.68.0 and pytest 9.2.0. Exact dependencies are in requirements-tested.txt.

- `python evaluate.py`: trained the three real classifiers and exported the 500 training points, 300 held-out predictions and measured results.
- `python -m pytest -q`: **13 passed** in 2.31 seconds, including Streamlit AppTest query/model interactions.
- `python -m pip check`: no broken requirements.
- `python -m compileall -q model.py app.py evaluate.py tests`: succeeded.
- Started Streamlit on loopback port 8542, requested `/_stcore/health`, observed HTTP 200 with `ok`, then terminated the server.

Tests cover an exact two-point RBF calculation, positive semidefinite kernel sanity, train-only scaler/map/classifier fits and training targets, disjoint train/test IDs, no prediction/evaluation refitting, the explicit cosine map, the off-diagonal kernel diagnostic, metric recomputation, reproducibility and ID independence, model convergence, decision mesh shape and decisions, invalid input rejection, and executable UI reruns.

Test mistakes: linear logistic 37/300, Fourier logistic 6/300, RBF SVC 5/300. Kernel-entry MAE on the fixed 80-point probe was 0.05961041671814132. These are a single synthetic geometric experiment, not real-task accuracy or a scalability benchmark.

Health checks verify startup; AppTest separately exercises the interface. No manual cross-browser audit, hosted deployment, probability calibration, resource benchmark or other platform execution was verified.
