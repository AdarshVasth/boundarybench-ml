# Learn BoundaryBench in an hour

## 1. Observe the geometry (10 minutes)

Run the app. The two arcs cannot be separated perfectly by one straight line. Switch from linear logistic to Fourier logistic and inspect how the sampled regions bend. Class labels are fictional; the purpose is to understand representation choices.

## 2. Follow the train-only preprocessing (10 minutes)

Read fit in model.py. The scaler learns means and standard deviations from the 500 training points. The same fitted transform handles test data, grid points and the interactive query. Fitting a new scaler on those sets would change the coordinate system and leak information from evaluation.

## 3. Understand the random feature map (15 minutes)

A Gaussian/RBF kernel assigns similarity `exp(-gamma * distance²)` to two standardized points. At gamma 2, points [0,0] and [1,0] have similarity exp(-2). The hand-calculation test checks this.

RBFSampler samples weights and phases. Applying cosine creates 128 new coordinates. Their dot product approximates the RBF similarity. The map is random and reproducible, not trained on labels. Logistic regression then learns class weights in this richer space. The test reconstructs the cosine formula and compares the resulting Gram matrix against the exact kernel.

## 4. Interpret the comparisons (10 minutes)

Linear and Fourier logistic use the same regularization setting but different representations. RBF SVC uses another loss and regularization convention. Similar accuracy does not mean identical learned models. Kernel approximation error and classification error measure different things; inspect both in metrics.json.

## 5. Audit held-out mistakes (15 minutes)

Open test_audit.csv. Count errors for each model and reconstruct accuracy. The test split has 150 examples of each class, so balanced accuracy equals accuracy. The noise makes nearby classes overlap, and finite training also causes mistakes. A smooth decision region outside the arcs does not demonstrate reliable extrapolation.

## Internship questions

1. Why can a linear classifier in Fourier space make a nonlinear boundary in the original coordinates?
2. Which parameters are sampled, which are learned from data, and which are fixed by the programmer?
3. How does gamma affect RBF similarity?
4. Why must a fitted scaler and random map be reused at prediction time?
5. Why isn't Fourier logistic the same classifier as RBF SVC?
6. Does lower kernel-entry MAE guarantee better classification accuracy?
7. What experiment would justify a claim about speed or memory?

## Extend without test leakage

Before tuning feature count or gamma, create a separate training/validation/test protocol. Compare several preselected random map seeds and report their spread. Add nonlinear geometries not designed around these two arcs. Measure actual fit/prediction time and memory under controlled workloads before making scalability claims. Keep the final test set untouched until all choices are frozen; do not replace it with a favorable seed.
