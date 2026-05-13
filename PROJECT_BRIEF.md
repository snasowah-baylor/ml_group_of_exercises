# Project Brief — AI Principles ML Exercises

**Owner:** Stephen Sowah
**Course:** AI Principles, Baylor University
**Scope:** Coursework — small, standalone scikit-learn exercises. Not a package, not production code.

## Purpose

Work through the standard supervised-learning workflow on a series of small, well-known datasets so that the *pipeline* becomes second nature before the datasets get harder. Each script is one exercise; each exercise practices one or two new pieces of the pipeline.

## Scripts and What Each One Teaches

| Script | Dataset | Model | Concept being practiced |
|---|---|---|---|
| `iris.py` | Iris (150 samples, 4 features, 3 classes) | `KNeighborsClassifier` | End-to-end classification: split → fit → predict → score → confusion matrix → heatmap. Also: indexing predictions back into `target_names` for human-readable output. |
| `ml1.py` | Digits (1,797 8×8 grayscale digit images) | `KNeighborsClassifier` | Same KNN pipeline as Iris, but on image data — practices viewing samples with `plt.subplots` + `imshow` before training. |
| `ml2.py` | California housing | (regression — in progress) | Loading a regression dataset into a pandas `DataFrame`, configuring display options, sampling, and visualizing with seaborn. |
| `ml3.py` | HuggingFace `auto-mpg` | `LinearRegression` | First regression model; multi-feature input matrix built by hand from a dict; comparing actual vs. predicted with a scatter plot. |
| `diabetes.py` | scikit-learn diabetes | `LinearRegression` (stub) | Reading dataset metadata (`DESCR`), inspecting `.data.shape` and feature meaning, then fitting a regression and plotting the line. Currently unimplemented — TODO comments outline the steps. |

## The Mental Model This Project Is Building

By the end of these exercises the pattern should feel automatic:

1. **Load** — `load_X()` from `sklearn.datasets` (or HuggingFace for outside data).
2. **Inspect** — `.DESCR`, `.data.shape`, `.target.shape`, `.feature_names`, `.target_names`. Always look before you model.
3. **Split** — `train_test_split(X, y, random_state=...)`. Fixed `random_state` so results are reproducible across runs and grading.
4. **Fit** — instantiate the estimator, call `.fit(X_train, y_train)`.
5. **Predict & evaluate** —
   - Classification: `.predict()`, `.score()`, `confusion_matrix`, seaborn heatmap.
   - Regression: `.predict()`, scatter plot of actual vs. predicted, eventually `r2_score` / `mean_squared_error`.
6. **Visualize** — every exercise ends with a plot, because "the model works" isn't believed until it's seen.

## Recurring Mistakes Worth Watching For

These are bugs that have shown up in the current scripts; they're worth naming because the *category* of mistake will repeat:

- **Python literals vs. Python objects** — `NONE` (undefined name) vs. `None` (the singleton). Casing matters.
- **Typos in method names that only fail at runtime** — `samle` instead of `sample`, `tight_layout` (the function object) instead of `tight_layout()` (calling it). Linters / running the script catch these; reading doesn't.
- **Re-importing the same module under two names** — `import matplotlib.pyplot as plt2` *and* `as plt` in `ml1.py` is harmless but confusing; pick one alias per script.
- **Shadowing loop variables** — in `iris.py`, `for (predicted, expected) in zip(predicted, expected)` overwrites the arrays it's iterating over. Works here because it's the last use, but it's a footgun.

## What Comes Next (Suggested, Not Required)

Once the pipeline is automatic, the natural next steps for this kind of course are:
- **Model selection** — try `LogisticRegression`, `DecisionTreeClassifier`, `SVC` on Iris/Digits and compare scores.
- **Cross-validation** — replace single `train_test_split` with `cross_val_score` for a more honest estimate.
- **Hyperparameter search** — `GridSearchCV` over `n_neighbors` for KNN, `alpha` for regularized regression.
- **Regression metrics** — once `ml2.py` / `diabetes.py` are running, learn `r2_score`, `mean_squared_error`, residual plots.

## Working Conventions for This Repo

- Scripts stay flat — no `if __name__ == "__main__":`, no package structure, no test files.
- Bugs that block the script from running are the actual blocker for the assignment; fix those before any polish.
- Plots use `matplotlib` + `seaborn`. `plt.show()` is the last line; comment it out only while iterating.
- Environment is the local `.venv/` with pinned versions in `requirements.txt` — don't introduce libraries that aren't already installed without saying so.
