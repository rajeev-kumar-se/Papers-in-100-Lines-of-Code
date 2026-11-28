# Classical Machine Learning: Seventy Years of Algorithmic Learning Evolution

The paper is a bibliometric survey of classical machine learning, so this folder
implements the survey's **algorithm taxonomy**, not its citation analysis. Every
algorithm in the taxonomy lives in one file, `classical_ml.py`, using only Python
and PyTorch: no NumPy, scikit-learn, SciPy, pandas, or plotting libraries.

A 55-algorithm taxonomy does not fit in 100 lines. The "100-line" spirit here is
that each algorithm keeps only its essential idea; the extra lines are split
search, numerical guards, and the shared `fit` / `predict` / `transform` API.

- Paper: [Classical Machine Learning: Seventy Years of Algorithmic Learning Evolution](https://arxiv.org/abs/2408.01747)
- Authors: Absalom E. Ezugwu, Yuh-Shan Ho, Ojonukpe S. Egwuche, Olufisayo S. Ekundayo, Annette Van Der Merwe, Apu K. Saha, Jayanta Pal
- `2024-08-03`

## Files

- `classical_ml.py` — all algorithms, grouped by taxonomy family, with interview-oriented comments
- `smoke_test.py` — one toy check per family (and a few harder cases)
- `requirements.txt` — PyTorch only

```bash
pip install -r requirements.txt
python smoke_test.py
```

## What is implemented

| Family | Algorithms |
| --- | --- |
| Classification | linear least-squares classifier, logistic regression, k-NN, linear SVM, decision tree, random forest, gradient boosting, AdaBoost, Gaussian naive Bayes, perceptron, QDA, SGD classifier, ridge classifier, lasso classifier, elastic-net classifier |
| Regression | linear, ridge, lasso, elastic net, polynomial, linear SVR, decision tree, random forest, gradient boosting, AdaBoost.R2, Bayesian linear regression, LARS, OMP, SGD regressor |
| Clustering | k-means, agglomerative/hierarchical, DBSCAN, mean shift, Gaussian mixture, BIRCH, OPTICS, affinity propagation |
| Dimensionality reduction | PCA, LDA, kernel PCA, factor analysis, FastICA, t-SNE, classical MDS, Isomap, LLE, NMF, UMAP |
| Ensembles | bagging, random forest, AdaBoost, gradient boosting, XGBoost, LightGBM, CatBoost, stacking, voting classifier/regressor |
| Anomaly detection | isolation forest, local outlier factor, one-class SVM |
| Association rules | Apriori, Eclat |

## Design

All estimators use tensors and a small, consistent API:

```python
import torch
from classical_ml import LogisticRegression

X = torch.randn(200, 5)
y = (X[:, 0] + X[:, 1] > 0).long()

model = LogisticRegression().fit(X, y)
model.predict(X)
model.predict_proba(X)
```

- `X` is `(n_samples, n_features)`; `y` is long for classification and float for regression.
- Supervised models expose `fit`, `predict`, and usually `predict_proba` or `transform`.
- Clustering models expose `fit`, `labels_`, and `predict` where a new point can be assigned.
- Decompositions expose `fit_transform` (and `transform` when out-of-sample projection is defined).
- Every randomized method takes a `seed`.

The comments explain the interview-level idea: the objective, the update, and the
one thing that makes the algorithm different from its neighbors in the taxonomy.

## Simplifications

The implementations are compact teaching versions of the real systems. The core
mechanism is present, but the following are intentionally reduced:

- **Linear SVM / SVR**: primal soft-margin and epsilon-insensitive objectives trained
  with gradient descent. No SMO or kernel trick. The one-class SVM does use an RBF
  kernel and solves its dual with projected gradient ascent on the simplex.
- **LARS**: implements the LARS path and stops after `n_nonzero` variables; it does
  not expose the full lasso path parameterized by `alpha`.
- **BIRCH**: clustering features plus agglomerative merging, without the in-memory
  CF tree and rebuilding logic.
- **OPTICS**: full reachability ordering, then DBSCAN-style extraction at `eps`.
- **XGBoost**: exact greedy second-order trees; no row/column subsampling or
  sparsity-aware split finding.
- **LightGBM**: histogram split finding, but depth-wise growth rather than leaf-wise.
- **CatBoost**: ordered target statistics for categorical columns and symmetric
  (oblivious) trees; no permutation-based ordered boosting.
- **t-SNE / UMAP**: exact O(n²) optimization for small datasets. t-SNE has no
  Barnes-Hut approximation; UMAP uses full repulsion instead of negative sampling.
- **Apriori / Eclat**: frequent itemsets and confidence rules; no lift/leverage
  pruning beyond the support and confidence thresholds.

These trade-offs keep each algorithm short enough to read in one sitting while
preserving the idea you would be asked to explain in an interview.
