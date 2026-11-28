"""
Classical machine learning, from scratch, in one file.
https://www.alphaxiv.org/pdf/2408.01747
https://www.alphaxiv.org/pdf/2310.11470

Every algorithm in the taxonomy of "Classical Machine Learning: Seventy Years of
Algorithmic Learning Evolution" (arXiv:2408.01747), implemented with only Python
and PyTorch.  The style is deliberately uniform: fit / predict / transform, and
all data is a float tensor (n_samples, n_features).

The comments give the interview-level idea, not a textbook proof.  Several
large-scale systems (BIRCH, LightGBM, CatBoost, UMAP) are implemented in their
educationally important form and marked "simplified"; the core mechanism is real.
"""

from __future__ import annotations

import copy
import heapq
import math
from itertools import combinations, combinations_with_replacement

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _as_X(X):
    X = torch.as_tensor(X, dtype=torch.float32)
    return X.reshape(-1, 1) if X.ndim == 1 else X


def _as_y(y):
    y = torch.as_tensor(y)
    return y.reshape(-1).float() if y.is_floating_point() else y.reshape(-1).long()


def _bias(X):
    return torch.cat([X, torch.ones(X.shape[0], 1)], dim=1)


def _sqdist(X, Y):
    return torch.cdist(X, Y, p=2).pow(2)


def _one_hot(y, k):
    return F.one_hot(y.long(), k).float()


def _clone(est):
    return copy.deepcopy(est)


def _global_proba(est, X, classes, use_proba=True):
    """Align an estimator's (possibly subset) class probabilities to `classes`."""
    P = torch.zeros(len(X), len(classes))
    if use_proba and hasattr(est, "predict_proba"):
        p = est.predict_proba(X)
        for j, c in enumerate(getattr(est, "classes_", classes)):
            P[:, int(torch.searchsorted(classes, c))] += p[:, j]
    else:
        idx = torch.searchsorted(classes, est.predict(X)).unsqueeze(1)
        P.scatter_add_(1, idx, torch.ones(len(X), 1))
    return P


def _max_features(value, d):
    if value is None:
        return d
    if value == "sqrt":
        return max(1, int(math.sqrt(d)))
    if value == "log2":
        return max(1, int(math.log2(d)))
    if isinstance(value, float):
        return max(1, int(value * d))
    return max(1, min(d, int(value)))


def _weighted_median(values, weights):
    """Row-wise weighted median for (n_samples, n_estimators) predictions."""
    order = torch.argsort(values, dim=1)
    sorted_v = values.gather(1, order)
    sorted_w = weights.gather(1, order)
    cw = sorted_w.cumsum(1)
    idx = (cw >= 0.5 * cw[:, -1:]).float().argmax(1)
    return sorted_v[torch.arange(len(values)), idx]


# ---------------------------------------------------------------------------
# Classification
# ---------------------------------------------------------------------------


class LinearClassifier:
    """Least-squares classifier: regress one-hot targets, then take argmax."""

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y)
        self.classes_ = torch.unique(y)
        Y = _one_hot(torch.searchsorted(self.classes_, y), len(self.classes_))
        self.W_ = torch.linalg.lstsq(_bias(X), Y).solution
        return self

    def predict(self, X):
        return self.classes_[(_bias(_as_X(X)) @ self.W_).argmax(1)]


class LogisticRegression:
    """Multinomial logistic regression trained by full-batch gradient descent."""

    def __init__(self, lr=0.5, epochs=400, weight_decay=0.0):
        self.lr, self.epochs, self.weight_decay = lr, epochs, weight_decay

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y)
        self.classes_ = torch.unique(y)
        Y = _one_hot(torch.searchsorted(self.classes_, y), len(self.classes_))
        Xb = _bias(X)
        self.W_ = torch.zeros(Xb.shape[1], len(self.classes_))
        for _ in range(self.epochs):
            P = F.softmax(Xb @ self.W_, dim=1)
            grad = Xb.T @ (P - Y) / len(X)
            grad[:-1] += self.weight_decay * self.W_[:-1]
            self.W_ -= self.lr * grad
        return self

    def predict_proba(self, X):
        return F.softmax(_bias(_as_X(X)) @ self.W_, dim=1)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


class KNNClassifier:
    """Majority vote among the k nearest training points; no training phase."""

    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X_, self.y_ = _as_X(X), _as_y(y)
        self.classes_ = torch.unique(self.y_)
        return self

    def predict_proba(self, X):
        D = torch.cdist(_as_X(X), self.X_)
        idx = D.topk(min(self.k, len(self.X_)), largest=False).indices
        votes = torch.zeros(len(X), len(self.classes_))
        votes.scatter_add_(1, torch.searchsorted(self.classes_, self.y_[idx]),
                           torch.ones_like(idx, dtype=torch.float32))
        return votes / votes.sum(1, keepdim=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


class LinearSVM:
    """One-vs-rest soft-margin SVM: L2 weights + hinge loss, full-batch GD."""

    def __init__(self, C=1.0, lr=0.1, epochs=400):
        self.C, self.lr, self.epochs = C, lr, epochs

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y)
        self.classes_ = torch.unique(y)
        Xb = _bias(X)
        self.W_ = torch.zeros(Xb.shape[1], len(self.classes_))
        for c in range(len(self.classes_)):
            t = torch.where(y == self.classes_[c], 1.0, -1.0)
            w = torch.zeros(Xb.shape[1])
            for _ in range(self.epochs):
                margin = t * (Xb @ w)
                grad = w.clone()
                grad[-1] = 0
                grad += self.C * Xb.T @ (-t * (margin < 1).float()) / len(X)
                w -= self.lr * grad
            self.W_[:, c] = w
        return self

    def predict(self, X):
        return self.classes_[(_bias(_as_X(X)) @ self.W_).argmax(1)]


class DecisionTree:
    """CART: greedily split on the feature/threshold with the largest impurity drop."""

    def __init__(self, task="classification", max_depth=8, min_samples_split=2,
                 min_samples_leaf=1, max_features=None, n_thresholds=32, seed=0):
        self.task = task
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.n_thresholds = n_thresholds
        self.seed = seed

    def fit(self, X, y, sample_weight=None):
        X = _as_X(X)
        if self.task == "classification":
            y = _as_y(y)
            self.classes_ = torch.unique(y)
            y = torch.searchsorted(self.classes_, y)
        else:
            y = _as_y(y).float()
        w = torch.ones(len(X)) if sample_weight is None else torch.as_tensor(
            sample_weight, dtype=torch.float32).reshape(-1)
        self.n_features_ = X.shape[1]
        self.feature_importances_ = torch.zeros(self.n_features_)
        torch.manual_seed(self.seed)
        self.root_ = self._grow(X, y, w, 0)
        if self.feature_importances_.sum() > 0:
            self.feature_importances_ /= self.feature_importances_.sum()
        return self

    def _impurity(self, y, w):
        if self.task == "classification":
            counts = torch.zeros(len(self.classes_)).scatter_add_(0, y, w)
            p = counts / counts.sum()
            return 1.0 - (p * p).sum()
        mean = (w * y).sum() / w.sum()
        return (w * (y - mean).pow(2)).sum() / w.sum()

    def _grow(self, X, y, w, depth):
        n = len(y)
        if self.task == "classification":
            counts = torch.zeros(len(self.classes_)).scatter_add_(0, y, w)
            leaf = {"proba": counts / counts.sum()}
            pure = counts.max() == counts.sum()
        else:
            leaf = {"value": (w * y).sum() / w.sum()}
            pure = (y - leaf["value"]).abs().max() < 1e-12
        if depth >= self.max_depth or n < self.min_samples_split or pure:
            return leaf
        split = self._best_split(X, y, w)
        if split is None:
            return leaf
        f, t, gain = split
        mask = X[:, f] <= t
        if mask.sum() < self.min_samples_leaf or (~mask).sum() < self.min_samples_leaf:
            return leaf
        self.feature_importances_[f] += gain
        return {"feat": f, "thr": t,
                "left": self._grow(X[mask], y[mask], w[mask], depth + 1),
                "right": self._grow(X[~mask], y[~mask], w[~mask], depth + 1)}

    def _best_split(self, X, y, w):
        d = X.shape[1]
        feats = torch.arange(d)
        if self.max_features is not None:
            k = _max_features(self.max_features, d)
            feats = feats[torch.randperm(d)[:k]]
        parent = self._impurity(y, w)
        total_w = w.sum()
        best_gain, best = 0.0, None
        for f in feats:
            order = torch.argsort(X[:, f])
            xs, ys, ws = X[order, f], y[order], w[order]
            m = len(xs)
            q = torch.linspace(0, m - 1, min(m, self.n_thresholds + 2)).long().unique()
            q = q[q < m - 1]
            q = q[xs[q] < xs[q + 1]]
            if len(q) == 0:
                continue
            wl, wr = ws.cumsum(0)[q], total_w - ws.cumsum(0)[q]
            if self.task == "classification":
                oh = _one_hot(ys, len(self.classes_)) * ws[:, None]
                cl, cr = oh.cumsum(0)[q], oh.sum(0) - oh.cumsum(0)[q]
                gl = 1.0 - (cl / wl[:, None]).pow(2).sum(1)
                gr = 1.0 - (cr / wr[:, None]).pow(2).sum(1)
            else:
                sw, swy = ws.cumsum(0)[q], (ws * ys).cumsum(0)[q]
                swy2 = (ws * ys * ys).cumsum(0)[q]
                gl = swy2 / sw - (swy / sw).pow(2)
                sr, sry = total_w - sw, (ws * ys).sum() - swy
                sry2 = (ws * ys * ys).sum() - swy2
                gr = sry2 / sr - (sry / sr).pow(2)
            gains = parent - (wl * gl + wr * gr) / total_w
            j = gains.argmax()
            if gains[j] > best_gain:
                best_gain = float(gains[j])
                best = (int(f), float((xs[q[j]] + xs[q[j] + 1]) / 2), best_gain)
        return best

    def _leaf(self, x, node):
        while "feat" in node:
            node = node["left"] if x[node["feat"]] <= node["thr"] else node["right"]
        return node

    def predict_proba(self, X):
        leaves = [self._leaf(x, self.root_) for x in _as_X(X)]
        return torch.stack([leaf["proba"] for leaf in leaves])

    def predict(self, X):
        if self.task == "classification":
            return self.classes_[self.predict_proba(X).argmax(1)]
        leaves = [self._leaf(x, self.root_) for x in _as_X(X)]
        return torch.stack([leaf["value"] for leaf in leaves])


class DecisionTreeClassifier(DecisionTree):
    def __init__(self, **kw):
        super().__init__(task="classification", **kw)


class DecisionTreeRegressor(DecisionTree):
    def __init__(self, **kw):
        super().__init__(task="regression", **kw)


class RandomForest:
    """Bagged CART trees with a random feature subset at every split."""

    def __init__(self, n_estimators=25, task="classification", max_depth=8,
                 max_features="sqrt", min_samples_leaf=1, seed=0):
        self.n_estimators, self.task = n_estimators, task
        self.max_depth, self.max_features = max_depth, max_features
        self.min_samples_leaf, self.seed = min_samples_leaf, seed

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y)
        self.classes_ = torch.unique(y) if self.task == "classification" else None
        self.trees_ = []
        for i in range(self.n_estimators):
            g = torch.Generator().manual_seed(self.seed + i)
            idx = torch.randint(len(X), (len(X),), generator=g)
            if self.task == "classification" and len(torch.unique(y[idx])) < 2:
                continue
            tree = DecisionTree(task=self.task, max_depth=self.max_depth,
                                max_features=self.max_features,
                                min_samples_leaf=self.min_samples_leaf, seed=self.seed + i)
            tree.fit(X[idx], y[idx])
            self.trees_.append(tree)
        return self

    def predict_proba(self, X):
        P = torch.zeros(len(X), len(self.classes_))
        for tree in self.trees_:
            cols = torch.searchsorted(self.classes_, tree.classes_)
            P[:, cols] += tree.predict_proba(X)
        return P / len(self.trees_)

    def predict(self, X):
        if self.task == "classification":
            return self.classes_[self.predict_proba(X).argmax(1)]
        return torch.stack([t.predict(X) for t in self.trees_]).mean(0)


class RandomForestClassifier(RandomForest):
    def __init__(self, **kw):
        super().__init__(task="classification", **kw)


class RandomForestRegressor(RandomForest):
    def __init__(self, **kw):
        super().__init__(task="regression", **kw)


class GradientBoostingClassifier:
    """Stagewise additive model: each tree fits the negative gradient of log-loss."""

    def __init__(self, n_estimators=50, lr=0.1, max_depth=3, seed=0):
        self.n_estimators, self.lr, self.max_depth, self.seed = n_estimators, lr, max_depth, seed

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y)
        self.classes_ = torch.unique(y)
        k = len(self.classes_)
        Y = _one_hot(torch.searchsorted(self.classes_, y), k)
        priors = Y.mean(0).clamp_min(1e-6)
        self.F0_ = priors.log()
        F = self.F0_.repeat(len(X), 1)
        self.trees_ = []
        for _ in range(self.n_estimators):
            P = F.softmax(1)
            round_trees = []
            for c in range(k):
                tree = DecisionTreeRegressor(max_depth=self.max_depth, seed=self.seed)
                tree.fit(X, Y[:, c] - P[:, c])
                F[:, c] += self.lr * tree.predict(X)
                round_trees.append(tree)
            self.trees_.append(round_trees)
        return self

    def predict_proba(self, X):
        F = self.F0_.repeat(len(X), 1)
        for round_trees in self.trees_:
            for c, tree in enumerate(round_trees):
                F[:, c] += self.lr * tree.predict(X)
        return F.softmax(1)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


class AdaBoostClassifier:
    """SAMME: reweight misclassified points and vote with alpha = log((1-e)/e)+log(K-1)."""

    def __init__(self, n_estimators=30, max_depth=1, lr=1.0, seed=0):
        self.n_estimators, self.max_depth, self.lr, self.seed = n_estimators, max_depth, lr, seed

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y)
        self.classes_ = torch.unique(y)
        y = torch.searchsorted(self.classes_, y)
        k = len(self.classes_)
        w = torch.ones(len(X)) / len(X)
        self.trees_, self.alphas_ = [], []
        for m in range(self.n_estimators):
            tree = DecisionTreeClassifier(max_depth=self.max_depth, seed=self.seed + m)
            tree.fit(X, self.classes_[y], sample_weight=w)
            pred = torch.searchsorted(self.classes_, tree.predict(X))
            err = (w * (pred != y).float()).sum().clamp(1e-9, 1 - 1e-9)
            if err >= 1 - 1 / k:
                break
            alpha = torch.log((1 - err) / err) + math.log(k - 1)
            w *= torch.exp(alpha * (pred != y).float())
            w /= w.sum()
            self.trees_.append(tree)
            self.alphas_.append(alpha)
        return self

    def predict(self, X):
        scores = torch.zeros(len(X), len(self.classes_))
        for tree, alpha in zip(self.trees_, self.alphas_):
            idx = torch.searchsorted(self.classes_, tree.predict(X)).unsqueeze(1)
            scores.scatter_add_(1, idx, alpha.expand(len(X), 1))
        return self.classes_[scores.argmax(1)]


class GaussianNB:
    """Naive Bayes with per-class Gaussian likelihoods and a shared prior."""

    def __init__(self, var_smoothing=1e-6):
        self.var_smoothing = var_smoothing

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y)
        self.classes_ = torch.unique(y)
        self.mean_, self.var_, self.prior_ = [], [], []
        for c in self.classes_:
            Xc = X[y == c]
            self.mean_.append(Xc.mean(0))
            self.var_.append(Xc.var(0, unbiased=False) + self.var_smoothing * X.var(0, unbiased=False).mean())
            self.prior_.append(len(Xc) / len(X))
        self.mean_ = torch.stack(self.mean_)
        self.var_ = torch.stack(self.var_)
        self.prior_ = torch.tensor(self.prior_)
        return self

    def _joint(self, X):
        return torch.stack([
            -0.5 * (((X - m).pow(2) / v) + v.log() + math.log(2 * math.pi)).sum(1) + p.log()
            for m, v, p in zip(self.mean_, self.var_, self.prior_)
        ], 1)

    def predict(self, X):
        return self.classes_[self._joint(_as_X(X)).argmax(1)]


class Perceptron:
    """Mistake-driven linear classifier: add x to the true class, subtract from the winner."""

    def __init__(self, lr=1.0, epochs=100):
        self.lr, self.epochs = lr, epochs

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y)
        self.classes_ = torch.unique(y)
        yi = torch.searchsorted(self.classes_, y)
        Xb = _bias(X)
        self.W_ = torch.zeros(Xb.shape[1], len(self.classes_))
        for _ in range(self.epochs):
            pred = (Xb @ self.W_).argmax(1)
            wrong = pred != yi
            if not wrong.any():
                break
            Xw = Xb[wrong]
            self.W_.index_add_(1, yi[wrong], self.lr * Xw.T)
            self.W_.index_add_(1, pred[wrong], -self.lr * Xw.T)
        return self

    def predict(self, X):
        return self.classes_[(_bias(_as_X(X)) @ self.W_).argmax(1)]


class QDA:
    """Quadratic discriminant analysis: class-specific Gaussian covariance."""

    def __init__(self, reg=1e-4):
        self.reg = reg

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y)
        self.classes_ = torch.unique(y)
        self.means_, self.covs_, self.priors_ = [], [], []
        for c in self.classes_:
            Xc = X[y == c]
            diff = Xc - Xc.mean(0)
            cov = diff.T @ diff / max(1, len(Xc) - 1)
            self.means_.append(Xc.mean(0))
            self.covs_.append(cov + self.reg * torch.eye(X.shape[1]))
            self.priors_.append(len(Xc) / len(X))
        return self

    def _score(self, X):
        out = []
        for m, cov, p in zip(self.means_, self.covs_, self.priors_):
            diff = X - m
            L = torch.linalg.cholesky(cov)
            sol = torch.cholesky_solve(diff.T, L).T
            maha = (diff * sol).sum(1)
            logdet = 2 * torch.log(torch.diagonal(L)).sum()
            out.append(-0.5 * (maha + logdet + X.shape[1] * math.log(2 * math.pi)) + math.log(p))
        return torch.stack(out, 1)

    def predict(self, X):
        return self.classes_[self._score(_as_X(X)).argmax(1)]


class SGDClassifier:
    """Linear classifier trained one sample at a time with logistic or hinge loss."""

    def __init__(self, loss="log_loss", lr=0.05, epochs=100, alpha=1e-4, seed=0):
        self.loss, self.lr, self.epochs, self.alpha, self.seed = loss, lr, epochs, alpha, seed

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y)
        self.classes_ = torch.unique(y)
        yi = torch.searchsorted(self.classes_, y)
        Xb = _bias(X)
        k = len(self.classes_)
        self.W_ = torch.zeros(Xb.shape[1], k)
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            for i in torch.randperm(len(X), generator=g):
                score = Xb[i] @ self.W_
                if self.loss == "log_loss":
                    grad = F.softmax(score, 0) - _one_hot(yi[i:i + 1], k)[0]
                else:
                    grad = torch.zeros(k)
                    other = score.clone()
                    other[yi[i]] = -float("inf")
                    j = int(other.argmax())
                    if score[yi[i]] - other[j] < 1:
                        grad[yi[i]], grad[j] = -1.0, 1.0
                self.W_ -= self.lr * (torch.outer(Xb[i], grad) + self.alpha * self.W_)
        return self

    def predict(self, X):
        return self.classes_[(_bias(_as_X(X)) @ self.W_).argmax(1)]


class RidgeClassifier:
    """One-vs-rest ridge regression on one-hot targets."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y)
        self.classes_ = torch.unique(y)
        Y = _one_hot(torch.searchsorted(self.classes_, y), len(self.classes_))
        Xb = _bias(X)
        reg = self.alpha * torch.eye(Xb.shape[1])
        reg[-1, -1] = 0
        self.W_ = torch.linalg.solve(Xb.T @ Xb + reg, Xb.T @ Y)
        return self

    def predict(self, X):
        return self.classes_[(_bias(_as_X(X)) @ self.W_).argmax(1)]


def _cd_linear(X, y, alpha, l1_ratio=1.0, n_iter=300, tol=1e-7):
    """Coordinate descent for L1/L2-regularized least squares (bias unpenalized)."""
    Xb, y = _bias(X), y.float()
    n, d = Xb.shape
    w = torch.zeros(d)
    col_sq = (Xb * Xb).sum(0).clamp_min(1e-12)
    l1, l2 = alpha * l1_ratio, alpha * (1 - l1_ratio)
    for _ in range(n_iter):
        old = w.clone()
        for j in range(d):
            r = y - Xb @ w + Xb[:, j] * w[j]
            rho = Xb[:, j] @ r
            if j == d - 1:
                w[j] = rho / col_sq[j]
            else:
                w[j] = math.copysign(max(abs(rho) - l1, 0.0), rho) / (col_sq[j] + l2)
        if (w - old).abs().max() < tol:
            break
    return w


class LassoClassifier:
    """One-vs-rest Lasso (L1 logistic surrogate) using coordinate descent."""

    def __init__(self, alpha=0.1):
        self.alpha = alpha

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y)
        self.classes_ = torch.unique(y)
        Y = _one_hot(torch.searchsorted(self.classes_, y), len(self.classes_))
        self.W_ = torch.stack([_cd_linear(X, Y[:, c], self.alpha) for c in range(len(self.classes_))], 1)
        return self

    def predict(self, X):
        return self.classes_[(_bias(_as_X(X)) @ self.W_).argmax(1)]


class ElasticNetClassifier:
    """One-vs-rest elastic net: L1 + L2 penalty controlled by l1_ratio."""

    def __init__(self, alpha=0.1, l1_ratio=0.5):
        self.alpha, self.l1_ratio = alpha, l1_ratio

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y)
        self.classes_ = torch.unique(y)
        Y = _one_hot(torch.searchsorted(self.classes_, y), len(self.classes_))
        self.W_ = torch.stack([_cd_linear(X, Y[:, c], self.alpha, self.l1_ratio)
                               for c in range(len(self.classes_))], 1)
        return self

    def predict(self, X):
        return self.classes_[(_bias(_as_X(X)) @ self.W_).argmax(1)]


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------


class LinearRegression:
    """Ordinary least squares via the pseudoinverse (torch.linalg.lstsq)."""

    def fit(self, X, y):
        self.w_ = torch.linalg.lstsq(_bias(_as_X(X)), _as_y(y).float()).solution
        return self

    def predict(self, X):
        return _bias(_as_X(X)) @ self.w_


class RidgeRegression:
    """L2-regularized least squares: solve (X'X + alpha I) w = X'y."""

    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        Xb = _bias(_as_X(X))
        reg = self.alpha * torch.eye(Xb.shape[1])
        reg[-1, -1] = 0
        self.w_ = torch.linalg.solve(Xb.T @ Xb + reg, Xb.T @ _as_y(y).float())
        return self

    def predict(self, X):
        return _bias(_as_X(X)) @ self.w_


class LassoRegression:
    """L1-regularized least squares via cyclic coordinate descent."""

    def __init__(self, alpha=0.1):
        self.alpha = alpha

    def fit(self, X, y):
        self.w_ = _cd_linear(_as_X(X), _as_y(y), self.alpha, 1.0)
        return self

    def predict(self, X):
        return _bias(_as_X(X)) @ self.w_


class ElasticNetRegression:
    """L1 + L2 regression; l1_ratio=1 is Lasso, 0 is Ridge."""

    def __init__(self, alpha=0.1, l1_ratio=0.5):
        self.alpha, self.l1_ratio = alpha, l1_ratio

    def fit(self, X, y):
        self.w_ = _cd_linear(_as_X(X), _as_y(y), self.alpha, self.l1_ratio)
        return self

    def predict(self, X):
        return _bias(_as_X(X)) @ self.w_


class PolynomialRegression:
    """Expand x into all monomials up to degree d, then fit ordinary least squares."""

    def __init__(self, degree=2):
        self.degree = degree

    def _expand(self, X):
        cols = []
        for deg in range(1, self.degree + 1):
            for combo in combinations_with_replacement(range(X.shape[1]), deg):
                cols.append(X[:, combo].prod(1))
        return torch.stack(cols, 1)

    def fit(self, X, y):
        self.model_ = LinearRegression().fit(self._expand(_as_X(X)), y)
        return self

    def predict(self, X):
        return self.model_.predict(self._expand(_as_X(X)))


class SVR:
    """Linear epsilon-insensitive SVR: ignore errors inside the tube, L2 weights."""

    def __init__(self, C=1.0, epsilon=0.1, lr=0.05, epochs=500):
        self.C, self.epsilon, self.lr, self.epochs = C, epsilon, lr, epochs

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y).float()
        Xb = _bias(X)
        self.w_ = torch.zeros(Xb.shape[1])
        for _ in range(self.epochs):
            err = Xb @ self.w_ - y
            active = (err.abs() > self.epsilon).float() * err.sign()
            grad = self.w_.clone()
            grad[-1] = 0
            grad += self.C * Xb.T @ active / len(X)
            self.w_ -= self.lr * grad
        return self

    def predict(self, X):
        return _bias(_as_X(X)) @ self.w_


class GradientBoostingRegressor:
    """Fit each tree to the current residual; shrink every step by lr."""

    def __init__(self, n_estimators=50, lr=0.1, max_depth=3, seed=0):
        self.n_estimators, self.lr, self.max_depth, self.seed = n_estimators, lr, max_depth, seed

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y).float()
        self.base_ = y.mean()
        pred = self.base_.repeat(len(X))
        self.trees_ = []
        for i in range(self.n_estimators):
            tree = DecisionTreeRegressor(max_depth=self.max_depth, seed=self.seed + i)
            tree.fit(X, y - pred)
            pred += self.lr * tree.predict(X)
            self.trees_.append(tree)
        return self

    def predict(self, X):
        X = _as_X(X)
        out = self.base_.repeat(len(X))
        for tree in self.trees_:
            out += self.lr * tree.predict(X)
        return out


class AdaBoostRegressor:
    """AdaBoost.R2: later trees focus on points with large relative error."""

    def __init__(self, n_estimators=30, max_depth=3, seed=0):
        self.n_estimators, self.max_depth, self.seed = n_estimators, max_depth, seed

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y).float()
        w = torch.ones(len(X)) / len(X)
        self.trees_, self.alphas_ = [], []
        for i in range(self.n_estimators):
            tree = DecisionTreeRegressor(max_depth=self.max_depth, seed=self.seed + i)
            tree.fit(X, y, sample_weight=w)
            pred = tree.predict(X)
            err = (pred - y).abs()
            loss = err / err.max().clamp_min(1e-12)
            avg = (w * loss).sum().clamp(1e-9, 1 - 1e-9)
            if avg >= 0.5:
                break
            beta = (avg / (1 - avg)).clamp(1e-9, 1 - 1e-9)
            w *= beta.pow(1 - loss)
            w /= w.sum()
            self.trees_.append(tree)
            self.alphas_.append(-beta.log())
        return self

    def predict(self, X):
        preds = torch.stack([t.predict(X) for t in self.trees_], 1)
        w = torch.stack(self.alphas_).expand(len(preds), -1)
        return _weighted_median(preds, w)


class BayesianRegression:
    """Conjugate Bayesian linear regression; predictive variance includes noise."""

    def __init__(self, alpha=1.0, beta=1.0):
        self.alpha, self.beta = alpha, beta

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y).float()
        self.y_mean_ = y.mean()
        Xb, yc = _bias(X), y - self.y_mean_
        prec = self.alpha * torch.eye(Xb.shape[1]) + self.beta * Xb.T @ Xb
        self.cov_ = torch.linalg.inv(prec)
        self.w_ = self.beta * self.cov_ @ Xb.T @ yc
        return self

    def predict(self, X, return_std=False):
        Xb = _bias(_as_X(X))
        mean = Xb @ self.w_ + self.y_mean_
        if not return_std:
            return mean
        var = 1 / self.beta + (Xb @ self.cov_ * Xb).sum(1)
        return mean, var.sqrt()


class LarsLasso:
    """Least-angle regression: add the variable most correlated with the residual,
    then move along the equiangular direction until another variable ties."""

    def __init__(self, n_nonzero=None, tol=1e-8):
        self.n_nonzero, self.tol = n_nonzero, tol

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y).float()
        self.x_mean_, self.y_mean_ = X.mean(0), y.mean()
        Xc, yc = X - self.x_mean_, y - self.y_mean_
        n, d = Xc.shape
        mu = torch.zeros(n)
        beta = torch.zeros(d)
        active, signs = [], []
        max_steps = self.n_nonzero or d
        for _ in range(max_steps):
            c = Xc.T @ (yc - mu)
            corr = c.abs().clone()
            corr[active] = -1
            C = corr.max()
            if C < self.tol:
                break
            j = int(corr.argmax())
            active.append(j)
            signs.append(1.0 if c[j] >= 0 else -1.0)
            XA = Xc[:, active] * torch.tensor(signs)
            G = XA.T @ XA
            inv = torch.linalg.inv(G + 1e-10 * torch.eye(len(active)))
            ones = torch.ones(len(active))
            A = 1.0 / torch.sqrt(ones @ inv @ ones)
            w = inv @ ones * A
            u = XA @ w
            a = Xc.T @ u
            if len(active) == d:
                gamma = C / A
            else:
                rest = [k for k in range(d) if k not in active]
                cand = []
                for k in rest:
                    for num, den in ((C - c[k], A - a[k]), (C + c[k], A + a[k])):
                        if den > self.tol and num > 0:
                            cand.append(num / den)
                gamma = min(cand) if cand else C / A
            mu += gamma * u
            beta[active] += gamma * torch.tensor(signs) * w
        self.coef_ = beta
        self.intercept_ = self.y_mean_ - self.x_mean_ @ beta
        return self

    def predict(self, X):
        return _as_X(X) @ self.coef_ + self.intercept_


class OMP:
    """Orthogonal matching pursuit: greedily pick the column most correlated with
    the residual, then re-solve least squares on the selected support."""

    def __init__(self, n_nonzero=5, tol=1e-8):
        self.n_nonzero, self.tol = n_nonzero, tol

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y).float()
        self.x_mean_, self.y_mean_ = X.mean(0), y.mean()
        Xc, yc = X - self.x_mean_, y - self.y_mean_
        active, residual = [], yc.clone()
        for _ in range(min(self.n_nonzero, X.shape[1])):
            corr = (Xc.T @ residual).abs()
            corr[active] = -1
            active.append(int(corr.argmax()))
            coef = torch.linalg.lstsq(Xc[:, active], yc).solution
            residual = yc - Xc[:, active] @ coef
            if residual.norm() < self.tol:
                break
        self.coef_ = torch.zeros(X.shape[1])
        self.coef_[active] = coef
        self.intercept_ = self.y_mean_ - self.x_mean_ @ self.coef_
        return self

    def predict(self, X):
        return _as_X(X) @ self.coef_ + self.intercept_


class SGDRegressor:
    """Stochastic gradient descent on squared error with L2 regularization."""

    def __init__(self, lr=0.01, epochs=100, alpha=1e-4, seed=0):
        self.lr, self.epochs, self.alpha, self.seed = lr, epochs, alpha, seed

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y).float()
        Xb = _bias(X)
        self.w_ = torch.zeros(Xb.shape[1])
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            for i in torch.randperm(len(X), generator=g):
                err = Xb[i] @ self.w_ - y[i]
                grad = err * Xb[i]
                grad[:-1] += self.alpha * self.w_[:-1]
                self.w_ -= self.lr * grad
        return self

    def predict(self, X):
        return _bias(_as_X(X)) @ self.w_


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------


class KMeans:
    """Lloyd's algorithm with k-means++ seeding; minimize within-cluster SSE."""

    def __init__(self, n_clusters=3, n_iter=100, tol=1e-4, seed=0):
        self.n_clusters, self.n_iter, self.tol, self.seed = n_clusters, n_iter, tol, seed

    def _init(self, X, g):
        centers = [X[torch.randint(len(X), (1,), generator=g)]]
        for _ in range(1, self.n_clusters):
            d2 = _sqdist(X, torch.cat(centers)).min(1).values
            if d2.sum() <= 0:
                centers.append(X[torch.randint(len(X), (1,), generator=g)])
            else:
                centers.append(X[torch.multinomial(d2, 1, generator=g)])
        return torch.cat(centers)

    def fit(self, X):
        X = _as_X(X)
        g = torch.Generator().manual_seed(self.seed)
        self.cluster_centers_ = self._init(X, g)
        for _ in range(self.n_iter):
            labels = torch.cdist(X, self.cluster_centers_).argmin(1)
            new = self.cluster_centers_.clone()
            for j in range(self.n_clusters):
                members = X[labels == j]
                if len(members):
                    new[j] = members.mean(0)
                else:
                    new[j] = X[torch.randint(len(X), (1,), generator=g)]
            if (new - self.cluster_centers_).norm() < self.tol:
                self.cluster_centers_ = new
                break
            self.cluster_centers_ = new
        self.labels_ = torch.cdist(X, self.cluster_centers_).argmin(1)
        self.inertia_ = _sqdist(X, self.cluster_centers_[self.labels_]).sum()
        return self

    def predict(self, X):
        return torch.cdist(_as_X(X), self.cluster_centers_).argmin(1)

    def fit_predict(self, X):
        return self.fit(X).labels_


class AgglomerativeClustering:
    """Bottom-up merging; Ward minimizes the increase in within-cluster SSE."""

    def __init__(self, n_clusters=3, linkage="ward"):
        self.n_clusters, self.linkage = n_clusters, linkage

    def _distance(self, X, a, b):
        if self.linkage == "single":
            return torch.cdist(X[a], X[b]).min()
        if self.linkage == "complete":
            return torch.cdist(X[a], X[b]).max()
        if self.linkage == "average":
            return torch.cdist(X[a], X[b]).mean()
        ma, mb = X[a].mean(0), X[b].mean(0)
        return len(a) * len(b) / (len(a) + len(b)) * (ma - mb).pow(2).sum()

    def fit(self, X):
        X = _as_X(X)
        clusters = [[i] for i in range(len(X))]
        while len(clusters) > self.n_clusters:
            best = (None, None, float("inf"))
            for i in range(len(clusters)):
                for j in range(i + 1, len(clusters)):
                    d = float(self._distance(X, clusters[i], clusters[j]))
                    if d < best[2]:
                        best = (i, j, d)
            i, j, _ = best
            clusters[i] += clusters[j]
            clusters.pop(j)
        self.labels_ = torch.zeros(len(X), dtype=torch.long)
        for c, members in enumerate(clusters):
            self.labels_[members] = c
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_


class DBSCAN:
    """Density clustering: core points have min_samples neighbors within eps;
    clusters are connected components of core points plus their border points."""

    def __init__(self, eps=0.5, min_samples=5):
        self.eps, self.min_samples = eps, min_samples

    def fit(self, X):
        X = _as_X(X)
        D = torch.cdist(X, X)
        neighbors = D <= self.eps
        core = neighbors.sum(1) >= self.min_samples
        labels = torch.full((len(X),), -1, dtype=torch.long)
        cluster = 0
        for i in range(len(X)):
            if labels[i] != -1 or not core[i]:
                continue
            stack = [i]
            labels[i] = cluster
            while stack:
                j = stack.pop()
                if not core[j]:
                    continue
                for k in neighbors[j].nonzero().flatten().tolist():
                    if labels[k] == -1:
                        labels[k] = cluster
                        stack.append(k)
            cluster += 1
        self.labels_ = labels
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_


class MeanShift:
    """Mode seeking: repeatedly replace each point by the mean of its bandwidth
    neighborhood, then merge modes that land close together."""

    def __init__(self, bandwidth=None, tol=1e-3, max_iter=100):
        self.bandwidth, self.tol, self.max_iter = bandwidth, tol, max_iter

    def fit(self, X):
        X = _as_X(X)
        if self.bandwidth is None:
            self.bandwidth = float(torch.cdist(X, X).median())
        modes = []
        for x in X:
            for _ in range(self.max_iter):
                mask = torch.cdist(x[None], X)[0] <= self.bandwidth
                new = X[mask].mean(0)
                if (new - x).norm() < self.tol:
                    x = new
                    break
                x = new
            modes.append(x)
        modes = torch.stack(modes)
        centers = []
        for m in modes:
            if not centers or torch.cdist(m[None], torch.stack(centers)).min() > self.bandwidth / 2:
                centers.append(m)
        self.cluster_centers_ = torch.stack(centers)
        self.labels_ = torch.cdist(X, self.cluster_centers_).argmin(1)
        return self

    def predict(self, X):
        return torch.cdist(_as_X(X), self.cluster_centers_).argmin(1)

    def fit_predict(self, X):
        return self.fit(X).labels_


class GaussianMixture:
    """EM for a mixture of full-covariance Gaussians: E-step responsibilities,
    M-step weighted means/covariances."""

    def __init__(self, n_components=3, n_iter=100, tol=1e-5, reg=1e-4, seed=0):
        self.n_components, self.n_iter = n_components, n_iter
        self.tol, self.reg, self.seed = tol, reg, seed

    def _log_prob(self, X):
        out = []
        for w, m, cov in zip(self.weights_, self.means_, self.covs_):
            diff = X - m
            L = torch.linalg.cholesky(cov)
            sol = torch.cholesky_solve(diff.T, L).T
            maha = (diff * sol).sum(1)
            logdet = 2 * torch.log(torch.diagonal(L)).sum()
            out.append(-0.5 * (maha + logdet + X.shape[1] * math.log(2 * math.pi)) + w.log())
        return torch.stack(out, 1)

    def fit(self, X):
        X = _as_X(X)
        n, d = X.shape
        km = KMeans(self.n_components, seed=self.seed).fit(X)
        self.weights_ = torch.full((self.n_components,), 1 / self.n_components)
        self.means_ = km.cluster_centers_.clone()
        self.covs_ = torch.stack([torch.eye(d) for _ in range(self.n_components)])
        old = -float("inf")
        for _ in range(self.n_iter):
            logp = self._log_prob(X)
            ll = torch.logsumexp(logp, 1)
            R = (logp - ll[:, None]).exp()
            Nk = R.sum(0).clamp_min(1e-9)
            self.weights_ = Nk / n
            self.means_ = (R.T @ X) / Nk[:, None]
            for j in range(self.n_components):
                diff = X - self.means_[j]
                self.covs_[j] = (R[:, j:j + 1] * diff).T @ diff / Nk[j]
                self.covs_[j] += self.reg * torch.eye(d)
            if ll.mean() - old < self.tol:
                break
            old = ll.mean()
        self.labels_ = self.predict(X)
        return self

    def predict_proba(self, X):
        logp = self._log_prob(_as_X(X))
        return (logp - torch.logsumexp(logp, 1, keepdim=True)).exp()

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def fit_predict(self, X):
        return self.fit(X).labels_


class BIRCH:
    """Simplified BIRCH: stream points into Clustering Features (count, sum,
    sum of squares) while the CF radius stays under threshold, then cluster the
    CF centroids agglomeratively."""

    def __init__(self, n_clusters=3, threshold=None):
        self.n_clusters, self.threshold = n_clusters, threshold

    @staticmethod
    def _radius(cf):
        n, ls, ss = cf
        return (ss / n - (ls / n).pow(2)).sum().clamp_min(0).sqrt()

    def fit(self, X):
        X = _as_X(X)
        if self.threshold is None:
            self.threshold = float(torch.cdist(X, X).median()) / 2
        cfs = []
        for x in X:
            best, best_d = None, float("inf")
            for i, (n, ls, ss) in enumerate(cfs):
                cand = (n + 1, ls + x, ss + x * x)
                if self._radius(cand) <= self.threshold:
                    d = (ls / n - x).norm()
                    if d < best_d:
                        best, best_d = i, d
            if best is None:
                cfs.append((1, x.clone(), x * x))
            else:
                n, ls, ss = cfs[best]
                cfs[best] = (n + 1, ls + x, ss + x * x)
        self.cf_ = cfs
        centroids = torch.stack([ls / n for n, ls, _ in cfs])
        cf_labels = AgglomerativeClustering(self.n_clusters).fit_predict(centroids)
        point_cf = torch.cdist(X, centroids).argmin(1)
        self.labels_ = cf_labels[point_cf]
        self.cluster_centers_ = torch.stack([
            X[self.labels_ == c].mean(0) for c in range(self.n_clusters)])
        return self

    def predict(self, X):
        return torch.cdist(_as_X(X), self.cluster_centers_).argmin(1)

    def fit_predict(self, X):
        return self.fit(X).labels_


class OPTICS:
    """Order points by reachability distance; a reachability valley is a cluster.
    Uses a priority queue instead of DBSCAN's fixed eps during ordering."""

    def __init__(self, min_samples=5, eps=None, max_eps=float("inf")):
        self.min_samples, self.eps, self.max_eps = min_samples, eps, max_eps

    def fit(self, X):
        X = _as_X(X)
        D = torch.cdist(X, X)
        n = len(X)
        core = D.topk(min(self.min_samples, n), largest=False).values[:, -1]
        reach = torch.full((n,), float("inf"))
        done = torch.zeros(n, dtype=torch.bool)
        order = []
        for start in range(n):
            if done[start]:
                continue
            heap = [(float("inf"), start)]
            while heap:
                r, i = heapq.heappop(heap)
                if done[i]:
                    continue
                done[i] = True
                order.append(i)
                reach[i] = r
                if core[i] <= self.max_eps:
                    for j in range(n):
                        if not done[j]:
                            nd = max(float(core[i]), float(D[i, j]))
                            if nd < reach[j]:
                                reach[j] = nd
                                heapq.heappush(heap, (nd, j))
        self.ordering_ = torch.tensor(order)
        self.reachability_ = reach
        self.core_distances_ = core
        eps = self.eps if self.eps is not None else float(reach[reach < float("inf")].max())
        labels = torch.full((n,), -1, dtype=torch.long)
        cluster = -1
        for i in order:
            if reach[i] > eps:
                if core[i] <= eps:
                    cluster += 1
                    labels[i] = cluster
            elif cluster >= 0:
                labels[i] = cluster
        self.labels_ = labels
        return self

    def fit_predict(self, X):
        return self.fit(X).labels_


class AffinityPropagation:
    """Message passing between points: responsibilities say 'be my exemplar',
    availabilities say 'how much support do I have'; exemplars maximize both."""

    def __init__(self, damping=0.9, preference=None, n_iter=200, tol=1e-6):
        self.damping, self.preference, self.n_iter, self.tol = damping, preference, n_iter, tol

    def fit(self, X):
        X = _as_X(X)
        S = -torch.cdist(X, X)
        if self.preference is not None:
            S.fill_diagonal_(self.preference)
        else:
            S.fill_diagonal_(S.median())
        n = len(X)
        R = torch.zeros_like(S)
        A = torch.zeros_like(S)
        eye = torch.eye(n, dtype=torch.bool)
        for _ in range(self.n_iter):
            tmp = S + A
            tmp[eye] = -float("inf")
            R_new = S - tmp.max(1, keepdim=True).values
            R = self.damping * R + (1 - self.damping) * R_new
            pos = R.clamp_min(0)
            total = pos.sum(0)
            # A(i,k) = min(0, R(k,k) + sum_{i' != i,k} max(0, R(i',k)));
            # the R(k,k) term is what lets a point stop being its own exemplar.
            A_new = torch.minimum(torch.zeros_like(R),
                                  torch.diagonal(R)[None, :] + total[None, :] - pos)
            A_new[eye] = total - torch.diagonal(R).clamp_min(0)
            A = self.damping * A + (1 - self.damping) * A_new
            if (R + A - (R_new + A_new)).abs().max() < self.tol:
                break
        E = R + A
        exemplars = torch.unique(E.argmax(1))
        # E.argmax gives exemplar row indices; remap them to 0..k-1 so
        # labels_ and predict() speak the same cluster ids.
        remap = {int(e): i for i, e in enumerate(exemplars)}
        self.labels_ = torch.tensor([remap[int(v)] for v in E.argmax(1)])
        self.cluster_centers_ = X[exemplars]
        return self

    def predict(self, X):
        return torch.cdist(_as_X(X), self.cluster_centers_).argmin(1)

    def fit_predict(self, X):
        return self.fit(X).labels_


# ---------------------------------------------------------------------------
# Dimensionality reduction
# ---------------------------------------------------------------------------


class PCA:
    """Project on the top right-singular vectors of the centered data."""

    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X):
        X = _as_X(X)
        self.mean_ = X.mean(0)
        _, S, Vh = torch.linalg.svd(X - self.mean_, full_matrices=False)
        k = min(self.n_components, len(S))
        self.components_ = Vh[:k]
        self.explained_variance_ = S[:k].pow(2) / max(1, len(X) - 1)
        self.explained_variance_ratio_ = self.explained_variance_ / self.explained_variance_.sum()
        return self

    def transform(self, X):
        return (_as_X(X) - self.mean_) @ self.components_.T

    def inverse_transform(self, Z):
        return Z @ self.components_ + self.mean_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class LDA:
    """Supervised projection: maximize between-class scatter relative to within-class
    scatter by solving the generalized eigenproblem Sb v = lambda Sw v."""

    def __init__(self, n_components=2, reg=1e-6):
        self.n_components, self.reg = n_components, reg

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y)
        self.classes_ = torch.unique(y)
        overall = X.mean(0)
        d = X.shape[1]
        Sw = torch.zeros(d, d)
        Sb = torch.zeros(d, d)
        for c in self.classes_:
            Xc = X[y == c]
            diff = Xc - Xc.mean(0)
            Sw += diff.T @ diff
            mean_diff = (Xc.mean(0) - overall).unsqueeze(1)
            Sb += len(Xc) * (mean_diff @ mean_diff.T)
        L = torch.linalg.cholesky(Sw + self.reg * torch.eye(d))
        Sb_w = torch.linalg.solve_triangular(L, Sb, upper=False)
        Sb_w = torch.linalg.solve_triangular(L, Sb_w.T, upper=False).T
        vals, vecs = torch.linalg.eigh(Sb_w)
        vecs = torch.linalg.solve_triangular(L.T, vecs, upper=True)
        order = torch.argsort(vals, descending=True)
        k = min(self.n_components, len(self.classes_) - 1, d)
        self.components_ = vecs[:, order[:k]]
        self.mean_ = overall
        return self

    def transform(self, X):
        return (_as_X(X) - self.mean_) @ self.components_

    def fit_transform(self, X, y):
        return self.fit(X, y).transform(X)


class KernelPCA:
    """PCA in an RBF feature space without ever forming the feature vectors:
    eigendecompose the centered kernel matrix instead."""

    def __init__(self, n_components=2, gamma=None, kernel="rbf"):
        self.n_components, self.gamma, self.kernel = n_components, gamma, kernel

    def _K(self, A, B):
        if self.kernel == "linear":
            return A @ B.T
        gamma = self.gamma or 1.0 / A.shape[1]
        return torch.exp(-gamma * _sqdist(A, B))

    def fit(self, X):
        X = _as_X(X)
        self.X_ = X
        K = self._K(X, X)
        n = len(K)
        one = torch.ones(n, n) / n
        self.K_ = K
        Kc = K - one @ K - K @ one + one @ K @ one
        vals, vecs = torch.linalg.eigh(Kc)
        order = torch.argsort(vals, descending=True)
        vals, vecs = vals[order], vecs[:, order]
        k = min(self.n_components, n)
        self.eigvals_ = vals[:k].clamp_min(0)
        self.eigvecs_ = vecs[:, :k] / self.eigvals_.sqrt().clamp_min(1e-12)
        return self

    def transform(self, X):
        Kt = self._K(_as_X(X), self.X_)
        Kt = Kt - Kt.mean(1, keepdim=True) - self.K_.mean(0, keepdim=True) + self.K_.mean()
        return Kt @ self.eigvecs_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class FactorAnalysis:
    """Latent linear model x = W z + mu + noise; EM alternates posterior over z
    with updates of W and the diagonal noise covariance."""

    def __init__(self, n_components=2, n_iter=200, tol=1e-6, seed=0):
        self.n_components, self.n_iter, self.tol, self.seed = n_components, n_iter, tol, seed

    def fit(self, X):
        X = _as_X(X)
        n, d = X.shape
        k = self.n_components
        g = torch.Generator().manual_seed(self.seed)
        self.mean_ = X.mean(0)
        Xc = X - self.mean_
        W = torch.randn(d, k, generator=g) * 0.1
        psi = Xc.var(0, unbiased=False).clamp_min(1e-3)
        for _ in range(self.n_iter):
            M = W.T @ (W / psi[:, None]) + torch.eye(k)
            Minv = torch.linalg.inv(M)
            Ez = (Xc / psi) @ W @ Minv
            Ezz = n * Minv + Ez.T @ Ez
            W_new = (Xc.T @ Ez) @ torch.linalg.inv(Ezz)
            S = Xc.T @ Xc / n
            psi_new = torch.diagonal(S - W_new @ (Ez.T @ Xc / n)).clamp_min(1e-6)
            if (W_new - W).abs().max() < self.tol and (psi_new - psi).abs().max() < self.tol:
                W, psi = W_new, psi_new
                break
            W, psi = W_new, psi_new
        self.W_, self.psi_ = W, psi
        return self

    def transform(self, X):
        Xc = _as_X(X) - self.mean_
        M = self.W_.T @ (self.W_ / self.psi_[:, None]) + torch.eye(self.W_.shape[1])
        return (Xc / self.psi_) @ self.W_ @ torch.linalg.inv(M)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class ICA:
    """FastICA: whiten the data, then rotate the whitened axes to maximize
    non-Gaussianity (negentropy approximated by tanh)."""

    def __init__(self, n_components=None, n_iter=500, tol=1e-5, seed=0):
        self.n_components, self.n_iter, self.tol, self.seed = n_components, n_iter, tol, seed

    def fit(self, X):
        X = _as_X(X)
        n, d = X.shape
        k = min(self.n_components or d, d)
        self.mean_ = X.mean(0)
        Xc = X - self.mean_
        cov = Xc.T @ Xc / n
        vals, vecs = torch.linalg.eigh(cov)
        order = torch.argsort(vals, descending=True)[:k]
        vals, vecs = vals[order], vecs[:, order]
        self.whitening_ = vecs @ torch.diag(vals.clamp_min(1e-8).rsqrt())
        Xw = Xc @ self.whitening_
        g = torch.Generator().manual_seed(self.seed)
        W = torch.linalg.qr(torch.randn(k, k, generator=g)).Q
        for _ in range(self.n_iter):
            G = torch.tanh(W @ Xw.T)
            W_new = (G @ Xw) / n - (1 - G.pow(2)).mean(1, keepdim=True) * W
            U, _, Vh = torch.linalg.svd(W_new)
            W_new = U @ Vh
            if (W_new * W).sum(1).abs().sub(1).abs().max() < self.tol:
                W = W_new
                break
            W = W_new
        self.components_ = W
        return self

    def transform(self, X):
        return (_as_X(X) - self.mean_) @ self.whitening_ @ self.components_.T

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class TSNE:
    """Stochastic neighbor embedding: match high-dimensional neighbor probabilities
    with a heavy-tailed Student-t distribution in 2-D, optimized by gradient descent."""

    def __init__(self, n_components=2, perplexity=30.0, n_iter=500, lr=200.0, seed=0):
        self.n_components, self.perplexity = n_components, perplexity
        self.n_iter, self.lr, self.seed = n_iter, lr, seed

    def _affinities(self, X):
        D = _sqdist(X, X)
        n = len(X)
        P = torch.zeros(n, n)
        target = math.log(min(self.perplexity, max(2, n - 1)))
        for i in range(n):
            Di = D[i].clone()
            Di[i] = 0.0
            lo, hi, beta = 0.0, 1e9, 1.0
            for _ in range(50):
                p = torch.exp(-Di * beta)
                p[i] = 0
                s = p.sum().clamp_min(1e-12)
                H = torch.log(s) + beta * (Di * p).sum() / s
                if H > target:
                    lo, beta = beta, (beta * 2 if hi == 1e9 else (beta + hi) / 2)
                else:
                    hi, beta = beta, (beta + lo) / 2
            p = torch.exp(-Di * beta)
            p[i] = 0
            P[i] = p / p.sum().clamp_min(1e-12)
        P = (P + P.T) / (2 * n)
        return P.clamp_min(1e-12)

    def fit_transform(self, X):
        X = _as_X(X)
        n = len(X)
        P = self._affinities(X)
        g = torch.Generator().manual_seed(self.seed)
        Y = torch.randn(n, self.n_components, generator=g) * 1e-4
        update = torch.zeros_like(Y)
        for it in range(self.n_iter):
            exag = 4.0 if it < 100 else 1.0
            D2 = _sqdist(Y, Y)
            num = (1 + D2).reciprocal()
            num.fill_diagonal_(0)
            Q = num / num.sum().clamp_min(1e-12)
            A = (P * exag - Q) * num
            grad = 4 * (A.sum(1, keepdim=True) * Y - A @ Y)
            update = 0.9 * update - self.lr * grad
            Y = Y + update
            Y = Y - Y.mean(0)
        return Y


class MDS:
    """Classical multidimensional scaling: double-center squared distances and
    take the top eigenvectors of the resulting Gram matrix."""

    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit_transform(self, X):
        X = _as_X(X)
        n = len(X)
        D2 = _sqdist(X, X)
        J = torch.eye(n) - torch.ones(n, n) / n
        B = -0.5 * J @ D2 @ J
        vals, vecs = torch.linalg.eigh(B)
        order = torch.argsort(vals, descending=True)[:self.n_components]
        return vecs[:, order] * vals[order].clamp_min(0).sqrt()


class Isomap:
    """Estimate geodesic distances on a k-NN graph, then run classical MDS."""

    def __init__(self, n_components=2, n_neighbors=5):
        self.n_components, self.n_neighbors = n_components, n_neighbors

    def fit_transform(self, X):
        X = _as_X(X)
        n = len(X)
        D = torch.cdist(X, X)
        G = torch.full((n, n), float("inf"))
        G.fill_diagonal_(0)
        idx = D.topk(min(self.n_neighbors + 1, n), largest=False).indices
        G.scatter_(1, idx, D.gather(1, idx))
        G = torch.minimum(G, G.T)
        for k in range(n):
            G = torch.minimum(G, G[:, k:k + 1] + G[k:k + 1, :])
        finite = G[G < float("inf")]
        G = torch.where(G < float("inf"), G, finite.max())
        return MDS(self.n_components).fit_transform(G)


class LLE:
    """Locally linear embedding: reconstruct each point from its neighbors, then
    find coordinates that preserve those reconstruction weights."""

    def __init__(self, n_components=2, n_neighbors=5, reg=1e-3):
        self.n_components, self.n_neighbors, self.reg = n_components, n_neighbors, reg

    def fit_transform(self, X):
        X = _as_X(X)
        n = len(X)
        k = min(self.n_neighbors, n - 1)
        D = torch.cdist(X, X)
        D.fill_diagonal_(float("inf"))
        idx = D.topk(k, largest=False).indices
        W = torch.zeros(n, n)
        for i in range(n):
            Z = X[idx[i]] - X[i]
            C = Z @ Z.T
            C += self.reg * torch.trace(C).clamp_min(1e-9) * torch.eye(k)
            w = torch.linalg.solve(C, torch.ones(k))
            W[i, idx[i]] = w / w.sum().clamp_min(1e-12)
        M = (torch.eye(n) - W).T @ (torch.eye(n) - W)
        vals, vecs = torch.linalg.eigh(M)
        return vecs[:, 1:self.n_components + 1]


class NMF:
    """Nonnegative matrix factorization X ~ W H via multiplicative updates that
    preserve nonnegativity."""

    def __init__(self, n_components=2, n_iter=500, seed=0):
        self.n_components, self.n_iter, self.seed = n_components, n_iter, seed

    def fit_transform(self, X):
        X = _as_X(X).clamp_min(0)
        n, d = X.shape
        k = self.n_components
        g = torch.Generator().manual_seed(self.seed)
        W = torch.rand(n, k, generator=g).clamp_min(1e-4)
        H = torch.rand(k, d, generator=g).clamp_min(1e-4)
        for _ in range(self.n_iter):
            H *= (W.T @ X) / (W.T @ W @ H + 1e-9)
            W *= (X @ H.T) / (W @ H @ H.T + 1e-9)
        self.components_ = H
        return W

    def transform(self, X):
        X = _as_X(X).clamp_min(0)
        g = torch.Generator().manual_seed(self.seed)
        W = torch.rand(len(X), self.n_components, generator=g).clamp_min(1e-4)
        for _ in range(200):
            W *= (X @ self.components_.T) / (W @ self.components_ @ self.components_.T + 1e-9)
        return W


class UMAP:
    """Simplified UMAP: build a fuzzy k-NN graph, then optimize a low-dimensional
    layout with attraction along graph edges and repulsion everywhere else."""

    def __init__(self, n_components=2, n_neighbors=10, n_iter=500, lr=0.1, seed=0):
        self.n_components, self.n_neighbors = n_components, n_neighbors
        self.n_iter, self.lr, self.seed = n_iter, lr, seed

    def _graph(self, X):
        n = len(X)
        k = min(self.n_neighbors, n - 1)
        D = torch.cdist(X, X)
        Dk = D.clone()
        Dk.fill_diagonal_(float("inf"))
        rho = Dk.topk(k, largest=False).values[:, -1]
        target = math.log2(k)
        P = torch.zeros(n, n)
        for i in range(n):
            lo, hi, sigma = 0.0, 1e9, 1.0
            for _ in range(40):
                p = torch.exp(-(D[i] - rho[i]).clamp_min(0) / sigma)
                p[i] = 0
                if p.sum() > target:
                    hi = sigma
                else:
                    lo = sigma
                sigma = (lo + hi) / 2
            p = torch.exp(-(D[i] - rho[i]).clamp_min(0) / sigma)
            p[i] = 0
            P[i] = p / p.sum().clamp_min(1e-12) * target
        return P + P.T - P * P.T

    def fit_transform(self, X):
        X = _as_X(X)
        n = len(X)
        P = self._graph(X)
        g = torch.Generator().manual_seed(self.seed)
        Y = torch.randn(n, self.n_components, generator=g) * 0.01
        a, b = 1.577, 0.895
        for _ in range(self.n_iter):
            diff = Y[:, None, :] - Y[None, :, :]
            d2 = diff.pow(2).sum(-1)
            q = (1 + a * d2.pow(b)).reciprocal()
            attr = 2 * a * b * d2.clamp_min(1e-12).pow(b - 1) * q * P
            rep = -2 * b * ((0.001 + d2) * (1 + a * d2.pow(b))).reciprocal() * (1 - P)
            grad = ((attr + rep).unsqueeze(-1) * diff).sum(1)
            grad = torch.nan_to_num(grad, nan=0.0, posinf=0.0, neginf=0.0)
            Y = Y - self.lr * grad.clamp(-4, 4)
            Y = Y - Y.mean(0)
        return Y


# ---------------------------------------------------------------------------
# Ensembles
# ---------------------------------------------------------------------------


class Bagging:
    """Bootstrap aggregating: fit the same learner on resampled datasets and
    average (or vote).  Variance drops without increasing bias."""

    def __init__(self, base, n_estimators=10, task="classification", seed=0):
        self.base, self.n_estimators, self.task, self.seed = base, n_estimators, task, seed

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y)
        self.classes_ = torch.unique(y) if self.task == "classification" else None
        self.estimators_ = []
        for i in range(self.n_estimators):
            g = torch.Generator().manual_seed(self.seed + i)
            idx = torch.randint(len(X), (len(X),), generator=g)
            est = _clone(self.base).fit(X[idx], y[idx])
            self.estimators_.append(est)
        return self

    def _features(self, est, X):
        if self.task == "regression":
            return est.predict(X).reshape(-1, 1)
        return _global_proba(est, X, self.classes_)

    def predict_proba(self, X):
        return torch.stack([self._features(e, _as_X(X)) for e in self.estimators_]).mean(0)

    def predict(self, X):
        if self.task == "classification":
            return self.classes_[self.predict_proba(X).argmax(1)]
        return self.predict_proba(X).squeeze(1)


class BaggingClassifier(Bagging):
    def __init__(self, base, **kw):
        super().__init__(base, task="classification", **kw)


class BaggingRegressor(Bagging):
    def __init__(self, base, **kw):
        super().__init__(base, task="regression", **kw)


class VotingClassifier:
    """Combine heterogeneous models by majority vote or by averaging probabilities."""

    def __init__(self, estimators, voting="soft"):
        self.estimators, self.voting = estimators, voting

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y)
        self.classes_ = torch.unique(y)
        self.estimators_ = [_clone(e).fit(X, y) for e in self.estimators]
        return self

    def predict_proba(self, X):
        X = _as_X(X)
        P = sum((_global_proba(e, X, self.classes_, self.voting == "soft")
                 for e in self.estimators_), torch.zeros(len(X), len(self.classes_)))
        return P / len(self.estimators_)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


class VotingRegressor:
    """Average the predictions of several regressors."""

    def __init__(self, estimators):
        self.estimators = estimators

    def fit(self, X, y):
        self.estimators_ = [_clone(e).fit(_as_X(X), _as_y(y).float()) for e in self.estimators]
        return self

    def predict(self, X):
        return torch.stack([e.predict(_as_X(X)) for e in self.estimators_]).mean(0)


class Stacking:
    """Train a meta-learner on out-of-fold predictions of several base learners.
    OOF predictions prevent the meta-learner from seeing in-sample overconfidence."""

    def __init__(self, estimators, meta=None, task="classification", cv=3, seed=0):
        self.estimators, self.meta, self.task, self.cv, self.seed = estimators, meta, task, cv, seed

    def _features(self, est, X):
        if self.task == "regression":
            return est.predict(X).reshape(-1, 1)
        return _global_proba(est, X, self.classes_)

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y)
        n = len(X)
        self.classes_ = torch.unique(y) if self.task == "classification" else None
        self.estimators_ = [_clone(e) for e in self.estimators]
        g = torch.Generator().manual_seed(self.seed)
        fold = torch.randperm(n, generator=g) % self.cv
        oof = []
        for est in self.estimators_:
            F = None
            for f in range(self.cv):
                tr, va = fold != f, fold == f
                e = _clone(est).fit(X[tr], y[tr])
                feat = self._features(e, X[va])
                if F is None:
                    F = torch.zeros(n, feat.shape[1])
                F[va] = feat
            est.fit(X, y)
            oof.append(F)
        meta_X = torch.cat(oof, 1)
        if self.meta is None:
            self.meta_ = LogisticRegression(epochs=300) if self.task == "classification" else RidgeRegression()
        else:
            self.meta_ = _clone(self.meta)
        self.meta_.fit(meta_X, y)
        return self

    def predict(self, X):
        X = _as_X(X)
        meta_X = torch.cat([self._features(e, X) for e in self.estimators_], 1)
        return self.meta_.predict(meta_X)


class _NewtonTree:
    """XGBoost-style regression tree: split by second-order gain and store leaf
    weights -G/(H+lambda), where g/h are loss gradient and Hessian."""

    def __init__(self, max_depth=3, min_child_weight=1.0, lam=1.0, gamma=0.0,
                 max_features=None, n_thresholds=32, seed=0):
        self.max_depth, self.min_child_weight = max_depth, min_child_weight
        self.lam, self.gamma = lam, gamma
        self.max_features, self.n_thresholds, self.seed = max_features, n_thresholds, seed

    def fit(self, X, g, h):
        X = _as_X(X)
        self.root_ = self._grow(X, g, h, 0)
        return self

    def _grow(self, X, g, h, depth):
        G, H = g.sum(), h.sum()
        leaf = -G / (H + self.lam)
        if depth >= self.max_depth or H < 2 * self.min_child_weight:
            return leaf
        split = self._best_split(X, g, h)
        if split is None:
            return leaf
        f, t = split
        mask = X[:, f] <= t
        return (f, t, self._grow(X[mask], g[mask], h[mask], depth + 1),
                self._grow(X[~mask], g[~mask], h[~mask], depth + 1))

    def _best_split(self, X, g, h):
        d = X.shape[1]
        feats = torch.arange(d)
        if self.max_features is not None:
            feats = feats[torch.randperm(d)[: _max_features(self.max_features, d)]]
        G, H = g.sum(), h.sum()
        parent = G * G / (H + self.lam)
        best_gain, best = 0.0, None
        for f in feats:
            order = torch.argsort(X[:, f])
            xs, gs, hs = X[order, f], g[order], h[order]
            m = len(xs)
            q = torch.linspace(0, m - 1, min(m, self.n_thresholds + 2)).long().unique()
            q = q[q < m - 1]
            q = q[xs[q] < xs[q + 1]]
            if len(q) == 0:
                continue
            gl, hl = gs.cumsum(0)[q], hs.cumsum(0)[q]
            gr, hr = G - gl, H - hl
            gains = gl.pow(2) / (hl + self.lam) + gr.pow(2) / (hr + self.lam) - parent - self.gamma
            gains[(hl < self.min_child_weight) | (hr < self.min_child_weight)] = -float("inf")
            j = gains.argmax()
            if gains[j] > best_gain:
                best_gain = float(gains[j])
                best = (int(f), float((xs[q[j]] + xs[q[j] + 1]) / 2))
        return best

    def predict(self, X):
        X = _as_X(X)
        out = []
        for x in X:
            node = self.root_
            while isinstance(node, tuple):
                f, t, left, right = node
                node = left if x[f] <= t else right
            out.append(node)
        return torch.stack(out)


class XGBoostRegressor:
    """Gradient boosting with second-order Taylor expansion and L2 leaf weights."""

    def __init__(self, n_estimators=50, lr=0.1, max_depth=3, lam=1.0, gamma=0.0, seed=0):
        self.n_estimators, self.lr, self.max_depth = n_estimators, lr, max_depth
        self.lam, self.gamma, self.seed = lam, gamma, seed

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y).float()
        self.base_ = y.mean()
        pred = self.base_.repeat(len(X))
        self.trees_ = []
        for i in range(self.n_estimators):
            g, h = pred - y, torch.ones(len(X))
            tree = _NewtonTree(self.max_depth, lam=self.lam, gamma=self.gamma,
                               seed=self.seed + i).fit(X, g, h)
            pred += self.lr * tree.predict(X)
            self.trees_.append(tree)
        return self

    def predict(self, X):
        X = _as_X(X)
        return self.base_ + self.lr * sum((t.predict(X) for t in self.trees_),
                                          torch.zeros(len(X)))


class XGBoostClassifier:
    """XGBoost for binary (sigmoid) or multiclass (softmax) classification."""

    def __init__(self, n_estimators=50, lr=0.1, max_depth=3, lam=1.0, gamma=0.0, seed=0):
        self.n_estimators, self.lr, self.max_depth = n_estimators, lr, max_depth
        self.lam, self.gamma, self.seed = lam, gamma, seed

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y)
        self.classes_ = torch.unique(y)
        k = len(self.classes_)
        self.trees_ = []
        if k == 2:
            yb = (y == self.classes_[1]).float()
            p = yb.mean().clamp(1e-6, 1 - 1e-6)
            self.base_ = torch.log(p / (1 - p))
            F = self.base_.repeat(len(X))
            for i in range(self.n_estimators):
                p = torch.sigmoid(F)
                tree = _NewtonTree(self.max_depth, lam=self.lam, gamma=self.gamma,
                                   seed=self.seed + i).fit(X, p - yb, p * (1 - p))
                F += self.lr * tree.predict(X)
                self.trees_.append(tree)
        else:
            Y = _one_hot(torch.searchsorted(self.classes_, y), k)
            F = torch.zeros(len(X), k)
            for i in range(self.n_estimators):
                P = F.softmax(1)
                round_trees = []
                for c in range(k):
                    tree = _NewtonTree(self.max_depth, lam=self.lam, gamma=self.gamma,
                                       seed=self.seed + i).fit(
                        X, P[:, c] - Y[:, c], P[:, c] * (1 - P[:, c]))
                    F[:, c] += self.lr * tree.predict(X)
                    round_trees.append(tree)
                self.trees_.append(round_trees)
        return self

    def predict_proba(self, X):
        X = _as_X(X)
        if len(self.classes_) == 2:
            F = self.base_.repeat(len(X))
            for tree in self.trees_:
                F += self.lr * tree.predict(X)
            p = torch.sigmoid(F)
            return torch.stack([1 - p, p], 1)
        F = torch.zeros(len(X), len(self.classes_))
        for round_trees in self.trees_:
            for c, tree in enumerate(round_trees):
                F[:, c] += self.lr * tree.predict(X)
        return F.softmax(1)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


class _HistTree:
    """LightGBM-style tree: bucket features into histograms once, then find splits
    from cumulative gradient/Hessian sums over bins."""

    def __init__(self, max_depth=3, n_bins=32, min_child_weight=1.0, lam=1.0, seed=0):
        self.max_depth, self.n_bins = max_depth, n_bins
        self.min_child_weight, self.lam, self.seed = min_child_weight, lam, seed

    def _bin(self, X):
        edges = []
        for f in range(X.shape[1]):
            q = torch.linspace(0, 1, self.n_bins + 1)[1:-1]
            edges.append(torch.unique(torch.quantile(X[:, f], q)))
        self.edges_ = edges
        return self._apply(X)

    def _apply(self, X):
        return torch.stack([torch.bucketize(X[:, f].contiguous(), self.edges_[f])
                            for f in range(X.shape[1])], 1)

    def fit(self, X, g, h):
        Xb = self._bin(_as_X(X))
        self.root_ = self._grow(Xb, g, h, 0)
        return self

    def _grow(self, Xb, g, h, depth):
        G, H = g.sum(), h.sum()
        leaf = -G / (H + self.lam)
        if depth >= self.max_depth or H < 2 * self.min_child_weight:
            return leaf
        split = self._best_split(Xb, g, h)
        if split is None:
            return leaf
        f, b = split
        mask = Xb[:, f] <= b
        return (f, b, self._grow(Xb[mask], g[mask], h[mask], depth + 1),
                self._grow(Xb[~mask], g[~mask], h[~mask], depth + 1))

    def _best_split(self, Xb, g, h):
        G, H = g.sum(), h.sum()
        parent = G * G / (H + self.lam)
        best_gain, best = 0.0, None
        for f in range(Xb.shape[1]):
            nb = len(self.edges_[f]) + 1
            if nb < 2:
                continue
            gb = torch.zeros(nb).index_add_(0, Xb[:, f], g)
            hb = torch.zeros(nb).index_add_(0, Xb[:, f], h)
            gl, hl = gb.cumsum(0)[:-1], hb.cumsum(0)[:-1]
            gr, hr = G - gl, H - hl
            gains = gl.pow(2) / (hl + self.lam) + gr.pow(2) / (hr + self.lam) - parent
            gains[(hl < self.min_child_weight) | (hr < self.min_child_weight)] = -float("inf")
            j = gains.argmax()
            if gains[j] > best_gain:
                best_gain = float(gains[j])
                best = (f, int(j))
        return best

    def predict(self, X):
        Xb = self._apply(_as_X(X))
        out = []
        for x in Xb:
            node = self.root_
            while isinstance(node, tuple):
                f, b, left, right = node
                node = left if x[f] <= b else right
            out.append(node)
        return torch.stack(out)


class LightGBMRegressor:
    """Histogram-based gradient boosting (depth-wise growth for brevity)."""

    def __init__(self, n_estimators=50, lr=0.1, max_depth=3, n_bins=32, lam=1.0, seed=0):
        self.n_estimators, self.lr, self.max_depth = n_estimators, lr, max_depth
        self.n_bins, self.lam, self.seed = n_bins, lam, seed

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y).float()
        self.base_ = y.mean()
        pred = self.base_.repeat(len(X))
        self.trees_ = []
        for i in range(self.n_estimators):
            tree = _HistTree(self.max_depth, self.n_bins, lam=self.lam,
                             seed=self.seed + i).fit(X, pred - y, torch.ones(len(X)))
            pred += self.lr * tree.predict(X)
            self.trees_.append(tree)
        return self

    def predict(self, X):
        X = _as_X(X)
        return self.base_ + self.lr * sum((t.predict(X) for t in self.trees_),
                                          torch.zeros(len(X)))


class _ObliviousTree:
    """CatBoost-style symmetric tree: every node at a level uses the same split."""

    def __init__(self, depth=3, lam=1.0, n_thresholds=16, seed=0):
        self.depth, self.lam, self.n_thresholds, self.seed = depth, lam, n_thresholds, seed

    def fit(self, X, g, h):
        X = _as_X(X)
        n = len(X)
        leaf = torch.zeros(n, dtype=torch.long)
        self.splits_ = []
        for level in range(self.depth):
            best = (None, None, -float("inf"))
            for f in range(X.shape[1]):
                order = torch.argsort(X[:, f])
                xs = X[order, f]
                q = torch.linspace(0, n - 1, min(n, self.n_thresholds + 2)).long().unique()
                q = q[q < n - 1]
                q = q[xs[q] < xs[q + 1]]
                for j in q:
                    t = (xs[j] + xs[j + 1]) / 2
                    left = X[:, f] <= t
                    nl = 2 ** level
                    gl = torch.zeros(nl).index_add_(0, leaf, g * left)
                    hl = torch.zeros(nl).index_add_(0, leaf, h * left)
                    G = torch.zeros(nl).index_add_(0, leaf, g)
                    H = torch.zeros(nl).index_add_(0, leaf, h)
                    gr, hr = G - gl, H - hl
                    gain = (gl.pow(2) / (hl + self.lam) + gr.pow(2) / (hr + self.lam)
                            - G.pow(2) / (H + self.lam)).sum()
                    if gain > best[2]:
                        best = (int(f), float(t), float(gain))
            if best[0] is None:
                break
            self.splits_.append(best[:2])
            leaf += (X[:, best[0]] > best[1]).long() << level
        self.leaf_values_ = torch.zeros(2 ** len(self.splits_))
        for l in range(len(self.leaf_values_)):
            mask = leaf == l
            self.leaf_values_[l] = -g[mask].sum() / (h[mask].sum() + self.lam)
        return self

    def predict(self, X):
        X = _as_X(X)
        leaf = torch.zeros(len(X), dtype=torch.long)
        for level, (f, t) in enumerate(self.splits_):
            leaf += (X[:, f] > t).long() << level
        return self.leaf_values_[leaf]


class CatBoostRegressor:
    """Simplified CatBoost: ordered target statistics for categorical columns and
    symmetric (oblivious) trees, trained by gradient boosting."""

    def __init__(self, n_estimators=50, lr=0.1, depth=3, cat_features=(), lam=1.0, seed=0):
        self.n_estimators, self.lr, self.depth = n_estimators, lr, depth
        self.cat_features, self.lam, self.seed = list(cat_features), lam, seed

    def _encode_fit(self, X, y):
        X = X.clone()
        self.stats_ = {}
        for f in self.cat_features:
            codes, inv = torch.unique(X[:, f].long(), return_inverse=True)
            sums = torch.zeros(len(codes))
            counts = torch.zeros(len(codes))
            out = torch.zeros(len(X))
            prior = y.mean()
            for i in torch.randperm(len(X), generator=torch.Generator().manual_seed(self.seed)):
                c = inv[i]
                out[i] = (sums[c] + prior) / (counts[c] + 1)
                sums[c] += y[i]
                counts[c] += 1
            self.stats_[f] = (codes, sums, counts, prior)
            X[:, f] = out
        return X

    def _encode(self, X):
        X = X.clone()
        for f in self.cat_features:
            codes, sums, counts, prior = self.stats_[f]
            pos = torch.searchsorted(codes, X[:, f].long()).clamp(max=len(codes) - 1)
            seen = codes[pos] == X[:, f].long()
            out = (sums[pos] + prior) / (counts[pos] + 1)
            X[:, f] = torch.where(seen, out, prior.expand_as(out))
        return X

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y).float()
        X = self._encode_fit(X, y)
        self.base_ = y.mean()
        pred = self.base_.repeat(len(X))
        self.trees_ = []
        for i in range(self.n_estimators):
            tree = _ObliviousTree(self.depth, self.lam, seed=self.seed + i)
            tree.fit(X, pred - y, torch.ones(len(X)))
            pred += self.lr * tree.predict(X)
            self.trees_.append(tree)
        return self

    def predict(self, X):
        X = self._encode(_as_X(X))
        return self.base_ + self.lr * sum((t.predict(X) for t in self.trees_),
                                          torch.zeros(len(X)))


class CatBoostClassifier:
    """CatBoost with logistic loss; same ordered categorical encoding."""

    def __init__(self, n_estimators=50, lr=0.1, depth=3, cat_features=(), lam=1.0, seed=0):
        self.n_estimators, self.lr, self.depth = n_estimators, lr, depth
        self.cat_features, self.lam, self.seed = list(cat_features), lam, seed

    def _encode_fit(self, X, y):
        X = X.clone()
        self.stats_ = {}
        for f in self.cat_features:
            codes, inv = torch.unique(X[:, f].long(), return_inverse=True)
            sums = torch.zeros(len(codes))
            counts = torch.zeros(len(codes))
            out = torch.zeros(len(X))
            prior = y.mean()
            for i in torch.randperm(len(X), generator=torch.Generator().manual_seed(self.seed)):
                c = inv[i]
                out[i] = (sums[c] + prior) / (counts[c] + 1)
                sums[c] += y[i]
                counts[c] += 1
            self.stats_[f] = (codes, sums, counts, prior)
            X[:, f] = out
        return X

    def _encode(self, X):
        X = X.clone()
        for f in self.cat_features:
            codes, sums, counts, prior = self.stats_[f]
            pos = torch.searchsorted(codes, X[:, f].long()).clamp(max=len(codes) - 1)
            seen = codes[pos] == X[:, f].long()
            out = (sums[pos] + prior) / (counts[pos] + 1)
            X[:, f] = torch.where(seen, out, prior.expand_as(out))
        return X

    def fit(self, X, y):
        X, y = _as_X(X), _as_y(y)
        self.classes_ = torch.unique(y)
        k = len(self.classes_)
        Y = _one_hot(torch.searchsorted(self.classes_, y), k)
        X = self._encode_fit(X, y.float())
        F = torch.zeros(len(X), k)
        self.trees_ = []
        for i in range(self.n_estimators):
            P = F.softmax(1)
            round_trees = []
            for c in range(k):
                tree = _ObliviousTree(self.depth, self.lam, seed=self.seed + i)
                tree.fit(X, P[:, c] - Y[:, c], P[:, c] * (1 - P[:, c]))
                F[:, c] += self.lr * tree.predict(X)
                round_trees.append(tree)
            self.trees_.append(round_trees)
        return self

    def predict_proba(self, X):
        X = self._encode(_as_X(X))
        F = torch.zeros(len(X), len(self.classes_))
        for round_trees in self.trees_:
            for c, tree in enumerate(round_trees):
                F[:, c] += self.lr * tree.predict(X)
        return F.softmax(1)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]


# ---------------------------------------------------------------------------
# Anomaly detection
# ---------------------------------------------------------------------------


def _avg_path(n):
    if n <= 1:
        return 0.0
    return 2 * sum(1 / i for i in range(1, n)) - 2 * (n - 1) / n


class _IsoTree:
    def __init__(self, max_depth, seed):
        self.max_depth, self.seed = max_depth, seed

    def fit(self, X):
        torch.manual_seed(self.seed)
        self.root_ = self._grow(X, 0)
        return self

    def _grow(self, X, depth):
        if depth >= self.max_depth or len(X) <= 1:
            return {"size": len(X)}
        f = int(torch.randint(X.shape[1], (1,)))
        lo, hi = X[:, f].min(), X[:, f].max()
        if lo == hi:
            return {"size": len(X)}
        t = lo + (hi - lo) * torch.rand(1)
        mask = X[:, f] < t
        return (f, t, self._grow(X[mask], depth + 1),
                self._grow(X[~mask], depth + 1))

    def path(self, x):
        node, depth = self.root_, 0
        while isinstance(node, tuple):
            f, t, left, right = node
            node = left if x[f] < t else right
            depth += 1
        return depth + _avg_path(node["size"])


class IsolationForest:
    """Anomalies are isolated by fewer random splits; score = 2^(-mean path / c(n))."""

    def __init__(self, n_estimators=50, max_samples=None, contamination=0.1, seed=0):
        self.n_estimators, self.max_samples = n_estimators, max_samples
        self.contamination, self.seed = contamination, seed

    def fit(self, X):
        X = _as_X(X)
        n = len(X)
        psi = self.max_samples or min(256, n)
        self.psi_ = psi
        depth = max(1, int(math.ceil(math.log2(max(2, psi)))))
        self.trees_ = []
        for i in range(self.n_estimators):
            g = torch.Generator().manual_seed(self.seed + i)
            idx = torch.randint(n, (psi,), generator=g)
            self.trees_.append(_IsoTree(depth, self.seed + i).fit(X[idx]))
        self.threshold_ = self.score_samples(X).quantile(self.contamination)
        return self

    def score_samples(self, X):
        X = _as_X(X)
        paths = torch.stack([torch.tensor([t.path(x) for x in X]) for t in self.trees_])
        return -(2.0 ** (-paths.mean(0) / _avg_path(self.psi_)))

    def predict(self, X):
        return torch.where(self.score_samples(X) < self.threshold_,
                           -torch.ones(len(X), dtype=torch.long),
                           torch.ones(len(X), dtype=torch.long))


class LOF:
    """Local outlier factor: compare a point's local density with the densities of
    its neighbors; ratio > 1 means it is in a sparser region."""

    def __init__(self, k=5, contamination=0.1):
        self.k, self.contamination = k, contamination

    def fit(self, X):
        X = _as_X(X)
        n = len(X)
        k = min(self.k, n - 1)
        self.X_, self.k_ = X, k
        D = torch.cdist(X, X)
        D.fill_diagonal_(float("inf"))
        dist, idx = D.topk(k, largest=False)
        self.kdist_ = dist[:, -1]
        reach = torch.maximum(D.gather(1, idx), self.kdist_[idx])
        self.lrd_ = 1 / reach.mean(1).clamp_min(1e-12)
        self.lof_ = self._score(X)
        self.threshold_ = self.lof_.quantile(1 - self.contamination)
        return self

    def _score(self, X):
        D = torch.cdist(_as_X(X), self.X_)
        dist, idx = D.topk(min(self.k_ + 1, len(self.X_)), largest=False)
        if dist[:, 0].max() < 1e-12:
            dist, idx = dist[:, 1:], idx[:, 1:]
        else:
            dist, idx = dist[:, :self.k_], idx[:, :self.k_]
        reach = torch.maximum(D.gather(1, idx), self.kdist_[idx])
        lrd = 1 / reach.mean(1).clamp_min(1e-12)
        return self.lrd_[idx].mean(1) / lrd

    def score_samples(self, X):
        return -self._score(X)

    def predict(self, X):
        lof = self._score(X)
        return torch.where(lof > self.threshold_,
                           -torch.ones(len(X), dtype=torch.long),
                           torch.ones(len(X), dtype=torch.long))


def _project_box_simplex(v, cap):
    """Project v onto {a : sum(a)=1, 0 <= a <= cap} by bisecting the threshold."""
    lo, hi = float(v.min()) - cap, float(v.max())
    for _ in range(60):
        mid = (lo + hi) / 2
        if float((v - mid).clamp(0, cap).sum()) > 1:
            lo = mid
        else:
            hi = mid
    a = (v - hi).clamp(0, cap)
    return a / a.sum().clamp_min(1e-12)


class OneClassSVM:
    """Kernel one-class SVM: learn a tight RBF boundary around the data.
    The dual is min 1/2 a'Ka subject to sum(a)=1 and 0<=a<=1/(nu n)."""

    def __init__(self, nu=0.1, gamma=None, epochs=500):
        self.nu, self.gamma, self.epochs = nu, gamma, epochs

    def fit(self, X):
        X = _as_X(X)
        n, d = X.shape
        self.gamma_ = self.gamma or 1.0 / d
        self.X_ = X
        K = torch.exp(-self.gamma_ * _sqdist(X, X))
        cap = 1.0 / (self.nu * n)
        alpha = torch.full((n,), 1 / n)
        lr = 1.0 / n
        for _ in range(self.epochs):
            alpha = _project_box_simplex(alpha - lr * (K @ alpha), cap)
        self.alpha_ = alpha
        scores = K @ alpha
        sv = (alpha > 1e-5) & (alpha < cap - 1e-5)
        self.rho_ = scores[sv].median() if sv.any() else scores.median()
        return self

    def decision_function(self, X):
        K = torch.exp(-self.gamma_ * _sqdist(_as_X(X), self.X_))
        return K @ self.alpha_ - self.rho_

    def predict(self, X):
        return torch.where(self.decision_function(X) >= 0,
                           torch.ones(len(X), dtype=torch.long),
                           -torch.ones(len(X), dtype=torch.long))


# ---------------------------------------------------------------------------
# Association rules
# ---------------------------------------------------------------------------


def _as_transactions(transactions):
    if torch.is_tensor(transactions):
        return [set(row.nonzero().flatten().tolist()) for row in transactions.bool()]
    return [set(t) for t in transactions]


class Apriori:
    """Level-wise frequent itemsets: a k-itemset can only be frequent if all of
    its (k-1)-subsets are frequent.  Then turn itemsets into confidence rules."""

    def __init__(self, min_support=0.1, min_confidence=0.5):
        self.min_support, self.min_confidence = min_support, min_confidence

    def fit(self, transactions):
        trans = _as_transactions(transactions)
        n = len(trans)
        min_count = math.ceil(self.min_support * n)
        items = sorted(set().union(*trans)) if trans else []
        current = [frozenset([i]) for i in items]
        self.freq_itemsets_ = {}
        while current:
            counts = {s: sum(1 for t in trans if s <= t) for s in current}
            current = [s for s in current if counts[s] >= min_count]
            for s in current:
                self.freq_itemsets_[s] = counts[s] / n
            frequent = set(current)
            candidates = set()
            for a, b in combinations(current, 2):
                cand = a | b
                if len(cand) == len(a) + 1 and all(
                        frozenset(sub) in frequent for sub in combinations(cand, len(cand) - 1)):
                    candidates.add(cand)
            current = sorted(candidates, key=lambda s: (len(s), sorted(s)))
        self.rules_ = []
        for itemset, supp in self.freq_itemsets_.items():
            if len(itemset) < 2:
                continue
            for r in range(1, len(itemset)):
                for ante in combinations(itemset, r):
                    ante = frozenset(ante)
                    cons = itemset - ante
                    conf = supp / self.freq_itemsets_.get(ante, 1e-12)
                    if conf >= self.min_confidence:
                        self.rules_.append((ante, cons, conf, supp))
        return self


class Eclat:
    """Vertical Apriori: store each item's transaction ids, then intersect tidsets
    depth-first; support is just the intersection size."""

    def __init__(self, min_support=0.1):
        self.min_support = min_support

    def fit(self, transactions):
        trans = _as_transactions(transactions)
        n = len(trans)
        min_count = math.ceil(self.min_support * n)
        tids = {}
        for i, t in enumerate(trans):
            for item in t:
                tids.setdefault(item, set()).add(i)
        self.freq_itemsets_ = {}

        def dfs(prefix, candidates, prefix_tids):
            for j, (item, tidset) in enumerate(candidates):
                new_tids = tidset if not prefix else prefix_tids & tidset
                if len(new_tids) >= min_count:
                    new = prefix | {item}
                    self.freq_itemsets_[frozenset(new)] = len(new_tids) / n
                    dfs(new, candidates[j + 1:], new_tids)

        dfs(set(), sorted(tids.items()), None)
        return self
