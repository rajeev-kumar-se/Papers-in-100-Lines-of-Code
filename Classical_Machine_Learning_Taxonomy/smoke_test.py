"""Smoke tests for classical_ml.py: every algorithm on small toy tensors."""

import torch

import classical_ml as ml


def blobs(n=40, k=3):
    centers = torch.tensor([[-2.0, -2.0], [0.0, 2.0], [2.0, -2.0]])
    X = torch.cat([c + 0.55 * torch.randn(n, 2) for c in centers])
    y = torch.arange(k).repeat_interleave(n)
    p = torch.randperm(len(X))
    return X[p], y[p]


def regression_data(n=120):
    X = torch.rand(n, 3) * 4 - 2
    y = X @ torch.tensor([1.5, -2.0, 0.5]) + 0.1 * torch.randn(n)
    return X, y


def accuracy(pred, y):
    return (pred == y).float().mean().item()


def r2(pred, y):
    return (1 - (pred - y).pow(2).sum() / (y - y.mean()).pow(2).sum()).item()


def purity(labels, y):
    total = 0
    for c in torch.unique(labels):
        if c < 0:
            continue
        total += torch.unique(y[labels == c], return_counts=True)[1].max()
    return total / len(y)


def test_classification(X, y):
    models = [
        ml.LinearClassifier(), ml.LogisticRegression(epochs=500), ml.KNNClassifier(5),
        ml.LinearSVM(epochs=500), ml.DecisionTreeClassifier(max_depth=6),
        ml.RandomForestClassifier(n_estimators=15, max_depth=6),
        ml.GradientBoostingClassifier(n_estimators=30), ml.AdaBoostClassifier(n_estimators=20),
        ml.GaussianNB(), ml.Perceptron(), ml.QDA(), ml.SGDClassifier(epochs=150),
        ml.RidgeClassifier(), ml.LassoClassifier(alpha=0.02),
        ml.ElasticNetClassifier(alpha=0.02),
    ]
    for model in models:
        model.fit(X, y)
        assert accuracy(model.predict(X), y) > 0.75, type(model).__name__


def test_regression(X, y):
    models = [
        ml.LinearRegression(), ml.RidgeRegression(0.1), ml.LassoRegression(0.01),
        ml.ElasticNetRegression(0.01), ml.PolynomialRegression(2),
        ml.SVR(C=2, epsilon=0.05, epochs=800), ml.DecisionTreeRegressor(max_depth=8),
        ml.RandomForestRegressor(n_estimators=15), ml.GradientBoostingRegressor(n_estimators=30),
        ml.AdaBoostRegressor(n_estimators=20), ml.BayesianRegression(), ml.LarsLasso(),
        ml.OMP(3), ml.SGDRegressor(epochs=300),
    ]
    for model in models:
        model.fit(X, y)
        assert r2(model.predict(X), y) > 0.6, type(model).__name__


def test_clustering(X, y):
    models = [
        ml.KMeans(3), ml.AgglomerativeClustering(3), ml.DBSCAN(eps=1.2, min_samples=4),
        ml.MeanShift(bandwidth=1.5), ml.GaussianMixture(3), ml.BIRCH(3, threshold=1.2),
        ml.OPTICS(min_samples=4, eps=1.0), ml.AffinityPropagation(preference=-10.0),
    ]
    for model in models:
        model.fit(X)
        assert purity(model.labels_, y) > 0.75, type(model).__name__


def test_dimensionality_reduction():
    X = torch.randn(80, 4)
    X[:, 2:] = X[:, :2] @ torch.tensor([[1.0, 2.0], [3.0, -1.0]]) + 0.05 * torch.randn(80, 2)
    y = (X[:, 0] > 0).long()
    models = [
        (ml.PCA(2), ()), (ml.LDA(1), (y,)), (ml.KernelPCA(2), ()),
        (ml.FactorAnalysis(2), ()), (ml.ICA(2), ()), (ml.MDS(2), ()),
        (ml.Isomap(2), ()), (ml.LLE(2), ()), (ml.TSNE(2, n_iter=250), ()),
        (ml.UMAP(2, n_iter=150), ()),
    ]
    for model, args in models:
        Z = model.fit_transform(X, *args)
        assert Z.shape[0] == len(X) and torch.isfinite(Z).all(), type(model).__name__
    assert torch.isfinite(ml.NMF(3).fit_transform(torch.rand(60, 5))).all()


def test_ensembles(Xc, yc, Xr, yr):
    classifiers = [
        ml.BaggingClassifier(ml.DecisionTreeClassifier(max_depth=4), n_estimators=10),
        ml.VotingClassifier([ml.LogisticRegression(epochs=300), ml.KNNClassifier(5)]),
        ml.Stacking([ml.LogisticRegression(epochs=300), ml.DecisionTreeClassifier(max_depth=4)]),
        ml.XGBoostClassifier(n_estimators=20), ml.CatBoostClassifier(n_estimators=20),
    ]
    for model in classifiers:
        model.fit(Xc, yc)
        assert accuracy(model.predict(Xc), yc) > 0.75, type(model).__name__
    regressors = [
        ml.BaggingRegressor(ml.DecisionTreeRegressor(max_depth=6), n_estimators=10),
        ml.VotingRegressor([ml.LinearRegression(), ml.DecisionTreeRegressor(max_depth=6)]),
        ml.Stacking([ml.LinearRegression(), ml.DecisionTreeRegressor(max_depth=6)],
                    task="regression"),
        ml.XGBoostRegressor(n_estimators=20), ml.LightGBMRegressor(n_estimators=20),
        ml.CatBoostRegressor(n_estimators=20),
    ]
    for model in regressors:
        model.fit(Xr, yr)
        assert r2(model.predict(Xr), yr) > 0.6, type(model).__name__
    Xcat = torch.cat([Xr[:, :1], torch.randint(0, 4, (len(Xr), 1)).float(), Xr[:, 1:]], 1)
    cat = ml.CatBoostRegressor(n_estimators=20, cat_features=[1]).fit(Xcat, yr)
    Xcat[0, 1] = 99  # unseen category falls back to the prior
    assert r2(cat.predict(Xcat), yr) > 0.4


def test_anomaly():
    normal = torch.randn(100, 2)
    outliers = torch.tensor([[6.0, 6.0], [-6.0, 6.0], [6.0, -6.0], [-6.0, -6.0]])
    X = torch.cat([normal, outliers])
    for model in [ml.IsolationForest(n_estimators=30, contamination=0.05),
                  ml.LOF(k=5, contamination=0.05)]:
        model.fit(X)
        assert model.score_samples(outliers).mean() < model.score_samples(normal).mean()
    svm = ml.OneClassSVM(nu=0.05).fit(normal)
    assert svm.decision_function(outliers).mean() < svm.decision_function(normal).mean()


def test_association():
    transactions = [{0, 1, 2}, {0, 1}, {1, 2}, {0, 1, 2}, {0, 2}, {2, 3}]
    apriori = ml.Apriori(min_support=0.3, min_confidence=0.5).fit(transactions)
    eclat = ml.Eclat(min_support=0.3).fit(transactions)
    assert frozenset({0, 1}) in apriori.freq_itemsets_
    assert set(apriori.freq_itemsets_) == set(eclat.freq_itemsets_)
    assert apriori.rules_


def test_embeddings():
    centers = torch.tensor([[-3.0, 0.0], [3.0, 0.0], [0.0, 3.0]])
    X = torch.cat([c + 0.3 * torch.randn(30, 2) for c in centers])
    y = torch.arange(3).repeat_interleave(30)
    for model in [ml.TSNE(2, perplexity=15, n_iter=400),
                  ml.UMAP(2, n_neighbors=10, n_iter=500)]:
        labels = ml.KMeans(3).fit_predict(model.fit_transform(X))
        assert purity(labels, y) > 0.8, type(model).__name__


if __name__ == "__main__":
    torch.manual_seed(0)
    Xc, yc = blobs()
    Xr, yr = regression_data()
    for name, fn in [
        ("classification", lambda: test_classification(Xc, yc)),
        ("regression", lambda: test_regression(Xr, yr)),
        ("clustering", lambda: test_clustering(Xc, yc)),
        ("dimensionality reduction", test_dimensionality_reduction),
        ("ensembles", lambda: test_ensembles(Xc, yc, Xr, yr)),
        ("anomaly detection", test_anomaly),
        ("association rules", test_association),
        ("embeddings", test_embeddings),
    ]:
        fn()
        print(f"OK  {name}")
