"""
playstore_predictor.py  -  use the saved Play Store popularity model anywhere.

Needs only NumPy and pandas. Keep this file next to playstore_model.pkl.

    # in Python / any notebook
    from playstore_predictor import predict_new
    result = predict_new("new_apps.csv")

    # from a terminal
    python playstore_predictor.py new_apps.csv          # writes new_apps_predictions.csv

The new CSV needs the same columns as googleplaystore.csv
(App, Category, Rating, Reviews, Size, Type, Price, Content Rating, Genres, Last Updated, Android Ver).
Installs is NOT needed: that is what the model predicts.

The feature function and model classes below are copied unchanged from the project notebook,
so new apps are processed exactly like the training data.
"""
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- features (same as notebook Section 2.2)
def make_features(df, info=None):
    df = df.copy()
    df["Reviews"] = pd.to_numeric(df["Reviews"], errors="coerce").fillna(0)
    df["Price"] = pd.to_numeric(df["Price"].astype(str).str.replace("$", ""), errors="coerce").fillna(0)
    df["Size_MB"] = pd.to_numeric(df["Size"].astype(str).str.replace("M", "").str.replace("k", "e-3"), errors="coerce")  # "Varies with device" -> NaN
    df["Is_Paid"] = (df["Type"] == "Paid").astype(int)
    df["Genre_Count"] = df["Genres"].str.count(";") + 1
    df["Last Updated"] = pd.to_datetime(df["Last Updated"], format="%B %d, %Y")
    df["Min_Android"] = df["Android Ver"].astype(str).str.extract(r"^(\d+\.\d+)")[0].astype(float)
    df["Name_Length"] = df["App"].str.len()
    df["Log_Reviews"] = np.log1p(df["Reviews"])              # reviews are very skewed

    if info is None:                                          # training data: learn these values once
        info = {"ref_date": df["Last Updated"].max(),
                "medians": {c: df[c].median() for c in ["Rating", "Size_MB", "Min_Android"]},
                "categories": sorted(df["Category"].unique()),
                "content": sorted(df["Content Rating"].unique())}
    df["Days_Since_Update"] = (info["ref_date"] - df["Last Updated"]).dt.days
    for col, med in info["medians"].items():                  # missing values -> training median
        df[col] = df[col].fillna(med)
    df["Category_Code"] = df["Category"].map({c: i for i, c in enumerate(info["categories"])}).fillna(-1).astype(int)
    df["Content_Code"] = df["Content Rating"].map({c: i for i, c in enumerate(info["content"])}).fillna(-1).astype(int)  # unknown -> -1

    if "Installs" in df:                                      # target (new apps won't have it)
        df["Installs"] = df["Installs"].astype(str).str.replace("+", "").str.replace(",", "").astype(int)
        df["Tier"] = pd.cut(df["Installs"], [-1, 9_999, 999_999, 9_999_999, np.inf], labels=[0, 1, 2, 3]).astype(int)
    return df, info


# ---------------------------------------------------------------- models (same as notebook Section 5)
def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)

class LogReg:
    def fit(self, X, y, lr=0.5, epochs=1000):
        self.W, self.b = np.zeros((X.shape[1], 4)), np.zeros(4)
        Y = np.eye(4)[y]
        for _ in range(epochs):
            P = softmax(X @ self.W + self.b)
            self.W -= lr * X.T @ (P - Y) / len(X)
            self.b -= lr * (P - Y).mean(0)
        return self
    def proba(self, X):
        return softmax(X @ self.W + self.b)

class KNN:
    def __init__(self, k=15):
        self.k = k
    def fit(self, X, y):
        self.X, self.y = X, y
        return self
    def proba(self, X):
        d = np.sqrt(np.maximum((X**2).sum(1)[:, None] + (self.X**2).sum(1)[None, :] - 2 * X @ self.X.T, 0))
        nearest = self.y[np.argsort(d, axis=1)[:, :self.k]]
        return np.stack([(nearest == c).mean(1) for c in range(4)], axis=1)

class GaussianNB:
    def fit(self, X, y):
        self.prior = np.array([np.mean(y == c) for c in range(4)])
        self.mu = np.array([X[y == c].mean(0) for c in range(4)])
        self.var = np.array([X[y == c].var(0) for c in range(4)]) + 1e-2   # smoothing: a 0/1 column can have 0 variance in a class
        return self
    def proba(self, X):
        logp = np.log(self.prior) - 0.5 * (np.log(2 * np.pi * self.var) + (X[:, None] - self.mu) ** 2 / self.var).sum(2)
        return softmax(logp)


class MultinomialNB:
    # features -> bin counts -> multinomial Naive Bayes with Laplace smoothing (alpha = 1)
    def __init__(self, bins=10, alpha=1.0):
        self.bins, self.alpha = bins, alpha
    def counts(self, X):
        cols = []
        for j, e in enumerate(self.edges):
            b = np.searchsorted(e, X[:, j], side="right")        # which bin each value falls in
            cols.append(np.eye(len(e) + 1)[b])                   # one-hot = a count of 1 for that bin
        return np.hstack(cols)
    def fit(self, X, y):
        q = np.linspace(0, 1, self.bins + 1)[1:-1]
        self.edges = []                                          # bin edges from train only
        for j in range(X.shape[1]):
            u = np.unique(X[:, j])
            if len(u) <= self.bins:                               # few values (e.g. 0/1 columns): one bin per value
                self.edges.append((u[:-1] + u[1:]) / 2)
            else:
                self.edges.append(np.unique(np.quantile(X[:, j], q)))
        C = self.counts(X)
        self.log_prior = np.log([np.mean(y == c) for c in range(4)])
        n = np.array([C[y == c].sum(0) for c in range(4)]) + self.alpha        # count per (class, bin) + smoothing
        self.log_theta = np.log(n / n.sum(1, keepdims=True))                  # P(bin | class)
        return self
    def proba(self, X):
        return softmax(self.log_prior + self.counts(X) @ self.log_theta.T)

class LinearSVM:
    # multi-class (Crammer-Singer) SVM: the true tier's score must beat every other tier's score by a margin of 1
    # loss = lam/2 * ||W||^2 + mean(max(0, 1 + best_wrong_score - true_score)), trained by (sub)gradient descent
    def __init__(self, lam=0.001):
        self.lam = lam
    def fit(self, X, y, lr=0.1, epochs=1000):
        lam, n = self.lam, len(X)
        self.W, self.b = np.zeros((X.shape[1], 4)), np.zeros(4)
        for _ in range(epochs):
            S = X @ self.W + self.b
            M = S - S[np.arange(n), y][:, None] + 1               # margin violation for each wrong tier
            M[np.arange(n), y] = 0
            j = M.argmax(1)                                       # the most-violating wrong tier
            hit = M[np.arange(n), j] > 0                          # only points inside the margin push
            G = np.zeros((n, 4))
            G[np.arange(n)[hit], j[hit]] += 1                     # push the wrong tier's score down
            G[np.arange(n)[hit], y[hit]] -= 1                     # push the true tier's score up
            self.W -= lr * (lam * self.W + X.T @ G / n)
            self.b -= lr * G.mean(0)
        return self
    def proba(self, X):
        return softmax(X @ self.W + self.b)     # SVM gives scores, not probabilities; softmax only for soft voting


def accuracy(model, Xa, ya):
    return np.mean(model.proba(Xa).argmax(1) == ya)

class DecisionTree:
    def __init__(self, max_depth=10, min_leaf=5, max_features=None, n_thresh=16, seed=0):
        self.max_depth, self.min_leaf, self.max_features, self.n_thresh, self.seed = max_depth, min_leaf, max_features, n_thresh, seed

    def fit(self, X, y, w=None):
        self.r = np.random.default_rng(self.seed)
        w = np.ones(len(y)) if w is None else w
        self.importance = np.zeros(X.shape[1])                    # total Gini decrease per feature
        self.root = self.grow(X, np.eye(4)[y] * w[:, None], 0)   # weighted one-hot labels (weights used by AdaBoost)
        return self

    def grow(self, X, Y, depth):
        counts = Y.sum(0)
        total = counts.sum()
        leaf = counts / total                                     # class probabilities at this node
        if depth == self.max_depth or len(X) < 2 * self.min_leaf or counts.max() >= total * (1 - 1e-9):
            return leaf
        best_score, best = total - (counts**2).sum() / total, None   # Gini of the parent (times weight)
        feats = range(X.shape[1]) if self.max_features is None else \
                self.r.choice(X.shape[1], self.max_features, replace=False)
        for f in feats:
            thr = np.unique(np.quantile(X[:, f], np.linspace(0, 1, self.n_thresh + 2)[1:-1]))
            M = X[:, f][:, None] <= thr                           # rows going left, for every threshold
            left = M.T.astype(float) @ Y                          # class weights on the left
            right = counts - left
            nl, nr = left.sum(1), right.sum(1)
            gini = nl - (left**2).sum(1) / np.maximum(nl, 1e-12) + nr - (right**2).sum(1) / np.maximum(nr, 1e-12)
            ok = (M.sum(0) >= self.min_leaf) & ((~M).sum(0) >= self.min_leaf)
            gini[~ok] = np.inf
            i = np.argmin(gini)
            if gini[i] < best_score - 1e-12:
                best_score, best = gini[i], (f, thr[i])
        if best is None:
            return leaf
        f, t = best
        self.importance[f] += total - (counts**2).sum() / total - best_score
        go_left = X[:, f] <= t
        return (f, t, self.grow(X[go_left], Y[go_left], depth + 1), self.grow(X[~go_left], Y[~go_left], depth + 1))

    def proba(self, X):
        out = np.zeros((len(X), 4))
        def walk(node, idx):
            if isinstance(node, np.ndarray):
                out[idx] = node
                return
            f, t, L, R = node
            go_left = X[idx, f] <= t
            walk(L, idx[go_left])
            walk(R, idx[~go_left])
        walk(self.root, np.arange(len(X)))
        return out

class RandomForest:
    def __init__(self, n_trees=50, max_depth=10, seed=0):
        self.n_trees, self.max_depth, self.seed = n_trees, max_depth, seed
    def fit(self, X, y):
        r = np.random.default_rng(self.seed)
        m = max(1, int(np.sqrt(X.shape[1])))                      # features tried at each split
        self.trees = []
        for t in range(self.n_trees):
            rows = r.integers(0, len(X), len(X))                  # bootstrap sample
            self.trees.append(DecisionTree(self.max_depth, max_features=m, seed=self.seed + t).fit(X[rows], y[rows]))
        return self
    def proba(self, X):
        return np.mean([t.proba(X) for t in self.trees], axis=0)  # average the trees
    def importance(self):
        imp = np.mean([t.importance for t in self.trees], axis=0)
        return imp / imp.sum()

class AdaBoost:
    # SAMME (multi-class AdaBoost) with decision stumps
    def __init__(self, n_rounds=100, depth=1):
        self.n_rounds, self.depth = n_rounds, depth
    def fit(self, X, y):
        w = np.ones(len(y)) / len(y)
        self.stumps, self.alphas = [], []
        for _ in range(self.n_rounds):
            stump = DecisionTree(max_depth=self.depth, min_leaf=1).fit(X, y, w)
            wrong = stump.proba(X).argmax(1) != y
            err = w[wrong].sum() / w.sum()
            if err >= 1 - 1 / 4:                                  # no better than guessing: stop
                break
            err = max(err, 1e-10)
            alpha = np.log((1 - err) / err) + np.log(4 - 1)
            w = w * np.exp(alpha * wrong)                         # boost the weight of the mistakes
            w /= w.sum()
            self.stumps.append(stump)
            self.alphas.append(alpha)
        return self
    def proba(self, X):
        votes = sum(a * np.eye(4)[s.proba(X).argmax(1)] for s, a in zip(self.stumps, self.alphas))
        return votes / votes.sum(1, keepdims=True)


# ---------------------------------------------------------------- loading and predicting
class _Unpickler(pickle.Unpickler):
    # The model was saved from the notebook, where the classes lived in "__main__".
    # Point those names to the copies in this file, so the .pkl opens anywhere.
    def find_class(self, module, name):
        if module == "__main__" and name in globals():
            return globals()[name]
        return super().find_class(module, name)


def load_model(model_path=os.path.join(HERE, "playstore_model.pkl")):
    with open(model_path, "rb") as f:
        return _Unpickler(f).load()


def predict_new(data, model_path=os.path.join(HERE, "playstore_model.pkl")):
    """data: a CSV path or a pandas DataFrame with the Play Store columns."""
    b = load_model(model_path)
    new = pd.read_csv(data) if isinstance(data, str) else data
    new, _ = make_features(new, b["info"])                   # same processing as training
    onehot = (new["Category"].to_numpy()[:, None] == np.array(b["info"]["categories"])[None, :]).astype(float)
    X = np.hstack([new[b["numeric"]].to_numpy(float), onehot])
    P = b["model"].proba((X - b["mean"]) / b["std"])
    new["Predicted_Tier"] = [b["tiers"][i] for i in P.argmax(1)]
    new["Confidence"] = P.max(1).round(3)
    for i, t in enumerate(b["tiers"]):
        new[f"P_{t}"] = P[:, i].round(3)
    return new


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python playstore_predictor.py new_apps.csv [playstore_model.pkl]")
        sys.exit(1)
    csv_in = sys.argv[1]
    result = predict_new(csv_in, *sys.argv[2:3])
    csv_out = os.path.splitext(csv_in)[0] + "_predictions.csv"
    result.to_csv(csv_out, index=False)
    print(f"Model: {load_model(*sys.argv[2:3])['model_name']}")
    print(result[["App", "Category", "Predicted_Tier", "Confidence"]].to_string(index=False))
    print(f"\nSaved {len(result)} predictions to {csv_out}")
