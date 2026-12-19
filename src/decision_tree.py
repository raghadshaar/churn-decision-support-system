import numpy as np


def gini(y):
    if len(y) == 0:
        return 0
    p = np.mean(y)
    return 1 - (p**2 + (1 - p)**2)


def best_split(X, y):
    best = {"gain": 0, "feature": None, "threshold": None}
    parent = gini(y)
    n = len(y)
    for j in range(X.shape[1]):
        values = np.unique(X[:, j])
        if len(values) > 50:
            values = np.percentile(X[:, j], np.linspace(2, 98, 49))
        for t in values:
            left = X[:, j] <= t
            y_left, y_right = y[left], y[~left]
            if len(y_left) == 0 or len(y_right) == 0:
                continue
            weighted = (len(y_left) * gini(y_left) + len(y_right) * gini(y_right)) / n
            gain = parent - weighted
            if gain > best["gain"]:
                best = {"gain": gain, "feature": j, "threshold": t}
    return best


class DecisionTreeScratch:
    def __init__(self, max_depth=5, min_samples_split=20):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split

    def fit(self, X, y):
        self.root = self._build(X, y, depth=0)
        return self

    def _leaf(self, y):
        return {"leaf": True, "prob": float(np.mean(y))}

    def _build(self, X, y, depth):
        if depth >= self.max_depth or len(y) < self.min_samples_split or gini(y) == 0:
            return self._leaf(y)
        split = best_split(X, y)
        if split["feature"] is None:
            return self._leaf(y)
        j, t = split["feature"], split["threshold"]
        left = X[:, j] <= t
        return {
            "leaf": False, "feature": j, "threshold": t,
            "left": self._build(X[left], y[left], depth + 1),
            "right": self._build(X[~left], y[~left], depth + 1),
        }

    def _predict_one(self, x, node):
        while not node["leaf"]:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node["prob"]

    def predict_proba(self, X):
        return np.array([self._predict_one(x, self.root) for x in X])

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)