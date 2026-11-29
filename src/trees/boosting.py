"""Boosting bậc nhất cài bằng NumPy (Phần A.3).

- ``AdaBoostClassifier``: AdaBoost rời rạc hai lớp (Freund & Schapire 1997) với cây gốc
  (decision stump) cực tiểu sai số có trọng số; α_t = ½ ln((1-ε_t)/ε_t) đúng như B.3.
- ``GradientBoostingRegressor``: tăng cường gradient (Friedman 2001) cho hồi quy với mất mát
  bình phương hoặc Huber, hệ số co ``learning_rate`` và lấy mẫu con không hoàn lại ``subsample``.
"""

import numpy as np

from .cart import DecisionTreeRegressor


# =============================================================== AdaBoost

def _best_stump(X, ys, D):
    """Cây gốc cực tiểu sai số có trọng số Σ D_i 1{h(x_i) ≠ y_i}, nhãn ys ∈ {-1, +1}.

    h(x) = s nếu x_f <= ngưỡng, ngược lại -s. Trả về (sai số, f, ngưỡng, s).
    Khi bằng nhau: đặc trưng nhỏ hơn, rồi vị trí tách nhỏ hơn, rồi s = +1 trước.
    """
    n, d = X.shape
    total = D.sum()
    best = (np.inf, 0, np.inf, 1)
    for f in range(d):
        order = np.argsort(X[:, f], kind="stable")
        xs, yo, Do = X[order, f], ys[order], D[order]
        # vị trí k = 0..n: k mẫu đầu sang trái
        neg_left = np.concatenate([[0.0], np.cumsum(Do * (yo < 0))])
        pos_left = np.concatenate([[0.0], np.cumsum(Do * (yo > 0))])
        err_plus = neg_left + (pos_left[-1] - pos_left)  # trái dự đoán +1, phải -1
        valid = np.ones(n + 1, dtype=bool)
        valid[1:n] = xs[1:] > xs[:-1]
        errs = np.concatenate([np.where(valid, err_plus, np.inf),
                               np.where(valid, total - err_plus, np.inf)])
        j = int(np.argmin(errs))
        if errs[j] < best[0]:
            k, s = j % (n + 1), (1 if j <= n else -1)
            thr = -np.inf if k == 0 else np.inf if k == n else (xs[k - 1] + xs[k]) / 2
            best = (float(errs[j]), f, thr, s)
    return best


class AdaBoostClassifier:
    """AdaBoost rời rạc hai lớp với cây gốc.

    Thuộc tính sau khi fit (dùng cho bài C.2 và kiểm chứng B.3):
    ``estimator_errors_`` (ε_t), ``estimator_weights_`` (α_t), ``sample_weights_`` (phân phối D_t
    trước vòng t, thêm D_{T+1} ở cuối), ``train_errors_`` (sai số huấn luyện sau t vòng),
    ``error_bounds_`` (∏ 2√(ε(1-ε))).
    """

    def __init__(self, n_estimators=50):
        self.n_estimators = n_estimators

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("Cài đặt này chỉ hỗ trợ hai lớp")
        ys = np.where(np.asarray(y) == self.classes_[1], 1.0, -1.0)
        n = len(ys)
        D = np.full(n, 1.0 / n)
        F = np.zeros(n)
        self.stumps_, eps_l, alpha_l, err_l, bound_l, hist = [], [], [], [], [], [D.copy()]
        bound = 1.0
        for _ in range(self.n_estimators):
            eps, f, thr, s = _best_stump(X, ys, D)
            if eps >= 0.5:  # không còn bộ học yếu tốt hơn ngẫu nhiên
                break
            eps_c = max(eps, 1e-10)  # ε = 0: bộ học hoàn hảo, giới hạn α cho hữu hạn
            alpha = 0.5 * np.log((1 - eps_c) / eps_c)
            h = np.where(X[:, f] <= thr, s, -s)
            D = D * np.exp(-alpha * ys * h)
            D /= D.sum()
            F += alpha * h
            bound *= 2 * np.sqrt(eps * (1 - eps))
            self.stumps_.append((f, thr, s))
            eps_l.append(eps); alpha_l.append(alpha); hist.append(D.copy())
            err_l.append(float(np.mean(ys * F <= 0))); bound_l.append(bound)
            if eps == 0:
                break
        self.estimator_errors_ = np.array(eps_l)
        self.estimator_weights_ = np.array(alpha_l)
        self.sample_weights_ = np.array(hist)
        self.train_errors_ = np.array(err_l)
        self.error_bounds_ = np.array(bound_l)
        return self

    def staged_decision_function(self, X):
        X = np.asarray(X, dtype=float)
        F = np.zeros(len(X))
        for (f, thr, s), a in zip(self.stumps_, self.estimator_weights_):
            F = F + a * np.where(X[:, f] <= thr, s, -s)
            yield F

    def decision_function(self, X):
        F = np.zeros(len(X))
        for F in self.staged_decision_function(X):
            pass
        return F

    def predict(self, X):
        return np.where(self.decision_function(X) > 0, self.classes_[1], self.classes_[0])


# ===================================================== Gradient boosting

def _huber(r, delta):
    a = np.abs(r)
    return np.where(a <= delta, 0.5 * r ** 2, delta * (a - 0.5 * delta))


class GradientBoostingRegressor:
    """Tăng cường gradient cho hồi quy.

    loss="squared_error": F_0 = trung bình, giả phần dư r = y - F, giá trị lá = trung bình r.
    loss="huber": F_0 = trung vị, δ_m = phân vị ``alpha`` của |y - F| (Friedman 2001), giả phần
    dư bị cắt ở ±δ; giá trị lá theo Friedman: trung vị + trung bình phần chênh bị cắt ở ±δ.
    ``subsample`` < 1: mỗi vòng huấn luyện cây trên mẫu con không hoàn lại (stochastic GB).
    """

    def __init__(self, loss="squared_error", learning_rate=0.1, n_estimators=100, max_depth=3,
                 min_samples_split=2, min_samples_leaf=1, max_features=None, subsample=1.0,
                 alpha=0.9, random_state=None):
        if loss not in ("squared_error", "huber"):
            raise ValueError("loss phải là 'squared_error' hoặc 'huber'")
        self.loss = loss
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.subsample = subsample
        self.alpha = alpha
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        n = len(y)
        rng = np.random.default_rng(self.random_state)
        huber = self.loss == "huber"
        self.init_ = float(np.median(y) if huber else np.mean(y))
        F = np.full(n, self.init_)
        n_sub = max(1, int(self.subsample * n))
        self.estimators_ = []
        self.train_score_ = np.empty(self.n_estimators)  # mất mát trên mẫu trong túi sau mỗi vòng
        for m in range(self.n_estimators):
            r = y - F
            if huber:
                delta = np.quantile(np.abs(r), self.alpha)
                g = np.clip(r, -delta, delta)  # = -∂L/∂F của mất mát Huber
            else:
                g = r
            idx = np.arange(n) if n_sub == n else np.sort(rng.choice(n, n_sub, replace=False))
            tree = DecisionTreeRegressor(
                max_depth=self.max_depth, min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf, max_features=self.max_features,
                random_state=int(rng.integers(2**32)),
            ).fit(X[idx], g[idx])
            if huber:
                self._huber_leaf_values(tree, X[idx], r[idx], delta)
            F += self.learning_rate * tree.predict(X)
            self.estimators_.append(tree)
            ri = y[idx] - F[idx]
            self.train_score_[m] = (np.mean(_huber(ri, delta)) if huber else np.mean(ri ** 2))
        return self

    @staticmethod
    def _huber_leaf_values(tree, X, r, delta):
        """Bước tìm đường một chiều xấp xỉ của Friedman cho từng lá (thay giá trị lá tại chỗ)."""
        leaves = tree.apply(X)
        for leaf in np.unique(leaves):
            rl = r[leaves == leaf]
            med = np.median(rl)
            diff = rl - med
            tree.tree_value_[leaf] = med + np.mean(np.sign(diff) * np.minimum(delta, np.abs(diff)))

    def staged_predict(self, X):
        """Dự đoán sau từng vòng (dùng cho dừng sớm theo tập kiểm định)."""
        X = np.asarray(X, dtype=float)
        F = np.full(len(X), self.init_)
        for tree in self.estimators_:
            F = F + self.learning_rate * tree.predict(X)
            yield F

    def predict(self, X):
        F = None
        for F in self.staged_predict(X):
            pass
        return np.full(len(X), self.init_) if F is None else F

    @property
    def feature_importances_(self):
        imp = np.mean([t.feature_importances_ for t in self.estimators_], axis=0)
        return imp / imp.sum() if imp.sum() > 0 else imp
