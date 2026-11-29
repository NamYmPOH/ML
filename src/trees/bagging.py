"""Bagging và rừng ngẫu nhiên (Breiman 1996, 2001) trên CART của nhóm, kèm ước lượng ngoài túi (OOB).

Mẫu bootstrap được biểu diễn bằng ``sample_weight`` = số lần mỗi mẫu được rút (giống
scikit-learn), tương đương huấn luyện trên tập đã nhân bản dòng (xem test_cart).
Mẫu có số lần rút bằng 0 là mẫu ngoài túi của cây đó.

- Bagging: mỗi nút xét mọi đặc trưng (``max_features=None``).
- Rừng ngẫu nhiên: mỗi nút chỉ xét ``max_features`` đặc trưng rút ngẫu nhiên, làm giảm tương
  quan ρ giữa các cây; theo B.2, Var = ρσ² + (1-ρ)σ²/B nên giảm ρ mới giảm được phần không
  triệt tiêu khi B → ∞.
Mặc định ``max_features`` giống scikit-learn: "sqrt" cho phân loại, 1.0 (mọi đặc trưng) cho hồi quy.
"""

import numpy as np

from .cart import DecisionTreeClassifier, DecisionTreeRegressor


class _BaseForest:
    _tree_class = None

    def __init__(self, n_estimators=100, max_features=None, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_samples=None, random_state=None):
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_samples = max_samples
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        n = len(X)
        m = self._n_draws(n)
        rng = np.random.default_rng(self.random_state)
        self._init_target(y)

        self.estimators_ = []
        self.oob_errors_ = np.empty(self.n_estimators)  # sai số OOB sau b cây (bài C.4)
        oob_sum = np.zeros((n,) + self._pred_shape())
        oob_count = np.zeros(n, dtype=int)
        for b in range(self.n_estimators):
            counts = np.bincount(rng.integers(0, n, size=m), minlength=n)
            tree = self._tree_class(
                max_depth=self.max_depth, min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf, max_features=self.max_features,
                random_state=int(rng.integers(2**32)),
            ).fit(X, y, sample_weight=counts)
            self.estimators_.append(tree)

            oob = counts == 0
            if oob.any():
                oob_sum[oob] += self._tree_output(tree, X[oob])
                oob_count[oob] += 1
            seen = oob_count > 0
            self.oob_errors_[b] = (self._error(oob_sum[seen] / self._bcast(oob_count[seen]), y[seen])
                                   if seen.any() else np.nan)

        self.oob_count_ = oob_count  # số cây mà mỗi mẫu nằm ngoài túi; trung bình/B ≈ e^-1 (B.5)
        seen = oob_count > 0
        oob_pred = np.full_like(oob_sum, np.nan)
        oob_pred[seen] = oob_sum[seen] / self._bcast(oob_count[seen])
        self._set_oob(oob_pred, y, seen)
        return self

    def _n_draws(self, n):
        if self.max_samples is None:
            return n
        if isinstance(self.max_samples, float):
            return max(1, int(round(self.max_samples * n)))
        return int(self.max_samples)

    @staticmethod
    def _bcast(count):
        """Định dạng số đếm để chia cho tổng dự đoán (lớp con phân loại thêm trục lớp)."""
        return count

    def _mean_output(self, X):
        X = np.asarray(X, dtype=float)
        return sum(self._tree_output(t, X) for t in self.estimators_) / len(self.estimators_)

    @property
    def feature_importances_(self):
        imp = np.mean([t.feature_importances_ for t in self.estimators_], axis=0)
        return imp / imp.sum() if imp.sum() > 0 else imp


class RandomForestRegressor(_BaseForest):
    _tree_class = DecisionTreeRegressor

    def __init__(self, n_estimators=100, max_features=1.0, **kwargs):
        super().__init__(n_estimators=n_estimators, max_features=max_features, **kwargs)

    def _init_target(self, y):
        pass

    def _pred_shape(self):
        return ()

    def _tree_output(self, tree, X):
        return tree.predict(X)

    @staticmethod
    def _error(pred, y):
        return float(np.mean((pred - y) ** 2))

    def _set_oob(self, oob_pred, y, seen):
        self.oob_prediction_ = oob_pred
        resid = np.sum((y[seen] - oob_pred[seen]) ** 2)
        self.oob_score_ = 1.0 - resid / np.sum((y[seen] - y[seen].mean()) ** 2)  # R² như sklearn

    def predict(self, X):
        return self._mean_output(X)


class RandomForestClassifier(_BaseForest):
    """Bỏ phiếu mềm: trung bình xác suất của các cây (như scikit-learn)."""
    _tree_class = DecisionTreeClassifier

    def __init__(self, n_estimators=100, max_features="sqrt", **kwargs):
        super().__init__(n_estimators=n_estimators, max_features=max_features, **kwargs)

    def _init_target(self, y):
        self.classes_ = np.unique(y)

    def _pred_shape(self):
        return (len(self.classes_),)

    @staticmethod
    def _bcast(count):
        return count[:, None]

    def _tree_output(self, tree, X):
        return tree.predict_proba(X)  # cây nhận toàn bộ y nên có đủ mọi lớp, đúng thứ tự classes_

    def _error(self, proba, y):
        return float(np.mean(self.classes_[np.argmax(proba, axis=1)] != y))

    def _set_oob(self, oob_pred, y, seen):
        self.oob_decision_function_ = oob_pred
        self.oob_score_ = 1.0 - self._error(oob_pred[seen], y[seen])  # độ chính xác

    def predict_proba(self, X):
        return self._mean_output(X)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class BaggingRegressor(RandomForestRegressor):
    """Bagging cây hồi quy: rừng ngẫu nhiên với mọi đặc trưng ở mọi nút."""

    def __init__(self, n_estimators=100, **kwargs):
        super().__init__(n_estimators=n_estimators, max_features=None, **kwargs)


class BaggingClassifier(RandomForestClassifier):
    """Bagging cây phân loại: rừng ngẫu nhiên với mọi đặc trưng ở mọi nút."""

    def __init__(self, n_estimators=100, **kwargs):
        super().__init__(n_estimators=n_estimators, max_features=None, **kwargs)
