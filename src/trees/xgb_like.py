"""Tăng cường gradient bậc hai theo cách tiếp cận của XGBoost (Chen & Guestrin 2016), Phần A.4.

Mỗi vòng xấp xỉ mất mát bằng khai triển Taylor bậc hai quanh dự đoán hiện tại (g_i, h_i là đạo
hàm bậc nhất, bậc hai) với chính quy hóa Ω(f) = γT + ½λΣw_j². Theo B.4:

    w*_j = -G_j / (H_j + λ)
    Gain = ½ [G_L²/(H_L+λ) + G_R²/(H_R+λ) - (G_L+G_R)²/(H_L+H_R+λ)] - γ

Thuật toán tham lam chính xác (exact greedy): duyệt mọi ngưỡng giữa hai giá trị liên tiếp.
Giống XGBoost: cây được mở rộng khi phần độ lợi chưa trừ γ dương, rồi cắt tỉa từ dưới lên các
nút có hai con là lá và Gain < 0. Nhờ vậy một phép tách yếu vẫn được giữ nếu bên dưới có phép
tách mạnh. Lưu ý quy ước: XGBoost bỏ hệ số ½ khi so với ``gamma``, nên ``gamma`` của XGBoost
bằng 2γ ở đây.
"""

import numpy as np

_LEAF = -1


class _SecondOrderTree:
    """Cây hồi quy trên (g, h) với trọng số lá w* và độ lợi B.4."""

    def __init__(self, max_depth, reg_lambda, gamma, min_child_weight):
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.min_child_weight = min_child_weight

    def fit(self, X, g, h, features):
        lam = self.reg_lambda
        max_depth = np.inf if self.max_depth is None else self.max_depth
        feature, threshold, left, right, value, gain = [], [], [], [], [], []
        stack = [(np.arange(len(g)), 0, _LEAF, False)]
        while stack:  # duyệt trước, trái trước
            idx, depth, parent, is_left = stack.pop()
            node = len(feature)
            G, H = g[idx].sum(), h[idx].sum()
            feature.append(_LEAF); threshold.append(np.nan); left.append(_LEAF); right.append(_LEAF)
            value.append(-G / (H + lam)); gain.append(0.0)
            if parent != _LEAF:
                (left if is_left else right)[parent] = node
            if depth >= max_depth or len(idx) < 2:
                continue
            best = self._best_split(X[idx], g[idx], h[idx], G, H, features)
            if best is None:
                continue
            f, thr, half_gain = best
            feature[node], threshold[node], gain[node] = f, thr, half_gain - self.gamma
            go_left = X[idx, f] <= thr
            stack.append((idx[~go_left], depth + 1, node, False))
            stack.append((idx[go_left], depth + 1, node, True))

        self.feature_ = np.array(feature, dtype=int)
        self.threshold_ = np.array(threshold)
        self.left_ = np.array(left, dtype=int)
        self.right_ = np.array(right, dtype=int)
        self.value_ = np.array(value)
        self.gain_ = np.array(gain)
        self._prune()
        return self

    def _best_split(self, X, g, h, G, H, features):
        lam, mcw = self.reg_lambda, self.min_child_weight
        parent_score = G ** 2 / (H + lam)
        best_gain, best = 1e-6 / 2, None  # như XGBoost: chỉ mở rộng khi độ lợi (chưa trừ γ) > kRtEps
        for f in features:
            order = np.argsort(X[:, f], kind="stable")
            xs = X[order, f]
            GL = np.cumsum(g[order])[:-1]
            HL = np.cumsum(h[order])[:-1]
            GR, HR = G - GL, H - HL
            valid = (xs[1:] > xs[:-1]) & (HL >= mcw) & (HR >= mcw)
            if not valid.any():
                continue
            half_gain = 0.5 * (GL ** 2 / (HL + lam) + GR ** 2 / (HR + lam) - parent_score)
            half_gain = np.where(valid, half_gain, -np.inf)
            i = int(np.argmax(half_gain))
            if half_gain[i] > best_gain:
                best_gain = half_gain[i]
                best = (int(f), float((xs[i] + xs[i + 1]) / 2), float(half_gain[i]))
        return best

    def _prune(self):
        """Cắt từ dưới lên: nút có hai con là lá và Gain < 0 trở thành lá (lặp tới khi hết)."""
        for t in range(len(self.left_) - 1, -1, -1):  # con có chỉ số lớn hơn cha
            l, r = self.left_[t], self.right_[t]
            if l != _LEAF and self.left_[l] == _LEAF and self.left_[r] == _LEAF and self.gain_[t] < 0:
                self.left_[t] = self.right_[t] = self.feature_[t] = _LEAF

    def predict(self, X):
        node = np.zeros(len(X), dtype=int)
        active = self.left_[node] != _LEAF
        while active.any():
            a = np.flatnonzero(active)
            nd = node[a]
            go_left = X[a, self.feature_[nd]] <= self.threshold_[nd]
            node[a] = np.where(go_left, self.left_[nd], self.right_[nd])
            active[a] = self.left_[node[a]] != _LEAF
        return self.value_[node]

    def n_leaves(self):
        stack, n = [0], 0
        while stack:
            t = stack.pop()
            if self.left_[t] == _LEAF:
                n += 1
            else:
                stack += [self.left_[t], self.right_[t]]
        return n


class _BaseXGB:
    def __init__(self, n_estimators=100, learning_rate=0.3, max_depth=6, reg_lambda=1.0, gamma=0.0,
                 min_child_weight=1.0, subsample=1.0, colsample_bytree=1.0, base_score=None,
                 random_state=None):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.gamma = gamma
        self.min_child_weight = min_child_weight
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.base_score = base_score
        self.random_state = random_state

    def fit(self, X, y, eval_set=None):
        """``eval_set=(X_val, y_val)``: ghi mất mát kiểm định mỗi vòng vào ``eval_loss_`` (dừng sớm)."""
        X = np.asarray(X, dtype=float)
        y = self._prepare_target(y)
        n, d = X.shape
        rng = np.random.default_rng(self.random_state)
        self.base_margin_ = self._base_margin(y)
        F = np.full(n, self.base_margin_)
        if eval_set is not None:
            Xv = np.asarray(eval_set[0], dtype=float)
            yv = self._prepare_target(eval_set[1])
            Fv = np.full(len(Xv), self.base_margin_)
        n_rows = max(1, int(round(self.subsample * n)))
        n_cols = max(1, int(round(self.colsample_bytree * d)))
        self.estimators_ = []
        self.train_loss_ = np.empty(self.n_estimators)
        self.eval_loss_ = np.empty(self.n_estimators) if eval_set is not None else None
        for m in range(self.n_estimators):
            g, h = self._grad_hess(y, F)
            rows = np.arange(n) if n_rows == n else np.sort(rng.choice(n, n_rows, replace=False))
            cols = np.arange(d) if n_cols == d else np.sort(rng.choice(d, n_cols, replace=False))
            tree = _SecondOrderTree(self.max_depth, self.reg_lambda, self.gamma,
                                    self.min_child_weight).fit(X[rows], g[rows], h[rows], cols)
            F += self.learning_rate * tree.predict(X)
            self.estimators_.append(tree)
            self.train_loss_[m] = self._loss(y, F)
            if eval_set is not None:
                Fv += self.learning_rate * tree.predict(Xv)
                self.eval_loss_[m] = self._loss(yv, Fv)
        return self

    def staged_margin(self, X):
        X = np.asarray(X, dtype=float)
        F = np.full(len(X), self.base_margin_)
        for tree in self.estimators_:
            F = F + self.learning_rate * tree.predict(X)
            yield F

    def margin(self, X, n_trees=None):
        """Tổng điểm (trước hàm liên kết); ``n_trees`` để dùng số cây tốt nhất khi dừng sớm."""
        X = np.asarray(X, dtype=float)
        F = np.full(len(X), self.base_margin_)
        for tree in self.estimators_[:n_trees]:
            F = F + self.learning_rate * tree.predict(X)
        return F


class XGBLikeRegressor(_BaseXGB):
    """objective="squared_error": g = F - y, h = 1.
    objective="pseudo_huber" (độ dốc δ = ``huber_slope``): với r = F - y,
    g = r / √(1+(r/δ)²), h = (1+(r/δ)²)^(-3/2) – bền với ngoại lai.
    """

    def __init__(self, objective="squared_error", huber_slope=1.0, **kwargs):
        if objective not in ("squared_error", "pseudo_huber"):
            raise ValueError("objective phải là 'squared_error' hoặc 'pseudo_huber'")
        self.objective = objective
        self.huber_slope = huber_slope
        super().__init__(**kwargs)

    def _prepare_target(self, y):
        return np.asarray(y, dtype=float)

    def _base_margin(self, y):
        return float(np.mean(y)) if self.base_score is None else float(self.base_score)

    def _grad_hess(self, y, F):
        r = F - y
        if self.objective == "squared_error":
            return r, np.ones_like(r)
        s = 1.0 + (r / self.huber_slope) ** 2
        return r / np.sqrt(s), s ** -1.5

    def _loss(self, y, F):
        r = F - y
        if self.objective == "squared_error":
            return float(np.mean(r ** 2))
        d = self.huber_slope
        return float(np.mean(d ** 2 * (np.sqrt(1 + (r / d) ** 2) - 1)))

    def staged_predict(self, X):
        yield from self.staged_margin(X)

    def predict(self, X, n_trees=None):
        return self.margin(X, n_trees)


class XGBLikeClassifier(_BaseXGB):
    """Phân loại hai lớp, mất mát logistic: p = σ(F), g = p - y, h = p(1 - p).

    Đây là trường hợp h_i thực sự thay đổi theo mẫu, nên khác hẳn boosting bậc nhất.
    """

    def _prepare_target(self, y):
        y = np.asarray(y)
        if not hasattr(self, "classes_") or self.classes_ is None:
            self.classes_ = np.unique(y)
        if len(self.classes_) != 2:
            raise ValueError("Chỉ hỗ trợ hai lớp")
        return (y == self.classes_[1]).astype(float)

    def fit(self, X, y, eval_set=None):
        self.classes_ = None
        return super().fit(X, y, eval_set)

    def _base_margin(self, y):
        p = 0.5 if self.base_score is None else float(self.base_score)
        return float(np.log(p / (1 - p)))

    def _grad_hess(self, y, F):
        p = 1.0 / (1.0 + np.exp(-F))
        return p - y, np.maximum(p * (1 - p), 1e-16)

    def _loss(self, y, F):
        return float(np.mean(np.logaddexp(0, F) - y * F))  # log-loss tính ổn định số

    def predict_proba(self, X, n_trees=None):
        p = 1.0 / (1.0 + np.exp(-self.margin(X, n_trees)))
        return np.column_stack([1 - p, p])

    def predict(self, X, n_trees=None):
        return self.classes_[(self.predict_proba(X, n_trees)[:, 1] > 0.5).astype(int)]
