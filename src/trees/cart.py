"""CART (Breiman và cộng sự, 1984) cài đặt từ đầu bằng NumPy.

- Phân loại: tiêu chí Gini hoặc entropy (log tự nhiên).
- Hồi quy: sai số bình phương (phương sai có trọng số tại nút).
- Cắt tỉa theo độ phức tạp chi phí (weakest-link, tham số ``ccp_alpha``).
- Hỗ trợ ``sample_weight`` (dùng cho AdaBoost) và ``max_features`` lấy mẫu
  đặc trưng tại *mỗi nút* (dùng cho rừng ngẫu nhiên).

Quy ước bám theo scikit-learn để đối chiếu được: ngưỡng là trung điểm hai giá
trị liên tiếp, mẫu có ``x <= ngưỡng`` đi sang trái, nút được đánh số theo thứ
tự duyệt trước (trái trước), cắt tỉa từng nút yếu nhất một.
Khác biệt: entropy dùng log tự nhiên (sklearn dùng log2) nên tạp chất và các
giá trị alpha của entropy bằng sklearn nhân ln 2; phép tách không đổi.
"""

import numpy as np

_LEAF = -1
_EPS = np.finfo(float).eps
_FEATURE_THRESHOLD = 1e-7  # hai giá trị chênh nhỏ hơn mức này coi như bằng nhau (như sklearn)


class _BaseCART:
    _is_classifier = False

    def __init__(self, criterion, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, ccp_alpha=0.0, random_state=None):
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.ccp_alpha = ccp_alpha
        self.random_state = random_state

    # ------------------------------------------------------------------ fit
    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("X phải là ma trận 2 chiều")
        n, d = X.shape
        Y = self._prepare_target(y)
        if len(Y) != n:
            raise ValueError("X và y khác số mẫu")
        w = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        if w.shape != (n,) or np.any(w < 0):
            raise ValueError("sample_weight phải không âm và có độ dài n")
        if self.ccp_alpha < 0:
            raise ValueError("ccp_alpha phải không âm")

        self.n_features_in_ = d
        self._rng = np.random.default_rng(self.random_state)
        self._k = self._resolve_max_features(d)
        self._build(X, Y, w)
        if self.ccp_alpha > 0:
            self._prune(self.ccp_alpha)
        return self

    def _build(self, X, Y, w):
        feature, threshold, left, right = [], [], [], []
        value, impurity, n_samples, w_samples = [], [], [], []
        max_depth = np.inf if self.max_depth is None else self.max_depth

        # Duyệt trước, trái trước: phần tử (chỉ số mẫu, độ sâu, nút cha, là con trái?)
        stack = [(np.arange(len(w)), 0, _LEAF, False)]
        while stack:
            idx, depth, parent, is_left = stack.pop()
            node = len(feature)
            val, imp = self._node_stats(Y[idx], w[idx])
            feature.append(_LEAF); threshold.append(np.nan)
            left.append(_LEAF); right.append(_LEAF)
            value.append(val); impurity.append(imp)
            n_samples.append(len(idx)); w_samples.append(w[idx].sum())
            if parent != _LEAF:
                (left if is_left else right)[parent] = node

            n = len(idx)
            if (depth >= max_depth or n < self.min_samples_split
                    or n < 2 * self.min_samples_leaf or imp <= _EPS):
                continue
            split = self._best_split(X[idx], Y[idx], w[idx])
            if split is None:
                continue
            f, thr = split
            feature[node], threshold[node] = f, thr
            go_left = X[idx, f] <= thr
            stack.append((idx[~go_left], depth + 1, node, False))
            stack.append((idx[go_left], depth + 1, node, True))

        self.tree_feature_ = np.array(feature, dtype=int)
        self.tree_threshold_ = np.array(threshold, dtype=float)
        self.tree_left_ = np.array(left, dtype=int)
        self.tree_right_ = np.array(right, dtype=int)
        self.tree_value_ = np.array(value, dtype=float)
        self.tree_impurity_ = np.array(impurity, dtype=float)
        self.tree_n_node_samples_ = np.array(n_samples, dtype=int)
        self.tree_weighted_n_node_samples_ = np.array(w_samples, dtype=float)

    def _resolve_max_features(self, d):
        m = self.max_features
        if m is None:
            return d
        if m == "sqrt":
            return max(1, int(np.sqrt(d)))
        if m == "log2":
            return max(1, int(np.log2(d)))
        if isinstance(m, float):
            return max(1, int(m * d))
        return max(1, min(int(m), d))

    def _best_split(self, X, Y, w):
        """Tìm (đặc trưng, ngưỡng) làm cực tiểu tổng tạp chất có trọng số của hai con."""
        n, d = X.shape
        leaf = self.min_samples_leaf
        features = self._rng.permutation(d)[:self._k] if self._k < d else range(d)
        best_cost, best = np.inf, None
        pos = np.arange(n - 1)  # tách giữa vị trí i và i+1 (sau khi sắp xếp)
        for f in features:
            order = np.argsort(X[:, f], kind="stable")
            xs = X[order, f]
            valid = (xs[1:] > xs[:-1] + _FEATURE_THRESHOLD) & (pos >= leaf - 1) & (pos <= n - leaf - 1)
            if not valid.any():
                continue
            with np.errstate(divide="ignore", invalid="ignore"):  # con có tổng trọng số 0
                cost = self._children_cost(Y[order], w[order])
            cost = np.where(valid & np.isfinite(cost), cost, np.inf)
            i = int(np.argmin(cost))  # vị trí đầu tiên nếu bằng nhau
            if cost[i] < best_cost:  # chặt: giữ đặc trưng duyệt trước nếu bằng nhau
                best_cost = cost[i]
                thr = (xs[i] + xs[i + 1]) / 2.0
                if thr == xs[i + 1] or not np.isfinite(thr):
                    thr = xs[i]
                best = (int(f), float(thr))
        return best

    # ---------------------------------------------------------- dự đoán
    def apply(self, X):
        """Chỉ số nút lá mà mỗi mẫu rơi vào."""
        X = np.asarray(X, dtype=float)
        node = np.zeros(len(X), dtype=int)
        active = self.tree_left_[node] != _LEAF
        while active.any():
            a = np.flatnonzero(active)
            nd = node[a]
            go_left = X[a, self.tree_feature_[nd]] <= self.tree_threshold_[nd]
            node[a] = np.where(go_left, self.tree_left_[nd], self.tree_right_[nd])
            active[a] = self.tree_left_[node[a]] != _LEAF
        return node

    # ------------------------------------------------------------ tiện ích
    def _reachable(self):
        keep = np.zeros(len(self.tree_left_), dtype=bool)
        stack = [0]
        while stack:
            t = stack.pop()
            keep[t] = True
            if self.tree_left_[t] != _LEAF:
                stack += [self.tree_right_[t], self.tree_left_[t]]
        return keep

    def get_n_leaves(self):
        return int(np.sum(self._reachable() & (self.tree_left_ == _LEAF)))

    def get_depth(self):
        depth = np.zeros(len(self.tree_left_), dtype=int)
        for t in np.flatnonzero(self._reachable()):  # cha luôn có chỉ số nhỏ hơn con
            if self.tree_left_[t] != _LEAF:
                depth[self.tree_left_[t]] = depth[self.tree_right_[t]] = depth[t] + 1
        return int(depth[self._reachable()].max())

    @property
    def feature_importances_(self):
        """Độ quan trọng dựa trên mức giảm tạp chất (MDI), chuẩn hóa tổng bằng 1."""
        imp = np.zeros(self.n_features_in_)
        W, I = self.tree_weighted_n_node_samples_, self.tree_impurity_
        for t in np.flatnonzero(self._reachable() & (self.tree_left_ != _LEAF)):
            l, r = self.tree_left_[t], self.tree_right_[t]
            imp[self.tree_feature_[t]] += W[t] * I[t] - W[l] * I[l] - W[r] * I[r]
        total = imp.sum()
        return imp / total if total > 0 else imp

    # ---------------------------------------------------------- cắt tỉa
    def _prune(self, alpha_stop):
        """Cắt tỉa weakest-link tại chỗ cho tới khi alpha hiệu dụng nhỏ nhất > alpha_stop.

        R(t) = (w_t / w_gốc) * tạp chất(t); alpha hiệu dụng của nút trong t là
        g(t) = (R(t) - R(T_t)) / (|lá(T_t)| - 1). Trả về dãy (alpha, tổng R các lá).
        """
        left, right = self.tree_left_.copy(), self.tree_right_.copy()
        R = self.tree_weighted_n_node_samples_ / self.tree_weighted_n_node_samples_[0] * self.tree_impurity_
        n_nodes = len(left)
        in_tree = np.ones(n_nodes, dtype=bool)
        alphas, impurities = [0.0], []
        while True:
            r_branch = np.zeros(n_nodes)
            n_leaves = np.zeros(n_nodes, dtype=int)
            for t in range(n_nodes - 1, -1, -1):  # con có chỉ số lớn hơn cha
                if not in_tree[t]:
                    continue
                if left[t] == _LEAF:
                    r_branch[t], n_leaves[t] = R[t], 1
                else:
                    r_branch[t] = r_branch[left[t]] + r_branch[right[t]]
                    n_leaves[t] = n_leaves[left[t]] + n_leaves[right[t]]
            if len(impurities) < len(alphas):
                impurities.append(r_branch[0])
            internal = np.flatnonzero(in_tree & (left != _LEAF))
            if len(internal) == 0:
                break
            g = (R[internal] - r_branch[internal]) / (n_leaves[internal] - 1)
            j = int(np.argmin(g))
            if g[j] > alpha_stop:
                break
            t = internal[j]
            stack = [left[t], right[t]]  # bỏ toàn bộ cây con dưới t
            while stack:
                s = stack.pop()
                in_tree[s] = False
                if left[s] != _LEAF:
                    stack += [left[s], right[s]]
            left[t] = right[t] = _LEAF
            alphas.append(float(g[j]))
        self.tree_left_, self.tree_right_ = left, right
        self.tree_feature_ = np.where(left == _LEAF, _LEAF, self.tree_feature_)
        return np.array(alphas), np.array(impurities)

    def cost_complexity_pruning_path(self, X, y, sample_weight=None):
        """Dãy alpha hiệu dụng và tổng tạp chất các lá tương ứng (giống sklearn)."""
        full = self.__class__(**{**self.get_params(), "ccp_alpha": 0.0})
        full.fit(X, y, sample_weight)
        alphas, impurities = full._prune(np.inf)
        return {"ccp_alphas": alphas, "impurities": impurities}

    def get_params(self):
        return {k: getattr(self, k) for k in ("criterion", "max_depth", "min_samples_split",
                                              "min_samples_leaf", "max_features", "ccp_alpha",
                                              "random_state")}


class DecisionTreeClassifier(_BaseCART):
    _is_classifier = True

    def __init__(self, criterion="gini", **kwargs):
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion phải là 'gini' hoặc 'entropy'")
        super().__init__(criterion, **kwargs)

    def _prepare_target(self, y):
        self.classes_, y_enc = np.unique(np.asarray(y), return_inverse=True)
        return np.eye(len(self.classes_))[y_enc]  # one-hot n x K

    def _node_stats(self, Y, w):
        counts = w @ Y
        p = counts / counts.sum()
        if self.criterion == "gini":
            imp = 1.0 - np.sum(p ** 2)
        else:
            nz = p[p > 0]
            imp = -np.sum(nz * np.log(nz))
        return p, float(imp)

    def _children_cost(self, Y, w):
        """Tổng tạp chất có trọng số của hai con, cho mọi vị trí tách (độ dài n-1)."""
        c = np.cumsum(Y * w[:, None], axis=0)
        cl = c[:-1]
        cr = c[-1] - cl
        cost = 0.0
        for c in (cl, cr):
            wc = c.sum(axis=1)
            if self.criterion == "gini":
                cost = cost + wc - np.sum(c ** 2, axis=1) / wc
            else:
                with np.errstate(divide="ignore", invalid="ignore"):
                    terms = np.where(c > 0, c * np.log(c / wc[:, None]), 0.0)
                cost = cost - terms.sum(axis=1)
        return cost

    def predict_proba(self, X):
        return self.tree_value_[self.apply(X)]

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class DecisionTreeRegressor(_BaseCART):
    def __init__(self, criterion="squared_error", **kwargs):
        if criterion != "squared_error":
            raise ValueError("criterion chỉ hỗ trợ 'squared_error'")
        super().__init__(criterion, **kwargs)

    def _prepare_target(self, y):
        return np.asarray(y, dtype=float).ravel()

    def _node_stats(self, y, w):
        W = w.sum()
        mean = np.dot(w, y) / W
        return mean, float(np.dot(w, (y - mean) ** 2) / W)

    def _children_cost(self, y, w):
        # SSE_trái + SSE_phải = hằng số - (S_l^2/W_l + S_r^2/W_r): chỉ cần phần phụ thuộc vị trí tách
        s = np.cumsum(w * y)
        ws = np.cumsum(w)
        sl, wl = s[:-1], ws[:-1]
        sr, wr = s[-1] - sl, ws[-1] - wl
        return -(sl ** 2 / wl + sr ** 2 / wr)

    def predict(self, X):
        return self.tree_value_[self.apply(X)]
