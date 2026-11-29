"""Kiểm thử CART (Phần A.1).

Nhóm 1 chỉ cần NumPy: so với tìm kiếm vét cạn, ví dụ tính tay, tính chất cắt tỉa.
Nhóm 2 đối chiếu với scikit-learn: tự bỏ qua nếu không import được sklearn.
"""

import numpy as np
import pytest

from trees import DecisionTreeClassifier, DecisionTreeRegressor


def _clf_data(n=300, d=5, k=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = (X[:, 0] + 0.5 * X[:, 1] ** 2 + 0.3 * rng.normal(size=n) > 0.5).astype(int)
    if k == 3:
        y = y + (X[:, 2] > 1)
    return X, y


def _reg_data(n=300, d=5, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(n, d))
    y = np.sin(2 * X[:, 0]) + X[:, 1] ** 2 + 0.2 * rng.normal(size=n)
    return X, y


# ------------------------------------------------- nhóm 1: chỉ NumPy

def _impurity(y, criterion):
    if criterion == "squared_error":
        return np.var(y) * len(y)
    p = np.bincount(y) / len(y)
    p = p[p > 0]
    h = 1 - np.sum(p ** 2) if criterion == "gini" else -np.sum(p * np.log(p))
    return h * len(y)


def _brute_force_root(X, y, criterion):
    best = (np.inf, None, None)
    for f in range(X.shape[1]):
        xs = np.unique(X[:, f])
        for a, b in zip(xs[:-1], xs[1:]):
            thr = (a + b) / 2
            m = X[:, f] <= thr
            cost = _impurity(y[m], criterion) + _impurity(y[~m], criterion)
            if cost < best[0] - 1e-12:
                best = (cost, f, thr)
    return best[1], best[2]


@pytest.mark.parametrize("criterion", ["gini", "entropy", "squared_error"])
def test_root_split_matches_brute_force(criterion):
    if criterion == "squared_error":
        X, y = _reg_data(n=60, d=3, seed=1)
        tree = DecisionTreeRegressor(max_depth=1).fit(X, y)
    else:
        X, y = _clf_data(n=60, d=3, seed=1)
        tree = DecisionTreeClassifier(criterion=criterion, max_depth=1).fit(X, y)
    f, thr = _brute_force_root(X, y, criterion)
    assert tree.tree_feature_[0] == f
    assert tree.tree_threshold_[0] == pytest.approx(thr)


def test_hand_example_regression():
    X = np.array([[1.0], [2], [3], [10], [11], [12]])
    y = np.array([1.0, 1, 1, 5, 5, 5])
    tree = DecisionTreeRegressor().fit(X, y)
    assert tree.tree_threshold_[0] == 6.5
    assert tree.get_n_leaves() == 2  # hai con đều thuần nhất nên dừng
    np.testing.assert_allclose(tree.predict([[0], [7], [100]]), [1, 5, 5])


@pytest.mark.parametrize("make_tree", [
    lambda: DecisionTreeClassifier(criterion="gini"),
    lambda: DecisionTreeClassifier(criterion="entropy"),
    lambda: DecisionTreeRegressor(),
])
def test_full_tree_fits_training_data(make_tree):
    X, y = (_reg_data if isinstance(make_tree(), DecisionTreeRegressor) else _clf_data)(n=120)
    tree = make_tree().fit(X, y)
    np.testing.assert_allclose(tree.predict(X), y)


def test_integer_weights_equal_duplicated_rows():
    X, y = _clf_data(n=80, seed=2)
    w = np.random.default_rng(0).integers(1, 4, size=len(y))
    a = DecisionTreeClassifier(max_depth=4).fit(X, y, sample_weight=w)
    b = DecisionTreeClassifier(max_depth=4).fit(np.repeat(X, w, axis=0), np.repeat(y, w))
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    np.testing.assert_allclose(a.predict_proba(X), b.predict_proba(X))

    Xr, yr = _reg_data(n=80, seed=2)
    a = DecisionTreeRegressor(max_depth=4).fit(Xr, yr, sample_weight=w)
    b = DecisionTreeRegressor(max_depth=4).fit(np.repeat(Xr, w, axis=0), np.repeat(yr, w))
    np.testing.assert_allclose(a.predict(Xr), b.predict(Xr))


@pytest.mark.parametrize("make_tree,data", [
    (lambda **k: DecisionTreeClassifier(criterion="gini", **k), _clf_data),
    (lambda **k: DecisionTreeRegressor(**k), _reg_data),
])
def test_pruning_path_properties(make_tree, data):
    X, y = data(n=200)
    path = make_tree().cost_complexity_pruning_path(X, y)
    alphas, imps = path["ccp_alphas"], path["impurities"]
    assert alphas[0] == 0 and len(alphas) == len(imps)
    assert np.all(np.diff(alphas) >= -1e-12)     # alpha không giảm
    assert np.all(np.diff(imps) >= -1e-12)       # tạp chất lá không giảm khi cắt bớt
    root = make_tree(max_depth=0).fit(X, y)
    assert imps[-1] == pytest.approx(root.tree_impurity_[0])  # cuối cùng chỉ còn gốc

    leaves = [make_tree(ccp_alpha=a).fit(X, y).get_n_leaves() for a in alphas[1:]]
    assert all(l1 >= l2 for l1, l2 in zip(leaves, leaves[1:]))
    assert leaves[-1] == 1


def test_feature_importances_sum_to_one_and_ignore_noise():
    X, y = _reg_data(n=400)
    imp = DecisionTreeRegressor(max_depth=5).fit(X, y).feature_importances_
    assert imp.sum() == pytest.approx(1)
    assert imp[:2].sum() > 0.9  # chỉ đặc trưng 0 và 1 có tín hiệu


def test_max_features_is_reproducible():
    X, y = _clf_data()
    a = DecisionTreeClassifier(max_features="sqrt", random_state=7).fit(X, y)
    b = DecisionTreeClassifier(max_features="sqrt", random_state=7).fit(X, y)
    np.testing.assert_array_equal(a.tree_feature_, b.tree_feature_)


# ------------------------------------- nhóm 2: đối chiếu scikit-learn

def _sk():
    return pytest.importorskip("sklearn.tree")


def _f32(X):
    """sklearn ép X về float32 trước khi tách; làm tròn trước để hai bên thấy cùng dữ liệu."""
    return X.astype(np.float32).astype(float)


# Cây đầy đủ không dùng ở đây: tại nút rất nhỏ, hai đặc trưng có thể chia mẫu giống hệt nhau
# và sklearn chọn ngẫu nhiên giữa chúng (cùng phân hoạch, khác đặc trưng ghi trong cây).
PARITY_PARAMS = [{"max_depth": 4}, {"max_depth": 6}, {"min_samples_leaf": 5, "max_depth": 8}]
# sklearn đôi khi tách cả nút thuần vì tạp chất tính ra 4e-16 thay vì 0; chặn bằng tham số này.
SK_NO_ZERO_SPLIT = {"min_impurity_decrease": 1e-12}


def _assert_same_tree(ours, ref, X):
    """Hai cây chia tập huấn luyện thành cùng các lá (cùng phân hoạch) và có cùng gốc.

    Không so đặc trưng ở mọi nút: khi hai đặc trưng tách ra đúng cùng một nhóm mẫu (hay gặp ở nút
    nhỏ, vd. tách riêng một điểm cực trị), chi phí bằng nhau tuyệt đối và sklearn chọn theo thứ tự
    đặc trưng ngẫu nhiên. Vì thế dự đoán trên dữ liệu mới có thể lệch vài điểm dù cây đúng.
    """
    assert ours.get_n_leaves() == ref.get_n_leaves()
    a, b = ours.apply(X), ref.apply(X)
    pairs = set(zip(a.tolist(), b.tolist()))
    assert len(pairs) == len(set(a.tolist())) == len(set(b.tolist()))  # song ánh lá ↔ lá
    assert ours.tree_feature_[0] == ref.tree_.feature[0]
    assert ours.tree_threshold_[0] == pytest.approx(ref.tree_.threshold[0])


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize("params", PARITY_PARAMS)
def test_classifier_matches_sklearn(criterion, params):
    sk = _sk()
    X, y = _clf_data(n=400)
    X = _f32(X)
    # Trọng số liên tục ngẫu nhiên để không có hai phép tách cùng tạp chất: khi hòa, sklearn
    # chọn theo thứ tự đặc trưng ngẫu nhiên nên chính nó cũng cho cây khác nhau giữa các seed.
    w = np.random.default_rng(3).uniform(0.5, 1.5, size=len(y))
    ours = DecisionTreeClassifier(criterion=criterion, **params).fit(X, y, sample_weight=w)
    ref = sk.DecisionTreeClassifier(criterion=criterion, random_state=0, **SK_NO_ZERO_SPLIT, **params).fit(X, y, sample_weight=w)
    _assert_same_tree(ours, ref, X)
    np.testing.assert_allclose(ours.predict_proba(X), ref.predict_proba(X))


@pytest.mark.parametrize("params", PARITY_PARAMS)
def test_regressor_matches_sklearn(params):
    sk = _sk()
    X, y = _reg_data(n=400)
    X = _f32(X)
    ours = DecisionTreeRegressor(**params).fit(X, y)
    ref = sk.DecisionTreeRegressor(random_state=0, **SK_NO_ZERO_SPLIT, **params).fit(X, y)
    _assert_same_tree(ours, ref, X)
    np.testing.assert_allclose(ours.predict(X), ref.predict(X))


def test_feature_importances_match_sklearn_on_shallow_tree():
    sk = _sk()
    X, y = _reg_data(n=400)
    X = _f32(X)
    ours = DecisionTreeRegressor(max_depth=3).fit(X, y)
    ref = sk.DecisionTreeRegressor(max_depth=3, random_state=0).fit(X, y)
    np.testing.assert_allclose(ours.feature_importances_, ref.feature_importances_, atol=1e-10)


@pytest.mark.parametrize("kind", ["gini", "entropy", "squared_error"])
def test_pruning_matches_sklearn(kind):
    sk = _sk()
    w = None
    if kind == "squared_error":
        X, y = _reg_data(n=300)
        ours, Ref = DecisionTreeRegressor(), sk.DecisionTreeRegressor
        ref_kw = dict(SK_NO_ZERO_SPLIT)
    else:
        X, y = _clf_data(n=300)
        w = np.random.default_rng(3).uniform(0.5, 1.5, size=len(y))  # tránh hòa, xem test ở trên
        ours, Ref = DecisionTreeClassifier(criterion=kind), sk.DecisionTreeClassifier
        ref_kw = {"criterion": kind, **SK_NO_ZERO_SPLIT}
    X = _f32(X)
    scale = np.log(2) if kind == "entropy" else 1.0  # sklearn dùng log2 cho entropy
    p_ours = ours.cost_complexity_pruning_path(X, y, sample_weight=w)
    p_ref = Ref(random_state=0, **ref_kw).cost_complexity_pruning_path(X, y, sample_weight=w)
    np.testing.assert_allclose(p_ours["ccp_alphas"], p_ref.ccp_alphas * scale, atol=1e-12)
    np.testing.assert_allclose(p_ours["impurities"], p_ref.impurities * scale, atol=1e-12)

    # alpha nằm giữa hai điểm gãy để không phụ thuộc sai số làm tròn đúng tại điểm gãy
    i = len(p_ref.ccp_alphas) // 2
    a = (p_ref.ccp_alphas[i] + p_ref.ccp_alphas[i + 1]) / 2
    pruned = ours.__class__(**{**ours.get_params(), "ccp_alpha": a * scale}).fit(X, y, sample_weight=w)
    ref = Ref(random_state=0, ccp_alpha=a, **ref_kw).fit(X, y, sample_weight=w)
    assert pruned.get_n_leaves() == ref.get_n_leaves()
    np.testing.assert_allclose(pruned.predict(X), ref.predict(X))
