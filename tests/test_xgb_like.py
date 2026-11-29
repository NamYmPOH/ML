"""Kiểm thử boosting bậc hai kiểu XGBoost (Phần A.4)."""

import numpy as np
import pytest

from trees import DecisionTreeRegressor, GradientBoostingRegressor, XGBLikeClassifier, XGBLikeRegressor
from trees.xgb_like import _SecondOrderTree


def _f32(X):
    return X.astype(np.float32).astype(float)


def _reg(n, seed=0, outliers=0.0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(n, 5))
    y = np.sin(2 * X[:, 0]) + X[:, 1] ** 2 + 0.3 * rng.normal(size=n)
    k = int(outliers * n)
    if k:
        y[rng.choice(n, k, replace=False)] += rng.choice([-1, 1], k) * rng.uniform(10, 30, k)
    return X, y


def _clf(n, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    y = (X[:, 0] ** 2 + X[:, 1] + 0.5 * rng.normal(size=n) > 1).astype(int)
    return X, y


# ----------------------------------------------- công thức B.4 (chỉ NumPy)

def test_leaf_weight_and_gain_formula_b4():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 1))
    g, h = rng.normal(size=40), rng.uniform(0.2, 1.0, size=40)
    lam, gam = 2.0, 0.1
    tree = _SecondOrderTree(max_depth=1, reg_lambda=lam, gamma=gam, min_child_weight=0).fit(X, g, h, [0])
    m = X[:, 0] <= tree.threshold_[0]
    GL, HL, GR, HR = g[m].sum(), h[m].sum(), g[~m].sum(), h[~m].sum()
    expected = 0.5 * (GL**2 / (HL + lam) + GR**2 / (HR + lam) - (GL + GR)**2 / (HL + HR + lam)) - gam
    assert tree.gain_[0] == pytest.approx(expected)
    np.testing.assert_allclose(tree.predict(X[m]), -GL / (HL + lam))
    np.testing.assert_allclose(tree.predict(X[~m]), -GR / (HR + lam))
    # phép tách chọn được là phép có độ lợi lớn nhất trong mọi ngưỡng
    xs = np.sort(X[:, 0])
    gains = []
    for a, b in zip(xs[:-1], xs[1:]):
        mm = X[:, 0] <= (a + b) / 2
        gl, hl, gr, hr = g[mm].sum(), h[mm].sum(), g[~mm].sum(), h[~mm].sum()
        gains.append(0.5 * (gl**2 / (hl + lam) + gr**2 / (hr + lam) - (gl + gr)**2 / (hl + hr + lam)))
    assert tree.gain_[0] + gam == pytest.approx(max(gains))


def test_leaf_weight_minimizes_second_order_objective():
    """w* = -G/(H+λ) cực tiểu Gw + ½(H+λ)w²."""
    G, H, lam = 3.0, 5.0, 1.0
    w = -G / (H + lam)
    obj = lambda v: G * v + 0.5 * (H + lam) * v ** 2
    assert obj(w) < min(obj(w - 1e-3), obj(w + 1e-3))


def test_gamma_prunes_and_lambda_shrinks():
    X, y = _reg(300)
    big_gamma = XGBLikeRegressor(n_estimators=1, max_depth=6, gamma=1e6).fit(X, y)
    assert big_gamma.estimators_[0].n_leaves() == 1  # γ lớn: không phép tách nào bõ công
    w = lambda lam: np.abs(XGBLikeRegressor(n_estimators=1, max_depth=2, reg_lambda=lam)
                           .fit(X, y).estimators_[0].value_).max()
    assert w(100.0) < w(0.0)  # λ kéo trọng số lá về 0


def test_squared_error_lambda0_equals_first_order_gb():
    """Mất mát bình phương, λ = 0: h = 1 nên w* = trung bình phần dư → trùng GB bậc nhất."""
    X, y = _reg(300)
    ours = XGBLikeRegressor(n_estimators=20, learning_rate=0.1, max_depth=3, reg_lambda=0.0,
                            min_child_weight=0).fit(X, y)
    gb = GradientBoostingRegressor(n_estimators=20, learning_rate=0.1, max_depth=3).fit(X, y)
    np.testing.assert_allclose(ours.predict(X), gb.predict(X), atol=1e-10)


def test_one_tree_eta1_lambda0_equals_cart():
    X, y = _reg(200)
    ours = XGBLikeRegressor(n_estimators=1, learning_rate=1.0, max_depth=4, reg_lambda=0.0,
                            min_child_weight=0).fit(X, y)
    np.testing.assert_allclose(ours.predict(X), DecisionTreeRegressor(max_depth=4).fit(X, y).predict(X))


def test_pseudo_huber_is_robust_and_eval_set():
    X, y = _reg(800, outliers=0.05)
    Xt, yt = _reg(2000, seed=1)
    mse = lambda obj: np.mean((XGBLikeRegressor(objective=obj, n_estimators=100, learning_rate=0.1,
                                                max_depth=3).fit(X, y).predict(Xt) - yt) ** 2)
    assert mse("pseudo_huber") < 0.6 * mse("squared_error")

    m = XGBLikeRegressor(n_estimators=50, learning_rate=0.1, max_depth=3).fit(X, y, eval_set=(Xt, yt))
    assert len(m.eval_loss_) == 50
    k = int(np.argmin(m.eval_loss_)) + 1  # số cây tốt nhất trên tập kiểm định
    assert np.mean((m.predict(Xt, n_trees=k) - yt) ** 2) == pytest.approx(m.eval_loss_[k - 1])


def test_classifier_logistic():
    X, y = _clf(800)
    Xt, yt = _clf(2000, seed=1)
    clf = XGBLikeClassifier(n_estimators=60, learning_rate=0.2, max_depth=3).fit(X, y)
    assert np.mean(clf.predict(Xt) == yt) > 0.8
    assert np.all(np.diff(clf.train_loss_) < 0)  # bước Newton giảm log-loss
    P = clf.predict_proba(Xt)
    np.testing.assert_allclose(P.sum(axis=1), 1)


def test_subsample_colsample_reproducible():
    X, y = _reg(400)
    kw = dict(n_estimators=10, subsample=0.7, colsample_bytree=0.6, random_state=5)
    np.testing.assert_array_equal(XGBLikeRegressor(**kw).fit(X, y).predict(X),
                                  XGBLikeRegressor(**kw).fit(X, y).predict(X))


# ------------------------------------------------------ đối chiếu XGBoost

def _xgb_params(**kw):
    # tree_method="exact" = tham lam chính xác như cài đặt của nhóm; gamma của XGBoost = 2γ (xem docstring)
    return dict(tree_method="exact", n_jobs=1, **kw)


@pytest.mark.parametrize("params", [
    dict(max_depth=3, reg_lambda=1.0, gamma=0.0, min_child_weight=1.0),
    dict(max_depth=4, reg_lambda=5.0, gamma=0.5, min_child_weight=3.0),
])
def test_regressor_matches_xgboost(params):
    xgb = pytest.importorskip("xgboost")
    X, y = _reg(500)
    X = _f32(X)
    Xt = _f32(_reg(300, seed=1)[0])
    base = float(np.mean(y))
    ours = XGBLikeRegressor(n_estimators=30, learning_rate=0.1, base_score=base, **params).fit(X, y)
    ref = xgb.XGBRegressor(n_estimators=30, learning_rate=0.1, base_score=base,
                           **_xgb_params(**{**params, "gamma": 2 * params["gamma"]})).fit(X, y)
    # XGBoost tính gradient và dự đoán ở float32 nên chỉ khớp đến ~1e-5
    np.testing.assert_allclose(ours.predict(X), ref.predict(X), rtol=1e-4, atol=1e-4)
    close = np.isclose(ours.predict(Xt), ref.predict(Xt), rtol=1e-4, atol=1e-4)
    assert close.mean() >= 0.98  # vài điểm mới có thể lệch do hòa đặc trưng ở nút nhỏ


def test_classifier_matches_xgboost():
    xgb = pytest.importorskip("xgboost")
    X, y = _clf(600)
    X = _f32(X)
    params = dict(max_depth=3, reg_lambda=1.0, gamma=0.0, min_child_weight=1.0)
    ours = XGBLikeClassifier(n_estimators=30, learning_rate=0.2, base_score=0.5, **params).fit(X, y)
    ref = xgb.XGBClassifier(n_estimators=30, learning_rate=0.2, base_score=0.5,
                            **_xgb_params(**params)).fit(X, y)
    np.testing.assert_allclose(ours.predict_proba(X)[:, 1], ref.predict_proba(X)[:, 1], atol=1e-4)


def test_pseudo_huber_matches_xgboost():
    xgb = pytest.importorskip("xgboost")
    X, y = _reg(500, outliers=0.05)
    X = _f32(X)
    params = dict(max_depth=3, reg_lambda=1.0, gamma=0.0, min_child_weight=0.1)
    base = float(np.median(y))
    ours = XGBLikeRegressor(objective="pseudo_huber", huber_slope=1.0, n_estimators=30,
                            learning_rate=0.3, base_score=base, **params).fit(X, y)
    ref = xgb.XGBRegressor(objective="reg:pseudohubererror", huber_slope=1.0, n_estimators=30,
                           learning_rate=0.3, base_score=base, **_xgb_params(**params)).fit(X, y)
    np.testing.assert_allclose(ours.predict(X), ref.predict(X), rtol=1e-4, atol=1e-4)
