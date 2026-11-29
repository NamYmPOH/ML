"""Kiểm thử bagging và rừng ngẫu nhiên (Phần A.2)."""

import numpy as np
import pytest

from trees import (BaggingClassifier, BaggingRegressor, DecisionTreeRegressor,
                   RandomForestClassifier, RandomForestRegressor)


def _reg(n, seed=0, d=6):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(n, d))
    y = np.sin(2 * X[:, 0]) + X[:, 1] ** 2 + 0.5 * X[:, 2] + 0.5 * rng.normal(size=n)
    return X, y


def _clf(n, seed=0, d=6):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = (X[:, 0] + X[:, 1] ** 2 - 1 + 0.5 * rng.normal(size=n) > 0).astype(int) + (X[:, 2] > 1)
    return X, y


# ------------------------------------------------- chỉ NumPy

def test_oob_fraction_is_about_one_over_e():
    """B.5: P(mẫu không có trong mẫu bootstrap cỡ n) = (1-1/n)^n → e^-1."""
    n, B = 300, 200
    X, y = _reg(n)
    rf = BaggingRegressor(n_estimators=B, max_depth=2, random_state=0).fit(X, y)
    frac = rf.oob_count_.mean() / B
    assert frac == pytest.approx((1 - 1 / n) ** n, abs=0.01)
    assert frac == pytest.approx(np.exp(-1), abs=0.01)


def test_forest_beats_single_tree_and_oob_tracks_test_error():
    X, y = _reg(1500)
    Xt, yt = _reg(2000, seed=1)
    tree_mse = np.mean((DecisionTreeRegressor().fit(X, y).predict(Xt) - yt) ** 2)
    rf = RandomForestRegressor(n_estimators=60, max_features=0.5, random_state=0).fit(X, y)
    test_mse = np.mean((rf.predict(Xt) - yt) ** 2)
    assert test_mse < 0.7 * tree_mse                        # giảm phương sai
    assert rf.oob_errors_[-1] == pytest.approx(test_mse, rel=0.15)  # OOB ≈ sai số kiểm tra
    assert len(rf.oob_errors_) == 60
    assert rf.oob_errors_[-1] < rf.oob_errors_[4]           # sai số OOB giảm khi thêm cây


def test_random_features_decorrelate_trees():
    """B.2: lấy mẫu đặc trưng làm giảm tương quan dự đoán giữa các cây."""
    X, y = _reg(800)
    Xt, _ = _reg(500, seed=1)

    def mean_corr(model):
        P = np.array([t.predict(Xt) for t in model.fit(X, y).estimators_])
        C = np.corrcoef(P)
        return C[np.triu_indices_from(C, 1)].mean()

    bag = mean_corr(BaggingRegressor(n_estimators=30, random_state=0))
    rf = mean_corr(RandomForestRegressor(n_estimators=30, max_features=2, random_state=0))
    assert rf < bag


def test_classifier_oob_and_proba():
    X, y = _clf(1000)
    Xt, yt = _clf(1000, seed=1)
    rf = RandomForestClassifier(n_estimators=50, random_state=0).fit(X, y)
    acc = np.mean(rf.predict(Xt) == yt)
    assert acc > 0.75
    assert rf.oob_score_ == pytest.approx(acc, abs=0.05)
    P = rf.predict_proba(Xt)
    np.testing.assert_allclose(P.sum(axis=1), 1)
    assert P.shape == (len(Xt), len(rf.classes_))
    assert BaggingClassifier(n_estimators=5, random_state=0).fit(X, y).max_features is None


def test_reproducible_and_importances():
    X, y = _reg(400)
    a = RandomForestRegressor(n_estimators=10, max_features="sqrt", random_state=3).fit(X, y)
    b = RandomForestRegressor(n_estimators=10, max_features="sqrt", random_state=3).fit(X, y)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    imp = a.feature_importances_
    assert imp.sum() == pytest.approx(1)
    assert imp[:3].sum() > imp[3:].sum()


def test_max_samples_subsampling():
    X, y = _reg(400)
    rf = BaggingRegressor(n_estimators=50, max_samples=0.5, max_depth=1, random_state=0).fit(X, y)
    # rút n/2 lần có hoàn lại: P(ngoài túi) = (1-1/n)^(n/2) ≈ e^-0.5
    assert rf.oob_count_.mean() / 50 == pytest.approx(np.exp(-0.5), abs=0.02)


# ------------------------------------- đối chiếu scikit-learn (thống kê)

@pytest.mark.parametrize("max_features", [1.0, 0.33])
def test_regressor_close_to_sklearn(max_features):
    ens = pytest.importorskip("sklearn.ensemble")
    X, y = _reg(1200)
    Xt, yt = _reg(2000, seed=1)
    ours = RandomForestRegressor(n_estimators=80, max_features=max_features, min_samples_leaf=2,
                                 random_state=0).fit(X, y)
    ref = ens.RandomForestRegressor(n_estimators=80, max_features=max_features, min_samples_leaf=2,
                                    oob_score=True, random_state=0).fit(X, y)
    rmse = lambda m: np.sqrt(np.mean((m.predict(Xt) - yt) ** 2))
    assert rmse(ours) == pytest.approx(rmse(ref), rel=0.03)
    assert ours.oob_score_ == pytest.approx(ref.oob_score_, abs=0.02)


def test_classifier_close_to_sklearn():
    ens = pytest.importorskip("sklearn.ensemble")
    X, y = _clf(1200)
    Xt, yt = _clf(2000, seed=1)
    ours = RandomForestClassifier(n_estimators=80, random_state=0).fit(X, y)
    ref = ens.RandomForestClassifier(n_estimators=80, oob_score=True, random_state=0).fit(X, y)
    assert np.mean(ours.predict(Xt) == yt) == pytest.approx(np.mean(ref.predict(Xt) == yt), abs=0.015)
    assert ours.oob_score_ == pytest.approx(ref.oob_score_, abs=0.02)
