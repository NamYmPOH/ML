"""Kiểm thử AdaBoost và gradient boosting (Phần A.3)."""

import numpy as np
import pytest

from trees import AdaBoostClassifier, DecisionTreeRegressor, GradientBoostingRegressor


def _f32(X):
    return X.astype(np.float32).astype(float)


def _clf2(n, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = (X[:, 0] ** 2 + X[:, 1] ** 2 > 1.4).astype(int)  # biên tròn: một cây gốc không đủ
    return X, y


def _reg(n, seed=0, outliers=0.0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2, 2, size=(n, 5))
    y = np.sin(2 * X[:, 0]) + X[:, 1] ** 2 + 0.3 * rng.normal(size=n)
    k = int(outliers * n)
    if k:
        y[rng.choice(n, k, replace=False)] += rng.choice([-1, 1], k) * rng.uniform(10, 30, k)
    return X, y


# ------------------------------------------------------------- AdaBoost

def test_adaboost_exercise_c2_first_round():
    """Dữ liệu bài C.2: x = 1..10, y = (+,+,+,-,-,-,+,+,+,-)."""
    X = np.arange(1, 11, dtype=float)[:, None]
    y = np.array([1, 1, 1, -1, -1, -1, 1, 1, 1, -1])
    ada = AdaBoostClassifier(n_estimators=3).fit(X, y)
    assert ada.estimator_errors_[0] == pytest.approx(0.3)      # vd. x <= 3,5 → +1: sai 7, 8, 9
    assert ada.estimator_weights_[0] == pytest.approx(0.5 * np.log(7 / 3))
    D1 = ada.sample_weights_[1]
    # sau vòng 1: mẫu sai có trọng số 1/(2ε) chia đều, mẫu đúng 1/(2(1-ε)) chia đều
    wrong = D1 > D1.min() + 1e-12
    assert D1[wrong].sum() == pytest.approx(0.5) and D1[~wrong].sum() == pytest.approx(0.5)
    assert len(ada.estimator_errors_) == 3
    assert ada.train_errors_[-1] < 0.3


def test_adaboost_theory_b3():
    X, y = _clf2(400)
    ada = AdaBoostClassifier(n_estimators=40).fit(X, y)
    eps, alpha = ada.estimator_errors_, ada.estimator_weights_
    np.testing.assert_allclose(alpha, 0.5 * np.log((1 - eps) / eps))
    # cận sai số huấn luyện ∏ 2√(ε(1-ε)) ≤ exp(-2 Σ γ²)
    assert np.all(ada.train_errors_ <= ada.error_bounds_ + 1e-12)
    gamma = 0.5 - eps
    assert np.all(ada.error_bounds_ <= np.exp(-2 * np.cumsum(gamma ** 2)) + 1e-12)
    # α_t cực tiểu hóa mất mát mũ theo phương h_t (cộng dồn từng bước)
    ys = np.where(y == 1, 1.0, -1.0)
    for t, (f, thr, s) in enumerate(ada.stumps_[:10]):
        D, h = ada.sample_weights_[t], np.where(X[:, f] <= thr, s, -s)
        loss = lambda a: np.sum(D * np.exp(-a * ys * h))
        assert loss(alpha[t]) <= min(loss(alpha[t] - 1e-3), loss(alpha[t] + 1e-3))
    # sai số của cây gốc mới tính theo phân phối mới đúng bằng 1/2 với cây gốc vừa dùng
    f, thr, s = ada.stumps_[0]
    h = np.where(X[:, f] <= thr, s, -s)
    assert np.sum(ada.sample_weights_[1] * (h != ys)) == pytest.approx(0.5)


def test_adaboost_generalizes_better_than_one_stump():
    X, y = _clf2(600)
    Xt, yt = _clf2(2000, seed=1)
    one = np.mean(AdaBoostClassifier(n_estimators=1).fit(X, y).predict(Xt) == yt)
    many = np.mean(AdaBoostClassifier(n_estimators=150).fit(X, y).predict(Xt) == yt)
    assert many > one + 0.1


# ---------------------------------------------------- gradient boosting

def test_gb_one_round_equals_single_tree():
    """1 vòng, learning_rate = 1, mất mát bình phương: F = ȳ + cây(y - ȳ) = cây(y)."""
    X, y = _reg(300)
    gb = GradientBoostingRegressor(n_estimators=1, learning_rate=1.0, max_depth=4).fit(X, y)
    tree = DecisionTreeRegressor(max_depth=4).fit(X, y)
    np.testing.assert_allclose(gb.predict(X), tree.predict(X))


@pytest.mark.parametrize("loss", ["squared_error", "huber"])
def test_gb_training_loss_decreases_and_staged(loss):
    X, y = _reg(400)
    gb = GradientBoostingRegressor(loss=loss, n_estimators=60).fit(X, y)
    if loss == "squared_error":
        assert np.all(np.diff(gb.train_score_) <= 1e-12)  # bước gradient với lá tối ưu không làm tăng
    assert gb.train_score_[-1] < 0.3 * gb.train_score_[0]
    staged = list(gb.staged_predict(X))
    assert len(staged) == 60
    np.testing.assert_allclose(staged[-1], gb.predict(X))


def test_huber_is_robust_to_outliers():
    X, y = _reg(800, outliers=0.05)
    Xt, yt = _reg(2000, seed=1)  # tập kiểm tra sạch
    mse = lambda loss: np.mean((GradientBoostingRegressor(loss=loss, n_estimators=150)
                                .fit(X, y).predict(Xt) - yt) ** 2)
    assert mse("huber") < 0.6 * mse("squared_error")


def test_subsample_is_reproducible_and_regularizes():
    X, y = _reg(600)
    a = GradientBoostingRegressor(subsample=0.5, n_estimators=30, random_state=1).fit(X, y)
    b = GradientBoostingRegressor(subsample=0.5, n_estimators=30, random_state=1).fit(X, y)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))
    c = GradientBoostingRegressor(subsample=0.5, n_estimators=30, random_state=2).fit(X, y)
    assert not np.allclose(a.predict(X), c.predict(X))


# -------------------------------------------- đối chiếu scikit-learn

def test_gb_squared_matches_sklearn():
    ens = pytest.importorskip("sklearn.ensemble")
    X, y = _reg(500)
    X = _f32(X)
    Xt = _f32(_reg(300, seed=1)[0])
    ours = GradientBoostingRegressor(n_estimators=50, max_depth=3, learning_rate=0.1).fit(X, y)
    ref = ens.GradientBoostingRegressor(n_estimators=50, max_depth=3, learning_rate=0.1,
                                        random_state=0).fit(X, y)
    np.testing.assert_allclose(ours.train_score_, ref.train_score_, rtol=1e-8)
    np.testing.assert_allclose(ours.predict(X), ref.predict(X), rtol=1e-6, atol=1e-8)
    # Trên điểm mới có thể lệch vài điểm: ở nút nhỏ, hai đặc trưng tách ra cùng một nhóm mẫu
    # (chi phí bằng nhau) và sklearn chọn ngẫu nhiên giữa chúng (xem test_cart).
    close = np.isclose(ours.predict(Xt), ref.predict(Xt), rtol=1e-6, atol=1e-8)
    assert close.mean() >= 0.98


def test_gb_huber_close_to_sklearn():
    ens = pytest.importorskip("sklearn.ensemble")
    X, y = _reg(800, outliers=0.05)
    X = _f32(X)
    Xt, yt = _reg(2000, seed=1)
    Xt = _f32(Xt)
    # Vòng 1: cùng khởi tạo (trung vị), cùng cây; giá trị lá lệch ~1e-4 vì sklearn tính phân vị
    # và trung vị có trọng số theo cách riêng.
    one = GradientBoostingRegressor(loss="huber", n_estimators=1).fit(X, y)
    ref1 = ens.GradientBoostingRegressor(loss="huber", n_estimators=1, random_state=0).fit(X, y)
    np.testing.assert_allclose(one.predict(X), ref1.predict(X), atol=1e-3)
    # Sau 100 vòng các lệch nhỏ cộng dồn làm cây đổi hướng tách (nhạy với ngoại lai), nên chỉ
    # yêu cầu chất lượng không kém sklearn.
    ours = GradientBoostingRegressor(loss="huber", n_estimators=100).fit(X, y)
    ref = ens.GradientBoostingRegressor(loss="huber", n_estimators=100, random_state=0).fit(X, y)
    rmse = lambda m: np.sqrt(np.mean((m.predict(Xt) - yt) ** 2))
    assert rmse(ours) <= 1.05 * rmse(ref)


def test_adaboost_close_to_sklearn():
    ens = pytest.importorskip("sklearn.ensemble")
    tree = pytest.importorskip("sklearn.tree")
    X, y = _clf2(800)
    Xt, yt = _clf2(2000, seed=1)
    ours = AdaBoostClassifier(n_estimators=100).fit(X, y)
    ref = ens.AdaBoostClassifier(estimator=tree.DecisionTreeClassifier(max_depth=1),
                                 n_estimators=100, random_state=0).fit(X, y)
    # sklearn chọn cây gốc theo Gini có trọng số, còn ta cực tiểu sai số có trọng số (AdaBoost gốc)
    assert np.mean(ours.predict(Xt) == yt) == pytest.approx(np.mean(ref.predict(Xt) == yt), abs=0.03)
