"""Demo Phần A: chạy mọi mô hình tự cài đặt cạnh bản thư viện tương ứng.

Chạy:  python scripts/demo.py
Dữ liệu: bộ diabetes có sẵn trong scikit-learn (442 mẫu, 10 đặc trưng, hồi quy) – không cần tải.
Kết quả: RMSE trung bình ± độ lệch chuẩn qua kiểm định chéo 5 phần gập (seed cố định).
"""

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sklearn  # noqa: E402
from sklearn import ensemble, tree  # noqa: E402

import trees  # noqa: E402

try:
    import xgboost
except ImportError:
    xgboost = None


FEATURES = ["age", "sex", "bmi", "bp", "s1", "s2", "s3", "s4", "s5", "s6"]


def load_diabetes():
    """Đọc thẳng tệp dữ liệu đi kèm sklearn (tránh sklearn.datasets vì nó kéo theo scipy.io,
    bị Smart App Control chặn trên máy này). Dữ liệu gốc chưa chuẩn hóa; cây không phụ thuộc thang đo."""
    d = Path(sklearn.__file__).parent / "datasets" / "data"
    X = np.loadtxt(d / "diabetes_data_raw.csv.gz")
    y = np.loadtxt(d / "diabetes_target.csv.gz")
    return X, y


def kfold(n, k, seed):
    folds = np.array_split(np.random.default_rng(seed).permutation(n), k)
    for i in range(k):
        yield np.concatenate(folds[:i] + folds[i + 1:]), folds[i]


def cv_rmse(make, X, y, k=5, seed=0):
    errs, t0 = [], time.perf_counter()
    for tr, te in kfold(len(y), k, seed):
        pred = make().fit(X[tr], y[tr]).predict(X[te])
        errs.append(np.sqrt(np.mean((pred - y[te]) ** 2)))
    return np.mean(errs), np.std(errs), time.perf_counter() - t0


def section(title):
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def main():
    X, y = load_diabetes()
    X = X.astype(np.float32).astype(float)  # sklearn/xgboost làm việc ở float32
    print(f"Dữ liệu diabetes: {X.shape[0]} mẫu, {X.shape[1]} đặc trưng; độ lệch chuẩn y = {y.std():.1f}")

    section("1. So sánh RMSE (CV 5 phần gập, mean ± std) – nhóm tự cài vs thư viện")
    base = float(np.mean(y))
    rows = [
        ("A.1 CART (max_depth=4)",
         lambda: trees.DecisionTreeRegressor(max_depth=4),
         lambda: tree.DecisionTreeRegressor(max_depth=4, random_state=0)),
        ("A.1 CART cắt tỉa (ccp_alpha=30)",
         lambda: trees.DecisionTreeRegressor(ccp_alpha=30.0, min_samples_leaf=5),
         lambda: tree.DecisionTreeRegressor(ccp_alpha=30.0, min_samples_leaf=5, random_state=0)),
        ("A.2 Bagging (100 cây)",
         lambda: trees.BaggingRegressor(n_estimators=100, min_samples_leaf=5, random_state=0),
         lambda: ensemble.RandomForestRegressor(n_estimators=100, max_features=1.0, min_samples_leaf=5, random_state=0)),
        ("A.2 Rừng ngẫu nhiên (max_features=1/3)",
         lambda: trees.RandomForestRegressor(n_estimators=100, max_features=0.33, min_samples_leaf=5, random_state=0),
         lambda: ensemble.RandomForestRegressor(n_estimators=100, max_features=0.33, min_samples_leaf=5, random_state=0)),
        ("A.3 Gradient boosting (bình phương)",
         lambda: trees.GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, max_depth=2),
         lambda: ensemble.GradientBoostingRegressor(n_estimators=100, learning_rate=0.05, max_depth=2, random_state=0)),
        ("A.3 Gradient boosting (Huber)",
         lambda: trees.GradientBoostingRegressor(loss="huber", n_estimators=100, learning_rate=0.05, max_depth=2),
         lambda: ensemble.GradientBoostingRegressor(loss="huber", n_estimators=100, learning_rate=0.05, max_depth=2, random_state=0)),
    ]
    if xgboost is not None:
        rows.append(("A.4 Boosting bậc hai (XGBoost-like)",
                     lambda: trees.XGBLikeRegressor(n_estimators=100, learning_rate=0.05, max_depth=2, reg_lambda=1.0, base_score=base),
                     lambda: xgboost.XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=2, reg_lambda=1.0,
                                                  base_score=base, tree_method="exact", n_jobs=1)))
    print(f"{'Mô hình':<42}{'Nhóm':>17}{'Thư viện':>17}{'t nhóm':>8}")
    for name, ours, ref in rows:
        mo, so, to = cv_rmse(ours, X, y)
        mr, sr, _ = cv_rmse(ref, X, y)
        print(f"{name:<42}{mo:>9.2f} ± {so:<5.2f}{mr:>9.2f} ± {sr:<5.2f}{to:>7.1f}s")

    section("2. Rừng ngẫu nhiên: sai số OOB theo số cây (bài C.4) và tỷ lệ OOB (B.5)")
    rf = trees.RandomForestRegressor(n_estimators=200, max_features=0.33, min_samples_leaf=5, random_state=0).fit(X, y)
    for b in [1, 5, 10, 25, 50, 100, 200]:
        print(f"  {b:>4} cây: RMSE OOB = {np.sqrt(rf.oob_errors_[b - 1]):6.2f}")
    cv = cv_rmse(lambda: trees.RandomForestRegressor(n_estimators=200, max_features=0.33, min_samples_leaf=5,
                                                      random_state=0), X, y)
    n = len(y)
    print(f"  RMSE CV 5 phần gập  = {cv[0]:6.2f}   (OOB gần CV mà không cần huấn luyện lại)")
    print(f"  Tỷ lệ mẫu ngoài túi = {rf.oob_count_.mean() / 200:.4f}; (1-1/n)^n = {(1 - 1 / n) ** n:.4f}; e^-1 = {np.exp(-1):.4f}")

    section("3. AdaBoost – bài C.2: x = 1..10, y = (+,+,+,-,-,-,+,+,+,-)")
    Xc = np.arange(1, 11, dtype=float)[:, None]
    yc = np.array([1, 1, 1, -1, -1, -1, 1, 1, 1, -1])
    ada = trees.AdaBoostClassifier(n_estimators=3).fit(Xc, yc)
    np.set_printoptions(precision=4, suppress=True, linewidth=120)
    for t, (f, thr, s) in enumerate(ada.stumps_):
        print(f"  Vòng {t + 1}: h(x) = {s:+d} nếu x <= {thr}, ngược lại {-s:+d}")
        print(f"     ε = {ada.estimator_errors_[t]:.4f}   α = {ada.estimator_weights_[t]:.4f}   "
              f"sai số huấn luyện = {ada.train_errors_[t]:.1f}   cận ∏2√(ε(1-ε)) = {ada.error_bounds_[t]:.4f}")
        print(f"     D sau vòng: {ada.sample_weights_[t + 1]}")

    section("4. Độ quan trọng đặc trưng (rừng ngẫu nhiên của nhóm, MDI)")
    names = FEATURES
    for i in np.argsort(rf.feature_importances_)[::-1][:5]:
        print(f"  {names[i]:<5} {rf.feature_importances_[i]:.3f}  {'█' * int(60 * rf.feature_importances_[i])}")


if __name__ == "__main__":
    main()
