"""Kết quả SƠ BỘ Phần D trên dữ liệu chung cư công bố 2024 (TN8203) – chưa có dữ liệu mới, chưa
làm giàu không gian (OSM), chưa tối ưu siêu tham số.

Đánh giá: kiểm định chéo theo khối không gian – 5 phần gập, nhóm theo Phường/Xã (cùng một phường
không vừa ở tập huấn luyện vừa ở tập kiểm tra). Mục tiêu log(giá/m²).
Chỉ số: RMSE trên thang log và MAPE trên giá/m², trung bình ± độ lệch chuẩn qua 5 phần gập.

Chạy:  python scripts/part_d_baseline.py    → results/part_d_baseline.json
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import trees  # noqa: E402
from housing import load_tn8203  # noqa: E402


def group_kfold(groups, k=5, seed=0):
    """Chia các nhóm (phường) ngẫu nhiên thành k phần, cân bằng gần đúng số mẫu."""
    rng = np.random.default_rng(seed)
    uniq, counts = np.unique(groups, return_counts=True)
    order = rng.permutation(len(uniq))
    load, assign = np.zeros(k), {}
    for i in sorted(order, key=lambda i: -counts[i]):  # nhóm lớn trước, đưa vào phần đang nhẹ nhất
        f = int(np.argmin(load)); assign[uniq[i]] = f; load[f] += counts[i]
    fold = np.array([assign[g] for g in groups])
    for f in range(k):
        yield np.flatnonzero(fold != f), np.flatnonzero(fold == f)


class Hedonic:
    """Hồi quy hedonic tuyến tính: log(giá/m²) ~ số + one-hot biến phân loại (Ridge nhỏ cho ổn định)."""

    def __init__(self, cat_cols, lam=1.0):
        self.cat_cols, self.lam = cat_cols, lam

    def _design(self, X):
        parts = [np.ones((len(X), 1))]
        for j in range(X.shape[1]):
            if j in self.cat_cols:
                parts.append((X[:, [j]] == self.levels_[j][None, :]).astype(float))
            else:
                parts.append(((X[:, j] - self.mu_[j]) / self.sd_[j])[:, None])
        return np.hstack(parts)

    def fit(self, X, y):
        self.levels_ = {j: np.unique(X[:, j])[1:] for j in self.cat_cols}  # bỏ mức đầu làm tham chiếu
        self.mu_, self.sd_ = X.mean(0), X.std(0) + 1e-12
        A = self._design(X)
        P = self.lam * np.eye(A.shape[1]); P[0, 0] = 0
        self.beta_ = np.linalg.solve(A.T @ A + P, A.T @ y)
        return self

    def predict(self, X):
        return self._design(X) @ self.beta_


def main():
    X, y, groups, names, _ = load_tn8203()
    cat = [names.index(c) for c in ["Quận/Huyện", "Pháp lý", "Nội thất", "Loại hình chung cư", "Loại tin",
                                    "Hướng nhà", "Hướng ban công", "Tầng"]]
    models = {
        "Trung bình (mốc)": lambda: None,
        "Hedonic tuyến tính": lambda: Hedonic(cat),
        "CART (nhóm, ccp_alpha=1e-4)": lambda: trees.DecisionTreeRegressor(min_samples_leaf=5, ccp_alpha=1e-4),
        "Rừng ngẫu nhiên (nhóm)": lambda: trees.RandomForestRegressor(n_estimators=100, max_features=0.33,
                                                                       min_samples_leaf=3, random_state=0),
        "GB bậc hai (nhóm)": lambda: trees.XGBLikeRegressor(n_estimators=300, learning_rate=0.05, max_depth=6,
                                                            subsample=0.8, colsample_bytree=0.8, random_state=0),
    }
    try:
        from sklearn.ensemble import RandomForestRegressor
        models["Rừng ngẫu nhiên (sklearn)"] = lambda: RandomForestRegressor(
            n_estimators=100, max_features=0.33, min_samples_leaf=3, random_state=0, n_jobs=1)
    except ImportError:
        pass
    try:
        import xgboost
        models["XGBoost (thư viện)"] = lambda: xgboost.XGBRegressor(
            n_estimators=300, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
            random_state=0, n_jobs=1)
    except ImportError:
        pass

    res = {"n": int(len(y)), "d": int(X.shape[1]), "n_groups": int(len(np.unique(groups))), "models": {}}
    print(f"{len(y)} tin, {X.shape[1]} đặc trưng, {res['n_groups']} phường/xã")
    for name, make in models.items():
        t = time.perf_counter()
        rmse, mape = [], []
        for tr, te in group_kfold(groups):
            m = make()
            pred = np.full(len(te), y[tr].mean()) if m is None else m.fit(X[tr], y[tr]).predict(X[te])
            rmse.append(np.sqrt(np.mean((pred - y[te]) ** 2)))
            mape.append(np.mean(np.abs(np.exp(pred) - np.exp(y[te])) / np.exp(y[te])) * 100)
        res["models"][name] = {"rmse_log": [float(np.mean(rmse)), float(np.std(rmse))],
                               "mape_pct": [float(np.mean(mape)), float(np.std(mape))],
                               "seconds": round(time.perf_counter() - t, 1)}
        print(f"{name:<32} RMSE log {np.mean(rmse):.4f} ± {np.std(rmse):.4f}   MAPE {np.mean(mape):5.1f}% ± {np.std(mape):.1f}"
              f"   ({time.perf_counter() - t:.0f}s)")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "part_d_baseline.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
