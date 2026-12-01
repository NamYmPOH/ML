"""D.3 + D.5 – So sánh mô hình và đánh giá, diễn giải trên dữ liệu chung cư Hà Nội (TN8203, đã làm giàu).

Hai giao thức đánh giá (mục tiêu log(giá/m²), log là logarit tự nhiên):
  (i)  Không gian: 5 phần gập theo Phường/Xã 2025 (một phường không vừa huấn luyện vừa kiểm tra).
  (ii) Thời gian: huấn luyện trên tin đăng trước 04/03/2024, kiểm tra trên tuần cuối; 5 seed.
Chỉ số: RMSE trên thang log, MAPE trên giá/m²; trung bình ± độ lệch chuẩn qua 5 phần gập / 5 seed.
Siêu tham số XGBoost lấy từ D.4 (chỉ chọn trên kiểm định). Diễn giải: SHAP (giá trị Shapley chính xác
cho cây của XGBoost, pred_contribs) và đồ thị phụ thuộc riêng phần (PDP) tự cài trên rừng của nhóm.

Chạy:  python scripts/part_d.py   (cần scripts/d2_enrich.py, scripts/d4_hpo.py chạy trước)
       → results/part_d.json, report/figures/d5_*.png
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import trees  # noqa: E402
from housing import GEO, load_tn8203  # noqa: E402
from part_d_baseline import Hedonic, group_kfold  # noqa: E402

FIG = ROOT / "report" / "figures"
SEEDS = [0, 1, 2, 3, 4]
TEST_FROM = np.datetime64("2024-03-04")
CAT = ["Quận/Huyện", "Pháp lý", "Nội thất", "Loại hình chung cư", "Loại tin", "Hướng nhà", "Hướng ban công", "Tầng"]


def metrics(pred, y):
    return float(np.sqrt(np.mean((pred - y) ** 2))), float(np.mean(np.abs(np.exp(pred - y) - 1)) * 100)


def model_zoo(names, hp):
    import xgboost
    from sklearn.ensemble import RandomForestRegressor
    cat = [names.index(c) for c in CAT]
    p, n_est = hp["params"], hp["n_estimators"]
    ours_xgb = dict(p, gamma=p["gamma"] / 2)   # quy ước: gamma XGBoost = 2γ trong công thức B.4
    return {
        "Trung bình (mốc)": lambda s: None,
        "Hedonic tuyến tính": lambda s: Hedonic(cat),
        "CART (nhóm)": lambda s: trees.DecisionTreeRegressor(min_samples_leaf=5, ccp_alpha=1e-4),
        "Rừng ngẫu nhiên (nhóm)": lambda s: trees.RandomForestRegressor(
            n_estimators=100, max_features=0.33, min_samples_leaf=3, random_state=s),
        "Boosting bậc hai (nhóm, tham số D.4)": lambda s: trees.XGBLikeRegressor(
            n_estimators=n_est, random_state=s, **ours_xgb),
        "Rừng ngẫu nhiên (sklearn)": lambda s: RandomForestRegressor(
            n_estimators=100, max_features=0.33, min_samples_leaf=3, random_state=s, n_jobs=-1),
        "XGBoost (thư viện, tham số D.4)": lambda s: xgboost.XGBRegressor(
            n_estimators=n_est, random_state=s, n_jobs=4, tree_method="hist", **p),
    }


def fit_predict(make, seed, Xtr, ytr, Xte):
    m = make(seed)
    if m is None:
        return np.full(len(Xte), ytr.mean()), None
    return m.fit(Xtr, ytr).predict(Xte), m


def evaluate(zoo, X, y, groups, is_test, cols, label):
    out = {}
    tr, te = np.flatnonzero(~is_test), np.flatnonzero(is_test)
    for name, make in zoo.items():
        t = time.perf_counter()
        sp = [metrics(fit_predict(make, 0, X[a][:, cols], y[a], X[b][:, cols])[0], y[b])
              for a, b in group_kfold(groups, k=5, seed=0)]
        tm = [metrics(fit_predict(make, s, X[tr][:, cols], y[tr], X[te][:, cols])[0], y[te]) for s in SEEDS]
        sp, tm = np.array(sp), np.array(tm)
        out[name] = {"spatial_rmse": [sp[:, 0].mean(), sp[:, 0].std()], "spatial_mape": [sp[:, 1].mean(), sp[:, 1].std()],
                     "temporal_rmse": [tm[:, 0].mean(), tm[:, 0].std()], "temporal_mape": [tm[:, 1].mean(), tm[:, 1].std()],
                     "seconds": round(time.perf_counter() - t, 1)}
        out[name] = {k: ([float(x) for x in v] if isinstance(v, (list, np.ndarray)) else v) for k, v in out[name].items()}
        r = out[name]
        print(f"[{label}] {name:<38} KG {r['spatial_rmse'][0]:.4f}±{r['spatial_rmse'][1]:.4f} "
              f"TG {r['temporal_rmse'][0]:.4f}±{r['temporal_rmse'][1]:.4f}  MAPE TG {r['temporal_mape'][0]:.1f}% "
              f"({r['seconds']:.0f}s)", flush=True)
    return out


def partial_dependence(model, X, j, grid):
    """PDP: trung bình dự đoán khi gán cột j = v cho mọi mẫu (Friedman 2001)."""
    Z = X.copy()
    out = []
    for v in grid:
        Z[:, j] = v
        out.append(model.predict(Z).mean())
    return np.array(out)


def interpret(X, y, names, is_test, hp):
    import xgboost
    tr, te = np.flatnonzero(~is_test), np.flatnonzero(is_test)
    xgb = xgboost.XGBRegressor(n_estimators=hp["n_estimators"], random_state=0, n_jobs=4, tree_method="hist",
                               **hp["params"]).fit(X[tr], y[tr])
    phi = xgb.get_booster().predict(xgboost.DMatrix(X[te]), pred_contribs=True)
    assert np.allclose(phi.sum(1), xgb.predict(X[te]), atol=1e-3)   # tính chất cộng của SHAP
    mean_abs = np.abs(phi[:, :-1]).mean(0)
    order = np.argsort(-mean_abs)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.3]})
    top = order[:12][::-1]
    axes[0].barh([names[j] for j in top], mean_abs[top], color="#1f77b4")
    axes[0].set_title("Trung bình |φ| (thang log giá/m²)")
    for j in order[:12]:
        v = X[te, j]
        c = (v - v.min()) / (np.ptp(v) + 1e-12)
        rank = list(order[:12][::-1]).index(j)
        axes[1].scatter(phi[:, j], rank + np.random.default_rng(j).uniform(-0.3, 0.3, len(v)), c=c, cmap="coolwarm",
                        s=3, alpha=0.5)
    axes[1].set_yticks(range(12)); axes[1].set_yticklabels([names[j] for j in order[:12][::-1]])
    axes[1].axvline(0, color="k", lw=0.5)
    axes[1].set_title("Giá trị SHAP từng tin (màu: giá trị đặc trưng thấp → cao)")
    fig.suptitle("D.5 – SHAP của XGBoost trên tập kiểm tra theo thời gian")
    fig.tight_layout(); fig.savefig(FIG / "d5_shap.png", dpi=150); plt.close(fig)

    rf = trees.RandomForestRegressor(n_estimators=100, max_features=0.33, min_samples_leaf=3,
                                     random_state=0).fit(X[tr], y[tr])
    continuous = [j for j in order if names[j] in ["Diện tích"] + GEO][:4]
    pdp = {}
    fig, axes = plt.subplots(1, len(continuous), figsize=(4 * len(continuous), 3.6), sharey=True)
    for ax, j in zip(np.atleast_1d(axes), continuous):
        grid = np.unique(np.quantile(X[tr, j], np.linspace(0.05, 0.95, 15)))
        pd_ = partial_dependence(rf, X[te], j, grid)
        pdp[names[j]] = {"grid": grid.tolist(), "pd": pd_.tolist()}
        ax.plot(grid, np.exp(pd_), marker="o", ms=3)
        ax.set_xlabel(names[j]); ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("Giá/m² dự đoán trung bình (triệu đ)")
    fig.suptitle("D.5 – Phụ thuộc riêng phần (rừng ngẫu nhiên của nhóm)")
    fig.tight_layout(); fig.savefig(FIG / "d5_pdp.png", dpi=150); plt.close(fig)
    return {"shap_mean_abs": {names[j]: float(mean_abs[j]) for j in order}, "pdp": pdp}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    hp = json.loads((ROOT / "results" / "d4_best_params.json").read_text(encoding="utf-8"))
    X, y, groups, names, df = load_tn8203(dedup=True, enriched=True)
    is_test = (df["posted_at"] >= TEST_FROM).to_numpy()
    weeks = df["posted_at"].dt.to_period("W").astype(str).value_counts().sort_index()
    print(f"{len(y)} tin sau bỏ trùng, {X.shape[1]} đặc trưng, {len(np.unique(groups))} phường/xã 2025; "
          f"kiểm tra theo thời gian: {is_test.sum()} tin")
    res = {"n": int(len(y)), "d": int(X.shape[1]), "n_groups": int(len(np.unique(groups))),
           "n_test_temporal": int(is_test.sum()), "weeks": weeks.to_dict(), "hp": hp}

    zoo = model_zoo(names, hp)
    all_cols = list(range(X.shape[1]))
    base_cols = [j for j, n in enumerate(names) if n not in GEO]
    res["models"] = evaluate(zoo, X, y, groups, is_test, all_cols, "đủ")
    # Đóng góp của đặc trưng không gian D.2 (cùng mô hình, bỏ 4 cột OSM)
    ablate = {k: zoo[k] for k in ["Hedonic tuyến tính", "Rừng ngẫu nhiên (nhóm)", "XGBoost (thư viện, tham số D.4)"]}
    res["without_geo"] = evaluate(ablate, X, y, groups, is_test, base_cols, "không OSM")
    (ROOT / "results" / "part_d.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str),
                                                  encoding="utf-8")
    res["interpret"] = interpret(X, y, names, is_test, hp)
    (ROOT / "results" / "part_d.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str),
                                                  encoding="utf-8")


if __name__ == "__main__":
    main()
