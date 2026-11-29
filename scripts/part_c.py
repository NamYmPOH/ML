"""Thí nghiệm Phần C (C.1–C.4). Ghi kết quả vào results/part_c.json và hình vào report/figures/.

Chạy:  python scripts/part_c.py            (cần dữ liệu: python scripts/fetch_tn8203.py)
Thời gian: khoảng 5–10 phút (phần lớn là C.4).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import trees  # noqa: E402
from housing import load_tn8203  # noqa: E402

FIG = ROOT / "report" / "figures"
OUT = ROOT / "results"
SEEDS = [0, 1, 2, 3, 4]


# =========================================================== C.1 PlayTennis
PLAY_TENNIS = [  # Quinlan (1986), Bảng 1
    ("Sunny", "Hot", "High", "Weak", "No"), ("Sunny", "Hot", "High", "Strong", "No"),
    ("Overcast", "Hot", "High", "Weak", "Yes"), ("Rain", "Mild", "High", "Weak", "Yes"),
    ("Rain", "Cool", "Normal", "Weak", "Yes"), ("Rain", "Cool", "Normal", "Strong", "No"),
    ("Overcast", "Cool", "Normal", "Strong", "Yes"), ("Sunny", "Mild", "High", "Weak", "No"),
    ("Sunny", "Cool", "Normal", "Weak", "Yes"), ("Rain", "Mild", "Normal", "Weak", "Yes"),
    ("Sunny", "Mild", "Normal", "Strong", "Yes"), ("Overcast", "Mild", "High", "Strong", "Yes"),
    ("Overcast", "Hot", "Normal", "Weak", "Yes"), ("Rain", "Mild", "High", "Strong", "No"),
]
ATTRS = ["Outlook", "Temperature", "Humidity", "Wind"]


def _impurity(labels, kind):
    _, c = np.unique(labels, return_counts=True)
    p = c / c.sum()
    return float(-np.sum(p * np.log2(p))) if kind == "entropy" else float(1 - np.sum(p ** 2))


def _multiway_gains(rows, kind):
    y = np.array([r[-1] for r in rows])
    base = _impurity(y, kind)
    gains = {}
    for j, a in enumerate(ATTRS):
        col = np.array([r[j] for r in rows])
        rem = sum((col == v).mean() * _impurity(y[col == v], kind) for v in np.unique(col))
        gains[a] = round(base - rem, 4)
    return round(base, 4), gains


def c1():
    res = {}
    for kind in ["entropy", "gini"]:
        base, root = _multiway_gains(PLAY_TENNIS, kind)
        best = max(root, key=root.get)
        j = ATTRS.index(best)
        branches = {}
        for v in sorted({r[j] for r in PLAY_TENNIS}):
            sub = [r for r in PLAY_TENNIS if r[j] == v]
            b, g = _multiway_gains(sub, kind)
            g.pop(best)
            labels = [r[-1] for r in sub]
            branches[v] = {"n": len(sub), "Yes": labels.count("Yes"), "No": labels.count("No"),
                           "impurity": b, "gains": g, "best": None if b == 0 else max(g, key=g.get)}
        res[kind] = {"impurity_root": base, "gains_root": root, "root": best, "branches": branches}

    # Cây nhị phân CART của nhóm trên dữ liệu one-hot (để đối chiếu với cây nhiều nhánh ID3)
    cats = [sorted({r[j] for r in PLAY_TENNIS}) for j in range(4)]
    names = [f"{ATTRS[j]}={v}" for j in range(4) for v in cats[j]]
    X = np.array([[float(r[j] == v) for j in range(4) for v in cats[j]] for r in PLAY_TENNIS])
    y = np.array([r[-1] for r in PLAY_TENNIS])
    for kind in ["entropy", "gini"]:
        t = trees.DecisionTreeClassifier(criterion=kind, max_depth=2).fit(X, y)
        l, r = t.tree_left_[0], t.tree_right_[0]
        res[kind]["cart_binary"] = {
            "root": names[t.tree_feature_[0]],
            "left(=0)": names[t.tree_feature_[l]] if t.tree_feature_[l] >= 0 else "lá",
            "right(=1)": names[t.tree_feature_[r]] if t.tree_feature_[r] >= 0 else "lá",
            "train_acc": float(np.mean(t.predict(X) == y)),
        }
    return res


# ============================================================= C.2 AdaBoost
def c2():
    X = np.arange(1, 11, dtype=float)[:, None]
    y = np.array([1, 1, 1, -1, -1, -1, 1, 1, 1, -1])
    ada = trees.AdaBoostClassifier(n_estimators=3).fit(X, y)
    rounds = []
    for t, (f, thr, s) in enumerate(ada.stumps_):
        rounds.append({"stump": f"h(x) = {s:+d} nếu x <= {thr}, ngược lại {-s:+d}",
                       "eps": ada.estimator_errors_[t], "alpha": ada.estimator_weights_[t],
                       "train_error": ada.train_errors_[t], "bound": ada.error_bounds_[t],
                       "D_before": ada.sample_weights_[t].round(4).tolist(),
                       "D_after": ada.sample_weights_[t + 1].round(4).tolist()})
    F = list(ada.staged_decision_function(X))[-1]
    return {"rounds": rounds, "F_final": F.round(4).tolist()}


# ======================================== C.3 Độ quan trọng: MDI, hoán vị, SHAP
def _perm_importance(model, X, y, rng, repeats=5):
    base = np.mean((model.predict(X) - y) ** 2)
    out = np.zeros((X.shape[1], repeats))
    for j in range(X.shape[1]):
        for r in range(repeats):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            out[j, r] = np.mean((model.predict(Xp) - y) ** 2) - base
    return out.mean(axis=1), out.std(axis=1)


def c3(X, y, names):
    import xgboost

    rng = np.random.default_rng(0)
    n = len(y)
    Xi = np.column_stack([X, rng.permutation(n).astype(float)])  # cột "Mã định danh": n giá trị khác nhau, vô nghĩa
    names = names + ["ID ngẫu nhiên"]
    idx = rng.permutation(n)
    tr, te = idx[: int(0.8 * n)], idx[int(0.8 * n):]

    rf = trees.RandomForestRegressor(n_estimators=100, max_features=0.33, random_state=0).fit(Xi[tr], y[tr])
    mdi = rf.feature_importances_
    perm, perm_sd = _perm_importance(rf, Xi[te], y[te], rng)
    xgb = xgboost.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05, subsample=0.8,
                               colsample_bytree=0.8, random_state=0, n_jobs=1).fit(Xi[tr], y[tr])
    contrib = xgb.get_booster().predict(xgboost.DMatrix(Xi[te]), pred_contribs=True)[:, :-1]
    shap_abs = np.abs(contrib).mean(axis=0)

    rank = lambda v: int(np.argsort(-v).tolist().index(len(names) - 1)) + 1
    table = sorted(zip(names, mdi, perm, perm_sd, shap_abs), key=lambda r: -r[1])
    res = {"n_train": int(len(tr)), "n_test": int(len(te)),
           "rmse_test_rf": float(np.sqrt(np.mean((rf.predict(Xi[te]) - y[te]) ** 2))),
           "id_rank": {"MDI": rank(mdi), "permutation": rank(perm), "SHAP": rank(shap_abs)},
           "n_features": len(names),
           "table": [{"feature": a, "MDI": float(b), "perm": float(c), "perm_sd": float(d), "SHAP": float(e)}
                     for a, b, c, d, e in table]}

    top = table[:10] + ([r for r in table if r[0] == "ID ngẫu nhiên"] if not any(r[0] == "ID ngẫu nhiên" for r in table[:10]) else [])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    labels = [r[0] for r in top][::-1]
    for ax, k, title in zip(axes, [1, 2, 4], ["MDI (giảm tạp chất)", "Hoán vị (tăng MSE kiểm tra)", "SHAP: trung bình |φ|"]):
        vals = [r[k] for r in top][::-1]
        colors = ["#d62728" if lab == "ID ngẫu nhiên" else "#1f77b4" for lab in labels]
        ax.barh(labels, vals, color=colors)
        ax.set_title(title)
    fig.suptitle("C.3 – Độ quan trọng đặc trưng trên dữ liệu chung cư (đỏ: cột ID ngẫu nhiên)")
    fig.tight_layout()
    fig.savefig(FIG / "c3_importance.png", dpi=150)
    plt.close(fig)
    return res


# ===================================================== C.4 OOB so với CV
def c4(X, y, B=100):
    grid = [1, 2, 5, 10, 20, 50, B]
    params = dict(n_estimators=B, max_features=0.33, min_samples_leaf=3)
    oob = []
    for s in SEEDS:
        rf = trees.RandomForestRegressor(random_state=s, **params).fit(X, y)
        oob.append(np.sqrt(rf.oob_errors_))
    oob = np.array(oob)

    cv = np.zeros((len(SEEDS), len(grid)))  # mỗi seed: một lần chia 5 phần gập
    fold_rng = np.random.default_rng(123)
    for si, s in enumerate(SEEDS):
        perm = fold_rng.permutation(len(y))
        folds = np.array_split(perm, 5)
        sq = np.zeros(len(grid))
        for k in range(5):
            te = folds[k]
            tr = np.concatenate(folds[:k] + folds[k + 1:])
            rf = trees.RandomForestRegressor(random_state=100 * s + k, **params).fit(X[tr], y[tr])
            P = np.cumsum([t.predict(X[te]) for t in rf.estimators_], axis=0)
            for gi, b in enumerate(grid):
                sq[gi] += np.sum((P[b - 1] / b - y[te]) ** 2)
        cv[si] = np.sqrt(sq / len(y))

    fig, ax = plt.subplots(figsize=(7, 4.2))
    b_all = np.arange(1, B + 1)
    m, sd = oob.mean(0), oob.std(0)
    ax.plot(b_all, m, label="Sai số OOB (5 seed)")
    ax.fill_between(b_all, m - sd, m + sd, alpha=0.25)
    ax.errorbar(grid, cv.mean(0), yerr=cv.std(0), fmt="o-", capsize=3, label="CV 5 phần gập (5 lần chia)")
    ax.set_xscale("log"); ax.set_xlabel("Số cây B"); ax.set_ylabel("RMSE trên log(giá/m²)")
    ax.set_title("C.4 – Sai số OOB và sai số kiểm định chéo theo số cây"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(FIG / "c4_oob_vs_cv.png", dpi=150); plt.close(fig)

    return {"params": params, "grid": grid,
            "oob_mean": [float(oob.mean(0)[b - 1]) for b in grid], "oob_std": [float(oob.std(0)[b - 1]) for b in grid],
            "cv_mean": cv.mean(0).tolist(), "cv_std": cv.std(0).tolist()}


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    X, y, groups, names, df = load_tn8203()
    print(f"Dữ liệu: {X.shape[0]} tin, {X.shape[1]} đặc trưng")
    results = {"data": {"n": int(X.shape[0]), "d": int(X.shape[1]), "features": names}}
    for key, fn in [("C1", c1), ("C2", c2), ("C3", lambda: c3(X, y, names)), ("C4", lambda: c4(X, y))]:
        t = time.perf_counter()
        results[key] = fn()
        print(f"{key} xong sau {time.perf_counter() - t:.0f}s")
        (OUT / "part_c.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: results[k] for k in ["C1", "C2"]}, ensure_ascii=False, indent=1)[:3000])
    print("C3 id_rank", results["C3"]["id_rank"], "rmse", results["C3"]["rmse_test_rf"])
    print("C4", json.dumps(results["C4"], indent=0))


if __name__ == "__main__":
    main()
