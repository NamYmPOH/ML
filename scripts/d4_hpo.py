"""D.4 – So sánh tìm kiếm lưới, tìm kiếm ngẫu nhiên và Optuna TPE với CÙNG ngân sách.

Mô hình: XGBoost (thư viện, nhanh); tham số tốt nhất sau đó được dùng cho cả bản tự cài XGBLikeRegressor
ở scripts/part_d.py (gamma của ta = gamma của XGBoost / 2, xem README).
Dữ liệu: tin đã bỏ trùng + đặc trưng D.2. Tập kiểm tra theo thời gian (tuần cuối, đăng từ 04/03/2024)
KHÔNG được nhìn trong lúc tìm: điểm của mỗi lần thử = RMSE trung bình của kiểm định chéo 3 phần gập theo
Phường/Xã 2025 trên các tuần trước. Dừng sớm: 50 vòng không cải thiện trên phần gập kiểm định.
Mỗi phương pháp chạy 5 seed (seed đổi thứ tự lưới, mẫu ngẫu nhiên, TPE và seed của XGBoost).

Chạy:  python scripts/d4_hpo.py   → results/d4_hpo.json, results/d4_best_params.json, report/figures/d4_hpo.png
"""

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from housing import load_tn8203  # noqa: E402
from part_d_baseline import group_kfold  # noqa: E402

BUDGET = 30
SEEDS = [0, 1, 2, 3, 4]
TEST_FROM = np.datetime64("2024-03-04")
MAX_ROUNDS, PATIENCE = 2000, 50

# Không gian tìm kiếm (lưới, ngẫu nhiên và TPE dùng chung miền)
SPACE = {"max_depth": (3, 10), "learning_rate": (0.01, 0.3), "min_child_weight": (1.0, 50.0),
         "subsample": (0.5, 1.0), "colsample_bytree": (0.4, 1.0), "reg_lambda": (0.1, 30.0),
         "gamma": (0.0, 0.2)}
# Lưới 3 × 2 × 5 = 30 điểm = ngân sách; các tham số còn lại cố định ở giá trị thường dùng
GRID = [dict(max_depth=d, learning_rate=lr, reg_lambda=lam, min_child_weight=1.0, subsample=0.8,
             colsample_bytree=0.8, gamma=0.0)
        for d, lr, lam in itertools.product([4, 6, 8], [0.03, 0.1], [0.3, 1.0, 3.0, 10.0, 30.0])]
assert len(GRID) == BUDGET


def sample_random(rng):
    lo = lambda k: np.log(SPACE[k][0]); hi = lambda k: np.log(SPACE[k][1])  # noqa: E731
    return dict(max_depth=int(rng.integers(SPACE["max_depth"][0], SPACE["max_depth"][1] + 1)),
                learning_rate=float(np.exp(rng.uniform(lo("learning_rate"), hi("learning_rate")))),
                min_child_weight=float(np.exp(rng.uniform(lo("min_child_weight"), hi("min_child_weight")))),
                subsample=float(rng.uniform(*SPACE["subsample"])),
                colsample_bytree=float(rng.uniform(*SPACE["colsample_bytree"])),
                reg_lambda=float(np.exp(rng.uniform(lo("reg_lambda"), hi("reg_lambda")))),
                gamma=float(rng.uniform(*SPACE["gamma"])))


def suggest_optuna(trial):
    return dict(max_depth=trial.suggest_int("max_depth", *SPACE["max_depth"]),
                learning_rate=trial.suggest_float("learning_rate", *SPACE["learning_rate"], log=True),
                min_child_weight=trial.suggest_float("min_child_weight", *SPACE["min_child_weight"], log=True),
                subsample=trial.suggest_float("subsample", *SPACE["subsample"]),
                colsample_bytree=trial.suggest_float("colsample_bytree", *SPACE["colsample_bytree"]),
                reg_lambda=trial.suggest_float("reg_lambda", *SPACE["reg_lambda"], log=True),
                gamma=trial.suggest_float("gamma", *SPACE["gamma"]))


class Objective:
    """RMSE kiểm định chéo theo phường (3 phần gập) trên tập huấn luyện, có dừng sớm."""

    def __init__(self, X, y, groups):
        self.X, self.y = X, y
        self.folds = list(group_kfold(groups, k=3, seed=0))

    def __call__(self, params, seed):
        import xgboost
        rmse, iters = [], []
        for tr, va in self.folds:
            m = xgboost.XGBRegressor(n_estimators=MAX_ROUNDS, early_stopping_rounds=PATIENCE, random_state=seed,
                                     n_jobs=4, tree_method="hist", **params)
            m.fit(self.X[tr], self.y[tr], eval_set=[(self.X[va], self.y[va])], verbose=False)
            rmse.append(m.best_score); iters.append(m.best_iteration + 1)
        return float(np.mean(rmse)), int(np.mean(iters))


def run(method, obj, seed):
    rng = np.random.default_rng(seed)
    trials = []
    if method == "grid":
        for i in rng.permutation(BUDGET):
            s, n = obj(GRID[i], seed); trials.append((s, n, GRID[i]))
    elif method == "random":
        for _ in range(BUDGET):
            p = sample_random(rng); s, n = obj(p, seed); trials.append((s, n, p))
    else:
        import optuna
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        def f(trial):
            p = suggest_optuna(trial); s, n = obj(p, seed); trials.append((s, n, p)); return s
        optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed)) \
            .optimize(f, n_trials=BUDGET)
    scores = np.array([t[0] for t in trials])
    best = int(np.argmin(scores))
    return {"best_so_far": np.minimum.accumulate(scores).tolist(), "best_val_rmse": float(scores[best]),
            "best_params": trials[best][2], "best_n_estimators": trials[best][1]}


def main():
    import xgboost
    X, y, groups, names, df = load_tn8203(dedup=True, enriched=True)
    is_test = (df["posted_at"] >= TEST_FROM).to_numpy()
    tr = np.flatnonzero(~is_test)
    te = np.flatnonzero(is_test)
    print(f"Huấn luyện {len(tr)} tin, kiểm tra theo thời gian {len(te)} tin; {X.shape[1]} đặc trưng")
    obj = Objective(X[tr], y[tr], groups[tr])

    res = {"budget": BUDGET, "seeds": SEEDS, "n_train": int(len(tr)), "n_test": int(len(te)),
           "space": SPACE, "methods": {}}
    for method in ["grid", "random", "tpe"]:
        runs = []
        for s in SEEDS:
            t = time.perf_counter()
            r = run(method, obj, s)
            # Đánh giá một lần trên tập kiểm tra theo thời gian (chỉ để báo cáo, không dùng để chọn)
            m = xgboost.XGBRegressor(n_estimators=r["best_n_estimators"], random_state=s, n_jobs=4,
                                     tree_method="hist", **r["best_params"]).fit(X[tr], y[tr])
            r["test_rmse"] = float(np.sqrt(np.mean((m.predict(X[te]) - y[te]) ** 2)))
            r["seconds"] = round(time.perf_counter() - t, 1)
            runs.append(r)
            print(f"{method:<6} seed {s}: val {r['best_val_rmse']:.4f}  test {r['test_rmse']:.4f}  "
                  f"({r['seconds']:.0f}s)", flush=True)
        curves = np.array([r["best_so_far"] for r in runs])
        res["methods"][method] = {
            "runs": runs,
            "val_rmse": [float(np.mean([r["best_val_rmse"] for r in runs])),
                         float(np.std([r["best_val_rmse"] for r in runs]))],
            "test_rmse": [float(np.mean([r["test_rmse"] for r in runs])),
                          float(np.std([r["test_rmse"] for r in runs]))],
            "curve_mean": curves.mean(0).tolist(), "curve_std": curves.std(0).tolist()}
        (ROOT / "results" / "d4_hpo.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")

    # Tham số dùng cho Phần D: lần chạy có điểm KIỂM ĐỊNH tốt nhất trong mọi phương pháp và seed
    best = min((r for m in res["methods"].values() for r in m["runs"]), key=lambda r: r["best_val_rmse"])
    (ROOT / "results" / "d4_best_params.json").write_text(json.dumps(
        {"params": best["best_params"], "n_estimators": best["best_n_estimators"],
         "val_rmse": best["best_val_rmse"]}, indent=1), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.2))
    k = np.arange(1, BUDGET + 1)
    for method, label in [("grid", "Lưới"), ("random", "Ngẫu nhiên"), ("tpe", "Optuna TPE")]:
        mu, sd = np.array(res["methods"][method]["curve_mean"]), np.array(res["methods"][method]["curve_std"])
        ax.plot(k, mu, label=label); ax.fill_between(k, mu - sd, mu + sd, alpha=0.2)
    ax.set_xlabel("Số lần thử"); ax.set_ylabel("RMSE kiểm định tốt nhất (thang log)")
    ax.set_title("D.4 – Tối ưu siêu tham số, cùng ngân sách 30 lần thử (5 seed)")
    ax.grid(alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(ROOT / "report" / "figures" / "d4_hpo.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
