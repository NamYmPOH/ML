"""Sinh bảng LaTeX cho chương D và báo cáo tuần 2 từ results/*.json (số trong báo cáo luôn khớp kết quả chạy).

Chạy:  python scripts/make_tables.py   → report/chapters/part_d_tables.tex, report/tuan2_data.tex
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
OUT = ROOT / "report"


def num(x, k=4):
    return f"{x:.{k}f}".replace(".", "{,}")


def fmt_int(x):
    return f"{int(x):,}".replace(",", ".")


def pm(v, k=4):
    return f"${num(v[0], k)}\\pm{num(v[1], k)}$"


def esc(s):
    return s.replace("%", "\\%").replace("_", "\\_").replace("&", "\\&")


def prices_text(pr):
    u = pr["units"]
    return (f"Trong {fmt_int(pr['n_raw_unique'])} tin thô (khác mã tin), ô giá có ba đơn vị: giá tổng theo tỷ "
            f"({fmt_int(u['tỷ'])} tin) hoặc theo triệu ({fmt_int(u['triệu'])} tin), và đơn giá triệu/m² "
            f"({fmt_int(u['triệu/m²'])} tin); {fmt_int(pr['n_thoathuan'])} tin ({num(pr['thoathuan_rate'] * 100, 1)}\\%) "
            f"ghi ``thỏa thuận''. Nhóm tự quy đổi mọi tin về triệu đồng/m² (giá tổng chia diện tích, "
            f"\\texttt{{scripts/d2\\_prices.py}}) rồi đối chiếu với tệp đã xử lý của tác giả: "
            f"{fmt_int(pr['agree_within_1pct'])}/{fmt_int(pr['n_compared'])} tin "
            f"({num(pr['agree_rate'] * 100, 2)}\\%) khớp trong 1\\%.")


def d2_text(d2):
    lv = d2["geocode_level"]
    n = d2["n_listings"]
    pct = lambda k: 100 * lv.get(k, 0) / n  # noqa: E731
    src = d2["ward2025_source"]
    return (f"Sau lọc có {fmt_int(n)} tin ({fmt_int(d2['n_locations'])} bộ dự án–phường–quận). Tọa độ lấy theo dự án cho "
            f"{num(pct('dự án'), 1)}\\% số tin, theo phường cho {num(pct('phường'), 1)}\\% và theo tâm quận cho "
            f"{num(pct('quận'), 1)}\\%. Phường/Xã 2025: {fmt_int(src.get('bảng ánh xạ', 0))} tin ánh xạ duy nhất theo "
            f"nghị quyết, {fmt_int(src.get('OSM', 0))} tin xác định qua địa chỉ OSM (phường cũ bị chia), "
            f"{fmt_int(src.get('bảng ánh xạ (phần đầu, tách nhiều xã)', 0))} tin lấy phường mới đầu tiên; tổng "
            f"{d2['n_ward2025']} phường/xã 2025. Điểm OSM: {d2['osm_points']['metro']} ga đường sắt đô thị, "
            f"{fmt_int(d2['osm_points']['school'])} trường học, {fmt_int(d2['osm_points']['park'])} công viên.")


def main():
    d2 = json.loads((R / "d2_enrich.json").read_text(encoding="utf-8"))
    pd_ = json.loads((R / "part_d.json").read_text(encoding="utf-8"))
    hpo = json.loads((R / "d4_hpo.json").read_text(encoding="utf-8"))
    best = json.loads((R / "d4_best_params.json").read_text(encoding="utf-8"))
    L = []

    L.append("% Tự sinh bởi scripts/make_tables.py – không sửa tay.")
    L.append(f"\\newcommand{{\\dTwoText}}{{{d2_text(d2)}}}")
    pr = json.loads((R / "d2_prices.json").read_text(encoding="utf-8"))
    L.append(f"\\newcommand{{\\dPricesText}}{{{prices_text(pr)}}}")
    L.append(f"\\newcommand{{\\nD}}{{{pd_['n']:,}}}".replace(",", "."))
    L.append(f"\\newcommand{{\\nTestD}}{{{pd_['n_test_temporal']:,}}}".replace(",", "."))
    L.append(f"\\newcommand{{\\nGroupsD}}{{{pd_['n_groups']}}}")

    # Bảng tuần
    W = ["\\begin{table}[H]\\centering\\small\\begin{tabular}{lr}\\toprule Tuần đăng & Số tin \\\\\\midrule"]
    for w, c in pd_["weeks"].items():
        a, b = w.split("/")
        W.append(f"{a[8:10]}/{a[5:7]} – {b[8:10]}/{b[5:7]}/{b[:4]} & {c:,} \\\\".replace(",", "."))
    W.append("\\bottomrule\\end{tabular}\\caption{Số tin theo tuần đăng (sau bỏ trùng). Tập kiểm tra theo thời gian "
             "là các tin đăng từ 04/03/2024.}\\label{tab:weeks}\\end{table}")
    L.append("\\newcommand{\\tabWeeks}{" + "\n".join(W) + "}")
    L.append("")

    # Bảng HPO
    names = {"grid": "Tìm kiếm lưới", "random": "Tìm kiếm ngẫu nhiên", "tpe": "Optuna TPE"}
    L.append("\\newcommand{\\tabHPO}{\\begin{table}[H]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{lccc}\\toprule")
    L.append("Phương pháp & RMSE kiểm định tốt nhất & RMSE kiểm tra (tuần cuối) & Thời gian/lần chạy (s) \\\\\\midrule")
    for k, v in hpo["methods"].items():
        sec = sum(r["seconds"] for r in v["runs"]) / len(v["runs"])
        L.append(f"{names[k]} & {pm(v['val_rmse'])} & {pm(v['test_rmse'])} & {num(sec, 0)} \\\\")
    L.append(f"\\bottomrule\\end{{tabular}}\\caption{{Cùng ngân sách {hpo['budget']} lần thử, trung bình $\\pm$ độ lệch "
             f"chuẩn qua {len(hpo['seeds'])} hạt giống. Điểm kiểm định là RMSE của kiểm định chéo 3 phần gập theo phường "
             "trên các tuần huấn luyện; tập kiểm tra chỉ được đánh giá một lần sau khi chọn.}\\label{tab:hpo}\\end{table}}")
    p = best["params"]
    L.append("\\newcommand{\\bestHP}{" + ", ".join(
        [f"\\texttt{{max\\_depth}}$={p['max_depth']}$", f"$\\eta={num(p['learning_rate'], 3)}$",
         f"\\texttt{{min\\_child\\_weight}}$={num(p['min_child_weight'], 2)}$",
         f"\\texttt{{subsample}}$={num(p['subsample'], 2)}$", f"\\texttt{{colsample\\_bytree}}$={num(p['colsample_bytree'], 2)}$",
         f"$\\lambda={num(p['reg_lambda'], 2)}$", f"\\texttt{{gamma}}$={num(p['gamma'], 3)}$",
         f"{best['n_estimators']} cây"]) + "}")
    L.append("")

    # Bảng mô hình
    L.append("\\newcommand{\\tabModels}{\\begin{table}[H]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{lcccc}\\toprule")
    L.append("& \\multicolumn{2}{c}{Không gian (5 phần gập theo phường)} & \\multicolumn{2}{c}{Thời gian (tuần cuối, 5 seed)} \\\\")
    L.append("\\cmidrule(lr){2-3}\\cmidrule(lr){4-5} Mô hình & RMSE $\\log$ & MAPE (\\%) & RMSE $\\log$ & MAPE (\\%) \\\\\\midrule")
    for k, v in pd_["models"].items():
        L.append(f"{esc(k)} & {pm(v['spatial_rmse'])} & {pm(v['spatial_mape'], 1)} & {pm(v['temporal_rmse'])} & "
                 f"{pm(v['temporal_mape'], 1)} \\\\")
    L.append("\\bottomrule\\end{tabular}\\caption{So sánh mô hình (đủ 28 đặc trưng). Mô hình tất định (mốc, hedonic, "
             "CART) có độ lệch chuẩn 0 ở giao thức thời gian vì tập huấn luyện cố định.}\\label{tab:models}\\end{table}}")
    L.append("")

    # Bảng ablation OSM
    L.append("\\newcommand{\\tabGeo}{\\begin{table}[H]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\\begin{tabular}{lcccc}\\toprule")
    L.append("& \\multicolumn{2}{c}{RMSE không gian} & \\multicolumn{2}{c}{RMSE thời gian} \\\\")
    L.append("\\cmidrule(lr){2-3}\\cmidrule(lr){4-5} Mô hình & Không OSM & Có OSM & Không OSM & Có OSM \\\\\\midrule")
    for k, v in pd_["without_geo"].items():
        w = pd_["models"][k]
        L.append(f"{esc(k)} & {pm(v['spatial_rmse'])} & {pm(w['spatial_rmse'])} & {pm(v['temporal_rmse'])} & "
                 f"{pm(w['temporal_rmse'])} \\\\")
    L.append("\\bottomrule\\end{tabular}\\caption{Đóng góp của 4 đặc trưng không gian từ OpenStreetMap (D.2).}"
             "\\label{tab:geo}\\end{table}}")
    L.append("")

    # SHAP top
    shap = list(pd_["interpret"]["shap_mean_abs"].items())[:8]
    L.append("\\newcommand{\\tabShap}{\\begin{table}[H]\\centering\\small\\begin{tabular}{lc}\\toprule "
             "Đặc trưng & Trung bình $|\\phi_j|$ \\\\\\midrule")
    for k, v in shap:
        L.append(f"{esc(k)} & {num(v)} \\\\")
    L.append("\\bottomrule\\end{tabular}\\caption{8 đặc trưng có trung bình giá trị SHAP tuyệt đối lớn nhất "
             "(XGBoost, tập kiểm tra theo thời gian, thang $\\log$).}\\label{tab:shap}\\end{table}}")

    (OUT / "chapters" / "part_d_tables.tex").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")

    # Báo cáo tuần 2: phần dữ liệu (chỉ cần D.1–D.2)
    T = ["% Tự sinh bởi scripts/make_tables.py – không sửa tay.",
         "Nguồn: dữ liệu công bố 2024 (TN8203, 15.145 tin thô, đăng 31/01–11/03/2024, 6 tuần). Lọc diện tích "
         "15–500 m² và giá/m² ngoài phân vị 0,5–99,5\\% còn 12.141 tin; bỏ trùng gần đúng (cùng dự án, số phòng "
         f"ngủ, diện tích $\\pm$1 m², giá/m² lệch dưới 1\\%, giữ tin mới nhất) còn {fmt_int(pd_['n'])} tin.",
         "", d2_text(d2), "",
         "Bảng~\\ref{tab:weeks} cho thấy dữ liệu trải 6 tuần nhưng tập trung ở 3 tuần cuối; tập kiểm tra theo "
         f"thời gian là {fmt_int(pd_['n_test_temporal'])} tin đăng từ 04/03/2024."]
    T += W
    (OUT / "tuan2_data.tex").write_text("\n".join(T) + "\n", encoding="utf-8", newline="\n")
    print("Đã ghi report/chapters/part_d_tables.tex và report/tuan2_data.tex")


if __name__ == "__main__":
    main()
