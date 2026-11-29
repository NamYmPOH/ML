"""Nạp và mã hóa dữ liệu chung cư Hà Nội (bộ TN8203, 2024) thành ma trận số cho các mô hình cây.

Biến mục tiêu: log(giá/m²), giá tính bằng triệu đồng/m² (cột ``Mức giá`` của bộ dữ liệu).
Nhóm để kiểm định chéo theo khối không gian: Phường/Xã (cũ, trước sắp xếp 2025).
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "external" / "tn8203" / "eng_chungcu_priced.csv"

NUMERIC = ["Diện tích", "Số phòng ngủ", "Số toilet"]
CATEGORICAL = ["Quận/Huyện", "Pháp lý", "Nội thất", "Loại hình chung cư", "Loại tin",
               "Hướng nhà", "Hướng ban công"]
BINARY = ["Nhóm 1-Trường học", "Nhóm 1-Chợ/Siêu thị", "Nhóm 1-Bệnh viện", "Nhóm 2-Công viên",
          "Nhóm 2-Bể bơi", "Nhóm 2-Gym", "Slot ô tô", "Nhà thoáng", "Hiện đại", "Bán gấp", "Lô góc",
          "Hỗ trợ vay"]
FLOOR = {"Thấp": 1, "Trung": 2, "Cao": 3}


def load_tn8203(path=DATA):
    """Trả về (X, y, groups, feature_names, df_đã_lọc).

    Lọc: diện tích 15–500 m², giá/m² trong khoảng phân vị 0,5%–99,5% (bỏ tin nhập sai giá).
    Mã hóa: số giữ nguyên (thiếu → trung vị); tầng Thấp/Trung/Cao → 1/2/3 (thiếu → 0);
    biến phân loại → mã số nguyên theo tần suất (thiếu là một mã riêng) – cây không cần one-hot.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"Chưa có {path}. Chạy: python scripts/fetch_tn8203.py")
    df = pd.read_csv(path)
    lo, hi = df["Mức giá"].quantile([0.005, 0.995])
    df = df[df["Diện tích"].between(15, 500) & df["Mức giá"].between(lo, hi)].reset_index(drop=True)

    cols, names = [], []
    for c in NUMERIC:
        cols.append(df[c].fillna(df[c].median()).to_numpy(float)); names.append(c)
    cols.append(df["Tầng"].map(FLOOR).fillna(0).to_numpy(float)); names.append("Tầng")
    cols.append((df["Phân loại quận"] == "Nội thành").to_numpy(float)); names.append("Nội thành")
    for c in CATEGORICAL:
        order = df[c].value_counts().index
        codes = df[c].map({v: i for i, v in enumerate(order)}).fillna(len(order))
        cols.append(codes.to_numpy(float)); names.append(c)
    for c in BINARY:
        cols.append(df[c].to_numpy(float)); names.append(c)

    X = np.column_stack(cols)
    y = np.log(df["Mức giá"].to_numpy(float))
    groups = df["Phường/Xã"].fillna("NA-" + df["Quận/Huyện"]).to_numpy()
    return X, y, groups, names, df
