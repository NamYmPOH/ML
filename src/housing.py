"""Nạp và mã hóa dữ liệu chung cư Hà Nội (bộ TN8203, 2024) thành ma trận số cho các mô hình cây.

Biến mục tiêu: log(giá/m²) (log là logarit tự nhiên), giá tính bằng triệu đồng/m² (cột ``Mức giá``).
Nhóm để kiểm định chéo theo khối không gian: Phường/Xã cũ, hoặc Phường/Xã 2025 khi ``enriched=True``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "external" / "tn8203" / "eng_chungcu_priced.csv"
RAW = ROOT / "data" / "external" / "tn8203" / "raw_chungcu.csv"
MANUAL = ROOT / "data" / "manual" / "listings.csv"          # tin nhập tay (D.1), có thể trống
ENRICHED = ROOT / "data" / "processed" / "enriched.csv"     # do scripts/d2_enrich.py tạo

NUMERIC = ["Diện tích", "Số phòng ngủ", "Số toilet"]
CATEGORICAL = ["Quận/Huyện", "Pháp lý", "Nội thất", "Loại hình chung cư", "Loại tin",
               "Hướng nhà", "Hướng ban công"]
BINARY = ["Nhóm 1-Trường học", "Nhóm 1-Chợ/Siêu thị", "Nhóm 1-Bệnh viện", "Nhóm 2-Công viên",
          "Nhóm 2-Bể bơi", "Nhóm 2-Gym", "Slot ô tô", "Nhà thoáng", "Hiện đại", "Bán gấp", "Lô góc",
          "Hỗ trợ vay"]
GEO = ["Khoảng cách Hồ Gươm (km)", "Khoảng cách ga metro (km)", "Khoảng cách công viên (km)",
       "Số trường trong 1 km"]
FLOOR = {"Thấp": 1, "Trung": 2, "Cao": 3}
EARTH_R = 6371.0088  # bán kính trung bình Trái Đất (km)


def haversine(lat1, lon1, lat2, lon2):
    """Khoảng cách vòng lớn (km); các đối số là độ, có thể là mảng (broadcast)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def near_duplicates(df):
    """Mặt nạ các tin trùng gần đúng: cùng dự án, số phòng ngủ, diện tích làm tròn 1 m², giá/m² làm tròn
    1% (thang log). Giữ tin đăng muộn nhất trong mỗi nhóm (đăng lại thường cập nhật giá)."""
    key = pd.DataFrame({
        "p": df["Dự án"].fillna("").str.lower().str.strip(),
        "r": df["Số phòng ngủ"].fillna(-1),
        "a": df["Diện tích"].round(0),
        "g": np.round(np.log(df["Mức giá"]) / 0.01),
    })
    has_project = key["p"] != ""
    order = df["posted_at"].fillna(pd.Timestamp.min) if "posted_at" in df else pd.Series(0, index=df.index)
    dup = key.assign(o=order.values).sort_values("o").duplicated(["p", "r", "a", "g"], keep="last")
    return (dup.reindex(df.index) & has_project).to_numpy()


def _read(path):
    df = pd.read_csv(path)
    df["Mã tin"] = df["Mã tin"].astype(str)
    if RAW.exists() and Path(path) == DATA:
        raw = pd.read_csv(RAW, usecols=["Mã tin", "Ngày đăng"]).drop_duplicates("Mã tin")
        raw["Mã tin"] = raw["Mã tin"].astype(str)
        df = df.merge(raw, on="Mã tin", how="left")
    df["Nguồn"] = "TN8203"
    if Path(path) == DATA and MANUAL.exists():
        man = pd.read_csv(MANUAL, dtype={"Mã tin": str})
        if len(man):
            df = pd.concat([df, man.assign(**{"Nguồn": man.get("Nguồn", "nhập tay")})], ignore_index=True)
    df["posted_at"] = pd.to_datetime(df.get("Ngày đăng"), dayfirst=True, errors="coerce")
    return df


def load_tn8203(path=DATA, dedup=False, enriched=False):
    """Trả về (X, y, groups, feature_names, df_đã_lọc).

    Lọc: diện tích 15–500 m², giá/m² trong khoảng phân vị 0,5%–99,5% (bỏ tin nhập sai giá).
    Mã hóa: số giữ nguyên (thiếu → trung vị); tầng Thấp/Trung/Cao → 1/2/3 (thiếu → 0);
    biến phân loại → mã số nguyên theo tần suất (thiếu là một mã riêng) – cây không cần one-hot.
    ``dedup``: bỏ tin trùng gần đúng (Phần D). ``enriched``: thêm 4 đặc trưng không gian (D.2) và
    nhóm theo Phường/Xã 2025. Mặc định giữ nguyên hành vi cũ để số liệu Phần C tái lập được.
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"Chưa có {path}. Chạy: python scripts/fetch_tn8203.py")
    df = _read(path)
    lo, hi = df["Mức giá"].quantile([0.005, 0.995])
    df = df[df["Diện tích"].between(15, 500) & df["Mức giá"].between(lo, hi)].reset_index(drop=True)
    if dedup:
        df = df[~near_duplicates(df)].reset_index(drop=True)
    if enriched:
        if not ENRICHED.exists():
            raise FileNotFoundError(f"Chưa có {ENRICHED}. Chạy: python scripts/d2_enrich.py")
        geo = pd.read_csv(ENRICHED, dtype={"Mã tin": str})
        df = df.merge(geo, on="Mã tin", how="left")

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
    if enriched:
        for c in GEO:
            cols.append(df[c].fillna(df[c].median()).to_numpy(float)); names.append(c)

    X = np.column_stack(cols)
    y = np.log(df["Mức giá"].to_numpy(float))
    ward = df["Phường/Xã 2025"] if enriched else df["Phường/Xã"]
    groups = ward.fillna("NA-" + df["Quận/Huyện"]).to_numpy()
    return X, y, groups, names, df
