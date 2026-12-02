import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from housing import haversine, near_duplicates  # noqa: E402


def test_haversine_known_distances():
    assert haversine(0, 0, 0, 1) == np.float64(haversine(0, 0, 1, 0))          # 1° kinh = 1° vĩ ở xích đạo
    assert abs(haversine(0, 0, 0, 1) - 111.195) < 0.01
    assert haversine(21.0, 105.8, 21.0, 105.8) == 0
    # Hồ Gươm → ga Cát Linh khoảng 2 km
    assert 1.5 < haversine(21.0287, 105.8524, 21.0288, 105.8281) < 3.0
    d = haversine(np.array([[21.0]]), np.array([[105.8]]), np.array([[21.0, 21.1]]), np.array([[105.8, 105.8]]))
    assert d.shape == (1, 2) and abs(d[0, 1] - 11.12) < 0.05


def test_near_duplicates_keeps_latest_and_ignores_missing_project():
    df = pd.DataFrame({
        "Dự án": ["A", "a ", "A", "B", None, None],
        "Số phòng ngủ": [2, 2, 3, 2, 2, 2],
        "Diện tích": [70.2, 69.9, 70.0, 70.0, 50.0, 50.0],
        "Mức giá": [50.0, 50.1, 50.0, 50.0, 40.0, 40.0],
        "posted_at": pd.to_datetime(["2024-02-01", "2024-03-01", "2024-02-01", "2024-02-01",
                                     "2024-02-01", "2024-02-02"]),
    })
    dup = near_duplicates(df)
    assert dup.tolist() == [True, False, False, False, False, False]


def test_parse_price_units():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from d2_prices import parse_price
    assert parse_price("2,65 tỷ", "82 m²") == ("tỷ", 2650 / 82)
    assert parse_price("660 triệu", "56 m²") == ("triệu", 660 / 56)
    assert parse_price("35 triệu/m²", "128 m²") == ("triệu/m²", 35.0)
    assert parse_price("1.250 triệu", "50 m²") == ("triệu", 25.0)          # dấu chấm phân cách hàng nghìn
    assert parse_price("Thỏa thuận", "71 m²") == ("thỏa thuận", None)
    assert parse_price("3 tỷ", "") == ("tỷ", None)                            # thiếu diện tích
