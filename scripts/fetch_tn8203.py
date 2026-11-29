"""Tải bộ dữ liệu chung cư Hà Nội 2024 đã công bố của repo TN8203/Hanoi-Housing-Prices-Prediction.

Nguồn: https://github.com/TN8203/Hanoi-Housing-Prices-Prediction (Nguyễn Phương Thảo, Lê Thị Quỳnh Anh,
Kiều Thanh Tâm, 2024), thu thập từ batdongsan.com.vn, tin đăng 31/01–11/03/2024.
Repo không có giấy phép → chỉ dùng cho học tập, có trích dẫn, KHÔNG đưa dữ liệu vào repo của nhóm
(thư mục data/external/ đã được .gitignore). Chạy lại script này để tái lập.

Chạy:  python scripts/fetch_tn8203.py
"""

import shutil
import subprocess
import tempfile
from pathlib import Path

REPO = "https://github.com/TN8203/Hanoi-Housing-Prices-Prediction.git"
COMMIT = "5529654"  # phiên bản đã dùng (16/06/2024)
FILES = {
    "Dataset/data_chung cu.csv": "raw_chungcu.csv",                      # dữ liệu thô sau khi crawl
    "Preprocessing/chungcu_clean.csv": "clean_chungcu.csv",              # đã xóa trùng, chuẩn hóa
    "Feature engineering/chungcu_eng.csv": "eng_chungcu.csv",            # đã tạo đặc trưng (gồm cả giá thỏa thuận)
    "Feature engineering/remaining_chungcu.csv": "eng_chungcu_priced.csv",  # chỉ tin có giá
    "Feature engineering/thoa_thuan_chungcu.csv": "eng_chungcu_thoathuan.csv",  # tin giá "thỏa thuận"
}


def main():
    out = Path(__file__).resolve().parents[1] / "data" / "external" / "tn8203"
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "clone", "--quiet", REPO, tmp], check=True)
        subprocess.run(["git", "-C", tmp, "checkout", "--quiet", COMMIT], check=True)
        for src, dst in FILES.items():
            shutil.copyfile(Path(tmp) / src, out / dst)
            print(f"{src:45s} -> {out / dst}")


if __name__ == "__main__":
    main()
