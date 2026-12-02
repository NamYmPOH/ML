"""Tái lập toàn bộ kết quả: dữ liệu → làm giàu → Phần C → D.4 → D.3/D.5 → kiểm thử.

Chạy:  python scripts/run_all.py            (lần đầu ~2 giờ; các bước có cache sẽ nhanh hơn)
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = [
    ["scripts/fetch_tn8203.py"],     # bỏ qua nếu đã có dữ liệu
    ["scripts/d2_prices.py"],
    ["scripts/d2_enrich.py"],
    ["scripts/part_c.py"],
    ["scripts/part_d_baseline.py"],
    ["scripts/d4_hpo.py"],
    ["scripts/part_d.py"],
    ["scripts/make_tables.py"],
    ["-m", "pytest", "-q"],
]

for step in STEPS:
    if step[0] == "scripts/fetch_tn8203.py" and (ROOT / "data/external/tn8203/eng_chungcu_priced.csv").exists():
        continue
    print(">>", " ".join(step), flush=True)
    subprocess.run([sys.executable, *step], cwd=ROOT, check=True)
