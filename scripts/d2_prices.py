"""D.2 – Chuẩn hóa đơn vị giá và xử lý tin "thỏa thuận" từ dữ liệu thô của TN8203.

Ô ``Mức giá`` thô có ba đơn vị: "x tỷ" và "x triệu" (giá tổng), "x triệu/m²" (đơn giá); ngoài ra có
"Thỏa thuận" (không công bố giá). Script tự quy đổi mọi tin về triệu đồng/m² (tổng / diện tích),
đánh dấu tin thỏa thuận, rồi đối chiếu với cột ``Mức giá`` của tệp đã xử lý (eng_chungcu_priced.csv)
để kiểm tra bước tiền xử lý của tác giả bộ dữ liệu.

Tin "thỏa thuận" thiếu biến mục tiêu nên không dùng để huấn luyện hay đánh giá; chúng chỉ được
thống kê (tỷ lệ, phân bố theo quận) để kiểm tra việc loại bỏ có gây lệch mẫu không.

Chỉ dùng thư viện chuẩn.  Chạy:  python scripts/d2_prices.py  → results/d2_prices.json
"""

import csv
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TN = ROOT / "data" / "external" / "tn8203"
UNIT = {"tỷ": 1000.0, "triệu": 1.0}   # quy về triệu đồng


def num(s):
    """'1.234,5' (kiểu Việt Nam) → 1234.5"""
    return float(s.replace(".", "").replace(",", "."))


def parse_price(price, area):
    """Trả về (đơn vị, giá triệu/m²); giá None với tin thỏa thuận hoặc không đọc được."""
    p = " ".join(price.split()).lower()
    if not p or "thỏa thuận" in p or "thoả thuận" in p:
        return "thỏa thuận", None
    m = re.fullmatch(r"([\d.,]+) (tỷ|triệu)(/m²)?", p)
    a = re.match(r"([\d.,]+)", area or "")
    if not m:
        return "khác", None
    v = num(m[1]) * UNIT[m[2]]
    if m[3]:
        return f"{m[2]}/m²", v
    if not a or num(a[1]) <= 0:
        return m[2], None
    return m[2], v / num(a[1])


def read(name):
    with open(TN / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    raw = read("raw_chungcu.csv")
    priced = {r["Mã tin"]: float(r["Mức giá"]) for r in read("eng_chungcu_priced.csv")}
    tt = read("eng_chungcu_thoathuan.csv")

    units, ours, seen = Counter(), {}, set()
    for r in raw:
        if r["Mã tin"] in seen:     # tin trùng mã trong tệp thô
            continue
        seen.add(r["Mã tin"])
        u, v = parse_price(r["Mức giá"], r["Diện tích"])
        units[u] += 1
        if v is not None:
            ours[r["Mã tin"]] = v

    common = [k for k in ours if k in priced]
    rel = [abs(ours[k] / priced[k] - 1) for k in common]
    agree = sum(e < 0.01 for e in rel)
    # Tin ghi giá tổng (tỷ) vào ô đơn giá: đơn giá > 1.000 triệu/m² là phi thực tế cho chung cư Hà Nội
    absurd = sum(v > 1000 or v < 5 for v in ours.values())

    n_tt = units["thỏa thuận"]
    by_district = Counter(r["Quận/Huyện"] for r in tt)
    all_district = Counter(r["Quận/Huyện"] for r in read("eng_chungcu.csv"))
    tt_share = {d: round(by_district[d] / all_district[d], 3) for d, _ in all_district.most_common(8)}

    res = {
        "n_raw_unique": len(seen),
        "units": dict(units),
        "n_parsed": len(ours),
        "n_thoathuan": n_tt,
        "thoathuan_rate": round(n_tt / len(seen), 4),
        "thoathuan_rate_by_district_top8": tt_share,
        "n_thoathuan_file": len(tt),
        "n_compared": len(common),
        "agree_within_1pct": agree,
        "agree_rate": round(agree / len(common), 4),
        "n_implausible_unit_price": absurd,
    }
    assert sum(units.values()) == len(seen)
    assert res["agree_rate"] > 0.95, "quy đổi lệch nhiều so với tệp đã xử lý – kiểm tra lại parse_price"
    (ROOT / "results" / "d2_prices.json").write_text(json.dumps(res, ensure_ascii=False, indent=1),
                                                    encoding="utf-8", newline="\n")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
