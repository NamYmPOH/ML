"""D.2 – Làm giàu dữ liệu: Phường/Xã sau sắp xếp 2025, tọa độ dự án, đặc trưng không gian từ OpenStreetMap.

Nguồn (đều có cache trong data/external/, chạy lại không gọi mạng):
- Ánh xạ xã/phường cũ → mới theo NQ 1656/NQ-UBTVQH15 (Hà Nội, hiệu lực 01/07/2025): bảng mở của
  Dorabot (CC BY 4.0) https://github.com/Dorabot-io/sap-nhap-2025, commit 9a89430 → admin2025/ha-noi.csv.
- Nominatim (OSM): geocode theo dự án, tối đa 1 request/giây, User-Agent riêng, cache JSON.
- Overpass (OSM): tải một lần ga đường sắt đô thị, trường học, công viên trong khung bao Hà Nội.
Dữ liệu © OpenStreetMap contributors, ODbL.

Kết quả: data/processed/enriched.csv (một dòng mỗi tin, khóa ``Mã tin``).
Chạy:  python scripts/d2_enrich.py      (lần đầu ~20–40 phút vì giới hạn 1 request/giây)
"""

import json
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from housing import ENRICHED, GEO, haversine, load_tn8203  # noqa: E402

EXT = ROOT / "data" / "external"
WARD_MAP = EXT / "admin2025" / "ha-noi.csv"
WARD_MAP_URL = "https://raw.githubusercontent.com/Dorabot-io/sap-nhap-2025/9a89430af417136569bd89010806bb3ebf024041/data/ha-noi.csv"
GEO_CACHE = EXT / "osm" / "nominatim_cache.json"
OSM_FILE = EXT / "osm" / "overpass_hanoi.json"
UA = {"User-Agent": "de5-housing-ml-coursework/1.0 (educational, non-commercial; cached; 1 req/s)"}
BBOX = (20.55, 105.25, 21.40, 106.05)        # nam, tây, bắc, đông – toàn TP Hà Nội
HO_GUOM = (21.0287, 105.8524)
MAX_FROM_DISTRICT_KM = 10.0                   # kết quả geocode xa tâm quận hơn mức này coi là sai
# Ga đường sắt đô thị đang chạy (tuyến 2A, từ 11/2021) hoặc sắp chạy (8 ga trên cao tuyến 3, mở 08/2024,
# đã hoàn thiện lúc tin được đăng). OSM gắn cùng thẻ cho cả ga quy hoạch nên phải lọc theo tên.
METRO_OPEN = {"Cát Linh", "La Thành", "Thái Hà", "Láng", "Thượng Đình", "Vành Đai 3", "Phùng Khoang",
              "Văn Quán", "Hà Đông", "La Khê", "Văn Khê", "Yên Nghĩa",
              "Nhổn", "Minh Khai", "Phú Diễn", "Cầu Diễn", "Lê Đức Thọ", "Đại học Quốc gia", "Chùa Hà",
              "Cầu Giấy"}
# Tên trong dữ liệu 2024 khác tên trong nghị quyết (chính tả / đã đổi tên ở đợt 1286/NQ-UBTVQH15)
ALIAS = {("mỗ lao", "hà đông"): "mộ lao", ("trung tự", "đống đa"): "phương liên - trung tự",
         ("văn miếu", "đống đa"): "văn miếu - quốc tử giám"}


def norm(s):
    if pd.isna(s):
        return None
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(s))).strip().lower()


def strip_prefix(s):
    return re.sub(r"^(phường|xã|thị trấn|quận|huyện|thị xã) ", "", norm(s))


# ------------------------------------------------------------------ Nominatim (có cache)
class Geocoder:
    def __init__(self):
        GEO_CACHE.parent.mkdir(parents=True, exist_ok=True)
        self.cache = json.loads(GEO_CACHE.read_text(encoding="utf-8")) if GEO_CACHE.exists() else {}
        self.last = 0.0
        self.calls = 0
        self.http = requests.Session()     # giữ kết nối: mở kết nối mới mỗi lần tốn vài giây
        self.http.headers.update(UA)

    def __call__(self, q):
        if q in self.cache:
            return self.cache[q]
        time.sleep(max(0.0, 1.1 - (time.time() - self.last)))
        s, w, n, e = BBOX
        params = {"q": q, "format": "jsonv2", "addressdetails": 1, "limit": 1, "countrycodes": "vn",
                  "viewbox": f"{w},{n},{e},{s}", "bounded": 1}
        self.last = time.time()          # nhịp tính từ lúc GỬI request: ≤ 1 request/giây
        for attempt in range(3):
            try:
                r = self.http.get("https://nominatim.openstreetmap.org/search", params=params, timeout=30)
                r.raise_for_status()
                break
            except requests.RequestException:
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"Nominatim lỗi liên tiếp với truy vấn: {q}")
        self.calls += 1
        res = r.json()
        self.cache[q] = res[0] if res else None
        if self.calls % 20 == 0:
            self.save()
            print(f"  … {self.calls} truy vấn mới", flush=True)
        return self.cache[q]

    def save(self):
        GEO_CACHE.write_text(json.dumps(self.cache, ensure_ascii=False), encoding="utf-8")


def overpass():
    if OSM_FILE.exists():
        return json.loads(OSM_FILE.read_text(encoding="utf-8"))
    s, w, n, e = BBOX
    b = f"({s},{w},{n},{e})"
    q = f"""[out:json][timeout:180];
(
  nwr["railway"="station"]["station"~"subway|light_rail|monorail"]{b};
  nwr["public_transport"="station"]["subway"="yes"]{b};
  nwr["railway"="station"]["subway"="yes"]{b};
  nwr["amenity"="school"]{b};
  nwr["leisure"="park"]{b};
);
out center tags;"""
    r = requests.post("https://overpass-api.de/api/interpreter", data={"data": q}, headers=UA, timeout=300)
    r.raise_for_status()
    OSM_FILE.parent.mkdir(parents=True, exist_ok=True)
    OSM_FILE.write_text(r.text, encoding="utf-8")
    return r.json()


def osm_points(data):
    pts = {"metro": [], "school": [], "park": []}
    seen = set()
    for el in data["elements"]:
        t = el.get("tags", {})
        lat, lon = (el["lat"], el["lon"]) if "lat" in el else (el["center"]["lat"], el["center"]["lon"])
        if t.get("amenity") == "school":
            pts["school"].append((lat, lon))
        elif t.get("leisure") == "park":
            pts["park"].append((lat, lon))
        elif t.get("railway") == "station" and t.get("name") in METRO_OPEN \
                and ("network" in t or "wikidata" in t) and t["name"] not in seen:
            seen.add(t["name"])      # OSM có cả ga quy hoạch trùng tên; chỉ giữ ga đã/sắp vận hành
            pts["metro"].append((lat, lon))
    return {k: np.array(v) for k, v in pts.items()}


# ------------------------------------------------------------------ Phường/Xã 2025
def ward_mapping():
    if not WARD_MAP.exists():
        WARD_MAP.parent.mkdir(parents=True, exist_ok=True)
        WARD_MAP.write_bytes(requests.get(WARD_MAP_URL, headers=UA, timeout=60).content)
    m = pd.read_csv(WARD_MAP)
    m["k"] = list(zip(m["xa_cu"].map(strip_prefix), m["huyen_cu"].map(strip_prefix)))
    cand = m.groupby("k")["xa_moi"].agg(lambda s: list(dict.fromkeys(s)))   # giữ thứ tự, bỏ lặp
    return cand.to_dict(), sorted(m["xa_moi"].unique())


def osm_ward(hit, allowed):
    """Tìm tên phường/xã 2025 trong địa chỉ OSM trả về (OSM đã cập nhật địa giới mới)."""
    if not hit:
        return None
    addr = hit.get("address", {})
    names = {strip_prefix(v) for k, v in addr.items() if k in
             {"suburb", "quarter", "city_district", "village", "town", "municipality", "neighbourhood"}}
    for a in allowed:
        if strip_prefix(a) in names:
            return a
    return None


def main():
    _, _, _, _, df = load_tn8203()          # mọi tin sau lọc (chưa bỏ trùng) để khóa Mã tin đủ
    cand, all_new = ward_mapping()
    geo = Geocoder()

    # 1) Tâm quận/huyện để kiểm tra kết quả geocode
    centre = {}
    for d in df["Quận/Huyện"].dropna().unique():
        hit = geo(f"{d}, Hà Nội")
        centre[d] = (float(hit["lat"]), float(hit["lon"])) if hit else None

    def ok(hit, d):
        if not hit or not centre.get(d):
            return bool(hit)
        return haversine(float(hit["lat"]), float(hit["lon"]), *centre[d]) <= MAX_FROM_DISTRICT_KM

    # 2) Geocode theo (dự án, phường, quận): dự án → phường → quận
    keys = df[["Dự án", "Phường/Xã", "Quận/Huyện"]].drop_duplicates()
    print(f"{len(keys)} bộ (dự án, phường, quận); cache có {len(geo.cache)} truy vấn", flush=True)
    rows = []
    try:
        for p, w, d in keys.itertuples(index=False):
            hit, level = None, None
            tries = []
            if pd.notna(p):
                tries += [(f"{p}, {d}, Hà Nội", "dự án"), (f"{p}, Hà Nội", "dự án")]
            if pd.notna(w):
                tries.append((f"{w}, {d}, Hà Nội", "phường"))
            tries.append((f"{d}, Hà Nội", "quận"))
            for q, lv in tries:
                h = geo(q)
                if ok(h, d):
                    hit, level = h, lv
                    break
            # Phường/Xã 2025
            k = (strip_prefix(w), strip_prefix(d)) if pd.notna(w) else None
            k = (ALIAS.get(k, k[0]), k[1]) if k else None
            c = cand.get(k, [])
            if len(c) == 1:
                ward, src = c[0], "bảng ánh xạ"
            else:
                ward = osm_ward(hit, c or all_new)
                src = "OSM" if ward else None
                if not ward and c:
                    ward, src = c[0], "bảng ánh xạ (phần đầu, tách nhiều xã)"
            rows.append({"Dự án": p, "Phường/Xã": w, "Quận/Huyện": d,
                         "lat": float(hit["lat"]) if hit else np.nan, "lon": float(hit["lon"]) if hit else np.nan,
                         "Mức geocode": level, "Phường/Xã 2025": ward, "Nguồn phường 2025": src})
    finally:
        geo.save()
    loc = pd.DataFrame(rows)

    # 3) Đặc trưng không gian
    pts = osm_points(overpass())
    print({k: len(v) for k, v in pts.items()}, "điểm OSM")
    lat, lon = loc["lat"].to_numpy(), loc["lon"].to_numpy()

    def nearest(P):
        return haversine(lat[:, None], lon[:, None], P[None, :, 0], P[None, :, 1]).min(1)

    loc[GEO[0]] = haversine(lat, lon, *HO_GUOM)
    loc[GEO[1]] = nearest(pts["metro"])
    loc[GEO[2]] = nearest(pts["park"])
    loc[GEO[3]] = (haversine(lat[:, None], lon[:, None], pts["school"][None, :, 0],
                             pts["school"][None, :, 1]) <= 1.0).sum(1).astype(float)
    loc.loc[loc["lat"].isna(), GEO[3]] = np.nan

    out = df[["Mã tin", "Dự án", "Phường/Xã", "Quận/Huyện"]].merge(
        loc, on=["Dự án", "Phường/Xã", "Quận/Huyện"], how="left")
    ENRICHED.parent.mkdir(parents=True, exist_ok=True)
    out.drop(columns=["Dự án", "Phường/Xã", "Quận/Huyện"]).to_csv(ENRICHED, index=False)

    summary = {"n_listings": int(len(out)), "n_locations": int(len(loc)),
               "geocode_level": out["Mức geocode"].value_counts(dropna=False).to_dict(),
               "ward2025_source": out["Nguồn phường 2025"].value_counts(dropna=False).to_dict(),
               "n_ward2025": int(out["Phường/Xã 2025"].nunique()),
               "osm_points": {k: int(len(v)) for k, v in pts.items()},
               "geo_feature_median": {c: float(out[c].median()) for c in GEO}}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "d2_enrich.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1,
                                                                default=str), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
