from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

from config import BASE_URL, HEADER_DIR, META_DIR, N_WORKERS, ensure_dirs
from noaa_io import fetch_header, list_total_rw_files, parse_meta

GENUS_BY_CODE = {
    "PI": "Pinus", "PC": "Picea", "PS": "Pseudotsuga", "QU": "Quercus",
    "AB": "Abies", "JU": "Juniperus", "TS": "Tsuga", "LA": "Larix",
}


def to_float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def genus_of(species_name, species_code):
    name = (species_name or "").strip()
    if name:
        return name.split()[0].capitalize()
    return GENUS_BY_CODE.get((species_code or "").upper()[:2], "Unknown")


def get_file_list():
    path = META_DIR / "file_list.csv"
    if path.exists():
        files = pd.read_csv(path)["file"].tolist()
        print(f"使用已有文件清单：{len(files)} 个")
        return files
    print("正在读取 NOAA 目录……")
    files = list_total_rw_files(BASE_URL)
    if not files:
        raise RuntimeError("目录中未找到 *-rwl-noaa.txt 文件，请检查 BASE_URL 和网络")
    pd.DataFrame({"file": files}).to_csv(path, index=False)
    print(f"找到 {len(files)} 个总年轮宽度文件")
    return files


def download_headers(files):
    todo = [f for f in files if not (HEADER_DIR / f"{f}.hdr").exists()]
    print(f"需要下载文件头 {len(todo)} 个，已缓存 {len(files) - len(todo)} 个")

    def job(fname):
        text = fetch_header(BASE_URL + fname)
        (HEADER_DIR / f"{fname}.hdr").write_text(text, encoding="utf-8")

    failed = []
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futures = {ex.submit(job, f): f for f in todo}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="文件头"):
            try:
                fut.result()
            except Exception as e:
                failed.append((futures[fut], str(e)))
    return failed


def build_meta(files):
    rows = []
    for f in files:
        p = HEADER_DIR / f"{f}.hdr"
        if not p.exists():
            continue
        m = parse_meta(p.read_text(encoding="utf-8", errors="replace"))
        lat = (to_float(m.get("Northernmost_Latitude")) + to_float(m.get("Southernmost_Latitude"))) / 2
        lon = (to_float(m.get("Easternmost_Longitude")) + to_float(m.get("Westernmost_Longitude"))) / 2
        rows.append({
            "file": f,
            "site": f.split("-")[0].lower(),
            "site_name": m.get("Site_Name", ""),
            "location": m.get("Location", ""),
            "lat": lat,
            "lon": lon,
            "elev_m": to_float(m.get("Elevation_m")),
            "first_year": to_float(m.get("First_Year")),
            "last_year": to_float(m.get("Last_Year")),
            "species_code": m.get("Tree_Species_Code", ""),
            "species_name": m.get("Species_Name", ""),
            "genus": genus_of(m.get("Species_Name"), m.get("Tree_Species_Code")),
            "parameter": m.get("Parameter_Keywords", ""),
        })
    return pd.DataFrame(rows)


def main():
    ensure_dirs()
    files = get_file_list()
    failed = download_headers(files)
    meta = build_meta(files)
    meta.to_csv(META_DIR / "site_meta.csv", index=False, encoding="utf-8-sig")

    if failed:
        pd.DataFrame(failed, columns=["file", "error"]).to_csv(
            META_DIR / "header_failures.csv", index=False)
        print(f"有 {len(failed)} 个文件头下载失败，重新运行本脚本会自动补下")
    print(f"已解析 {len(meta)} 个站点的元数据")
    print(f"缺少坐标：{int(meta['lat'].isna().sum())} 个；缺少树种：{int((meta['genus'] == 'Unknown').sum())} 个")
    print("结果已写入 data/meta/site_meta.csv")


if __name__ == "__main__":
    main()
