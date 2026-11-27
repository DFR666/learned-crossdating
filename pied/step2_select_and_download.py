from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

from config import (BASE_URL, META_DIR, MIN_SITES_PER_REGION, N_WORKERS, RAW_DIR,
                    REGION_GENUS, REGIONS, ensure_dirs)
from noaa_io import http_get


def assign_region(lat, lon):
    for name, box in REGIONS.items():
        if box["lon"][0] <= lon <= box["lon"][1] and box["lat"][0] <= lat <= box["lat"][1]:
            return name
    return None


def download(fname):
    target = RAW_DIR / fname
    if target.exists() and target.stat().st_size > 0:
        return
    r = http_get(BASE_URL + fname)
    tmp = target.with_name(target.name + ".part")
    tmp.write_bytes(r.content)
    tmp.replace(target)


def select_sites(meta):
    meta = meta.dropna(subset=["lat", "lon"]).copy()
    meta["region"] = [assign_region(a, o) for a, o in zip(meta["lat"], meta["lon"])]
    meta = meta[meta["region"].notna()]

    chosen = []
    for region in REGIONS:
        sub = meta[meta["region"] == region]
        counts = sub["genus"].value_counts()
        print(f"\n[{region}] 区域内站点 {len(sub)} 个，按属统计（前 10）：")
        print(counts.head(10).to_string())
        genus = REGION_GENUS.get(region) or (counts.index[0] if len(counts) else None)
        picked = sub[sub["genus"] == genus]
        print(f"[{region}] 选用属：{genus}，站点 {len(picked)} 个，其中各树种：")
        print(picked["species_code"].value_counts().head(8).to_string())
        if len(picked) < MIN_SITES_PER_REGION:
            print(f"[{region}] 注意：站点数少于 {MIN_SITES_PER_REGION}")
        chosen.append(picked)
    return pd.concat(chosen, ignore_index=True)


def main():
    ensure_dirs()
    meta = pd.read_csv(META_DIR / "site_meta.csv")
    sel = select_sites(meta)
    sel.to_csv(META_DIR / "selected_sites.csv", index=False, encoding="utf-8-sig")
    print(f"\n共选中 {len(sel)} 个站点，开始下载完整文件……")

    failed = []
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futures = {ex.submit(download, f): f for f in sel["file"]}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="下载"):
            try:
                fut.result()
            except Exception as e:
                failed.append((futures[fut], str(e)))

    if failed:
        pd.DataFrame(failed, columns=["file", "error"]).to_csv(
            META_DIR / "download_failures.csv", index=False)
        print(f"有 {len(failed)} 个文件下载失败，重新运行本脚本会自动补下")
    else:
        print("全部下载完成")


if __name__ == "__main__":
    main()
