import io
import re
import threading
import time

import pandas as pd
import requests

from config import HEADER_MAX_BYTES, HTTP_RETRIES, HTTP_TIMEOUT

# 只要总年轮宽度文件：两位州代码 + 3~4 位数字，不带 e/l/x 等后缀
TOTAL_RW_PATTERN = re.compile(r"^([a-z]{2}\d{3,4})-rwl-noaa\.txt$", re.IGNORECASE)
HREF_PATTERN = re.compile(r'href="([^"]+)"', re.IGNORECASE)

META_KEYS = {
    "Site_Name", "Location",
    "Northernmost_Latitude", "Southernmost_Latitude",
    "Easternmost_Longitude", "Westernmost_Longitude",
    "Elevation_m", "Elevation", "Collection_Name",
    "First_Year", "Last_Year", "Earliest_Year", "Most_Recent_Year",
    "Time_Unit", "Parameter_Keywords",
    "Species_Name", "Common_Name", "Tree_Species_Code",
}

_local = threading.local()


def _session():
    s = getattr(_local, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": "Mozilla/5.0 (tree-ring data download)"})
        _local.session = s
    return s


def http_get(url, stream=False):
    last_err = None
    for attempt in range(HTTP_RETRIES):
        try:
            r = _session().get(url, timeout=HTTP_TIMEOUT, stream=stream)
            if r.status_code == 200:
                return r
            last_err = f"HTTP {r.status_code}"
            r.close()
            if r.status_code == 404:
                break
        except requests.RequestException as e:
            last_err = repr(e)
        time.sleep(2 ** attempt)
    raise RuntimeError(f"下载失败: {url} ({last_err})")


def list_total_rw_files(base_url):
    r = http_get(base_url)
    names = set()
    for href in HREF_PATTERN.findall(r.text):
        name = href.rstrip("/").split("/")[-1]
        if TOTAL_RW_PATTERN.match(name):
            names.add(name.lower())
    return sorted(names)


def fetch_header(url, max_bytes=HEADER_MAX_BYTES):
    # 元数据都在 "# Variables" 之前，读到这里就断开，不下载整个文件
    r = http_get(url, stream=True)
    buf = bytearray()
    try:
        for chunk in r.iter_content(chunk_size=8192):
            if not chunk:
                continue
            buf.extend(chunk)
            if b"\n# Variables" in buf or len(buf) >= max_bytes:
                break
    finally:
        r.close()
    return buf.decode("utf-8", errors="replace")


def parse_meta(text):
    meta = {}
    for line in text.splitlines():
        if not line.startswith("#") or line.startswith("##"):
            continue
        body = line.lstrip("#").strip()
        key, sep, value = body.partition(":")
        key = key.strip()
        if sep and key in META_KEYS and key not in meta:
            meta[key] = value.strip()
    return meta


def parse_template(text):
    """解析 NOAA 模板文件。

    返回 (df, info)：df 以年份为索引、每列一条序列（单位 mm），年份保持文件中的原始顺序；
    info 含元数据、变量说明、重复列名、非数字取值个数、年份重复数、是否已排序、数据段表头出现次数。
    """
    meta = parse_meta(text)
    var_desc = {}
    missing = "NA"
    lines = text.splitlines()
    data_start = None
    for i, line in enumerate(lines):
        if line.startswith("##"):
            name, _, desc = line[2:].strip().partition("\t")
            var_desc[name.strip()] = desc.strip()
        elif line.startswith("#"):
            body = line.lstrip("#").strip()
            if body.startswith("Missing_Values:"):
                missing = body.split(":", 1)[1].strip() or "NA"
        elif line.strip():
            data_start = i
            break
    if data_start is None:
        raise ValueError("没有找到数据段")

    header_tokens = [t.strip() for t in lines[data_start].split("\t")]
    year_name = header_tokens[0]
    dupes = sorted({t for t in header_tokens if t and header_tokens.count(t) > 1})
    n_header_rows = sum(1 for l in lines[data_start:] if l.split("\t")[0].strip() == year_name)

    block = "\n".join(lines[data_start:])
    raw = pd.read_csv(io.StringIO(block), sep="\t", na_values=[missing, "NA"], dtype=str)
    year_col = raw.columns[0]
    keep = [c for c in raw.columns[1:] if not str(c).startswith("Unnamed")]

    years = pd.to_numeric(raw[year_col], errors="coerce")
    ok = years.notna().to_numpy()
    raw_vals = raw.loc[ok, keep]
    vals = raw_vals.apply(pd.to_numeric, errors="coerce")
    n_coerced = int((raw_vals.notna() & vals.isna()).to_numpy().sum())

    index = pd.Index(years[ok].astype(int).to_numpy(), name="year")
    names = [re.sub(r"_raw$", "", str(c)) for c in keep]
    df = pd.DataFrame(vals.to_numpy(dtype=float), index=index, columns=names)

    info = {
        "meta": meta,
        "var_desc": var_desc,
        "year_col": year_col,
        "dupes": dupes,
        "n_coerced": n_coerced,
        "n_dup_years": int(index.duplicated().sum()),
        "sorted": bool(index.is_monotonic_increasing),
        "n_header_rows": n_header_rows,
    }
    return df, info
