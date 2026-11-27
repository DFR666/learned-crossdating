import pandas as pd
from tqdm import tqdm

from config import META_DIR, RAW_DIR, REPORT_DIR, TIDY_DIR, ensure_dirs
from noaa_io_v3 import parse_template


def series_rows(site, df):
    rows = []
    for col in df.columns:
        s = df[col]
        valid = s.dropna()
        if valid.empty:
            continue
        first, last = int(valid.index.min()), int(valid.index.max())
        span = s[(s.index >= first) & (s.index <= last)]
        rows.append({
            "site": site,
            "series": col,
            "first": first,
            "last": last,
            "n_years": last - first + 1,
            "n_gap": int(span.isna().sum()),
            "n_zero": int((valid == 0).sum()),
            "n_negative": int((valid < 0).sum()),
        })
    return rows


def site_issues(df, info):
    issues = []
    meta = info["meta"]
    if info["dupes"]:
        issues.append("列名重复")
    if info["n_coerced"]:
        issues.append("存在非数字取值")

    var_names = [k for k in info["var_desc"] if k != info["year_col"]]
    if len(var_names) != df.shape[1]:
        issues.append("变量说明数与数据列数不一致")
    other_params = ("earlywood", "latewood", "density", "blue intensity", "basal area")
    if any(w in info["var_desc"][k].lower() for k in var_names for w in other_params):
        issues.append("含非总年轮宽度变量")

    has_data = df.notna().any(axis=1).to_numpy()
    if not has_data.any():
        issues.append("没有任何数据")
        return issues
    first, last = int(df.index[has_data].min()), int(df.index[has_data].max())
    # 旧版模板用 Earliest_Year / Most_Recent_Year
    hf_raw = meta.get("First_Year") or meta.get("Earliest_Year") or ""
    hl_raw = meta.get("Last_Year") or meta.get("Most_Recent_Year") or ""
    try:
        hf = int(float(hf_raw))
        hl = int(float(hl_raw))
        if (hf, hl) != (first, last):
            issues.append("文件头起止年份与数据不符")
    except ValueError:
        issues.append("文件头缺少起止年份")
    return issues


def main():
    ensure_dirs()
    sel = pd.read_csv(META_DIR / "selected_sites.csv")
    parts, srows, flagged = [], [], []
    n_fail = n_skip = 0

    for _, row in tqdm(sel.iterrows(), total=len(sel), desc="解析"):
        site = row["site"]
        path = RAW_DIR / row["file"]
        if not path.exists():
            flagged.append((site, "文件缺失"))
            n_fail += 1
            continue
        try:
            df, info = parse_template(path.read_text(encoding="utf-8", errors="replace"))
        except Exception as e:
            flagged.append((site, f"解析失败: {e}"))
            n_fail += 1
            continue

        # 数据段里出现多次表头或年份重复，说明文件拼接了多段数据，整站跳过
        if info["n_header_rows"] > 1 or info["n_dup_years"] > 0:
            flagged.append((site, "数据段重复或拼接（整站跳过）"))
            n_skip += 1
            continue
        if df.empty:
            flagged.append((site, "没有任何数据"))
            n_fail += 1
            continue

        try:
            if not info["sorted"]:
                df = df.sort_index()
                flagged.append((site, "年份未排序（已重新排序）"))
            full_years = pd.RangeIndex(int(df.index.min()), int(df.index.max()) + 1, name="year")
            if len(full_years) != len(df.index):
                df = df.reindex(full_years)
                flagged.append((site, "年份行不连续（缺的年份已补为缺测）"))
            for msg in site_issues(df, info):
                flagged.append((site, msg))
            srows.extend(series_rows(site, df))
            long = (df.reset_index()
                      .melt(id_vars="year", var_name="series", value_name="width")
                      .dropna(subset=["width"]))
            long.insert(0, "site", site)
            parts.append(long)
        except Exception as e:
            flagged.append((site, f"处理失败: {e}"))
            n_fail += 1

    data = pd.concat(parts, ignore_index=True)
    data["year"] = data["year"].astype("int32")
    data["width"] = data["width"].astype("float32")
    data.to_parquet(TIDY_DIR / "rw_long.parquet", index=False)

    summary = pd.DataFrame(srows)
    summary.to_csv(TIDY_DIR / "series_summary.csv", index=False)
    flags = pd.DataFrame(flagged, columns=["site", "issue"])
    flags.to_csv(REPORT_DIR / "step3_flags.csv", index=False, encoding="utf-8-sig")

    lines = []
    lines.append(f"选中站点 {len(sel)} 个，可用 {len(sel) - n_fail - n_skip} 个，"
                 f"跳过 {n_skip} 个，失败 {n_fail} 个")
    lines.append(f"序列 {len(summary)} 条，年轮 {len(data)} 个")
    lines.append("")
    lines.append("问题类型（按站点计数）：")
    if flags.empty:
        lines.append("  无")
    else:
        for issue, n in flags["issue"].str.split(":").str[0].value_counts().items():
            lines.append(f"  {issue}: {n}")

    lines.append("")
    lines.append(f"含零宽度的序列 {int((summary['n_zero'] > 0).sum())} 条，零宽度共 {int(summary['n_zero'].sum())} 个")
    lines.append(f"序列内部有缺测的 {int((summary['n_gap'] > 0).sum())} 条")
    lines.append(f"出现负值的序列 {int((summary['n_negative'] > 0).sum())} 条")

    info_cols = sel[["site", "region", "species_code"]]
    merged = summary.merge(info_cols, on="site", how="left")
    table = (merged.groupby(["region", "species_code"])
                   .agg(sites=("site", "nunique"),
                        series=("series", "size"),
                        median_len=("n_years", "median"),
                        len_ge120=("n_years", lambda x: int((x >= 120).sum())),
                        pct_with_zero=("n_zero", lambda x: round(100 * (x > 0).mean(), 1)))
                   .reset_index())
    table = table[table["sites"] >= 10].sort_values(["region", "sites"], ascending=[True, False])
    lines.append("")
    lines.append("各区域主要树种（站点数不少于 10）：")
    lines.append(table.to_string(index=False))

    text = "\n".join(lines)
    print("\n" + text)
    (REPORT_DIR / "step3_check.txt").write_text(text, encoding="utf-8")
    print("\n详细问题清单：reports/step3_flags.csv")


if __name__ == "__main__":
    main()
