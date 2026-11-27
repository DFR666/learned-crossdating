import math

import numpy as np
import pandas as pd

from config_v2 import (BIN_WIDTH, CV_KEEP_FRACTION, FOCUS_SPECIES, GRID_DEG, MAX_ZERO_RUN,
                       META_DIR, MIN_SERIES_PER_YEAR, MIN_SITES_PER_YEAR, QUERY_LENGTHS,
                       REPORT_DIR, TIDY_DIR, WINDOW_TARGET, ensure_dirs)


def max_zero_run(w):
    best = cur = 0
    for v in w:
        cur = cur + 1 if v == 0 else 0
        best = max(best, cur)
    return best


def longest_span(rep, min_series, min_sites):
    ok = (rep["n_series"] >= min_series) & (rep["n_sites"] >= min_sites)
    best = (None, None, 0)
    start = None
    for year, flag in zip(rep.index, ok):
        if flag:
            if start is None:
                start = year
            if year - start + 1 > best[2]:
                best = (start, year, year - start + 1)
        else:
            start = None
    return best


def fmt_span(span):
    start, end, length = span
    if not length:
        return "无满足条件的年份"
    return f"{start}–{end}（{length} 年）"


def bin_coverage(series_df, span_start, span_end, length):
    # 每个 50 年段里，能截出一段长 length、且整段落在可用跨度内的序列有多少
    rows = []
    last_start = span_end - length + 1
    for b0 in range(span_start, last_start + 1, BIN_WIDTH):
        b1 = min(b0 + BIN_WIDTH - 1, last_start)
        lo = np.maximum(series_df["first"].to_numpy(), b0)
        hi = np.minimum(series_df["last"].to_numpy() - length + 1, b1)
        ok = lo <= hi
        rows.append({"start_years": f"{b0}-{b1}",
                     "n_series": int(ok.sum()),
                     "n_sites": int(series_df.loc[ok, "site"].nunique())})
    return pd.DataFrame(rows)


def main():
    ensure_dirs()
    sel = pd.read_csv(META_DIR / "selected_sites.csv")
    data = pd.read_parquet(TIDY_DIR / "rw_long.parquet")

    # 站点名单以整理后的数据为准，被跳过或解析失败的站点不会出现
    site_info = sel[["site", "region", "species_code", "lat", "lon"]]
    data = data.merge(site_info, on="site", how="inner")
    focus = pd.concat([data[(data["region"] == r) & (data["species_code"] == sp)]
                       for r, sp in FOCUS_SPECIES.items()], ignore_index=True)
    focus = focus.sort_values(["site", "series", "year"]).reset_index(drop=True)

    stats = (focus.groupby(["region", "site", "series"], sort=False)
                  .agg(first=("year", "min"), last=("year", "max"), n=("width", "size"),
                       n_zero=("width", lambda w: int((w == 0).sum())),
                       max_run=("width", max_zero_run))
                  .reset_index())
    stats["keep"] = stats["max_run"] <= stats["region"].map(MAX_ZERO_RUN)

    lines = ["一、主树种与清洗"]
    for region, sp in FOCUS_SPECIES.items():
        s = stats[stats["region"] == region]
        kept = s[s["keep"]]
        lines.append(f"{region} {sp}：站点 {s['site'].nunique()} 个，序列 {len(s)} 条，"
                     f"剔除 {int((~s['keep']).sum())} 条，保留 {len(kept)} 条（站点 {kept['site'].nunique()} 个）")
        zero_rate = 100 * kept["n_zero"].sum() / max(kept["n"].sum(), 1)
        lines.append(f"  保留序列中零宽度占全部年轮 {zero_rate:.2f}%，长度不少于 120 年的序列 {int((kept['n'] >= 120).sum())} 条")

    keep_keys = stats.loc[stats["keep"], ["site", "series"]]
    focus = focus.merge(keep_keys, on=["site", "series"], how="inner")
    focus[["site", "series", "year", "width", "region"]].to_parquet(
        TIDY_DIR / "focus_long.parquet", index=False)
    series_df = stats[stats["keep"]].drop(columns=["keep"]).merge(
        site_info[["site", "lat", "lon"]], on="site", how="left")
    series_df.to_csv(TIDY_DIR / "focus_series.csv", index=False)

    min_s = MIN_SERIES_PER_YEAR
    min_t = MIN_SITES_PER_YEAR
    cons_s = math.ceil(MIN_SERIES_PER_YEAR / CV_KEEP_FRACTION)
    cons_t = math.ceil(MIN_SITES_PER_YEAR / CV_KEEP_FRACTION)

    lines.append("")
    lines.append(f"二、参考年表可用跨度（全部站点：≥{min_s} 条序列且 ≥{min_t} 个站点；"
                 f"按 5 折折算：≥{cons_s} 条且 ≥{cons_t} 个站点）")
    spans = {}
    rep_all = []
    for region in FOCUS_SPECIES:
        f = focus[focus["region"] == region]
        rep = f.groupby("year").agg(n_series=("series", "size"), n_sites=("site", "nunique"))
        rep = rep.reindex(range(int(rep.index.min()), int(rep.index.max()) + 1), fill_value=0)
        rep_all.append(rep.assign(region=region))
        full = longest_span(rep, min_s, min_t)
        cons = longest_span(rep, cons_s, cons_t)
        spans[region] = cons
        lines.append(f"{region}：全部站点 {fmt_span(full)}；按 5 折折算 {fmt_span(cons)}")
    pd.concat(rep_all).to_csv(REPORT_DIR / "replication_by_year.csv")

    s_min = min(v[2] for v in spans.values())
    suggested = min(WINDOW_TARGET, max(0, (s_min - 100) // BIN_WIDTH * BIN_WIDTH))
    lines.append(f"两区域中较短的可用跨度为 {s_min} 年；"
                 f"按“窗口比跨度至少短 100 年”建议窗口长度 {suggested} 年（目标 {WINDOW_TARGET} 年）")

    lines.append("")
    lines.append(f"三、按 50 年分段能截出 L={max(QUERY_LENGTHS)} 年片段的序列数（只统计可用跨度内）")
    for region in FOCUS_SPECIES:
        start, end, length = spans[region]
        if length < max(QUERY_LENGTHS):
            lines.append(f"{region}：可用跨度不足 {max(QUERY_LENGTHS)} 年")
            continue
        cov = bin_coverage(series_df[series_df["region"] == region], start, end, max(QUERY_LENGTHS))
        lines.append(f"{region}：")
        lines.append(cov.to_string(index=False))

    lines.append("")
    lines.append(f"四、{GRID_DEG:g}°×{GRID_DEG:g}° 网格")
    sites = series_df.drop_duplicates("site")
    for region in FOCUS_SPECIES:
        s = sites[sites["region"] == region]
        cells = (np.floor(s["lat"] / GRID_DEG).astype(int).astype(str) + "_" +
                 np.floor(s["lon"] / GRID_DEG).astype(int).astype(str))
        per_cell = cells.value_counts()
        lines.append(f"{region}：网格 {len(per_cell)} 个，每格站点数 最少 {per_cell.min()}、"
                     f"中位数 {int(per_cell.median())}、最多 {per_cell.max()}")

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "step4_inventory.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step4_inventory.txt")


if __name__ == "__main__":
    main()
