import numpy as np
import pandas as pd

from config import HEADER_DIR, META_DIR, REPORT_DIR, TIDY_DIR
from config_v2 import FOCUS_SPECIES, MAX_ZERO_RUN
from noaa_io_v3 import parse_meta

BAD_PREFIXES = ("解析失败", "数据段重复", "处理失败", "没有任何数据", "文件缺失")


def to_int(x):
    try:
        return int(float(x))
    except (TypeError, ValueError):
        return None


def header_years(files):
    rows = []
    for f in files:
        p = HEADER_DIR / f"{f}.hdr"
        if not p.exists():
            continue
        m = parse_meta(p.read_text(encoding="utf-8", errors="replace"))
        rows.append({
            "file": f,
            "h_first": to_int(m.get("First_Year") or m.get("Earliest_Year")),
            "h_last": to_int(m.get("Last_Year") or m.get("Most_Recent_Year")),
        })
    return pd.DataFrame(rows)


def longest_run(mask):
    # 返回最长连续 True 的长度及其起止位置
    best, best_start, cur, start = 0, -1, 0, 0
    for i, v in enumerate(mask):
        if v:
            if cur == 0:
                start = i
            cur += 1
            if cur > best:
                best, best_start = cur, start
        else:
            cur = 0
    return best, best_start


def zero_patterns(data, sites):
    sub = data[data["site"].isin(sites)].sort_values(["site", "series", "year"])
    rows = []
    for (site, series), g in sub.groupby(["site", "series"], sort=False):
        w = g["width"].to_numpy()
        z = w == 0
        run, start = longest_run(z)
        rows.append({
            "site": site,
            "series": series,
            "n": len(w),
            "n_zero": int(z.sum()),
            "zero_first": bool(z[0]),
            "zero_last": bool(z[-1]),
            "max_run": run,
            "run_at_edge": bool(run > 0 and (start == 0 or start + run == len(w))),
        })
    per_series = pd.DataFrame(rows)

    by_year = (sub.assign(is_zero=sub["width"] == 0)
                  .groupby("year")
                  .agg(n_zero=("is_zero", "sum"), n_series=("is_zero", "size")))
    by_year["pct"] = (100 * by_year["n_zero"] / by_year["n_series"]).round(1)
    top_years = by_year[by_year["n_series"] >= 30].sort_values("n_zero", ascending=False).head(10)
    return sub, per_series, top_years


def main():
    sel = pd.read_csv(META_DIR / "selected_sites.csv")
    flags = pd.read_csv(REPORT_DIR / "step3_flags.csv")
    summary = pd.read_csv(TIDY_DIR / "series_summary.csv")
    data = pd.read_parquet(TIDY_DIR / "rw_long.parquet")
    lines = []

    bad = flags[flags["issue"].str.startswith(BAD_PREFIXES)]
    bad = bad.merge(sel[["site", "region", "species_code"]], on="site", how="left")
    lines.append(f"一、未能使用的站点 {len(bad)} 个")
    lines.append(bad.to_string(index=False) if len(bad) else "  无")

    span = (summary.groupby("site")
                   .agg(d_first=("first", "min"), d_last=("last", "max"))
                   .reset_index())
    hy = header_years(sel["file"]).merge(sel[["file", "site", "species_code"]], on="file")
    cmp_ = hy.merge(span, on="site").dropna(subset=["h_first", "h_last"])
    cmp_["diff_first"] = cmp_["d_first"] - cmp_["h_first"].astype(int)
    cmp_["diff_last"] = cmp_["d_last"] - cmp_["h_last"].astype(int)
    mism = cmp_[(cmp_["diff_first"] != 0) | (cmp_["diff_last"] != 0)]
    lines.append("")
    lines.append(f"二、文件头起止年份与数据不符的站点 {len(mism)} 个（数据年份减文件头年份）")
    lines.append("起始年份之差的分布：")
    lines.append(mism["diff_first"].value_counts().head(10).to_string())
    lines.append("结束年份之差的分布：")
    lines.append(mism["diff_last"].value_counts().head(10).to_string())
    small = mism[(mism["diff_first"].abs() <= 1) & (mism["diff_last"].abs() <= 1)]
    lines.append(f"两端都只差 1 年以内的：{len(small)} 个")

    for region, sp in FOCUS_SPECIES.items():
        sites = sel[(sel["region"] == region) & (sel["species_code"] == sp)]["site"]
        sub, per_series, top_years = zero_patterns(data, set(sites))
        total = len(sub)
        nz = int((sub["width"] == 0).sum())
        lines.append("")
        lines.append(f"三、{region} {sp}：零宽度年轮 {nz} 个，占全部年轮 {100 * nz / max(total, 1):.2f}%；"
                     f"含零的序列 {int((per_series['n_zero'] > 0).sum())} 条（共 {len(per_series)} 条）")
        lines.append(f"序列第一年为 0 的 {int(per_series['zero_first'].sum())} 条，"
                     f"最后一年为 0 的 {int(per_series['zero_last'].sum())} 条")
        runs = per_series.loc[per_series["n_zero"] > 0, "max_run"]
        bins = pd.cut(runs, bins=[0, 1, 2, 4, np.inf], labels=["1", "2", "3-4", ">=5"])
        lines.append("含零序列中，最长连续零的长度分布：")
        lines.append(bins.value_counts().sort_index().to_string())

        limit = MAX_ZERO_RUN[region]
        drop = per_series[per_series["max_run"] > limit]
        zeros_in_drop = int(drop["n_zero"].sum())
        lines.append(f"按现有规则（最长连续零超过 {limit} 个即整条剔除）：剔除 {len(drop)} 条序列，"
                     f"其中最长连续零位于序列首尾的 {int(drop['run_at_edge'].sum())} 条；"
                     f"这些序列含零 {zeros_in_drop} 个，占全部零的 {100 * zeros_in_drop / max(nz, 1):.1f}%")
        kept = per_series[per_series["max_run"] <= limit]
        kept_ids = set(zip(kept["site"], kept["series"]))
        mask = [k in kept_ids for k in zip(sub["site"], sub["series"])]
        kept_rings = sub[mask]
        kz = int((kept_rings["width"] == 0).sum())
        lines.append(f"剔除后保留 {len(kept)} 条序列，零宽度占保留年轮的 {100 * kz / max(len(kept_rings), 1):.2f}%")
        lines.append("零宽度最多的 10 个年份（该年至少 30 条序列）：")
        lines.append(top_years.to_string())

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "step3b_diagnose_v2.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step3b_diagnose_v2.txt")


if __name__ == "__main__":
    main()
