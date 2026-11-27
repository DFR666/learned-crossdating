import json

import numpy as np
import pandas as pd

from config_v4 import (MIN_SERIES_PER_YEAR, MIN_SITES_PER_YEAR, N_FOLDS, REF_RADIUS_KM,
                       REPORT_DIR, TIDY_DIR, ensure_dirs)
from step5_preprocess_qc import haversine_km
from step6_masters_queries import hollstein, replace_zeros


def site_tables(data, years):
    # 每个站点每年的 BP 均值、Hollstein 均值，以及该年有 BP 值的序列数
    g = (data.groupby(["site", "year"])
             .agg(bp=("bp", "mean"), ho=("ho", "mean"), n=("bp", "count"))
             .reset_index())
    bp = g.pivot(index="site", columns="year", values="bp").reindex(columns=years)
    ho = g.pivot(index="site", columns="year", values="ho").reindex(columns=years)
    n = g.pivot(index="site", columns="year", values="n").reindex(columns=years).fillna(0)
    return bp, ho, n


def local_master(dist, cand, bp, ho, n):
    order = np.argsort(dist, kind="stable")
    d = dist[order]
    names = cand[order]
    B = bp.loc[names].to_numpy()
    H = ho.loc[names].to_numpy()
    N = n.loc[names].to_numpy()
    has_b = ~np.isnan(B)
    has_h = ~np.isnan(H)
    cum_sites = np.cumsum(has_b, axis=0)
    cum_series = np.cumsum(np.where(has_b, N, 0), axis=0)
    ok = (cum_sites >= MIN_SITES_PER_YEAR) & (cum_series >= MIN_SERIES_PER_YEAR)

    # 每一年：半径内的站点全部用上；仍不够时按距离继续补，直到满足最低样本量
    n_in = int((d <= REF_RADIUS_KM).sum())
    first_ok = np.where(ok.any(axis=0), ok.argmax(axis=0), len(d) - 1)
    use = np.maximum(first_ok + 1, max(n_in, 1)) - 1
    cols = np.arange(B.shape[1])

    cum_b = np.cumsum(np.where(has_b, B, 0.0), axis=0)
    cum_h = np.cumsum(np.where(has_h, H, 0.0), axis=0)
    cum_hn = np.cumsum(has_h, axis=0)
    sites_used = cum_sites[use, cols]
    m_bp = np.where(sites_used > 0, cum_b[use, cols] / np.maximum(sites_used, 1), np.nan)
    m_ho = np.where(cum_hn[use, cols] > 0, cum_h[use, cols] / np.maximum(cum_hn[use, cols], 1), np.nan)
    return {
        "bp": m_bp, "ho": m_ho,
        "n_sites": sites_used, "n_series": cum_series[use, cols],
        "reach_km": d[use], "covered": ok.any(axis=0),
    }


def main():
    ensure_dirs()
    span = json.loads((TIDY_DIR / "eval_span.json").read_text(encoding="utf-8"))
    years = list(range(span["eval_start"], span["eval_end"] + 1))

    data = pd.read_parquet(TIDY_DIR / "bp_final.parquet")
    data = data.sort_values(["site", "series", "year"]).reset_index(drop=True)
    filled = data.groupby(["site", "series"], sort=False)["width"].transform(replace_zeros)
    data["ho"] = filled.groupby([data["site"], data["series"]], sort=False).transform(hollstein)
    sites = pd.read_csv(TIDY_DIR / "site_folds.csv")
    sites = sites[sites["site"].isin(data["site"].unique())].reset_index(drop=True)
    bp, ho, n = site_tables(data, years)

    out, summary = [], []
    for region, sr in sites.groupby("region"):
        sr = sr.reset_index(drop=True)
        for k in range(N_FOLDS):
            v = (k + 1) % N_FOLDS
            plans = (("test", sr[sr["fold"] == k], sr[sr["fold"] != k]),
                     ("val", sr[sr["fold"] == v], sr[~sr["fold"].isin([k, v])]))
            for split, targets, refs in plans:
                cand = refs["site"].to_numpy()
                for t in targets.itertuples(index=False):
                    dist = haversine_km(t.lat, t.lon, refs["lat"].to_numpy(), refs["lon"].to_numpy())
                    m = local_master(dist, cand, bp, ho, n)
                    out.append(pd.DataFrame({
                        "region": region, "fold": k, "split": split, "site": t.site, "year": years,
                        "bp": m["bp"], "ho": m["ho"], "n_sites": m["n_sites"],
                        "n_series": m["n_series"], "reach_km": m["reach_km"]}))
                    summary.append({
                        "region": region, "split": split, "site": t.site,
                        "within_radius": int((dist <= REF_RADIUS_KM).sum()),
                        "median_reach": float(np.median(m["reach_km"])),
                        "max_reach": float(np.max(m["reach_km"])),
                        "pct_years_extended": float(100 * np.mean(m["reach_km"] > REF_RADIUS_KM)),
                        "uncovered_years": int((~m["covered"]).sum()),
                    })

    masters = pd.concat(out, ignore_index=True)
    masters.to_parquet(TIDY_DIR / "local_masters.parquet", index=False)
    summ = pd.DataFrame(summary)
    summ.to_csv(TIDY_DIR / "local_master_summary.csv", index=False)

    lines = [f"局部参考年表：半径 {REF_RADIUS_KM} km 内的站点全部使用，"
             f"某年不足 {MIN_SERIES_PER_YEAR} 条序列或 {MIN_SITES_PER_YEAR} 个站点时按距离补充"]
    for (region, split), g in summ.groupby(["region", "split"]):
        lines.append(f"{region} {split}：查询站点 {len(g)} 个；半径内参考站点数 中位数 {int(g['within_radius'].median())}，"
                     f"半径内为 0 的 {int((g['within_radius'] == 0).sum())} 个；"
                     f"实际用到的最远距离 中位数 {g['median_reach'].median():.0f} km、最大 {g['max_reach'].max():.0f} km；"
                     f"需要往外补的年份平均占 {g['pct_years_extended'].mean():.1f}%；"
                     f"补到最后仍不达标的年份合计 {int(g['uncovered_years'].sum())} 个（应为 0）")

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "step6b_local_masters.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step6b_local_masters.txt")


if __name__ == "__main__":
    main()
