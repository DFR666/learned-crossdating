import numpy as np
import pandas as pd

from config_v3 import (EVAL_YEARS, GRID_DEG, MIN_SERIES_PER_YEAR, MIN_SITES_PER_YEAR, N_FOLDS,
                       QC_MAX_LAG, QC_MIN_GAIN, QC_MIN_NEIGHBORS, QC_MIN_OVERLAP, QC_RADIUS_KM,
                       QUERY_LENGTHS, REPORT_DIR, SPLIT_SEED, TIDY_DIR, ensure_dirs)


def replace_zeros(w):
    # 缺轮记为 0，取对数前替换成该序列最小正宽度的一半
    w = np.asarray(w, dtype=float)
    pos = w[w > 0]
    fill = 0.5 * pos.min() if pos.size else 0.01
    return np.where(w > 0, w, fill)


def bp_index(w):
    # Baillie-Pilcher：每年宽度除以以它为中心的 5 年滑动平均，乘 100 后取对数，首尾各 2 年无值
    s = pd.Series(np.asarray(w, dtype=float))
    ma = s.rolling(5, center=True, min_periods=5).mean()
    return np.log(100.0 * s / ma).to_numpy()


def lag_corr(x, y, lag):
    # x[t] 与 y[t+lag] 的相关，x、y 位于同一年份网格
    n = len(x)
    if lag >= 0:
        a, b = x[:n - lag], y[lag:]
    else:
        a, b = x[-lag:], y[:n + lag]
    m = ~(np.isnan(a) | np.isnan(b))
    if m.sum() < QC_MIN_OVERLAP:
        return np.nan
    a, b = a[m], b[m]
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def judge(x, y):
    prof = {lag: lag_corr(x, y, lag) for lag in range(-QC_MAX_LAG, QC_MAX_LAG + 1)}
    r0 = prof[0]
    valid = {k: v for k, v in prof.items() if not np.isnan(v)}
    if np.isnan(r0) or not valid:
        return r0, 0, 0.0, "unchecked"
    best = max(valid, key=valid.get)
    gain = valid[best] - r0
    status = "shifted" if best != 0 and gain >= QC_MIN_GAIN else "ok"
    return r0, best, gain, status


def nan_mean(mat, min_count, axis):
    cnt = np.sum(~np.isnan(mat), axis=axis)
    tot = np.nansum(mat, axis=axis)
    return np.where(cnt >= min_count, tot / np.maximum(cnt, 1), np.nan)


def series_qc(data):
    rows = []
    for site, g in data.groupby("site", sort=False):
        mat = g.pivot(index="year", columns="series", values="bp")
        mat = mat.reindex(range(int(mat.index.min()), int(mat.index.max()) + 1))
        vals = mat.to_numpy()
        cnt = np.sum(~np.isnan(vals), axis=1)
        tot = np.nansum(vals, axis=1)
        for j, name in enumerate(mat.columns):
            x = vals[:, j]
            have = ~np.isnan(x)
            others = cnt - have
            loo = np.where(others >= 2,
                           (tot - np.where(have, x, 0.0)) / np.maximum(others, 1), np.nan)
            r0, best, gain, status = judge(x, loo)
            rows.append({"site": site, "series": name, "r0": r0,
                         "best_lag": best, "gain": gain, "status": status})
    return pd.DataFrame(rows)


def site_chronologies(data):
    chron = data.groupby(["site", "year"])["bp"].agg(["mean", "count"]).reset_index()
    chron = chron[chron["count"] >= 3]
    mat = chron.pivot(index="site", columns="year", values="mean")
    return mat.reindex(columns=range(int(mat.columns.min()), int(mat.columns.max()) + 1))


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(lon2 - lon1)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def site_qc(sites, chron):
    rows = []
    for region, sr in sites.groupby("region"):
        sr = sr[sr["site"].isin(chron.index)]
        names = sr["site"].to_numpy()
        lat, lon = sr["lat"].to_numpy(), sr["lon"].to_numpy()
        mat = chron.loc[names].to_numpy()
        for i, site in enumerate(names):
            d = haversine_km(lat[i], lon[i], lat, lon)
            d[i] = np.inf
            near = np.where(d <= QC_RADIUS_KM)[0]
            if len(near) < QC_MIN_NEIGHBORS:
                near = np.argsort(d)[:QC_MIN_NEIGHBORS]
            ref = nan_mean(mat[near], 2, axis=0)
            r0, best, gain, status = judge(mat[i], ref)
            rows.append({"region": region, "site": site, "n_neighbors": len(near), "r0": r0,
                         "best_lag": best, "gain": gain, "status": status})
    return pd.DataFrame(rows)


def assign_folds(sites):
    out = []
    for region, sr in sites.groupby("region"):
        cells = sr.groupby("cell")["site"].count()
        # 先随机打乱再按站点数从大到小，逐个放进当前站点最少的折
        order = cells.sample(frac=1, random_state=SPLIT_SEED).sort_values(
            ascending=False, kind="stable")
        load = [0] * N_FOLDS
        fold_of = {}
        for cell, n in order.items():
            k = int(np.argmin(load))
            fold_of[cell] = k
            load[k] += int(n)
        out.append(sr.assign(fold=sr["cell"].map(fold_of)))
    return pd.concat(out, ignore_index=True)


def main():
    ensure_dirs()
    data = pd.read_parquet(TIDY_DIR / "focus_long.parquet")
    meta = pd.read_csv(TIDY_DIR / "focus_series.csv")
    data = data.sort_values(["site", "series", "year"]).reset_index(drop=True)
    data["is_zero"] = data["width"] == 0

    keys = ["site", "series"]
    data["width_filled"] = data.groupby(keys, sort=False)["width"].transform(replace_zeros)
    data["bp"] = data.groupby(keys, sort=False)["width_filled"].transform(bp_index)
    lines = []

    sq = series_qc(data)
    sq = sq.merge(meta[["site", "series", "region"]], on=keys, how="left")
    sq.to_csv(TIDY_DIR / "series_qc.csv", index=False)
    lines.append("一、序列级检查（与本站点其余序列的均值比对，滞后 ±%d 年）" % QC_MAX_LAG)
    for region, g in sq.groupby("region"):
        vc = g["status"].value_counts()
        lines.append(f"{region}：检查 {len(g)} 条，正常 {vc.get('ok', 0)}，"
                     f"错位剔除 {vc.get('shifted', 0)}，重叠不足未检查 {vc.get('unchecked', 0)}")
        lags = g.loc[g["status"] == "shifted", "best_lag"].value_counts().sort_index()
        if len(lags):
            lines.append("  错位序列的最佳滞后分布：" +
                         "，".join(f"{k:+d} 年 {v} 条" for k, v in lags.items()))
        r0 = g.loc[g["status"] == "ok", "r0"]
        lines.append(f"  正常序列 r0 中位数 {r0.median():.2f}，10% 分位 {r0.quantile(0.1):.2f}")

    bad_series = sq.loc[sq["status"] == "shifted", keys]
    data = data.merge(bad_series.assign(_bad=1), on=keys, how="left")
    data = data[data["_bad"].isna()].drop(columns="_bad")

    sites = meta.drop_duplicates("site")[["site", "region", "lat", "lon"]].reset_index(drop=True)
    chron = site_chronologies(data)
    stq = site_qc(sites, chron)
    stq.to_csv(TIDY_DIR / "site_qc.csv", index=False)
    lines.append("")
    lines.append(f"二、站点级检查（与 {QC_RADIUS_KM} km 内邻近站点的年表比对，"
                 f"邻居不足 {QC_MIN_NEIGHBORS} 个时取最近的 {QC_MIN_NEIGHBORS} 个）")
    for region, g in stq.groupby("region"):
        vc = g["status"].value_counts()
        lines.append(f"{region}：检查 {len(g)} 个，正常 {vc.get('ok', 0)}，"
                     f"错位剔除 {vc.get('shifted', 0)}，未检查 {vc.get('unchecked', 0)}")
        r0 = g.loc[g["status"] == "ok", "r0"]
        lines.append(f"  正常站点 r0 中位数 {r0.median():.2f}，10% 分位 {r0.quantile(0.1):.2f}，"
                     f"r0 < 0.2 的 {int((r0 < 0.2).sum())} 个（保留）")
        bad = g[g["status"] != "ok"]
        if len(bad):
            lines.append(bad[["site", "n_neighbors", "r0", "best_lag", "gain", "status"]]
                         .round(3).to_string(index=False))

    drop_sites = set(stq.loc[stq["status"] == "shifted", "site"])
    no_chron = set(sites["site"]) - set(chron.index)
    sites = sites[~sites["site"].isin(drop_sites | no_chron)].copy()
    data = data[data["site"].isin(sites["site"])]
    if no_chron:
        lines.append(f"不足 3 条序列、无法建站点年表而剔除的站点：{len(no_chron)} 个")

    sites["cell"] = (np.floor(sites["lat"] / GRID_DEG).astype(int).astype(str) + "_" +
                     np.floor(sites["lon"] / GRID_DEG).astype(int).astype(str))
    sites = assign_folds(sites)
    sites.to_csv(TIDY_DIR / "site_folds.csv", index=False)
    data = data.merge(sites[["site", "fold"]], on="site", how="inner")
    data[["site", "series", "year", "width", "is_zero", "bp", "region", "fold"]].to_parquet(
        TIDY_DIR / "bp_long.parquet", index=False)

    y0, y1 = EVAL_YEARS
    longest = max(QUERY_LENGTHS)
    lines.append("")
    lines.append(f"三、5 折划分与每折测试参考年表的覆盖（评估年份 {y0}–{y1}，"
                 f"要求每年 ≥{MIN_SERIES_PER_YEAR} 条序列且 ≥{MIN_SITES_PER_YEAR} 个站点）")
    in_eval = data[(data["year"] >= y0) & (data["year"] <= y1) & data["bp"].notna()]
    span = (data.groupby(keys)["year"].agg(["min", "max"]).reset_index()
                .merge(sites[["site", "fold"]], on="site"))
    span["eval_len"] = (np.minimum(span["max"], y1) - np.maximum(span["min"], y0) + 1).clip(lower=0)
    for region in sorted(sites["region"].unique()):
        lines.append(f"{region}：")
        for k in range(N_FOLDS):
            test_sites = sites[(sites["region"] == region) & (sites["fold"] == k)]
            ref = in_eval[(in_eval["region"] == region) & (in_eval["fold"] != k)]
            rep = ref.groupby("year").agg(n_series=("series", "size"), n_sites=("site", "nunique"))
            rep = rep.reindex(range(y0, y1 + 1), fill_value=0)
            short = int(((rep["n_series"] < MIN_SERIES_PER_YEAR) |
                         (rep["n_sites"] < MIN_SITES_PER_YEAR)).sum())
            n_q = int(((span["site"].isin(test_sites["site"])) &
                       (span["eval_len"] >= longest)).sum())
            lines.append(f"  第 {k} 折：测试网格 {test_sites['cell'].nunique()} 个、站点 {len(test_sites)} 个；"
                         f"参考年表每年最少 {rep['n_series'].min()} 条序列、{rep['n_sites'].min()} 个站点，"
                         f"不达标年份 {short} 个；评估年份内长度 ≥{longest} 年的测试序列 {n_q} 条")

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "step5_qc.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step5_qc.txt")


if __name__ == "__main__":
    main()
