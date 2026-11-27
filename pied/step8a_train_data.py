import json

import numpy as np
import pandas as pd

from config_v4 import (BIN_WIDTH, N_FOLDS, QUERY_LENGTHS, REF_RADIUS_KM, REPORT_DIR,
                       SPLIT_SEED, TIDY_DIR, ensure_dirs)
from step5_preprocess_qc import haversine_km
from step6_masters_queries import candidate_segments, hollstein, replace_zeros
from step6b_local_masters import local_master, site_tables
from step7_classical_v2 import score_query

TRAIN_PER_BIN = 400
TRAIN_MAX_PER_SITE = 80
TRAIN_MAX_PER_SERIES = 8


def sample_balanced(cand, length, y0, y1, per_bin, max_site, max_series, rng):
    # 与第 6 步相同的分段轮流抽样，只是名额上限按训练集放宽
    lo = y0 + length - 1
    edges = list(range(lo, y1 + 1, BIN_WIDTH))
    bins = np.searchsorted(edges, cand["end_year"].to_numpy(), side="right") - 1
    site_arr = cand["site"].to_numpy()
    series_arr = cand["series"].to_numpy()
    pools = [rng.permutation(np.flatnonzero(bins == b)) for b in range(len(edges))]
    pos = [0] * len(edges)
    count = [0] * len(edges)
    used_site, used_series, picked = {}, {}, []
    progress = True
    while progress:
        progress = False
        for b in range(len(edges)):
            if count[b] >= per_bin:
                continue
            pool = pools[b]
            while pos[b] < len(pool):
                i = pool[pos[b]]
                pos[b] += 1
                site, key = site_arr[i], (site_arr[i], series_arr[i])
                if used_site.get(site, 0) >= max_site or used_series.get(key, 0) >= max_series:
                    continue
                picked.append(i)
                used_site[site] = used_site.get(site, 0) + 1
                used_series[key] = used_series.get(key, 0) + 1
                count[b] += 1
                progress = True
                break
    return cand.iloc[picked].reset_index(drop=True)


def label_check(queries, filled_lookup, bp, ho, years, context=80):
    # 检查标注年份本身是否可靠，与查询难度无关：
    # 取查询所在序列（已定年、零已填补）中以查询为中心的 context 年，
    # 与本站点年表（含该序列）在整个评估期内逐位比对，最佳位置必须就是标注位置
    y0, y1 = years[0], years[-1]
    ok = np.empty(len(queries))
    for j, row in enumerate(queries.itertuples(index=False)):
        yrs, wf = filled_lookup[(row.site, row.series)]
        lo_y, hi_y = max(int(yrs[0]), y0), min(int(yrs[-1]), y1)
        mid = (row.first_year + row.end_year) // 2
        start = max(lo_y, min(mid - context // 2, hi_y - context + 1))
        end = min(hi_y, start + context - 1)
        w = wf[(yrs >= start) & (yrs <= end)]
        sc = score_query(w, bp.loc[row.site].to_numpy(), ho.loc[row.site].to_numpy())["tBP"]
        sc = np.where(np.isnan(sc), -np.inf, sc)
        ok[j] = float(int(np.argmax(sc)) == start - y0)
    return ok


def main():
    ensure_dirs()
    span = json.loads((TIDY_DIR / "eval_span.json").read_text(encoding="utf-8"))
    y0, y1, window = span["eval_start"], span["eval_end"], span["window"]
    years = list(range(y0, y1 + 1))

    data = pd.read_parquet(TIDY_DIR / "bp_final.parquet")
    data = data.sort_values(["site", "series", "year"]).reset_index(drop=True)
    filled = data.groupby(["site", "series"], sort=False)["width"].transform(replace_zeros)
    data["ho"] = filled.groupby([data["site"], data["series"]], sort=False).transform(hollstein)
    sites = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype={"site": str})
    sites = sites[sites["site"].isin(data["site"].unique())].reset_index(drop=True)
    bp, ho, n = site_tables(data, years)
    filled_lookup = {key: (g["year"].to_numpy(), g["filled"].to_numpy())
                     for key, g in data.assign(filled=filled).groupby(["site", "series"], sort=False)}

    masters, train_q = [], []
    for region, sr in sites.groupby("region"):
        sr = sr.reset_index(drop=True)
        rd = data[data["region"] == region]
        for k in range(N_FOLDS):
            v = (k + 1) % N_FOLDS
            tr = sr[~sr["fold"].isin([k, v])]
            # 训练站点的参考年表：只用训练折里、且不在本站点网格内的站点
            for t in tr.itertuples(index=False):
                refs = tr[tr["cell"] != t.cell]
                dist = haversine_km(t.lat, t.lon, refs["lat"].to_numpy(), refs["lon"].to_numpy())
                m = local_master(dist, refs["site"].to_numpy(), bp, ho, n)
                masters.append(pd.DataFrame({
                    "region": region, "fold": k, "site": t.site, "year": years,
                    "bp": m["bp"], "ho": m["ho"], "n_sites": m["n_sites"],
                    "n_series": m["n_series"], "reach_km": m["reach_km"]}))

            tab = rd[rd["site"].isin(tr["site"])].groupby(["site", "series"], sort=False)
            for length in QUERY_LENGTHS:
                rng = np.random.default_rng([SPLIT_SEED, k, length, 7, 0 if region == "EA" else 1])
                cand = candidate_segments(tab, length, y0, y1)
                q = sample_balanced(cand, length, y0, y1, TRAIN_PER_BIN,
                                    TRAIN_MAX_PER_SITE, TRAIN_MAX_PER_SERIES, rng)
                lo = np.maximum(y0, q["end_year"].to_numpy() - window + 1)
                hi = np.minimum(q["first_year"].to_numpy(), y1 - window + 1)
                q["window_start"] = lo + (rng.random(len(q)) * (hi - lo + 1)).astype(int)
                q["window_end"] = q["window_start"] + window - 1
                q["n_zero_in_span"] = q["end_year"] - q["first_year"] + 1 - length
                train_q.append(q.assign(region=region, fold=k, split="train", length=length))

    masters = pd.concat(masters, ignore_index=True)
    masters.to_parquet(TIDY_DIR / "train_masters.parquet", index=False)

    train_q = pd.concat(train_q, ignore_index=True)
    train_q.insert(0, "query_id", np.arange(len(train_q)))
    train_q["label_ok"] = label_check(train_q, filled_lookup, bp, ho, years)
    train_q.to_csv(TIDY_DIR / "train_queries.csv", index=False)

    queries = pd.read_csv(TIDY_DIR / "queries.csv", dtype={"site": str, "series": str})
    queries["label_ok"] = label_check(queries, filled_lookup, bp, ho, years)
    queries[["query_id", "label_ok"]].to_csv(TIDY_DIR / "label_check.csv", index=False)

    lines = ["一、训练集参考年表（训练折内、排除本站点所在网格）"]
    reach = masters.groupby(["region", "fold", "site"])["reach_km"].agg(["median", "max"]).reset_index()
    for region, g in reach.groupby("region"):
        ext = masters[masters["region"] == region]["reach_km"].gt(REF_RADIUS_KM).mean()
        lines.append(f"  {region}：{g['site'].nunique()} 个站点、{len(g)} 份年表；用到的最远距离 中位数 "
                     f"{g['median'].median():.0f} km、最大 {g['max'].max():.0f} km；需要往外补的年份占 {100 * ext:.1f}%")

    lines.append("")
    lines.append("二、训练查询（每折、每种长度）")
    for (region, length), g in train_q.groupby(["region", "length"]):
        per_fold = g.groupby("fold").size()
        lines.append(f"  {region} L={length}：每折 {per_fold.min()}–{per_fold.max()} 条，"
                     f"含缺轮 {100 * (g['n_zero_in_span'] > 0).mean():.1f}%")

    lines.append("")
    lines.append("三、标注一致性检查（以查询为中心取所在序列 80 年，与本站点年表在整个评估期内比对，最佳位置应为标注位置）")
    both = pd.concat([train_q.assign(src="train"),
                      queries.assign(src=queries["split"])], ignore_index=True)
    for (src, region), g in both.groupby(["src", "region"]):
        chk = g["label_ok"].dropna()
        lines.append(f"  {src} {region}：检查 {len(chk)} 条，不一致 {int((chk == 0).sum())} 条"
                     f"（{100 * (chk == 0).mean():.2f}%）")

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "step8a_train_data.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step8a_train_data.txt")


if __name__ == "__main__":
    main()
