import json

import numpy as np
import pandas as pd

from config_v3 import BIN_WIDTH, N_FOLDS, QUERY_LENGTHS, REPORT_DIR, SPLIT_SEED, TIDY_DIR, ensure_dirs

TEST_PER_BIN = 50
VAL_PER_BIN = 25
MAX_PER_SITE = 20
MAX_PER_SERIES = 3


def replace_zeros(w):
    w = np.asarray(w, dtype=float)
    pos = w[w > 0]
    fill = 0.5 * pos.min() if pos.size else 0.01
    return np.where(w > 0, w, fill)


def hollstein(w):
    # Hollstein 生长值：相邻两年宽度之比取对数乘 100，第一年无值
    w = np.asarray(w, dtype=float)
    out = np.full(len(w), np.nan)
    out[1:] = 100.0 * np.log(w[1:] / w[:-1])
    return out


def build_masters(data, years):
    # 先按站点平均，再跨站点平均，各站点权重相同
    site = (data.groupby(["site", "year"])
                .agg(bp=("bp", "mean"), ho=("ho", "mean"), n=("bp", "count"))
                .reset_index())
    m = (site.groupby("year")
             .agg(bp=("bp", "mean"), ho=("ho", "mean"),
                  n_series=("n", "sum"), n_sites=("n", lambda x: int((x > 0).sum()))))
    return m.reindex(years)


def candidate_segments(series_tab, length, y0, y1):
    # 一个查询 = 连续 length 个实测年轮（零宽度已删除）；终止年即最外圈年份
    sites, names, firsts, lasts = [], [], [], []
    for (site, series), g in series_tab:
        yrs = g["year"].to_numpy()[g["width"].to_numpy() > 0]
        if len(yrs) < length:
            continue
        first = yrs[: len(yrs) - length + 1]
        last = yrs[length - 1:]
        ok = (first >= y0) & (last <= y1)
        n = int(ok.sum())
        if n == 0:
            continue
        sites.append(np.repeat(site, n))
        names.append(np.repeat(series, n))
        firsts.append(first[ok])
        lasts.append(last[ok])
    if not sites:
        return pd.DataFrame(columns=["site", "series", "first_year", "end_year"])
    return pd.DataFrame({"site": np.concatenate(sites), "series": np.concatenate(names),
                         "first_year": np.concatenate(firsts).astype(int),
                         "end_year": np.concatenate(lasts).astype(int)})


def sample_queries(cand, length, y0, y1, per_bin, rng):
    # 各分段轮流各取一条，避免排在前面的分段先把站点名额用完
    lo = y0 + length - 1
    edges = list(range(lo, y1 + 1, BIN_WIDTH))
    bins = np.searchsorted(edges, cand["end_year"].to_numpy(), side="right") - 1
    site_arr = cand["site"].to_numpy()
    series_arr = cand["series"].to_numpy()
    pools = [rng.permutation(np.flatnonzero(bins == b)) for b in range(len(edges))]
    pos = [0] * len(edges)
    count = [0] * len(edges)
    used_site, used_series = {}, {}
    picked = []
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
                if used_site.get(site, 0) >= MAX_PER_SITE or used_series.get(key, 0) >= MAX_PER_SERIES:
                    continue
                picked.append(i)
                used_site[site] = used_site.get(site, 0) + 1
                used_series[key] = used_series.get(key, 0) + 1
                count[b] += 1
                progress = True
                break
    short_bins = [f"{edges[b]}起 {count[b]}/{per_bin}" for b in range(len(edges)) if count[b] < per_bin]
    return cand.iloc[picked].reset_index(drop=True), short_bins


def main():
    ensure_dirs()
    span = json.loads((TIDY_DIR / "eval_span.json").read_text(encoding="utf-8"))
    y0, y1, window = span["eval_start"], span["eval_end"], span["window"]
    years = range(y0, y1 + 1)

    data = pd.read_parquet(TIDY_DIR / "bp_final.parquet")
    data = data.sort_values(["site", "series", "year"]).reset_index(drop=True)
    keys = ["site", "series"]
    filled = data.groupby(keys, sort=False)["width"].transform(replace_zeros)
    data["ho"] = filled.groupby([data["site"], data["series"]], sort=False).transform(hollstein)

    masters, queries, lines = [], [], []
    lines.append(f"评估年份 {y0}–{y1}，窗口 {window} 年")
    for region, rd in data.groupby("region"):
        for k in range(N_FOLDS):
            val_fold = (k + 1) % N_FOLDS
            for kind, ref_folds in (("test", [f for f in range(N_FOLDS) if f != k]),
                                    ("val", [f for f in range(N_FOLDS) if f not in (k, val_fold)])):
                m = build_masters(rd[rd["fold"].isin(ref_folds)], years)
                masters.append(m.reset_index().rename(columns={"index": "year"})
                               .assign(region=region, fold=k, kind=kind))

            for split, q_fold, per_bin in (("test", k, TEST_PER_BIN), ("val", val_fold, VAL_PER_BIN)):
                tab = rd[rd["fold"] == q_fold].groupby(keys, sort=False)
                for length in QUERY_LENGTHS:
                    rng = np.random.default_rng([SPLIT_SEED, k, length, 0 if split == "test" else 1,
                                                 0 if region == "EA" else 1])
                    cand = candidate_segments(tab, length, y0, y1)
                    q, short = sample_queries(cand, length, y0, y1, per_bin, rng)
                    if q.empty:
                        continue
                    lo = np.maximum(y0, q["end_year"].to_numpy() - window + 1)
                    hi = np.minimum(q["first_year"].to_numpy(), y1 - window + 1)
                    q["window_start"] = lo + (rng.random(len(q)) * (hi - lo + 1)).astype(int)
                    q["window_end"] = q["window_start"] + window - 1
                    q["n_zero_in_span"] = q["end_year"] - q["first_year"] + 1 - length
                    q = q.assign(region=region, fold=k, split=split, length=length)
                    queries.append(q)
                    if short and split == "test":
                        lines.append(f"{region} 第 {k} 折 L={length} 未凑满的分段：" + "；".join(short))

    masters = pd.concat(masters, ignore_index=True)
    queries = pd.concat(queries, ignore_index=True)
    queries.insert(0, "query_id", np.arange(len(queries)))
    masters.to_parquet(TIDY_DIR / "masters.parquet", index=False)
    queries.to_csv(TIDY_DIR / "queries.csv", index=False)

    bad = queries[(queries["window_start"] > queries["first_year"]) |
                  (queries["window_end"] < queries["end_year"]) |
                  (queries["window_start"] < y0) | (queries["window_end"] > y1)]
    lines.append("")
    lines.append(f"窗口未完全包含片段或越出评估年份的查询：{len(bad)} 条（应为 0）")
    thin = masters[(masters["n_series"] < 10) | (masters["n_sites"] < 3)]
    lines.append(f"参考年表中样本量不达标的年份记录：{len(thin)} 条（应为 0）")

    lines.append("")
    lines.append("查询数量（测试 / 验证）与含缺轮的比例：")
    for (region, length), g in queries.groupby(["region", "length"]):
        t = g[g["split"] == "test"]
        v = g[g["split"] == "val"]
        lines.append(f"  {region} L={length}：测试 {len(t)} 条（来自 {t['site'].nunique()} 个站点），"
                     f"验证 {len(v)} 条；测试中含缺轮的 {100 * (t['n_zero_in_span'] > 0).mean():.1f}%，"
                     f"候选位置 {window - length + 1} 个")

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "step6_queries.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step6_queries.txt")


if __name__ == "__main__":
    main()
