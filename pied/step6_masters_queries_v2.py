import json

import numpy as np
import pandas as pd

from config_v4 import BIN_WIDTH, N_FOLDS, QUERY_LENGTHS, REPORT_DIR, SPLIT_SEED, TIDY_DIR, ensure_dirs
from step6_masters_queries import candidate_segments

TEST_PER_BIN = 50
VAL_PER_BIN = 25
MAX_PER_SITE = 20
MAX_PER_SERIES = 3


def bin_quotas(length, y0, y1, per_bin):
    # 最后一个分段往往不满 50 年，名额按分段实际年数折算，保证各年份被抽到的密度一致
    lo = y0 + length - 1
    edges = list(range(lo, y1 + 1, BIN_WIDTH))
    widths = [min(BIN_WIDTH, y1 - e + 1) for e in edges]
    return edges, [max(1, round(per_bin * w / BIN_WIDTH)) for w in widths]


def sample_queries(cand, edges, quotas, max_site, max_series, rng):
    # 各分段轮流各取一条，避免排在前面的分段先把站点名额用完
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
            if count[b] >= quotas[b]:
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
    short = [f"{edges[b]}起 {count[b]}/{quotas[b]}" for b in range(len(edges)) if count[b] < quotas[b]]
    return cand.iloc[picked].reset_index(drop=True), short


def main():
    ensure_dirs()
    span = json.loads((TIDY_DIR / "eval_span.json").read_text(encoding="utf-8"))
    y0, y1 = span["eval_start"], span["eval_end"]

    data = pd.read_parquet(TIDY_DIR / "bp_final.parquet")
    data = data.sort_values(["site", "series", "year"]).reset_index(drop=True)
    keys = ["site", "series"]

    queries, lines = [], []
    lines.append(f"评估年份 {y0}–{y1}：每条查询都在整个评估期内搜索位置")
    for region, rd in data.groupby("region"):
        for k in range(N_FOLDS):
            val_fold = (k + 1) % N_FOLDS
            for split, q_fold, per_bin in (("test", k, TEST_PER_BIN), ("val", val_fold, VAL_PER_BIN)):
                tab = rd[rd["fold"] == q_fold].groupby(keys, sort=False)
                for length in QUERY_LENGTHS:
                    rng = np.random.default_rng([SPLIT_SEED, k, length, 0 if split == "test" else 1,
                                                 0 if region == "EA" else 1])
                    cand = candidate_segments(tab, length, y0, y1)
                    edges, quotas = bin_quotas(length, y0, y1, per_bin)
                    q, short = sample_queries(cand, edges, quotas, MAX_PER_SITE, MAX_PER_SERIES, rng)
                    if q.empty:
                        continue
                    q["window_start"] = y0
                    q["window_end"] = y1
                    q["n_zero_in_span"] = q["end_year"] - q["first_year"] + 1 - length
                    queries.append(q.assign(region=region, fold=k, split=split, length=length))
                    if short and split == "test":
                        lines.append(f"{region} 第 {k} 折 L={length} 未凑满的分段：" + "；".join(short))

    queries = pd.concat(queries, ignore_index=True)
    queries.insert(0, "query_id", np.arange(len(queries)))
    queries.to_csv(TIDY_DIR / "queries.csv", index=False)

    lines.append("")
    lines.append("查询数量（测试 / 验证）、含缺轮比例，以及测试查询最外圈年份在各 50 年分段的密度"
                 "（每年条数，最小值/最大值，理想情况下两者接近）：")
    for (region, length), g in queries.groupby(["region", "length"]):
        t = g[g["split"] == "test"]
        v = g[g["split"] == "val"]
        edges, _ = bin_quotas(length, y0, y1, TEST_PER_BIN)
        b = np.searchsorted(edges, t["end_year"].to_numpy(), side="right") - 1
        widths = np.array([min(BIN_WIDTH, y1 - e + 1) for e in edges])
        dens = np.bincount(b, minlength=len(edges)) / widths
        lines.append(f"  {region} L={length}：测试 {len(t)} 条（来自 {t['site'].nunique()} 个站点），"
                     f"验证 {len(v)} 条；测试中含缺轮的 {100 * (t['n_zero_in_span'] > 0).mean():.1f}%；"
                     f"候选位置 {y1 - y0 + 1 - length + 1} 个；密度 {dens.min():.2f}/{dens.max():.2f}")

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "step6_queries_v2.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step6_queries_v2.txt")


if __name__ == "__main__":
    main()
