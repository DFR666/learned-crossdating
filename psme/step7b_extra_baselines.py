import json

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from config_v4 import DATA_DIR, N_FOLDS, REF_RADIUS_KM, REPORT_DIR, SPLIT_SEED, TIDY_DIR, ensure_dirs
from step5_preprocess_qc import bp_index, haversine_km
from step6_masters_queries import hollstein, replace_zeros
from step6b_local_masters import site_tables
from step7_classical_v2 import coverage_at, corr_rows, query_widths, score_query, series_lookup, t_from_r

RESULT_DIR = DATA_DIR / "results"
MIN_VOTERS = 3
RISKS = (0.01, 0.02, 0.05)
N_CHECK = 400


def cdi_like(sc):
    # 近似 CDI：t 值（Baillie-Pilcher）与同步率超出 50% 的部分相乘，两者都为正才计分
    return np.maximum(sc["tBP"], 0.0) * np.maximum(100.0 * sc["GLK"] - 50.0, 0.0)


def voters_for(row, sites, coords):
    # 与局部参考年表相同的参考站点范围：测试查询用其余各折，验证查询再去掉验证折；半径内全部使用，不足时按距离补到最少人数
    if row.split == "test":
        pool = sites[(sites["region"] == row.region) & (sites["fold"] != row.fold)]
    else:
        v = (row.fold + 1) % N_FOLDS
        pool = sites[(sites["region"] == row.region) & (~sites["fold"].isin([row.fold, v]))]
    lat, lon = coords[row.site]
    d = haversine_km(lat, lon, pool["lat"].to_numpy(), pool["lon"].to_numpy())
    order = np.argsort(d, kind="stable")
    n_in = int((d <= REF_RADIUS_KM).sum())
    return pool["site"].to_numpy()[order[:max(n_in, MIN_VOTERS)]]


def vote(q_bp, length, site_bp, names):
    # 每条站点年表各自找最佳位置并投票；位置必须被该站点年表完整覆盖
    vb = ~np.isnan(q_bp)
    q = q_bp[vb]
    n_pos = len(next(iter(site_bp.values()))) - length + 1
    votes = np.zeros(n_pos)
    tsum = np.zeros(n_pos)
    n_used = 0
    for s in names:
        W = sliding_window_view(site_bp[s], length)[:, vb]
        full = ~np.isnan(W).any(axis=1)
        if not full.any():
            continue
        idx = np.flatnonzero(full)
        t = t_from_r(corr_rows(q, W[idx]), vb.sum())
        j = int(np.argmax(t))
        votes[idx[j]] += 1
        tsum[idx[j]] += t[j]
        n_used += 1
    return votes, tsum, n_used


def main():
    ensure_dirs()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    span = json.loads((TIDY_DIR / "eval_span.json").read_text(encoding="utf-8"))
    years = list(range(span["eval_start"], span["eval_end"] + 1))

    data = pd.read_parquet(TIDY_DIR / "bp_final.parquet")
    data = data.sort_values(["site", "series", "year"]).reset_index(drop=True)
    filled = data.groupby(["site", "series"], sort=False)["width"].transform(replace_zeros)
    data["ho"] = filled.groupby([data["site"], data["series"]], sort=False).transform(hollstein)
    bp_tab, _, _ = site_tables(data, years)
    site_bp = {s: bp_tab.loc[s].to_numpy(dtype=float) for s in bp_tab.index}

    sites = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype={"site": str})
    sites = sites[sites["site"].isin(site_bp)].reset_index(drop=True)
    coords = {r.site: (r.lat, r.lon) for r in sites.itertuples(index=False)}
    masters = pd.read_parquet(TIDY_DIR / "local_masters.parquet")
    mdict = {}
    for key, g in masters.groupby(["region", "fold", "split", "site"]):
        g = g.set_index("year").reindex(years)
        mdict[key] = (g["bp"].to_numpy(), g["ho"].to_numpy())
    queries = pd.read_csv(TIDY_DIR / "queries.csv", dtype={"site": str, "series": str})
    lookup = series_lookup(data)

    rng = np.random.default_rng(SPLIT_SEED)
    check_ids = set(rng.choice(queries["query_id"].to_numpy(), size=min(N_CHECK, len(queries)), replace=False))
    own_hits = []
    rows, n_voters = [], []
    for row in queries.itertuples(index=False):
        w = query_widths(lookup, row)
        first_end = row.window_start + row.length - 1
        true_i = row.end_year - first_end
        a = row.window_start - years[0]
        b = a + (row.window_end - row.window_start + 1)

        m_bp, m_ho = mdict[(row.region, row.fold, row.split, row.site)]
        sc = score_query(w, m_bp[a:b], m_ho[a:b])
        c = cdi_like(sc)
        i = int(np.argmax(c))
        rows.append((row.query_id, "CDI~", first_end + i, int(i == true_i), float(c[i])))

        q_bp = bp_index(w)
        names = voters_for(row, sites, coords)
        sub = {s: site_bp[s][a:b] for s in names}
        votes, tsum, used = vote(q_bp, row.length, sub, names)
        n_voters.append((row.region, row.split, row.length, used))
        if votes.max() > 0:
            score = votes + 1e-3 * tsum / np.maximum(votes, 1)
            i = int(np.argmax(score))
            conf = float(score[i])
        else:
            i, conf = int(np.argmax(sc["tBP"])), -1.0
        rows.append((row.query_id, "vote", first_end + i, int(i == true_i), conf))

        if row.query_id in check_ids and row.n_zero_in_span == 0:
            # 自检：只用查询所在站点自己的年表（含查询序列）投票，应当几乎总是投在真实位置，
            # 用来确认站点年表、查询位置和年份之间的对应关系没有错位
            own = {row.site: site_bp[row.site][a:b]}
            ov, _, ou = vote(q_bp, row.length, own, [row.site])
            if ou:
                own_hits.append(int(np.argmax(ov)) == true_i)

    res = pd.DataFrame(rows, columns=["query_id", "method", "pred_end", "correct", "conf"])
    res = res.merge(queries, on="query_id")
    res.to_parquet(RESULT_DIR / "extra_baselines.parquet", index=False)

    nv = pd.DataFrame(n_voters, columns=["region", "split", "length", "used"])
    lines = ["多参考年表投票：查询与参考范围内的每条站点年表分别计算 tBP，各自投给最佳位置，得票最多者为结果，"
             "置信度为得票数（平票按得票站点的平均 t 值）；近似 CDI：tBP × (GLK% − 50)，两者都为正才计分，"
             "不是 TSAP 中的原始 CDI",
             f"自检：只用查询所在站点自己的年表投票，{len(own_hits)} 条不含缺轮的抽查查询中投在真实位置的占 "
             f"{100 * np.mean(own_hits):.1f}%（应接近 100%）"]
    for (region, split), g in nv.groupby(["region", "split"]):
        lines.append(f"{region} {split}：每条查询实际投票的站点年表数 中位数 {int(g['used'].median())}，"
                     f"最少 {int(g['used'].min())}")
    lines.append("")
    lines.append("测试集结果（准确率 / 误判率 1%、2%、5% 时的覆盖率；不含缺轮一层另列 C@2%）")
    test = res[res["split"] == "test"]
    for (region, length), g in test.groupby(["region", "length"]):
        lines.append(f"{region} L={length}（{g['query_id'].nunique()} 条）")
        for name in ("vote", "CDI~"):
            h = g[g["method"] == name]
            cov = [coverage_at(h["conf"].to_numpy(), h["correct"].to_numpy(), r) for r in RISKS]
            nz = h[h["n_zero_in_span"] == 0]
            c2 = coverage_at(nz["conf"].to_numpy(), nz["correct"].to_numpy(), 0.02)
            lines.append(f"  {name:5s} 全部：{100 * h['correct'].mean():5.1f}% / "
                         + " / ".join(f"{100 * c:5.1f}%" for c in cov)
                         + f"；不含缺轮 {len(nz)} 条 准确率 {100 * nz['correct'].mean():.1f}% C@2% {100 * c2:.1f}%")

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "step7b_extra_baselines.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step7b_extra_baselines.txt 和 data/results/extra_baselines.parquet")


if __name__ == "__main__":
    main()
