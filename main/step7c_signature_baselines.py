import json
import warnings

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from config_v4 import (DATA_DIR, MIN_SERIES_PER_YEAR, MIN_SITES_PER_YEAR, N_FOLDS, REF_RADIUS_KM,
                       REPORT_DIR, SPLIT_SEED, TIDY_DIR, ensure_dirs)
from step5_preprocess_qc import haversine_km
from step6_masters_queries import hollstein, replace_zeros
from step6b_local_masters import site_tables
from step7_classical_v2 import coverage_at, query_widths, series_lookup
from step8b_train_eval import CLASSICAL

RESULT_DIR = DATA_DIR / "results"
THETAS = (0.65, 0.70, 0.75, 0.80)
MIN_SIG = 5
POOL6 = CLASSICAL + ("vote", "CDI~")
N_CHECK = 300


def c2(conf, correct):
    return coverage_at(np.asarray(conf, dtype=float), np.asarray(correct, dtype=float), 0.02)


def consensus_tables(data, years):
    # 每个站点每年：年轮比上一年变宽的序列数、有变化值的序列数
    g = data[data["ho"].notna()].assign(up=lambda d: (d["ho"] > 0).astype(int))
    agg = g.groupby(["site", "year"]).agg(n_up=("up", "sum"), n_all=("up", "size")).reset_index()
    up = agg.pivot(index="site", columns="year", values="n_up").reindex(columns=years).fillna(0)
    tot = agg.pivot(index="site", columns="year", values="n_all").reindex(columns=years).fillna(0)
    return up, tot


def consensus(dist, cand, bp, n, up, tot):
    # 参考站点与第 6b 步完全相同：半径内全部使用，某年样本量不足时按距离往外补；返回每年变宽序列的比例
    order = np.argsort(dist, kind="stable")
    d, names = dist[order], cand[order]
    B, N = bp.loc[names].to_numpy(), n.loc[names].to_numpy()
    U, T = up.loc[names].to_numpy(), tot.loc[names].to_numpy()
    has_b = ~np.isnan(B)
    cum_sites = np.cumsum(has_b, axis=0)
    cum_series = np.cumsum(np.where(has_b, N, 0), axis=0)
    ok = (cum_sites >= MIN_SITES_PER_YEAR) & (cum_series >= MIN_SERIES_PER_YEAR)
    n_in = int((d <= REF_RADIUS_KM).sum())
    first_ok = np.where(ok.any(axis=0), ok.argmax(axis=0), len(d) - 1)
    use = np.maximum(first_ok + 1, max(n_in, 1)) - 1
    cols = np.arange(B.shape[1])
    cu, ct = np.cumsum(U, axis=0)[use, cols], np.cumsum(T, axis=0)[use, cols]
    return np.where(ct > 0, cu / np.maximum(ct, 1), np.nan)


def scores(q_ho, frac_win, m_ho_win):
    # frac_win、m_ho_win：各候选位置的窗口（位置 × 年）
    valid = ~np.isnan(q_ho)
    q_sign = np.sign(q_ho)
    out = {}
    strength = np.abs(2 * frac_win - 1)
    direction = np.sign(frac_win - 0.5)
    for th in THETAS:
        sig = (strength >= 2 * th - 1) & valid[None, :] & ~np.isnan(frac_win)
        n_sig = sig.sum(axis=1)
        agree = ((q_sign[None, :] == direction) & sig).sum(axis=1)
        z = np.where(n_sig >= MIN_SIG, (agree - n_sig / 2) / np.sqrt(np.maximum(n_sig, 1) / 4), -np.inf)
        out[f"SGLK_{th:.2f}"] = z
    # 一致程度加权的 Hollstein 相关（权重为参考序列方向一致的程度），按有效样本量换成 t 值
    w = np.where(valid[None, :] & ~np.isnan(m_ho_win) & ~np.isnan(frac_win), strength, 0.0)
    x = np.nan_to_num(q_ho)[None, :]
    y = np.nan_to_num(m_ho_win)
    sw = w.sum(axis=1, keepdims=True)
    mx = (w * x).sum(axis=1, keepdims=True) / np.maximum(sw, 1e-9)
    my = (w * y).sum(axis=1, keepdims=True) / np.maximum(sw, 1e-9)
    cov = (w * (x - mx) * (y - my)).sum(axis=1)
    vx = (w * (x - mx) ** 2).sum(axis=1)
    vy = (w * (y - my) ** 2).sum(axis=1)
    r = np.clip(cov / np.sqrt(np.maximum(vx * vy, 1e-12)), -0.999999, 0.999999)
    n_eff = sw[:, 0] ** 2 / np.maximum((w ** 2).sum(axis=1), 1e-12)
    out["tHO_w"] = np.where(n_eff > 3, r * np.sqrt(np.maximum(n_eff - 2, 1)) / np.sqrt(1 - r ** 2), -np.inf)
    return out


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ensure_dirs()
    span = json.loads((TIDY_DIR / "eval_span.json").read_text(encoding="utf-8"))
    years = list(range(span["eval_start"], span["eval_end"] + 1))

    data = pd.read_parquet(TIDY_DIR / "bp_final.parquet")
    data = data.sort_values(["site", "series", "year"]).reset_index(drop=True)
    filled = data.groupby(["site", "series"], sort=False)["width"].transform(replace_zeros)
    data["ho"] = filled.groupby([data["site"], data["series"]], sort=False).transform(hollstein)
    bp, ho_tab, n = site_tables(data, years)
    up, tot = consensus_tables(data, years)

    sites = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype={"site": str})
    sites = sites[sites["site"].isin(bp.index)].reset_index(drop=True)
    masters = pd.read_parquet(TIDY_DIR / "local_masters.parquet")
    mho = {}
    for (split, region, fold, site), g in masters.groupby(["split", "region", "fold", "site"]):
        mho[(split, region, int(fold), site)] = g.set_index("year").reindex(years)["ho"].to_numpy()
    queries = pd.read_csv(TIDY_DIR / "queries.csv", dtype={"site": str, "series": str})
    queries = queries.merge(pd.read_csv(TIDY_DIR / "label_check.csv"), on="query_id", how="left")
    lookup = series_lookup(data)

    cache = {}
    rows = []
    rng = np.random.default_rng(SPLIT_SEED)
    check_ids = set(rng.choice(queries.loc[(queries["length"] == 80) & (queries["n_zero_in_span"] == 0),
                                           "query_id"].to_numpy(), size=N_CHECK, replace=False))
    own_hits = []
    for row in queries.itertuples(index=False):
        key = (row.split, row.region, int(row.fold), row.site)
        if key not in cache:
            if row.split == "test":
                refs = sites[(sites["region"] == row.region) & (sites["fold"] != row.fold)]
            else:
                v = (row.fold + 1) % N_FOLDS
                refs = sites[(sites["region"] == row.region) & (~sites["fold"].isin([row.fold, v]))]
            me = sites[sites["site"] == row.site].iloc[0]
            dist = haversine_km(me["lat"], me["lon"], refs["lat"].to_numpy(), refs["lon"].to_numpy())
            cache[key] = consensus(dist, refs["site"].to_numpy(), bp, n, up, tot)
        frac = cache[key]
        w = query_widths(lookup, row)
        q_ho = hollstein(w)
        first_end = row.window_start + row.length - 1
        true_i = row.end_year - first_end
        F = sliding_window_view(frac, row.length)
        M = sliding_window_view(mho[key], row.length)
        for name, sc in scores(q_ho, F, M).items():
            i = int(np.argmax(sc))
            rows.append((row.query_id, name, first_end + i, int(i == true_i), float(sc[i])))
        if row.query_id in check_ids:
            # 自检：只用查询所在站点自己的方向一致比例（含查询序列），标志年同步率应几乎总在真实位置最高
            own = (up.loc[row.site] / tot.loc[row.site].replace(0, np.nan)).to_numpy()
            sc = scores(q_ho, sliding_window_view(own, row.length), M)["SGLK_0.75"]
            own_hits.append(int(np.argmax(sc)) == true_i)

    res = pd.DataFrame(rows, columns=["query_id", "method", "pred_end", "correct", "conf"]).merge(queries, on="query_id")
    res.to_parquet(RESULT_DIR / "signature_baselines.parquet", index=False)

    def a_stratum(df):
        keep = (df["region"] == "EA") | (df["n_zero_in_span"] == 0)
        return df[keep & (df["label_ok"] == 1)]

    cols = ["query_id", "method", "correct", "conf"]
    parts = [pd.read_parquet(RESULT_DIR / "classical_scores_v3.parquet")[cols]]
    if (RESULT_DIR / "extra_baselines.parquet").exists():
        parts.append(pd.read_parquet(RESULT_DIR / "extra_baselines.parquet")[cols])
    six = pd.concat(parts, ignore_index=True)
    six = a_stratum(six[six["method"].isin(POOL6)].merge(queries, on="query_id"))
    v2 = RESULT_DIR / "a_full_scores_v2.parquet"
    le = pd.read_parquet(v2) if v2.exists() else pd.read_parquet(RESULT_DIR / "a_full_scores.parquet")
    if "split_pred" in le.columns:
        le = le[le["split_pred"] == "test"]
    le = a_stratum(le[le["method"] == "learned"])
    sig = a_stratum(res)

    lines = ["标志年基线：参考序列在某一年变宽（或变窄）的比例达到阈值即为标志年；标志年同步率（SGLK）在查询窗口内的标志年上"
             f"计算方向一致的比例并换成标准分（标志年少于 {MIN_SIG} 个的位置不计）；阈值在 {', '.join(f'{t:.2f}' for t in THETAS)} 中按验证集 C@2% 选取；"
             "一致程度加权 t 值（tHO_w）以参考序列方向一致的程度为权重计算 Hollstein 相关；参考站点与局部参考年表相同",
             f"自检：只用查询所在站点自己的方向一致比例，{len(own_hits)} 条不含缺轮的 80 年片段中标志年同步率在真实位置最高的占 "
             f"{100 * np.mean(own_hits):.1f}%（应接近 100%）",
             "",
             "测试集 C@2%（只看东部全部、西部不含缺轮，剔除标注不一致的查询；最好的经典为六种方法中按验证集选出；学习模型为三个种子的平均）"]
    for (region, length), g in sig.groupby(["region", "length"]):
        val, test = g[g["split"] == "val"], g[g["split"] == "test"]
        sglk = [m for m in g["method"].unique() if m.startswith("SGLK")]
        best_sig = max(sglk, key=lambda m: c2(val.loc[val["method"] == m, "conf"], val.loc[val["method"] == m, "correct"]))
        sv = six[(six["region"] == region) & (six["length"] == length)]
        best6 = max(POOL6, key=lambda m: c2(sv.loc[(sv["split"] == "val") & (sv["method"] == m), "conf"],
                                             sv.loc[(sv["split"] == "val") & (sv["method"] == m), "correct"]))
        t6 = sv[(sv["split"] == "test") & (sv["method"] == best6)]
        ids = set(t6["query_id"])
        ls = le[(le["region"] == region) & (le["length"] == length) & le["query_id"].isin(ids)]
        lc = np.mean([c2(d["conf"], d["correct"]) for _, d in ls.groupby("seed")]) if len(ls) else np.nan
        parts_txt = []
        for m in (best_sig, "tHO_w"):
            tt = test[(test["method"] == m) & test["query_id"].isin(ids)]
            parts_txt.append(f"{m} {100 * c2(tt['conf'], tt['correct']):.1f}（准确率 {100 * tt['correct'].mean():.1f}）")
        lines.append(f"  {region} L={length}（{len(ids)} 条）：" + "；".join(parts_txt) +
                     f"；最好的经典 {best6} {100 * c2(t6['conf'], t6['correct']):.1f}；学习模型 {100 * lc:.1f}")

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "step7c_signature_baselines.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step7c_signature_baselines.txt 和 data/results/signature_baselines.parquet")


if __name__ == "__main__":
    main()
