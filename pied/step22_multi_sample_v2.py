import numpy as np
import pandas as pd
import torch

from config_v4 import REPORT_DIR, SPLIT_SEED, TIDY_DIR, ensure_dirs
from frozen_eval_v2 import (RESULT_DIR, a_stratum, bootstrap_diff, c2, chosen_classical, classical_predict,
                         learned_predict, load_context)
from step5_preprocess_qc import bp_index
from step6_masters_queries import hollstein
from step6b_local_masters import site_tables
import step7b_extra_baselines as s7b

KS = (1, 2, 3)
N_BOOT = 1000


def tree_key(series):
    # 序列号去掉最后一个字符视为树号（与第 11 步配对同树样芯的规则相同）
    return series[:-1] if len(series) >= 3 else series


def main():
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = load_context()
    years, data, sites, queries, lookup, store = (ctx[k] for k in ("years", "data", "sites", "queries", "lookup", "store"))
    y0 = years[0]
    best = chosen_classical(queries)
    rng = np.random.default_rng(SPLIT_SEED + 22)

    # 每个站点的序列：年份到宽度的映射
    by_site = {}
    for (site, series), (yrs, w) in lookup.items():
        by_site.setdefault(site, []).append((series, yrs, w))

    test = a_stratum(queries[queries["split"] == "test"])
    rows, made = [], []
    for row in test.itertuples(index=False):
        span = np.arange(row.first_year, row.end_year + 1)
        if len(span) != row.length:
            continue                      # 只用跨度内没有缺轮的查询（西部的“不含缺轮”一层本来如此）
        own_tree = tree_key(row.series)
        cands = []
        for series, yrs, w in by_site[row.site]:
            if series == row.series or tree_key(series) == own_tree:
                continue
            sel = (yrs >= row.first_year) & (yrs <= row.end_year)
            ww = w[sel]
            if len(ww) == len(span) and np.all(ww > 0) and np.all(np.isfinite(ww)):
                cands.append((series, ww.astype(float)))
        # 伙伴之间也必须来自不同的树
        chosen, used_trees = [], {own_tree}
        for i in rng.permutation(len(cands)):
            series, ww = cands[i]
            if tree_key(series) in used_trees:
                continue
            chosen.append(ww)
            used_trees.add(tree_key(series))
            if len(chosen) == max(KS) - 1:
                break
        if len(chosen) < max(KS) - 1:
            continue
        yrs, w = lookup[(row.site, row.series)]
        own = w[(yrs >= row.first_year) & (yrs <= row.end_year)].astype(float)
        series_set = [own] + chosen
        for k in KS:
            mean = np.mean([s / s.mean() for s in series_set[:k]], axis=0)
            made.append({"query_id": row.query_id, "k": k, "region": row.region, "length": row.length,
                         "fold": int(row.fold), "site": row.site, "end_year": row.end_year, "first_year": row.first_year,
                         "window_start": row.window_start, "widths": mean})

    made = pd.DataFrame(made)
    lines = ["多样本查询：同一站点、不同树的 k 条序列在同一年份范围内各自除以均值后平均成一条，再用已冻结的学习模型与主分析选出的"
             "最好经典方法定年；k=1 即原来的单条查询；只用 k=1、2、3 都能组成的查询（同站点至少还有两棵其他树覆盖同一年份且无缺轮）；"
             "剔除标注不一致的查询；学习模型为三个种子的平均；差值区间按网格整体重抽样"]
    for (region, length), g in made[made["k"] == 1].groupby(["region", "length"]):
        n_all = len(a_stratum(test[(test["region"] == region) & (test["length"] == length)]))
        lines.append(f"  {region} L={length}：可组成多样本查询的 {len(g)} 条（该分层共 {n_all} 条）")
    subset_note = []

    # 经典方法：主分析选出的那一种（投票法需要站点年表，另外计算）
    bp_tab, _, _ = site_tables(data, years)
    site_bp = {s: bp_tab.loc[s].to_numpy(dtype=float) for s in bp_tab.index}
    coords = {r.site: (r.lat, r.lon) for r in sites.itertuples(index=False)}
    cl_rows = []
    for r in made.itertuples(index=False):
        m_bp, m_ho = store[("test", r.region, r.fold, r.site)]
        true_i = r.end_year - (r.window_start + r.length - 1)
        method = best[(r.region, r.length)]
        if method == "vote":
            fake = pd.Series({"split": "test", "region": r.region, "fold": r.fold, "site": r.site})
            names = s7b.voters_for(fake, sites, coords)
            votes, tsum, _ = s7b.vote(bp_index(r.widths), r.length, {s: site_bp[s] for s in names}, names)
            score = votes + 1e-3 * tsum / np.maximum(votes, 1)
            i, conf = int(np.argmax(score)), float(score.max())
        else:
            i, conf = classical_predict(r.widths, m_bp, m_ho, rng)[method]
        cl_rows.append((r.query_id, r.k, method, int(i == true_i), conf))
    cl = pd.DataFrame(cl_rows, columns=["query_id", "k", "method", "correct", "conf"])

    # 学习模型：为每个 k 构造输入，用保存的模型打分
    le_parts = []
    for k in KS:
        sub = made[made["k"] == k]
        items = [{"query_id": int(r.query_id), "split": "test", "region": r.region, "fold": r.fold, "site": r.site,
                  "length": int(r.length), "first_year": int(r.first_year), "end_year": int(r.end_year),
                  "window_start": int(r.window_start), "label_ok": True,
                  "q_bp": bp_index(r.widths).astype(np.float32), "q_ho": hollstein(r.widths).astype(np.float32)}
                 for r in sub.itertuples(index=False)]
        le_parts.append(learned_predict(items, store, years, device).assign(k=k))
    le = pd.concat(le_parts, ignore_index=True)
    le.to_parquet(RESULT_DIR / "multi_sample_learned_v2.parquet", index=False)
    cl.to_parquet(RESULT_DIR / "multi_sample_classical_v2.parquet", index=False)

    # 自检：k=1 时输入只是整体缩放，BP 与 Hollstein 都不受影响，结果应与主分析逐条相同
    v2 = RESULT_DIR / "a_full_scores_v2.parquet"
    prev = pd.read_parquet(v2) if v2.exists() else pd.read_parquet(RESULT_DIR / "a_full_scores.parquet")
    if "split_pred" in prev.columns:
        prev = prev[prev["split_pred"] == "test"]
    prev = prev[prev["method"] == "learned"][["query_id", "seed", "correct", "conf"]]
    chk = le[le["k"] == 1].merge(prev, on=["query_id", "seed"], suffixes=("", "_main"))
    cols = ["query_id", "method", "correct", "conf"]
    saved = pd.concat([pd.read_parquet(RESULT_DIR / "classical_scores_v3.parquet")[cols],
                       pd.read_parquet(RESULT_DIR / "extra_baselines.parquet")[cols]], ignore_index=True)
    chk_c = cl[cl["k"] == 1].merge(saved, on=["query_id", "method"], suffixes=("", "_main"))
    lines.insert(1, f"自检：k=1 时学习模型与主分析比对 {len(chk)} 条，对错不一致 {int((chk['correct'] != chk['correct_main']).sum())} 条，"
                    f"置信度最大差异 {float((chk['conf'] - chk['conf_main']).abs().max()):.1e}；经典方法比对 {len(chk_c)} 条，"
                    f"对错不一致 {int((chk_c['correct'] != chk_c['correct_main']).sum())} 条")

    cells = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype={"site": str}).set_index("site")["cell"]
    lines.append("")
    lines.append("C@2%（学习模型 / 经典）与准确率（学习模型 / 经典），以及学习模型减经典的 C@2%（95% 区间）")
    for (region, length), g in made.groupby(["region", "length"]):
        method = best[(region, length)]
        lines.append(f"  {region} L={length}（经典方法 {method}）")
        # 子集与整个分层的对照（单条查询、主分析的已保存结果）：子集若明显更容易，k 的效应要相对子集的 k=1 来看
        whole = a_stratum(test[(test["region"] == region) & (test["length"] == length)])
        wl = prev[prev["query_id"].isin(whole["query_id"])]
        wc = saved[(saved["method"] == method) & saved["query_id"].isin(whole["query_id"])]
        lines.append(f"    整个分层（单条，{len(whole)} 条）：C@2% {100 * np.mean([c2(d['conf'], d['correct']) for _, d in wl.groupby('seed')]):.1f}"
                     f" / {100 * c2(wc['conf'], wc['correct']):.1f}")
        for k in KS:
            ids = sorted(g.loc[g["k"] == k, "query_id"])
            c = cl[(cl["k"] == k) & cl["query_id"].isin(ids)].set_index("query_id").loc[ids]
            per = {s: d.set_index("query_id").loc[ids] for s, d in le[(le["k"] == k) & le["query_id"].isin(ids)].groupby("seed")}
            l_c2 = np.mean([c2(p["conf"], p["correct"]) for p in per.values()])
            l_acc = np.mean([p["correct"].mean() for p in per.values()])
            cell_of = cells.reindex(g.loc[g["k"] == k].set_index("query_id").loc[ids, "site"]).to_numpy()
            lo, hi = bootstrap_diff({s: (p["conf"].to_numpy(), p["correct"].to_numpy()) for s, p in per.items()},
                                    (c["conf"].to_numpy(), c["correct"].to_numpy()), cell_of, rng, N_BOOT)
            lines.append(f"    k={k}：C@2% {100 * l_c2:.1f} / {100 * c2(c['conf'], c['correct']):.1f}；"
                         f"准确率 {100 * l_acc:.1f} / {100 * c['correct'].mean():.1f}；"
                         f"差值 {100 * (l_c2 - c2(c['conf'], c['correct'])):+.1f}（{100 * lo:+.1f}～{100 * hi:+.1f}）")

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "step22_multi_sample_v2.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step22_multi_sample_v2.txt")


if __name__ == "__main__":
    main()
