import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

try:
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier
except ImportError:
    sys.exit("需要 scikit-learn：请先在 dendro 环境中运行 pip install scikit-learn，再重新运行本脚本")

# 实验 5：非深度的强基线（判定规则见项目文档“补充实验 5”）。
# 每条查询取 tBP 前 10 与 tHO 前 10 的候选位置并集，用 15 个人工特征和梯度提升树重新排序；
# 训练数据与学习模型相同（训练折的训练查询与训练参考年表），每个树种每折一个模型，设置事先固定、不调参。
# 用法：在 E:\research3 运行
#   python step29_gbm_baseline.py --main E:\research3\dendro --psme E:\research3\dendro_psme --pied E:\research3\dendro_pied
TOPK = 10
RISK = 0.02
N_BOOT = 2000
N_PERM = 10000
SEED = 2029
GBM = dict(learning_rate=0.05, max_iter=300, max_leaf_nodes=31, min_samples_leaf=50, l2_regularization=1.0,
           early_stopping=False, random_state=0)
FEATS = ["tBP", "tHO", "GLK", "CDI", "z_tBP", "z_tHO", "rank_tBP", "rank_tHO", "gap_tBP", "gap_tHO",
         "tBP_a", "tBP_b", "tHO_a", "tHO_b", "length"]


def bp_index(w):
    s = pd.Series(np.asarray(w, dtype=float))
    ma = s.rolling(5, center=True, min_periods=5).mean()
    return np.log(100.0 * s / ma).to_numpy()


def hollstein(w):
    w = np.asarray(w, dtype=float)
    out = np.full(len(w), np.nan)
    out[1:] = 100.0 * np.log(w[1:] / w[:-1])
    return out


def corr_rows(x, X):
    xc = x - x.mean()
    Xc = X - X.mean(axis=1, keepdims=True)
    den = np.sqrt((Xc ** 2).sum(axis=1) * (xc ** 2).sum())
    return np.where(den > 0, Xc @ xc / np.where(den > 0, den, 1.0), 0.0)


def t_from_r(r, n):
    r = np.clip(r, -0.999999, 0.999999)
    return r * np.sqrt(max(n - 2, 1)) / np.sqrt(1 - r ** 2)


def t_part(q, M, cols):
    v = ~np.isnan(q)
    v[~cols] = False
    return t_from_r(corr_rows(q[v], M[:, v]), v.sum())


def features(q_w, m_bp, m_ho):
    length = len(q_w)
    q_bp, q_ho = bp_index(q_w), hollstein(q_w)
    Mb, Mh = sliding_window_view(m_bp, length), sliding_window_view(m_ho, length)
    every = np.ones(length, dtype=bool)
    first = np.arange(length) < length // 2
    t_bp, t_ho = t_part(q_bp, Mb, every), t_part(q_ho, Mh, every)
    vh = ~np.isnan(q_ho)
    prod = np.sign(q_ho[vh]) * np.sign(Mh[:, vh])
    glk = ((prod > 0) + 0.5 * (prod == 0)).mean(axis=1)
    cand = np.unique(np.concatenate([np.argsort(-t_bp, kind="stable")[:TOPK], np.argsort(-t_ho, kind="stable")[:TOPK]]))
    rank_bp = (-t_bp).argsort(kind="stable").argsort(kind="stable") + 1
    rank_ho = (-t_ho).argsort(kind="stable").argsort(kind="stable") + 1
    sort_bp, sort_ho = np.sort(t_bp)[::-1], np.sort(t_ho)[::-1]
    gap = lambda t, srt, i: t[i] - (srt[1] if t[i] >= srt[0] else srt[0])
    tbp_a, tbp_b = t_part(q_bp, Mb, first), t_part(q_bp, Mb, ~first)
    tho_a, tho_b = t_part(q_ho, Mh, first), t_part(q_ho, Mh, ~first)
    X = np.column_stack([
        t_bp[cand], t_ho[cand], glk[cand], np.maximum(t_bp[cand], 0) * np.maximum(100 * glk[cand] - 50, 0),
        (t_bp[cand] - t_bp.mean()) / (t_bp.std() + 1e-9), (t_ho[cand] - t_ho.mean()) / (t_ho.std() + 1e-9),
        rank_bp[cand], rank_ho[cand], [gap(t_bp, sort_bp, i) for i in cand], [gap(t_ho, sort_ho, i) for i in cand],
        tbp_a[cand], tbp_b[cand], tho_a[cand], tho_b[cand], np.full(len(cand), length)])
    return cand, X, int(np.argmax(t_bp)), int(np.argmax(t_ho))


def coverage_at(conf, correct, risk=RISK):
    order = np.argsort(-conf, kind="stable")
    err = np.cumsum(1 - correct[order]) / np.arange(1, len(order) + 1)
    ok = np.flatnonzero(err <= risk)
    return 0.0 if len(ok) == 0 else (ok[-1] + 1) / len(order)


def pct_rank(x):
    return pd.Series(x).rank(method="average").to_numpy() / len(x)


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def load_project(root):
    tidy, res = root / "data" / "tidy", root / "data" / "results"
    span = json.loads((tidy / "eval_span.json").read_text(encoding="utf-8"))
    years = list(range(span["eval_start"], span["eval_end"] + 1))
    data = pd.read_parquet(tidy / "bp_final.parquet")
    lookup = {k: (g["year"].to_numpy(), g["width"].to_numpy())
              for k, g in data.sort_values("year").groupby(["site", "series"], sort=False)}
    dt = {"site": str, "series": str}
    q = pd.read_csv(tidy / "queries.csv", dtype=dt).merge(pd.read_csv(tidy / "label_check.csv"), on="query_id", how="left")
    tq = pd.read_csv(tidy / "train_queries.csv", dtype=dt)
    tq = tq[tq["label_ok"] == 1]
    store = {}
    lm = pd.read_parquet(tidy / "local_masters.parquet")
    for (split, region, fold, site), g in lm.groupby(["split", "region", "fold", "site"]):
        g = g.set_index("year").reindex(years)
        store[(split, region, int(fold), site)] = (g["bp"].to_numpy(), g["ho"].to_numpy())
    tm = pd.read_parquet(tidy / "train_masters.parquet")
    for (region, fold, site), g in tm.groupby(["region", "fold", "site"]):
        g = g.set_index("year").reindex(years)
        store[("train", region, int(fold), site)] = (g["bp"].to_numpy(), g["ho"].to_numpy())
    cells = dict(pd.read_csv(tidy / "site_folds.csv", dtype={"site": str})[["site", "cell"]].itertuples(index=False))
    cols = ["query_id", "method", "pred_end", "correct", "conf"]
    cl = pd.concat([pd.read_parquet(res / "classical_scores_v3.parquet")[cols],
                    pd.read_parquet(res / "extra_baselines.parquet")[cols]], ignore_index=True)
    path = res / "a_full_scores_v2.parquet"
    md = pd.read_parquet(path if path.exists() else res / "a_full_scores.parquet")
    if "split_pred" in md.columns:
        md = md[md["split_pred"] == "test"]
    main = pd.read_csv(res / "tables" / "main_results.csv", encoding="utf-8-sig")
    return dict(years=years, lookup=lookup, q=q, tq=tq, store=store, cells=cells, cl=cl, md=md, main=main)


def query_rows(proj, df, split):
    out = []
    for r in df.itertuples(index=False):
        yrs, w = proj["lookup"][(r.site, r.series)]
        w = w[(yrs >= r.first_year) & (yrs <= r.end_year) & (w > 0)].astype(float)
        m_bp, m_ho = proj["store"][(split, r.region, int(r.fold), r.site)]
        a = r.window_start - proj["years"][0]
        b = a + (r.window_end - r.window_start + 1)
        cand, X, i_bp, i_ho = features(w, m_bp[a:b], m_ho[a:b])
        first_end = r.window_start + r.length - 1
        out.append((int(r.query_id), cand, X, r.end_year - first_end, first_end, i_bp, i_ho))
    return out


def run_species(proj, region, log):
    q, tq = proj["q"], proj["tq"]
    test_q = q[(q["split"] == "test") & (q["region"] == region)]
    preds, checks = [], []
    for k in sorted(test_q["fold"].unique()):
        t0 = time.time()
        tr = query_rows(proj, tq[(tq["region"] == region) & (tq["fold"] == k)], "train")
        X = np.vstack([x for _, _, x, _, _, _, _ in tr])
        y = np.concatenate([(cand == ti).astype(int) for _, cand, _, ti, _, _, _ in tr])
        model = HistGradientBoostingClassifier(**GBM).fit(X, y)
        te = query_rows(proj, test_q[test_q["fold"] == k], "test")
        for qid, cand, Xq, ti, first_end, i_bp, i_ho in te:
            p = model.predict_proba(Xq)[:, 1]
            j = int(np.argmax(p))
            preds.append((qid, int(cand[j] == ti), float(p[j] / p.sum()), int(ti in cand)))
            checks.append((qid, first_end + i_bp, first_end + i_ho))
        log(f"  第 {k} 折：训练查询 {len(tr)} 条，测试 {len(te)} 条，{time.time() - t0:.0f} 秒")
    gb = pd.DataFrame(preds, columns=["query_id", "correct", "conf", "in_cand"])
    ck = pd.DataFrame(checks, columns=["query_id", "tBP", "tHO"]).melt("query_id", var_name="method", value_name="pred_mine")
    ref = proj["cl"][proj["cl"]["method"].isin(["tBP", "tHO"])][["query_id", "method", "pred_end"]]
    m = ck.merge(ref, on=["query_id", "method"])
    return gb, int((m["pred_mine"] != m["pred_end"]).sum()), len(m)


def compare(proj, region, length, stratum, gb, rng):
    q, cl, md, main = proj["q"], proj["cl"], proj["md"], proj["main"]
    sel = q[(q["split"] == "test") & (q["label_ok"] == 1) & (q["region"] == region) & (q["length"] == length)]
    if stratum == "不含缺轮":
        sel = sel[sel["n_zero_in_span"] == 0]
    best = main[(main["region"] == region) & (main["length"] == length) & (main["stratum"] == stratum)]["best_classical"].iloc[0]
    c = cl[(cl["method"] == best)].set_index("query_id")
    lm = md[md["method"] == "learned"]
    cm = md[md["method"] == "combo"]
    seeds = sorted(lm["seed"].unique())
    n_seed = lm[lm["query_id"].isin(sel["query_id"])].groupby("query_id")["seed"].nunique()
    ids = sorted(set(n_seed[n_seed == len(seeds)].index) & set(c.index) & set(gb["query_id"]) & set(sel["query_id"]))
    sel = sel.set_index("query_id").loc[ids]
    g = gb.set_index("query_id").loc[ids]
    L = [lm[lm["seed"] == s].set_index("query_id").loc[ids] for s in seeds]
    C = [cm[cm["seed"] == s].set_index("query_id").loc[ids] for s in seeds]
    c2 = lambda d: coverage_at(d["conf"].to_numpy(float), d["correct"].to_numpy(float))
    learned, combo = np.mean([c2(d) for d in L]), np.mean([c2(d) for d in C])
    gbm, classical = c2(g), c2(c.loc[ids])
    cell = np.array([proj["cells"].get(s) for s in sel["site"]])
    codes, names = pd.factorize(pd.Series(cell))
    g_conf, g_cor = pct_rank(g["conf"].to_numpy(float)), g["correct"].to_numpy(float)
    l_conf = [pct_rank(d["conf"].to_numpy(float)) for d in L]
    l_cor = [d["correct"].to_numpy(float) for d in L]

    def stat(idx=None, mask=None):
        idx = np.arange(len(ids)) if idx is None else idx
        vals = []
        for lc, lr in zip(l_conf, l_cor):
            if mask is None:
                a_c, a_r, b_c, b_r = lc, lr, g_conf, g_cor
            else:
                a_c, a_r = np.where(mask, g_conf, lc), np.where(mask, g_cor, lr)
                b_c, b_r = np.where(mask, lc, g_conf), np.where(mask, lr, g_cor)
            vals.append(coverage_at(a_c[idx], a_r[idx]) - coverage_at(b_c[idx], b_r[idx]))
        return float(np.mean(vals))

    obs = stat()
    pos = {j: np.flatnonzero(codes == j) for j in range(len(names))}
    boot = np.array([stat(np.concatenate([pos[j] for j in rng.integers(0, len(names), len(names))])) for _ in range(N_BOOT)])
    p_boot = min(1.0, max(2 * min((boot <= 0).mean(), (boot >= 0).mean()), 1 / N_BOOT))
    perm = np.array([stat(mask=(rng.random(len(names)) < 0.5)[codes]) for _ in range(N_PERM)])
    p_rand = (np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (N_PERM + 1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"length": length, "n": len(ids), "recall": float(g["in_cand"].mean()), "classical": best,
            "c_classical": classical, "c_combo": combo, "c_gbm": gbm, "c_learned": learned, "diff": obs,
            "ci_low": lo, "ci_high": hi, "p_boot": p_boot, "p_rand": p_rand}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--psme", required=True)
    ap.add_argument("--pied", required=True)
    args = ap.parse_args()
    t_all = time.time()
    lines = ["实验 5：非深度的强基线（梯度提升树重新排序，判定规则见项目文档“补充实验 5”）",
             f"scikit-learn {sklearn.__version__}；候选 = tBP 前 {TOPK} 与 tHO 前 {TOPK} 的并集；特征 {len(FEATS)} 个；"
             f"模型设置 {GBM}", "C@2% 依次为经典方法 / 组合模型 / 提升树 / 学习模型；学习与组合为三个种子平均；"
             f"差值为学习模型减提升树，区间为网格重抽样 {N_BOOT} 次，随机化检验 {N_PERM} 次", ""]
    log = lambda s: (print(s, flush=True), lines.append(s))
    plan = [("PIPO", Path(args.main), "SW", "不含缺轮"), ("QUAL", Path(args.main), "EA", "全部"),
            ("PSME", Path(args.psme), "SW", "不含缺轮"), ("PIED", Path(args.pied), "SW", "不含缺轮")]
    cache, rows = {}, []
    rng = np.random.default_rng(SEED)
    for sp, root, region, stratum in plan:
        if root not in cache:
            cache[root] = load_project(root.resolve())
        proj = cache[root]
        log(f"[{sp}]")
        gb, bad, total = run_species(proj, region, log)
        log(f"  自检：测试查询重算的 tBP、tHO 最佳位置 {total} 个，与第 7 步不一致 {bad} 个")
        for length in (30, 50, 80):
            r = compare(proj, region, length, stratum, gb, rng)
            r["species"] = sp
            rows.append(r)
            log(f"  L={length}（{r['n']} 条，经典 {r['classical']}；真实位置在候选中 {100 * r['recall']:.1f}%）：C@2% "
                f"{100 * r['c_classical']:.1f} / {100 * r['c_combo']:.1f} / {100 * r['c_gbm']:.1f} / {100 * r['c_learned']:.1f}；"
                f"学习减提升树 {100 * r['diff']:+.1f}（{100 * r['ci_low']:+.1f}～{100 * r['ci_high']:+.1f}），"
                f"重抽样 p {r['p_boot']:.4f}，随机化 p {r['p_rand']:.4f}")
        log("")
    t = pd.DataFrame(rows)
    fam = t[t["length"].isin([50, 80])].copy()
    fam["holm_boot"], fam["holm_rand"] = holm(fam["p_boot"]), holm(fam["p_rand"])
    lines.append("按事先写定的规则判定（8 个比较，Holm 校正；两种检验都 < 0.05 才算学习特征的价值超出人工特征）：")
    for r in fam.itertuples(index=False):
        ok = r.holm_boot < 0.05 and r.holm_rand < 0.05 and r.diff > 0
        lines.append(f"  {r.species} L={r.length}：差 {100 * r.diff:+.1f}；Holm 后 重抽样 {r.holm_boot:.4f}、随机化 {r.holm_rand:.4f}"
                     f" → {'支持' if ok else '不支持'}")
    lines.append(f"\n用时 {(time.time() - t_all) / 60:.1f} 分钟")
    text = "\n".join(lines)
    out = Path(args.main).resolve() / "reports" / "step29_gbm_baseline.txt"
    out.write_text(text, encoding="utf-8")
    t.to_csv(Path(args.main).resolve() / "data" / "results" / "gbm_baseline.csv", index=False, encoding="utf-8-sig")
    print("\n" + "\n".join(lines[-(len(fam) + 3):]))
    print(f"\n结果已写入 {out}")


if __name__ == "__main__":
    main()
