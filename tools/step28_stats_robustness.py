import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# 实验 4：统计推断加固与权重诊断（判定规则见项目文档“补充实验 4”）。不训练模型，只读各项目已保存的结果。
# 用法：在 E:\research3 运行
#   python step28_stats_robustness.py --main E:\research3\dendro --psme E:\research3\dendro_psme --pied E:\research3\dendro_pied
N_PERM = 10000
RISK = 0.02
SEED = 2028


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


def load(root):
    tidy, res = root / "data" / "tidy", root / "data" / "results"
    q = pd.read_csv(tidy / "queries.csv", dtype={"site": str, "series": str})
    q = q.merge(pd.read_csv(tidy / "label_check.csv"), on="query_id", how="left")
    q = q[(q["split"] == "test") & (q["label_ok"] == 1)]
    cells = pd.read_csv(tidy / "site_folds.csv", dtype={"site": str})[["site", "cell"]]
    q = q.merge(cells, on="site", how="left")
    cols = ["query_id", "method", "correct", "conf"]
    cl = pd.concat([pd.read_parquet(res / "classical_scores_v3.parquet")[cols],
                    pd.read_parquet(res / "extra_baselines.parquet")[cols]], ignore_index=True)
    path = res / "a_full_scores_v2.parquet"
    md = pd.read_parquet(path if path.exists() else res / "a_full_scores.parquet")
    if "split_pred" in md.columns:
        md = md[md["split_pred"] == "test"]
    md = md[md["method"] == "learned"][["query_id", "seed", "correct", "conf"]]
    main = pd.read_csv(res / "tables" / "main_results.csv", encoding="utf-8-sig")
    return q, cl, md, main


def compare(proj, region, length, stratum, rng):
    q, cl, md, main = proj
    sel = q[(q["region"] == region) & (q["length"] == length)]
    if stratum == "不含缺轮":
        sel = sel[sel["n_zero_in_span"] == 0]
    ref = main[(main["region"] == region) & (main["length"] == length) & (main["stratum"] == stratum)].iloc[0]
    best = ref["best_classical"]
    seeds = sorted(md["seed"].unique())
    c = cl[(cl["method"] == best) & cl["query_id"].isin(sel["query_id"])].set_index("query_id")
    m = md[md["query_id"].isin(sel["query_id"])]
    n_seed = m.groupby("query_id")["seed"].nunique()
    ids = sorted(set(n_seed[n_seed == len(seeds)].index) & set(c.index))
    sel = sel.set_index("query_id").loc[ids]
    c_conf, c_cor = pct_rank(c.loc[ids, "conf"].to_numpy(float)), c.loc[ids, "correct"].to_numpy(float)
    l_conf, l_cor = [], []
    for s in seeds:
        ms = m[m["seed"] == s].set_index("query_id").loc[ids]
        l_conf.append(pct_rank(ms["conf"].to_numpy(float)))
        l_cor.append(ms["correct"].to_numpy(float))
    cell_codes, cell_names = pd.factorize(sel["cell"])
    fold = sel["fold"].to_numpy()

    def stat(mask=None, keep=None):
        idx = np.arange(len(ids)) if keep is None else np.flatnonzero(keep)
        vals = []
        for lc, lr in zip(l_conf, l_cor):
            if mask is None:
                a_c, a_r, b_c, b_r = lc, lr, c_conf, c_cor
            else:
                a_c, a_r = np.where(mask, c_conf, lc), np.where(mask, c_cor, lr)
                b_c, b_r = np.where(mask, lc, c_conf), np.where(mask, lr, c_cor)
            vals.append(coverage_at(a_c[idx], a_r[idx]) - coverage_at(b_c[idx], b_r[idx]))
        return float(np.mean(vals))

    obs = stat()
    perm = np.array([stat((rng.random(len(cell_names)) < 0.5)[cell_codes]) for _ in range(N_PERM)])
    p_rand = (np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (N_PERM + 1)
    loco = [stat(keep=cell_codes != j) for j in range(len(cell_names))]
    wins = 0
    for k in np.unique(fold):
        keep = fold == k
        l2 = np.mean([coverage_at(lc[keep], lr[keep]) for lc, lr in zip(l_conf, l_cor)])
        wins += int(l2 > coverage_at(c_conf[keep], c_cor[keep]))
    return {"region": region, "length": length, "stratum": stratum, "n": len(ids), "cells": len(cell_names),
            "classical": best, "diff": obs, "diff_main": float(ref["diff_C@2%"]), "ci_low": float(ref["ci_low"]),
            "ci_high": float(ref["ci_high"]), "p_boot": float(ref["p"]), "p_rand": float(p_rand),
            "loco_min": float(min(loco)), "loco_max": float(max(loco)),
            "sign_flips": int(sum(np.sign(x) != np.sign(obs) for x in loco)), "folds_won": wins,
            "folds": int(len(np.unique(fold)))}


def weights(root, region, name):
    rows = []
    for p in sorted((root / "data" / "models").glob(f"learned_{region}_fold*_seed*.pt")):
        sd = torch.load(p, map_location="cpu")
        a, b = float(sd["alpha"]), sd["beta"].numpy().astype(float)
        rows.append([a, *b, (np.abs(b).sum()) / (abs(a) + np.abs(b).sum())])
    w = np.array(rows)
    if len(w) == 0:
        return f"  {name}：没有找到模型文件"
    m, s = w.mean(axis=0), w.std(axis=0)
    return (f"  {name}（{len(w)} 个模型）：α {m[0]:.2f}±{s[0]:.2f}；β(tBP) {m[1]:.2f}±{s[1]:.2f}；β(tHO) {m[2]:.2f}±{s[2]:.2f}；"
            f"β(z_GLK) {m[3]:.2f}±{s[3]:.2f}；经典部分占比 {m[4]:.2f}±{s[4]:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--psme", required=True)
    ap.add_argument("--pied", required=True)
    args = ap.parse_args()
    roots = {"main": Path(args.main).resolve(), "psme": Path(args.psme).resolve(), "pied": Path(args.pied).resolve()}
    plan = [("PIPO", "main", "SW", "不含缺轮"), ("QUAL", "main", "EA", "全部"),
            ("PSME", "psme", "SW", "不含缺轮"), ("PIED", "pied", "SW", "不含缺轮")]
    data = {k: load(v) for k, v in roots.items()}
    rng = np.random.default_rng(SEED)
    rows = []
    for sp, key, region, stratum in plan:
        for length in (30, 50, 80):
            r = compare(data[key], region, length, stratum, rng)
            r["species"] = sp
            rows.append(r)
            print(f"{sp} L={length} 完成", flush=True)
    t = pd.DataFrame(rows)

    def family(mask, label):
        f = t[mask].copy()
        f["holm_boot"], f["holm_rand"] = holm(f["p_boot"]), holm(f["p_rand"])
        out = [f"[{label}]（{len(f)} 个比较）"]
        for r in f.itertuples(index=False):
            both = r.holm_boot < 0.05 and r.holm_rand < 0.05
            out.append(f"  {r.species} L={r.length}：差 {100 * r.diff:+.1f}；重抽样 p {r.p_boot:.4f}（Holm {r.holm_boot:.4f}），"
                       f"随机化 p {r.p_rand:.4f}（Holm {r.holm_rand:.4f}）→ {'两者都显著' if both else '不能写为显著'}")
        return out

    lines = ["实验 4：统计推断加固与权重诊断（按项目文档“补充实验 4”事先写定的规则）",
             f"按格随机化检验：每个网格以 1/2 的概率整体交换两种方法的预测（置信度先换成各自的百分位），{N_PERM} 次，双侧；"
             "统计量为学习模型三个种子平均的 C@2% 减经典方法的 C@2%；针叶树为不含缺轮的查询，白栎为全部查询", ""]
    lines.append("一、自检（本脚本算出的差值应与各项目主结果表一致）：最大相差 "
                 f"{100 * (t['diff'] - t['diff_main']).abs().max():.3f} 个百分点")
    lines.append("")
    lines.append("二、显著性（规则：网格重抽样与随机化检验 Holm 校正后都 < 0.05，才写为显著）")
    primary = t["species"].isin(["PIPO", "QUAL", "PSME"]) & t["length"].isin([50, 80])
    lines += family(primary, "主分析六个比较")
    lines += family(t["species"].isin(["PIPO", "QUAL", "PSME"]), "敏感性：加入 L=30 的九个比较")
    lines += family(t["species"] == "PIED", "矮松事先写定的三个比较")
    lines.append("")
    lines.append("三、按折占优与逐个去掉一个网格")
    for r in t.itertuples(index=False):
        lines.append(f"  {r.species} L={r.length}（{r.n} 条，{r.cells} 个网格，经典 {r.classical}）：按折占优 {r.folds_won}/{r.folds}；"
                     f"去掉一个网格后差值范围 {100 * r.loco_min:+.1f}～{100 * r.loco_max:+.1f}，变号 {r.sign_flips} 次")
    lines.append("")
    lines.append("四、权重诊断（学习模型的 α 与 β；经典部分占比 = (|β₁|+|β₂|+|β₃|)/(|α|+|β₁|+|β₂|+|β₃|)）")
    for sp, key, region, _ in plan:
        lines.append(weights(roots[key], region, sp))
    text = "\n".join(lines)
    out = roots["main"] / "reports" / "step28_stats_robustness.txt"
    out.write_text(text, encoding="utf-8")
    t.to_csv(roots["main"] / "data" / "results" / "stats_robustness.csv", index=False, encoding="utf-8-sig")
    print(text)
    print(f"\n结果已写入 {out}")


if __name__ == "__main__":
    main()
