import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# 实验 7a：基准内真正的历史建筑木材（判定规则见项目文档“补充实验 7”）。不训练模型，只读已有的测试预测。
# 历史木材 = 下列站点中最外圈年份不晚于 1900 年的序列；对照 = 其他站点最外圈不早于 1950 年的活树序列；
# 两组都只取片段最外圈不晚于 1900 年的测试查询。
# 用法：在 E:\research3 运行  python step31_historic_timbers.py --main E:\research3\dendro --psme E:\research3\dendro_psme
HISTORIC = {
    "QUAL": {"ar001", "ar002", "ar005", "ar007", "ar059", "va041", "wv017", "wv018", "wv019", "wv020", "wv023",
             "wv025", "wv026", "wv028", "wv029", "wv030", "wv031"},
    "PSME": {"ut523"},
    "PIPO": {"nm597", "nm603"},
}
HIST_LAST, LIVE_FIRST, QUERY_LAST = 1900, 1950, 1900
N_BOOT = 2000
SEED = 2031


def coverage_at(conf, correct, risk=0.02):
    order = np.argsort(-conf, kind="stable")
    err = np.cumsum(1 - correct[order]) / np.arange(1, len(order) + 1)
    ok = np.flatnonzero(err <= risk)
    return 0.0 if len(ok) == 0 else (ok[-1] + 1) / len(order)


def load(root):
    tidy, res = root / "data" / "tidy", root / "data" / "results"
    q = pd.read_csv(tidy / "queries.csv", dtype={"site": str, "series": str})
    q = q.merge(pd.read_csv(tidy / "label_check.csv"), on="query_id", how="left")
    q = q[(q["split"] == "test") & (q["label_ok"] == 1)]
    data = pd.read_parquet(tidy / "bp_final.parquet", columns=["site", "series", "year", "width"])
    last = data[data["width"].notna()].groupby(["site", "series"])["year"].max().rename("series_last").reset_index()
    q = q.merge(last, on=["site", "series"], how="left")
    q = q.merge(pd.read_csv(tidy / "site_folds.csv", dtype={"site": str})[["site", "cell"]], on="site", how="left")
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


def evaluate(sel, cl, md, best, rng):
    seeds = sorted(md["seed"].unique())
    c = cl[cl["method"] == best].set_index("query_id")
    n_seed = md[md["query_id"].isin(sel["query_id"])].groupby("query_id")["seed"].nunique()
    ids = sorted(set(n_seed[n_seed == len(seeds)].index) & set(c.index) & set(sel["query_id"]))
    if len(ids) < 5:
        return None
    s = sel.set_index("query_id").loc[ids]
    cc = c.loc[ids]
    L = [md[md["seed"] == k].set_index("query_id").loc[ids] for k in seeds]
    conf_c, cor_c = cc["conf"].to_numpy(float), cc["correct"].to_numpy(float)
    conf_l = [d["conf"].to_numpy(float) for d in L]
    cor_l = [d["correct"].to_numpy(float) for d in L]

    def diff(idx):
        return np.mean([coverage_at(a[idx], b[idx]) for a, b in zip(conf_l, cor_l)]) - coverage_at(conf_c[idx], cor_c[idx])

    codes, names = pd.factorize(s["cell"])
    pos = {j: np.flatnonzero(codes == j) for j in range(len(names))}
    allidx = np.arange(len(ids))
    boot = [diff(np.concatenate([pos[j] for j in rng.integers(0, len(names), len(names))])) for _ in range(N_BOOT)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"n": len(ids), "sites": int(s["site"].nunique()), "cells": len(names),
            "c_learned": float(np.mean([coverage_at(a, b) for a, b in zip(conf_l, cor_l)])),
            "c_classical": coverage_at(conf_c, cor_c), "diff": diff(allidx), "lo": lo, "hi": hi,
            "acc_learned": float(np.mean([b.mean() for b in cor_l])), "acc_classical": float(cor_c.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--psme", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)
    plan = [("QUAL", Path(args.main), "EA", "全部"), ("PIPO", Path(args.main), "SW", "不含缺轮"),
            ("PSME", Path(args.psme), "SW", "不含缺轮")]
    cache, rows = {}, []
    lines = ["实验 7a：基准内的历史建筑木材（按项目文档事先写定的定义与判读规则）",
             f"历史木材 = 指定站点中最外圈不晚于 {HIST_LAST} 年的序列；对照 = 其他站点最外圈不早于 {LIVE_FIRST} 年的活树序列；"
             f"两组都只取片段最外圈不晚于 {QUERY_LAST} 年的测试查询；剔除标注不一致；针叶树只看不含缺轮的查询；"
             f"学习模型为三个种子的平均；差值为学习模型减经典方法，区间按网格整体重抽样 {N_BOOT} 次", ""]
    for sp, root, region, stratum in plan:
        if root not in cache:
            cache[root] = load(root.resolve())
        q, cl, md, main = cache[root]
        q = q[q["region"] == region]
        if stratum == "不含缺轮":
            q = q[q["n_zero_in_span"] == 0]
        hist = q[q["site"].isin(HISTORIC[sp]) & (q["series_last"] <= HIST_LAST) & (q["end_year"] <= QUERY_LAST)]
        live = q[~q["site"].isin(HISTORIC[sp]) & (q["series_last"] >= LIVE_FIRST) & (q["end_year"] <= QUERY_LAST)]
        found = sorted(set(hist["site"]))
        lines.append(f"[{sp}] 历史木材查询来自 {len(found)} 个站点（{', '.join(found) if found else '无'}），"
                     f"{hist['series'].nunique()} 条序列；对照查询来自 {live['site'].nunique()} 个站点")
        for length in (30, 50, 80):
            best = main[(main["region"] == region) & (main["length"] == length) & (main["stratum"] == stratum)]["best_classical"].iloc[0]
            res = {}
            for name, sel in (("历史木材", hist[hist["length"] == length]), ("活树对照", live[live["length"] == length])):
                r = evaluate(sel, cl, md, best, rng)
                res[name] = r
                if r is None:
                    lines.append(f"  L={length} {name}：查询不足 5 条，不评价")
                    continue
                rows.append({"species": sp, "length": length, "group": name, "classical": best, **r})
                lines.append(f"  L={length} {name}（{r['n']} 条，{r['cells']} 个网格）：C@2% 学习 {100 * r['c_learned']:.1f} / "
                             f"经典 {best} {100 * r['c_classical']:.1f}，差 {100 * r['diff']:+.1f}（{100 * r['lo']:+.1f}～{100 * r['hi']:+.1f}）；"
                             f"准确率 学习 {100 * r['acc_learned']:.1f} / 经典 {100 * r['acc_classical']:.1f}")
            h, c = res.get("历史木材"), res.get("活树对照")
            if sp == "QUAL" and length in (50, 80) and h and c:
                same = np.sign(h["diff"]) == np.sign(c["diff"])
                inside = h["lo"] <= c["diff"] <= h["hi"]
                lines.append(f"    判读：{'一致' if same and inside else '不一致'}（同号：{bool(same)}；历史木材区间包含对照估计：{bool(inside)}）")
        lines.append("")
    text = "\n".join(lines)
    out = Path(args.main).resolve() / "reports" / "step31_historic_timbers.txt"
    out.write_text(text, encoding="utf-8")
    pd.DataFrame(rows).to_csv(Path(args.main).resolve() / "data" / "results" / "historic_timbers.csv",
                              index=False, encoding="utf-8-sig")
    print(text)
    print(f"结果已写入 {out}")


if __name__ == "__main__":
    main()
