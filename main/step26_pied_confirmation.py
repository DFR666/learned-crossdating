import sys
from pathlib import Path

import numpy as np
import pandas as pd

from step7_classical_v3 import coverage_at
import step24_mixture_calibration as s24
import step25_absent_ring_gate_v2 as s25

# 实验 2：矮松（PIED）确认性检验的判定，全部按项目文档里事先写定的标准。
# 主要假设一（不含缺轮）：L=30、50、80 三个比较做 Holm 校正；L=50 和 L=80 须校正后 p < 0.05、95% 区间下限 > 0、
# 5 折中至少 4 折学习模型占优（三个种子平均后按折计）。主要假设二（混合层）：预期学习模型不优于经典方法，只描述。
# 次要分析：不分层校准（实验 1c 的代码与标准）；冻结的第二版门控（实验 1a 第二版的代码原样，测试集只运行一次）。
# 用法：在主项目中运行 python step26_pied_confirmation.py E:\research3\dendro_pied
NAME = "矮松 PIED"


def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(p) - rank) * p[i])
        adj[i] = min(1.0, run)
    return adj


def fold_wins(root, main, length):
    res, tidy = root / "data" / "results", root / "data" / "tidy"
    q = pd.read_csv(tidy / "queries.csv", dtype={"site": str, "series": str})
    q = q.merge(pd.read_csv(tidy / "label_check.csv"), on="query_id", how="left")
    q = q[(q["split"] == "test") & (q["label_ok"] == 1) & (q["length"] == length) & (q["n_zero_in_span"] == 0)]
    best = main[(main["length"] == length) & (main["stratum"] == "不含缺轮")]["best_classical"].iloc[0]
    cols = ["query_id", "method", "correct", "conf"]
    cl = pd.concat([pd.read_parquet(res / "classical_scores_v3.parquet")[cols],
                    pd.read_parquet(res / "extra_baselines.parquet")[cols]], ignore_index=True)
    cl = cl[cl["method"] == best].merge(q[["query_id", "fold"]], on="query_id")
    md = pd.read_parquet(res / "a_full_scores_v2.parquet")
    if "split_pred" in md.columns:
        md = md[md["split_pred"] == "test"]
    md = md[md["method"] == "learned"][["query_id", "seed", "correct", "conf"]].merge(q[["query_id", "fold"]], on="query_id")
    ids = set(cl["query_id"]) & set(md["query_id"])
    out = []
    for k in sorted(q["fold"].unique()):
        c = cl[(cl["fold"] == k) & cl["query_id"].isin(ids)]
        m = md[(md["fold"] == k) & md["query_id"].isin(ids)]
        c2 = coverage_at(c["conf"].to_numpy(float), c["correct"].to_numpy(float), 0.02)
        l2 = np.mean([coverage_at(g["conf"].to_numpy(float), g["correct"].to_numpy(float), 0.02) for _, g in m.groupby("seed")])
        out.append((k, len(c), l2, c2))
    return best, out


def main():
    root = Path(sys.argv[1]).resolve()
    data_dir = root / "data"
    main = pd.read_csv(data_dir / "results" / "tables" / "main_results.csv", encoding="utf-8-sig")
    main = main[main["region"] == "SW"]
    lines = [f"实验 2：{NAME} 确认性检验（按项目文档中事先写定的标准判定）", ""]

    # 主要假设一
    clean = main[main["stratum"] == "不含缺轮"].sort_values("length").reset_index(drop=True)
    clean["p_holm"] = holm(clean["p"])
    lines.append("主要假设一（不含缺轮；L=30、50、80 三个比较做 Holm 校正）：")
    verdict = True
    for r in clean.to_dict("records"):
        best, folds = fold_wins(root, main, int(r["length"]))
        won = sum(l2 > c2 for _, _, l2, c2 in folds)
        lines.append(f"  L={r['length']}（{int(r['n'])} 条，经典 {best}）：学习 {100 * r['learned_C@2%']:.1f} / 经典 "
                     f"{100 * r['best_C@2%']:.1f}，差值 {100 * r['diff_C@2%']:+.1f}"
                     f"（{100 * r['ci_low']:+.1f}～{100 * r['ci_high']:+.1f}），p {r['p']:.4f}，Holm 校正后 {r['p_holm']:.4f}；"
                     f"按折占优 {won}/5（" + "，".join(f"第{k}折 {100 * l2:.1f}/{100 * c2:.1f}" for k, _, l2, c2 in folds) + "）")
        if r["length"] in (50, 80):
            ok = r["p_holm"] < 0.05 and r["ci_low"] > 0 and won >= 4
            verdict &= ok
            lines.append(f"    L={r['length']} 判定：{'达标' if ok else '未达标'}（校正后 p<0.05：{r['p_holm'] < 0.05}；"
                         f"区间下限>0：{r['ci_low'] > 0}；至少 4 折占优：{won >= 4}）")
    lines.append(f"  主要假设一结论：{'通过' if verdict else '未通过'}")

    # 主要假设二
    lines.append("")
    lines.append("主要假设二（混合层；事先预期学习模型在 2% 误判率下不优于经典方法，只描述）：")
    for d in main[main["stratum"] == "全部"].sort_values("length").to_dict("records"):
        better = d["ci_low"] > 0
        lines.append(f"  L={d['length']}（{int(d['n'])} 条）：学习 {100 * d['learned_C@2%']:.1f} / 经典 {d['best_classical']} "
                     f"{100 * d['best_C@2%']:.1f}，差值 {100 * d['diff_C@2%']:+.1f}（{100 * d['ci_low']:+.1f}～{100 * d['ci_high']:+.1f}）"
                     f"→ {'学习模型显著更好，与预期不一致' if better else '与预期一致'}")

    # 次要分析一：不分层校准（实验 1c 的代码与标准）
    lines.append("")
    lines.append("次要分析一：不分层校准（实验 1c 的代码与判定标准）")
    rows, checks, sub = [], [], []
    s24.run_project(data_dir, {"SW": NAME}, sub, rows, checks)
    lines += sub + ["  自检："] + [f"    {c}" for c in checks] + ["  判定："] + [f"  {x}" for x in s24.decide(rows)]

    # 次要分析二：冻结的第二版门控（代码原样，测试集只运行一次）
    lines.append("")
    lines.append("次要分析二：冻结的第二版门控（实验 1a 第二版的代码与设置原样）")
    proj = s25.load_project(root, ["cal", "test"], False)
    df = s25.apply_gate(s25.calibrate_classical(s25.build_rows(proj)), "test")
    gate_lines, summary = [], []
    s25.evaluate(df, "test", NAME, gate_lines, summary)
    lines += gate_lines
    rng = np.random.default_rng(2026)
    t = df[(df["part"] == "test") & (df["label_ok"] == 1)]
    s = pd.DataFrame(summary)
    for length in (50, 80):
        mix = s[(s["length"] == length) & (s["stratum"] == "混合（全部）")].iloc[0]
        cln = s[(s["length"] == length) & (s["stratum"] == "不含缺轮")].iloc[0]
        g = t[t["length"] == length]
        lo, hi = s25.bootstrap_diff(g, rng)
        d1 = mix["学习·门控_C@2%"] - mix["学习·校准_C@2%"]
        d2 = mix["学习·门控_C@2%"] - mix["经典·门控_C@2%"]
        d4 = cln["学习·门控_C@2%"] - cln["学习·校准_C@2%"]
        lines.append(f"  L={length}：① 门控 − 不加门控 {100 * d1:+.1f}（{'满足' if d1 >= 0 else '未满足'}）；"
                     f"② 学习·门控 − 经典·门控 {100 * d2:+.1f}，95% 区间 {100 * lo:+.1f}～{100 * hi:+.1f}"
                     f"（{'满足' if d2 >= -0.02 else '未满足'}）；③ 区间上限 ≥0：{'满足' if hi >= 0 else '未满足'}；"
                     f"④ 不含缺轮层变化 {100 * d4:+.1f}（{'满足' if d4 >= -0.02 else '未满足'}）")

    text = "\n".join(lines)
    (root / "reports" / "step26_pied_confirmation.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"\n结果已写入 {root / 'reports' / 'step26_pied_confirmation.txt'}")


if __name__ == "__main__":
    main()
