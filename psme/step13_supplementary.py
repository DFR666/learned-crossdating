import json

import numpy as np
import pandas as pd

from config_v4 import BIN_WIDTH, DATA_DIR, REPORT_DIR, TIDY_DIR, ensure_dirs
from step5_preprocess_qc import haversine_km
from step7_classical_v2 import coverage_at
from step8b_train_eval import CLASSICAL

RESULT_DIR = DATA_DIR / "results"
N_CAL_BINS = 10
HIGH_CONF = 0.9


def c2(conf, correct):
    return coverage_at(np.asarray(conf, dtype=float), np.asarray(correct, dtype=float), 0.02)


def a_stratum(df):
    # A 关心的分层：东部全部；西部只看不含缺轮。同时剔除标注不一致的查询
    keep = (df["region"] == "EA") | (df["n_zero_in_span"] == 0)
    return df[keep & (df["label_ok"] == 1)].copy()


def metrics(cl, le):
    seeds = sorted(le["seed"].unique())
    lc2 = np.mean([c2(le.loc[le["seed"] == s, "conf"], le.loc[le["seed"] == s, "correct"]) for s in seeds])
    return {"n": len(cl),
            "classical_acc": cl["correct"].mean(), "learned_acc": le["correct"].mean(),
            "classical_c2": c2(cl["conf"], cl["correct"]), "learned_c2": lc2}


def breakdown(cl, le, col, name, lines):
    rows = []
    for (region, length), gc in cl.groupby(["region", "length"]):
        gl = le[(le["region"] == region) & (le["length"] == length)]
        lines.append(f"  {region} L={length}")
        for label in sorted(gc[col].unique(), key=lambda v: gc.loc[gc[col] == v, col + "_order"].iloc[0]):
            m = metrics(gc[gc[col] == label], gl[gl[col] == label])
            rows.append({"region": region, "length": length, name: label, **m})
            lines.append(f"    {label}（{m['n']} 条）：准确率 经典 {100 * m['classical_acc']:.1f}% / "
                         f"学习 {100 * m['learned_acc']:.1f}%；C@2% 经典 {100 * m['classical_c2']:.1f}% / "
                         f"学习 {100 * m['learned_c2']:.1f}%（差 {100 * (m['learned_c2'] - m['classical_c2']):+.1f}）")
    return pd.DataFrame(rows)


def fit_logistic(x, y, iters=50):
    # 两参数逻辑回归（牛顿法），把经典方法的置信度换算成“答对的概率”
    mu, sd = x.mean(), x.std() + 1e-9
    X = np.column_stack([np.ones(len(x)), (x - mu) / sd])
    w = np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        h = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(2)
        w += np.linalg.solve(h, X.T @ (y - p))
    return lambda v: 1 / (1 + np.exp(-(w[0] + w[1] * (np.asarray(v, dtype=float) - mu) / sd)))


def calibration(prob, correct):
    bins = np.minimum((prob * N_CAL_BINS).astype(int), N_CAL_BINS - 1)
    ece, rows = 0.0, []
    for b in range(N_CAL_BINS):
        m = bins == b
        if m.any():
            ece += abs(correct[m].mean() - prob[m].mean()) * m.mean()
            rows.append({"bin": b, "n": int(m.sum()), "mean_prob": float(prob[m].mean()),
                         "accuracy": float(correct[m].mean())})
    return ece, rows


def main():
    ensure_dirs()
    span = json.loads((TIDY_DIR / "eval_span.json").read_text(encoding="utf-8"))
    y0 = span["eval_start"]
    dt = {"site": str, "series": str}
    queries = pd.read_csv(TIDY_DIR / "queries.csv", dtype=dt)
    queries = queries.merge(pd.read_csv(TIDY_DIR / "label_check.csv"), on="query_id", how="left")

    learned = pd.read_parquet(RESULT_DIR / "a_full_scores.parquet")
    learned = a_stratum(learned[learned["method"] == "learned"])
    classical = pd.read_parquet(RESULT_DIR / "classical_scores_v3.parquet")
    classical = classical[classical["method"].isin(CLASSICAL)].merge(
        queries[["query_id", "label_ok"]], on="query_id", how="left")
    classical = a_stratum(classical)

    # 最好的经典方法：在验证集上按 C@2% 选（与第 10 步相同）
    best = {}
    for (region, length), g in classical[classical["split"] == "val"].groupby(["region", "length"]):
        best[(region, length)] = max(CLASSICAL, key=lambda m: c2(g.loc[g["method"] == m, "conf"],
                                                               g.loc[g["method"] == m, "correct"]))
    pick = lambda df: pd.concat([df[(df["region"] == r) & (df["length"] == L) & (df["method"] == m)]
                                 for (r, L), m in best.items()], ignore_index=True)
    cl_val = pick(classical[classical["split"] == "val"])
    cl_test = pick(classical[classical["split"] == "test"])
    # 两边只保留共同的查询，三个种子都要有预测
    n_seed = learned["seed"].nunique()
    full = learned.groupby("query_id")["seed"].nunique()
    common = set(full[full == n_seed].index) & set(cl_test["query_id"])
    cl_test = cl_test[cl_test["query_id"].isin(common)].copy()
    learned = learned[learned["query_id"].isin(common)].copy()

    lines = ["补充分析：只看 A 关心的分层（东部全部、西部不含缺轮），剔除标注不一致的查询；"
             "经典方法为验证集上选出的最好方法，学习模型为三个种子"]

    # 一、按年代
    # 分段起点与抽样时一致：从 y0 + L - 1 开始，每 50 年一段
    y1 = span["eval_end"]
    for df in (cl_test, learned):
        first = y0 + df["length"] - 1
        start = first + ((df["end_year"] - first) // BIN_WIDTH) * BIN_WIDTH
        stop = np.minimum(start + BIN_WIDTH - 1, y1)
        df["period"] = start.astype(str) + "–" + stop.astype(str)
        df["period_order"] = start
    lines.append("")
    lines.append(f"一、按最外圈年份每 {BIN_WIDTH} 年分段")
    breakdown(cl_test, learned, "period", "period", lines).to_csv(
        RESULT_DIR / "supp_by_period.csv", index=False)

    # 二、按参考条件分档：离最近参考站点的距离；查询年份范围内参考年表用到的站点数（中位数）
    sites = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype={"site": str})
    lm = pd.read_parquet(TIDY_DIR / "local_masters.parquet", columns=["split", "fold", "site", "year", "n_sites"])
    lm = lm[lm["split"] == "test"]
    n_ref = {(int(f), s_): g.sort_values("year")["n_sites"].to_numpy() for (f, s_), g in lm.groupby(["fold", "site"])}
    nearest, density = {}, {}
    for r in cl_test.drop_duplicates("query_id").itertuples(index=False):
        me = sites[sites["site"] == r.site].iloc[0]
        refs = sites[(sites["region"] == r.region) & (sites["fold"] != r.fold)]
        nearest[r.query_id] = float(haversine_km(me["lat"], me["lon"], refs["lat"].to_numpy(),
                                                 refs["lon"].to_numpy()).min())
        density[r.query_id] = float(np.median(n_ref[(int(r.fold), r.site)][r.first_year - y0:r.end_year - y0 + 1]))
    for key, values, unit, title in (("nearest", nearest, "km", "离最近参考站点的距离"),
                                     ("density", density, "个站点", "参考年表在查询年份内用到的站点数")):
        for df in (cl_test, learned):
            df[key] = df["query_id"].map(values)
        for region, g in cl_test.groupby("region"):
            q1, q2 = np.quantile(g.drop_duplicates("query_id")[key], [1 / 3, 2 / 3])
            names = [f"≤{q1:.0f} {unit}", f"{q1:.0f}–{q2:.0f} {unit}", f">{q2:.0f} {unit}"]
            for df in (cl_test, learned):
                m = df["region"] == region
                tier = np.where(df.loc[m, key] <= q1, 0, np.where(df.loc[m, key] <= q2, 1, 2))
                df.loc[m, key + "_tier"] = [names[t] for t in tier]
                df.loc[m, key + "_tier_order"] = tier
        lines.append("")
        lines.append(f"{'二' if key == 'nearest' else '三'}、按{title}分三档（各区域按三分位数切分）")
        breakdown(cl_test, learned, key + "_tier", key, lines).to_csv(
            RESULT_DIR / f"supp_by_{key}.csv", index=False)

    # 三、置信度校准：学习模型直接用 softmax 概率；经典方法先在验证集上用逻辑回归把置信度换成概率
    lines.append("")
    lines.append(f"四、置信度校准（ECE 越小越好；另列出置信度不低于 {HIGH_CONF} 的查询占比及其中的误判率）")
    cal_rows = []
    for (region, length), g in learned.groupby(["region", "length"]):
        prob, corr = g["conf"].to_numpy(), g["correct"].to_numpy().astype(float)
        ece_l, rows_l = calibration(prob, corr)
        cv = cl_val[(cl_val["region"] == region) & (cl_val["length"] == length)]
        ct = cl_test[(cl_test["region"] == region) & (cl_test["length"] == length)]
        f = fit_logistic(cv["conf"].to_numpy(dtype=float), cv["correct"].to_numpy(dtype=float))
        prob_c, corr_c = f(ct["conf"].to_numpy()), ct["correct"].to_numpy().astype(float)
        ece_c, rows_c = calibration(prob_c, corr_c)
        for src, rows in (("learned", rows_l), ("classical", rows_c)):
            for r in rows:
                cal_rows.append({"region": region, "length": length, "source": src, **r})
        hi_l, hi_c = prob >= HIGH_CONF, prob_c >= HIGH_CONF
        lines.append(
            f"  {region} L={length}：ECE 学习 {ece_l:.3f} / 经典（校准后）{ece_c:.3f}；"
            f"置信度≥{HIGH_CONF}：学习 占 {100 * hi_l.mean():.1f}%、误判 {100 * (1 - corr[hi_l].mean()) if hi_l.any() else 0:.1f}%；"
            f"经典 占 {100 * hi_c.mean():.1f}%、误判 {100 * (1 - corr_c[hi_c].mean()) if hi_c.any() else 0:.1f}%")
    pd.DataFrame(cal_rows).to_csv(RESULT_DIR / "supp_calibration.csv", index=False)

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "step13_supplementary.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step13_supplementary.txt，明细在 data/results/supp_*.csv")


if __name__ == "__main__":
    main()
