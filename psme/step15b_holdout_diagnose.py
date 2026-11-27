import warnings

import numpy as np
import pandas as pd

from config_v4 import DATA_DIR, REPORT_DIR, TIDY_DIR
from step7_classical_v2 import coverage_at
from step8b_train_eval import CLASSICAL
from step10_a_full import SEEDS
from step15_temporal_holdout import DIRECTIONS, POOL, a_stratum

RESULT_DIR = DATA_DIR / "results"


def c2(conf, correct):
    return coverage_at(np.asarray(conf, dtype=float), np.asarray(correct, dtype=float), 0.02)


def auroc(conf, correct):
    # 置信度区分“答对”与“答错”的能力（0.5 为随机，1 为完全分开）
    conf, correct = np.asarray(conf, dtype=float), np.asarray(correct, dtype=bool)
    pos, neg = correct.sum(), (~correct).sum()
    if pos == 0 or neg == 0:
        return np.nan
    ranks = pd.Series(conf).rank(method="average").to_numpy()
    return (ranks[correct].sum() - pos * (pos + 1) / 2) / (pos * neg)


def ece(conf, correct, bins=10):
    conf, correct = np.asarray(conf, dtype=float), np.asarray(correct, dtype=float)
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    return sum(abs(correct[idx == b].mean() - conf[idx == b].mean()) * (idx == b).mean()
               for b in range(bins) if (idx == b).any())


def summary(df):
    per_seed = [(d["correct"].mean(), c2(d["conf"], d["correct"]), auroc(d["conf"], d["correct"]),
                 ece(d["conf"], d["correct"])) for _, d in df.groupby("seed")]
    return np.nanmean(np.array(per_seed), axis=0)


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    dt = {"site": str, "series": str}
    queries = pd.read_csv(TIDY_DIR / "queries.csv", dtype=dt)
    queries = queries.merge(pd.read_csv(TIDY_DIR / "label_check.csv"), on="query_id", how="left")
    held = pd.read_parquet(RESULT_DIR / "temporal_holdout_scores.parquet")
    std_path = RESULT_DIR / "a_full_scores_v2.parquet"
    std = pd.read_parquet(std_path) if std_path.exists() else pd.read_parquet(RESULT_DIR / "a_full_scores.parquet")
    if "split_pred" in std.columns:
        std = std[std["split_pred"] == "test"]
    std = std[std["method"] == "learned"][["query_id", "seed", "correct", "conf"]]
    cols = ["query_id", "method", "correct", "conf"]
    parts = [pd.read_parquet(RESULT_DIR / "classical_scores_v3.parquet")[cols]]
    extra = RESULT_DIR / "extra_baselines.parquet"
    if extra.exists():
        parts.append(pd.read_parquet(extra)[cols])
    classical = pd.concat(parts, ignore_index=True)
    classical = classical[classical["method"].isin(POOL)].merge(queries, on="query_id")

    lines = ["时间外推检验的诊断：在同一批测试查询上，比较 top-1 准确率（能否找到正确位置）、"
             "AUROC（置信度能否把答对和答错的查询分开，0.5 为随机）、ECE（置信度与实际正确率的差距）和 C@2%；"
             "学习模型各项为三个种子的平均；只看东部全部、西部不含缺轮，剔除标注不一致的查询",
             "格式：准确率 / AUROC / ECE / C@2%（%）"]
    for name, _, _ in DIRECTIONS:
        lines.append("")
        lines.append(f"[{name}]")
        d = a_stratum(held[held["direction"] == name])
        for (region, length), g in d.groupby(["region", "length"]):
            ids = set(g["query_id"])
            cv = a_stratum(classical[(classical["split"] == "val") & (classical["region"] == region) &
                                     (classical["length"] == length)])
            best = max(POOL, key=lambda m: c2(cv.loc[cv["method"] == m, "conf"], cv.loc[cv["method"] == m, "correct"]))
            ct = classical[(classical["method"] == best) & classical["query_id"].isin(ids)]
            rows = {"外推": summary(g[g["variant"] == "外推"]),
                    "同量随机": summary(g[g["variant"] == "同量随机"]),
                    "正常": summary(std[std["query_id"].isin(ids)])}
            cl_acc, cl_c2 = ct["correct"].mean(), c2(ct["conf"], ct["correct"])
            cl_auc = auroc(ct["conf"], ct["correct"])
            text = "；".join(f"{k} {100 * v[0]:.1f}/{v[2]:.2f}/{v[3]:.3f}/{100 * v[1]:.1f}" for k, v in rows.items())
            lines.append(f"  {region} L={length}（{len(ids)} 条）：{text}；经典 {best} {100 * cl_acc:.1f}/{cl_auc:.2f}/—/{100 * cl_c2:.1f}")

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "step15b_holdout_diagnose.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step15b_holdout_diagnose.txt")


if __name__ == "__main__":
    main()
