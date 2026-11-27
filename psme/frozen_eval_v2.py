import json
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch

from config_v4 import DATA_DIR, N_FOLDS, TIDY_DIR
from step6_masters_queries import hollstein, replace_zeros
from step7_classical_v2 import coverage_at, decide, score_query
from step7b_extra_baselines import cdi_like
from step8b_train_eval import CLASSICAL, Learned, load_masters, predict
from step10_a_full import SEEDS

RESULT_DIR = DATA_DIR / "results"
MODEL_DIR = DATA_DIR / "models"
POOL6 = CLASSICAL + ("vote", "CDI~")


def load_context():
    span = json.loads((TIDY_DIR / "eval_span.json").read_text(encoding="utf-8"))
    years = list(range(span["eval_start"], span["eval_end"] + 1))
    dt = {"site": str, "series": str}
    data = pd.read_parquet(TIDY_DIR / "bp_final.parquet").sort_values(["site", "series", "year"]).reset_index(drop=True)
    filled = data.groupby(["site", "series"], sort=False)["width"].transform(replace_zeros)
    data["ho"] = filled.groupby([data["site"], data["series"]], sort=False).transform(hollstein)
    sites = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype=dt)
    sites = sites[sites["site"].isin(data["site"].unique())].reset_index(drop=True)
    queries = pd.read_csv(TIDY_DIR / "queries.csv", dtype=dt)
    queries = queries.merge(pd.read_csv(TIDY_DIR / "label_check.csv"), on="query_id", how="left")
    lookup = {k: (g["year"].to_numpy(), g["width"].to_numpy()) for k, g in data.groupby(["site", "series"], sort=False)}
    return {"years": years, "data": data, "sites": sites, "queries": queries, "lookup": lookup, "store": load_masters()}


def a_stratum(df):
    keep = (df["region"] == "EA") | (df["n_zero_in_span"] == 0)
    return df[keep & (df["label_ok"] == 1)]


def c2(conf, correct):
    return coverage_at(np.asarray(conf, dtype=float), np.asarray(correct, dtype=float), 0.02)


def chosen_classical(queries):
    # 主分析中在验证集上选出的最好经典方法（六种方法，按 C@2%），每个区域、每种长度一个
    cols = ["query_id", "method", "correct", "conf"]
    cl = pd.concat([pd.read_parquet(RESULT_DIR / "classical_scores_v3.parquet")[cols],
                    pd.read_parquet(RESULT_DIR / "extra_baselines.parquet")[cols]], ignore_index=True)
    cl = a_stratum(cl[cl["method"].isin(POOL6)].merge(queries, on="query_id"))
    val = cl[cl["split"] == "val"]
    out = {}
    for (region, length), g in val.groupby(["region", "length"]):
        out[(region, length)] = max(POOL6, key=lambda m: c2(g.loc[g["method"] == m, "conf"], g.loc[g["method"] == m, "correct"]))
    return out


def classical_predict(widths, m_bp, m_ho, rng):
    # 四种基本统计量与近似 CDI；返回 方法 -> (位置下标, 置信度)
    sc = score_query(widths, m_bp, m_ho)
    out = {k: v for k, v in decide(sc, rng).items() if k in CLASSICAL}
    c = cdi_like(sc)
    i = int(np.argmax(c))
    out["CDI~"] = (i, float(c[i]))
    return out


def learned_predict(items, store, years, device):
    # 用保存的学习模型（每折三个种子）给 items 打分；items 的参考年表从 store 中按 (split, region, fold, site) 取
    window = len(years)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    rows = []
    by_key = {}
    for it in items:
        by_key.setdefault((it["region"], it["fold"]), []).append(it)
    for (region, k), part in sorted(by_key.items()):
        for s in SEEDS:
            model = Learned().to(device)
            model.load_state_dict(torch.load(MODEL_DIR / f"learned_{region}_fold{k}_seed{s}.pt", map_location=device))
            for qid, correct, conf in predict(model, part, store, years, window, device):
                rows.append((qid, s, correct, conf))
    return pd.DataFrame(rows, columns=["query_id", "seed", "correct", "conf"])


def bootstrap_diff(learned, classical, cells, rng, n_boot=1000):
    # learned：每个种子一列的 (置信度, 对错) 数组字典；classical：(置信度, 对错)；按网格整体重抽样，对各种子取平均
    uniq = np.unique(cells)
    pos = {c: np.flatnonzero(cells == c) for c in uniq}
    bconf, bcorr = classical
    diffs = []
    for _ in range(n_boot):
        sel = np.concatenate([pos[c] for c in rng.choice(uniq, size=len(uniq), replace=True)])
        b = c2(bconf[sel], bcorr[sel])
        diffs.append(np.mean([c2(lc[sel], lr[sel]) for lc, lr in learned.values()]) - b)
    return np.percentile(diffs, [2.5, 97.5])
