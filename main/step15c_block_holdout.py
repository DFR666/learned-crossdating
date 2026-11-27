import json
import os
import time
import warnings

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch

from config_v4 import DATA_DIR, N_FOLDS, REPORT_DIR, SPLIT_SEED, TIDY_DIR, ensure_dirs
from step8b_train_eval import load_masters, predict, prepare
from step10_a_full import SEEDS, train
from step15_temporal_holdout import POOL, a_stratum, c2
from step15b_holdout_diagnose import auroc, ece

RESULT_DIR = DATA_DIR / "results"
N_BOOT = 1000
# 交替的 100 年块：甲、乙两组都同时包含早期和晚期，年份互不重叠
BLOCKS = {"甲": ((1601, 1700), (1801, 1900)), "乙": ((1701, 1800), (1901, 2009))}
DIRECTIONS = (("甲训乙测", "甲", "乙"), ("乙训甲测", "乙", "甲"))


def in_group(df, group):
    keep = np.zeros(len(df), dtype=bool)
    for a, b in BLOCKS[group]:
        keep |= (df["first_year"].to_numpy() >= a) & (df["end_year"].to_numpy() <= b)
    return df[keep]


def matched_sample(pool_items, target_items, rng):
    # 同量随机对照：按片段长度分层，各长度抽取与外推训练集相同的条数
    out = []
    for length in sorted({it["length"] for it in target_items}):
        need = sum(1 for it in target_items if it["length"] == length)
        cand = [it for it in pool_items if it["length"] == length]
        pick = rng.choice(len(cand), size=min(need, len(cand)), replace=False)
        out += [cand[i] for i in pick]
    return out


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ensure_dirs()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    span = json.loads((TIDY_DIR / "eval_span.json").read_text(encoding="utf-8"))
    years = list(range(span["eval_start"], span["eval_end"] + 1))
    window = len(years)
    dt = {"site": str, "series": str}
    data = pd.read_parquet(TIDY_DIR / "bp_final.parquet")
    lookup = {k: (g["year"].to_numpy(), g["width"].to_numpy())
              for k, g in data.sort_values("year").groupby(["site", "series"], sort=False)}
    queries = pd.read_csv(TIDY_DIR / "queries.csv", dtype=dt)
    queries = queries.merge(pd.read_csv(TIDY_DIR / "label_check.csv"), on="query_id", how="left")
    train_q = pd.read_csv(TIDY_DIR / "train_queries.csv", dtype=dt)
    train_q = train_q[train_q["label_ok"] == 1]
    val_q = queries[(queries["split"] == "val") & (queries["label_ok"] == 1)]
    store = load_masters()

    all_tr = prepare(train_q, lookup)
    all_va = prepare(val_q, lookup)
    rows = []
    for d_i, (name, g_tr, g_te) in enumerate(DIRECTIONS):
        tr_all = prepare(in_group(train_q, g_tr), lookup)
        va_all = prepare(in_group(val_q, g_tr), lookup)
        te_all = prepare(in_group(queries[queries["split"] == "test"], g_te), lookup)
        for region in sorted(queries["region"].unique()):
            for k in range(N_FOLDS):
                def pick_items(items):
                    return [it for it in items if it["region"] == region and it["fold"] == k]
                tr, va, te = pick_items(tr_all), pick_items(va_all), pick_items(te_all)
                pool_tr, pool_va = pick_items(all_tr), pick_items(all_va)
                for s in SEEDS:
                    rng = np.random.default_rng([SPLIT_SEED, 7, d_i, k, s, 0 if region == "EA" else 1])
                    rand_tr = matched_sample(pool_tr, tr, rng)
                    for variant, t_items, v_items in (("外推", tr, va), ("同量随机", rand_tr, pool_va)):
                        t0 = time.time()
                        seed = SPLIT_SEED * 100 + k * 10 + s * 4 + 1
                        model, best, epochs, _ = train("learned", t_items, v_items, store, years, window, device, seed)
                        for qid, correct, conf in predict(model, te, store, years, window, device):
                            rows.append((name, variant, qid, s, correct, conf))
                        print(f"{name} {variant} {region} 第 {k} 折 种子 {s}：训练查询 {len(t_items)} 条，{epochs} 轮，"
                              f"{time.time() - t0:.0f} 秒", flush=True)

    held = pd.DataFrame(rows, columns=["direction", "variant", "query_id", "seed", "correct", "conf"]).merge(
        queries, on="query_id")
    held.to_parquet(RESULT_DIR / "block_holdout_scores.parquet", index=False)

    cols = ["query_id", "method", "correct", "conf"]
    parts = [pd.read_parquet(RESULT_DIR / "classical_scores_v3.parquet")[cols]]
    extra = RESULT_DIR / "extra_baselines.parquet"
    if extra.exists():
        parts.append(pd.read_parquet(extra)[cols])
    classical = pd.concat(parts, ignore_index=True)
    classical = classical[classical["method"].isin(POOL)].merge(queries, on="query_id")
    cells = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype={"site": str})[["site", "cell"]]

    blocks_txt = "；".join(f"{g}组 " + "、".join(f"{a}–{b}" for a, b in bl) for g, bl in BLOCKS.items())
    lines = [f"交替年块检验：{blocks_txt}；查询必须完全落在某一组的年块内；外推模型只用一组的训练查询训练（早停也只用同组的验证查询），"
             "在另一组的测试查询上评估；同量随机对照按片段长度分层、从全部年代的训练查询中抽取同样多的条数；"
             "只看东部全部、西部不含缺轮，剔除标注不一致的查询；C@2% 与差值区间按网格整体重抽样、对三个种子取平均",
             "每行先列 C@2%（外推 / 同量随机 / 经典）与外推减同量随机的区间，再列准确率 / AUROC / ECE（外推 → 同量随机）"]
    brng = np.random.default_rng(SPLIT_SEED + 7)
    for name, _, _ in DIRECTIONS:
        lines.append("")
        lines.append(f"[{name}]")
        d = a_stratum(held[held["direction"] == name])
        for (region, length), g in d.groupby(["region", "length"]):
            ids = sorted(set(g["query_id"]))
            cv = a_stratum(classical[(classical["split"] == "val") & (classical["region"] == region) &
                                     (classical["length"] == length)])
            best = max(POOL, key=lambda m: c2(cv.loc[cv["method"] == m, "conf"], cv.loc[cv["method"] == m, "correct"]))
            base = classical[(classical["method"] == best) & classical["query_id"].isin(ids)].set_index("query_id").loc[ids]
            h = {s: g[(g["variant"] == "外推") & (g["seed"] == s)].set_index("query_id").reindex(ids) for s in SEEDS}
            r = {s: g[(g["variant"] == "同量随机") & (g["seed"] == s)].set_index("query_id").reindex(ids) for s in SEEDS}
            if any(x[s]["conf"].isna().any() for x in (h, r) for s in SEEDS):
                lines.append(f"  {region} L={length}：有查询缺少预测，跳过")
                continue
            c_h = np.mean([c2(h[s]["conf"], h[s]["correct"]) for s in SEEDS])
            c_r = np.mean([c2(r[s]["conf"], r[s]["correct"]) for s in SEEDS])
            c_b = c2(base["conf"], base["correct"])
            cell_of = base[["site"]].merge(cells, on="site", how="left")["cell"].to_numpy()
            uniq = np.unique(cell_of)
            pos = {c: np.flatnonzero(cell_of == c) for c in uniq}
            diffs = []
            for _ in range(N_BOOT):
                sel = np.concatenate([pos[c] for c in brng.choice(uniq, size=len(uniq), replace=True)])
                diffs.append(np.mean([c2(h[s]["conf"].to_numpy()[sel], h[s]["correct"].to_numpy()[sel]) -
                                      c2(r[s]["conf"].to_numpy()[sel], r[s]["correct"].to_numpy()[sel]) for s in SEEDS]))
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            diag = lambda x: (np.mean([x[s]["correct"].mean() for s in SEEDS]),
                              np.nanmean([auroc(x[s]["conf"], x[s]["correct"]) for s in SEEDS]),
                              np.mean([ece(x[s]["conf"], x[s]["correct"]) for s in SEEDS]))
            dh, dr = diag(h), diag(r)
            lines.append(f"  {region} L={length}（测试 {len(ids)} 条）：C@2% {100 * c_h:.1f} / {100 * c_r:.1f} / "
                         f"{best} {100 * c_b:.1f}，外推减同量随机 {100 * (c_h - c_r):+.1f}（{100 * lo:+.1f}～{100 * hi:+.1f}）；"
                         f"准确率 {100 * dh[0]:.1f}→{100 * dr[0]:.1f}，AUROC {dh[1]:.2f}→{dr[1]:.2f}，"
                         f"ECE {dh[2]:.3f}→{dr[2]:.3f}；经典准确率 {100 * base['correct'].mean():.1f}")

    text = "\n".join(lines)
    print("\n" + text)
    (REPORT_DIR / "step15c_block_holdout.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step15c_block_holdout.txt")


if __name__ == "__main__":
    main()
