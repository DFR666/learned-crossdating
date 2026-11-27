import json
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch

from config_v4 import DATA_DIR, N_FOLDS, REPORT_DIR, SPLIT_SEED, TIDY_DIR, ensure_dirs
from step7_classical_v2 import coverage_at
from step8b_train_eval import CLASSICAL, load_masters, predict, prepare
from step10_a_full import SEEDS, train

RESULT_DIR = DATA_DIR / "results"
N_BOOT = 1000
POOL = CLASSICAL + ("vote", "CDI~")
EARLY_END = 1800     # 早期：最外圈年份不晚于 1800 年
LATE_START = 1851    # 晚期：最内圈年份不早于 1851 年，两段之间留出 50 年，测试片段与训练片段没有任何重叠年份
DIRECTIONS = (("早训晚测", "early", "late"), ("晚训早测", "late", "early"))


def in_period(df, period):
    if period == "early":
        return df[df["end_year"] <= EARLY_END]
    return df[df["first_year"] >= LATE_START]


def a_stratum(df):
    keep = (df["region"] == "EA") | (df["n_zero_in_span"] == 0)
    return df[keep & (df["label_ok"] == 1)]


def c2(conf, correct):
    return coverage_at(np.asarray(conf, dtype=float), np.asarray(correct, dtype=float), 0.02)


def main():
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
    store = load_masters()

    # 对照：从全部年代的训练查询中随机抽同样多的条数训练（早停用全部年代的验证查询），
    # 外推模型与它相比的差距只来自“训练时没见过测试年代”，不受训练量减少的影响
    all_tr = prepare(train_q, lookup)
    all_va = prepare(queries[(queries["split"] == "val") & (queries["label_ok"] == 1)], lookup)
    rows = []
    for d_i, (name, tr_period, te_period) in enumerate(DIRECTIONS):
        tr_items_all = prepare(in_period(train_q, tr_period), lookup)
        va_items_all = prepare(in_period(queries[(queries["split"] == "val") & (queries["label_ok"] == 1)], tr_period), lookup)
        te_items_all = prepare(in_period(queries[queries["split"] == "test"], te_period), lookup)
        for region in sorted(queries["region"].unique()):
            for k in range(N_FOLDS):
                tr = [it for it in tr_items_all if it["region"] == region and it["fold"] == k]
                va = [it for it in va_items_all if it["region"] == region and it["fold"] == k]
                te = [it for it in te_items_all if it["region"] == region and it["fold"] == k]
                pool_tr = [it for it in all_tr if it["region"] == region and it["fold"] == k]
                pool_va = [it for it in all_va if it["region"] == region and it["fold"] == k]
                for s in SEEDS:
                    rng = np.random.default_rng([SPLIT_SEED, d_i, k, s, 0 if region == "EA" else 1])
                    rand_tr = [pool_tr[i] for i in rng.choice(len(pool_tr), size=min(len(tr), len(pool_tr)), replace=False)]
                    for variant, t_items, v_items in (("外推", tr, va), ("同量随机", rand_tr, pool_va)):
                        t0 = time.time()
                        seed = SPLIT_SEED * 100 + k * 10 + s * 4 + 1
                        model, best, epochs, _ = train("learned", t_items, v_items, store, years, window, device, seed)
                        for qid, correct, conf in predict(model, te, store, years, window, device):
                            rows.append((name, variant, qid, s, correct, conf))
                        print(f"{name} {variant} {region} 第 {k} 折 种子 {s}：训练查询 {len(t_items)} 条，{epochs} 轮，"
                              f"验证损失 {best:.3f}，{time.time() - t0:.0f} 秒", flush=True)

    held = pd.DataFrame(rows, columns=["direction", "variant", "query_id", "seed", "correct", "conf"]).merge(
        queries, on="query_id")
    held.to_parquet(RESULT_DIR / "temporal_holdout_scores.parquet", index=False)

    # 正常训练的学习模型（第 10 步，训练查询覆盖全部年代）与经典方法，都在同一批测试查询上比较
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
    cells = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype={"site": str})[["site", "cell"]]

    lines = [f"时间外推检验：早期 = 最外圈年份不晚于 {EARLY_END} 年，晚期 = 最内圈年份不早于 {LATE_START} 年，"
             "两段没有重叠年份；外推模型只用其中一段的训练查询训练（早停也只用同一段的验证查询），在另一段的测试查询上评估；"
             "同量随机为对照：从全部年代的训练查询中随机抽取同样多的条数训练，用来排除训练量减少的影响；"
             "正常模型为第 10 步的学习模型；经典方法在验证集上按 C@2% 选出；只看东部全部、西部不含缺轮，剔除标注不一致的查询；"
             "差值区间按网格整体重抽样、对三个种子取平均"]
    brng = np.random.default_rng(SPLIT_SEED + 5)
    for name, tr_period, te_period in DIRECTIONS:
        lines.append("")
        lines.append(f"[{name}]")
        h_dir = a_stratum(held[(held["direction"] == name) & (held["variant"] == "外推")])
        r_dir = a_stratum(held[(held["direction"] == name) & (held["variant"] == "同量随机")])
        for (region, length), g in h_dir.groupby(["region", "length"]):
            ids = sorted(set(g["query_id"]))
            gr = r_dir[(r_dir["region"] == region) & (r_dir["length"] == length)]
            cv = a_stratum(classical[(classical["split"] == "val") & (classical["region"] == region) &
                                     (classical["length"] == length)])
            best = max(POOL, key=lambda m: c2(cv.loc[cv["method"] == m, "conf"], cv.loc[cv["method"] == m, "correct"]))
            base = classical[(classical["method"] == best) & classical["query_id"].isin(ids)].set_index("query_id").loc[ids]
            h = {s: g[g["seed"] == s].set_index("query_id").reindex(ids) for s in SEEDS}
            r = {s: gr[gr["seed"] == s].set_index("query_id").reindex(ids) for s in SEEDS}
            n = {s: std[std["seed"] == s].set_index("query_id").reindex(ids) for s in SEEDS}
            if any(x[s]["conf"].isna().any() for x in (h, r, n) for s in SEEDS):
                lines.append(f"  {region} L={length}：有查询缺少预测，跳过")
                continue
            c_h = [c2(h[s]["conf"], h[s]["correct"]) for s in SEEDS]
            c_r = [c2(r[s]["conf"], r[s]["correct"]) for s in SEEDS]
            c_n = [c2(n[s]["conf"], n[s]["correct"]) for s in SEEDS]
            c_b = c2(base["conf"], base["correct"])

            cell_of = base[["site"]].merge(cells, on="site", how="left")["cell"].to_numpy()
            uniq = np.unique(cell_of)
            pos = {c: np.flatnonzero(cell_of == c) for c in uniq}
            d_hr, d_hb = [], []
            for _ in range(N_BOOT):
                sel = np.concatenate([pos[c] for c in brng.choice(uniq, size=len(uniq), replace=True)])
                hv = [c2(h[s]["conf"].to_numpy()[sel], h[s]["correct"].to_numpy()[sel]) for s in SEEDS]
                rv = [c2(r[s]["conf"].to_numpy()[sel], r[s]["correct"].to_numpy()[sel]) for s in SEEDS]
                bv = c2(base["conf"].to_numpy()[sel], base["correct"].to_numpy()[sel])
                d_hr.append(np.mean(hv) - np.mean(rv))
                d_hb.append(np.mean(hv) - bv)
            lo1, hi1 = np.percentile(d_hr, [2.5, 97.5])
            lo2, hi2 = np.percentile(d_hb, [2.5, 97.5])
            lines.append(
                f"  {region} L={length}（测试 {len(ids)} 条）：C@2% 外推 {100 * np.mean(c_h):.1f}±{100 * np.std(c_h):.1f}，"
                f"同量随机 {100 * np.mean(c_r):.1f}，正常模型 {100 * np.mean(c_n):.1f}，经典 {best} {100 * c_b:.1f}；"
                f"外推减同量随机 {100 * (np.mean(c_h) - np.mean(c_r)):+.1f}（{100 * lo1:+.1f}～{100 * hi1:+.1f}），"
                f"外推减经典 {100 * (np.mean(c_h) - c_b):+.1f}（{100 * lo2:+.1f}～{100 * hi2:+.1f}）")

    text = "\n".join(lines)
    print("\n" + text)
    (REPORT_DIR / "step15_temporal_holdout.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step15_temporal_holdout.txt")


if __name__ == "__main__":
    main()
