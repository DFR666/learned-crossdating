import argparse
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
import step15_temporal_holdout as s15
import step15c_block_holdout as s15c

# 实验 3：哪一部分能推广到训练中没见过的年份（判定标准见项目文档“补充实验 3”）。
# 设计与第 15 步（早晚分割）和第 15c 步（交替年块）完全相同：训练子集、同量随机抽样和随机种子都照搬，
# 只是这次训练“只加权经典统计量”（组合）和“只用深度特征”两个对照模型；学习模型的结果直接读第 15、15c 步保存的文件。
# 在各项目文件夹中分别运行：python step27_holdout_controls.py（加 --quick 只用第 0 折、一个种子试跑，结果不能用）
RESULT_DIR = DATA_DIR / "results"
KINDS = ("combo", "deep")
N_BOOT = 1000
DESIGNS = {
    "早晚分割": dict(directions=s15.DIRECTIONS, select=s15.in_period, learned="temporal_holdout_scores.parquet"),
    "交替年块": dict(directions=s15c.DIRECTIONS, select=s15c.in_group, learned="block_holdout_scores.parquet"),
}


def subsets(design, d_i, region, k, s, tr, pool_tr):
    # 同量随机抽样与第 15、15c 步逐字相同，保证三种模型用的是同一批训练查询
    flag = 0 if region == "EA" else 1
    if design == "早晚分割":
        rng = np.random.default_rng([SPLIT_SEED, d_i, k, s, flag])
        return [pool_tr[i] for i in rng.choice(len(pool_tr), size=min(len(tr), len(pool_tr)), replace=False)]
    rng = np.random.default_rng([SPLIT_SEED, 7, d_i, k, s, flag])
    return s15c.matched_sample(pool_tr, tr, rng)


def run_training(quick):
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
    all_tr, all_va = prepare(train_q, lookup), prepare(val_q, lookup)
    folds = [0] if quick else list(range(N_FOLDS))
    seeds = SEEDS[:1] if quick else SEEDS
    rows = []
    for design, cfg in DESIGNS.items():
        for d_i, (name, g_tr, g_te) in enumerate(cfg["directions"]):
            tr_all = prepare(cfg["select"](train_q, g_tr), lookup)
            va_all = prepare(cfg["select"](val_q, g_tr), lookup)
            te_all = prepare(cfg["select"](queries[queries["split"] == "test"], g_te), lookup)
            for region in sorted(queries["region"].unique()):
                for k in folds:
                    pick = lambda items: [it for it in items if it["region"] == region and it["fold"] == k]
                    tr, va, te = pick(tr_all), pick(va_all), pick(te_all)
                    pool_tr, pool_va = pick(all_tr), pick(all_va)
                    for s in seeds:
                        rand_tr = subsets(design, d_i, region, k, s, tr, pool_tr)
                        for kind in KINDS:
                            for variant, t_items, v_items in (("外推", tr, va), ("同量随机", rand_tr, pool_va)):
                                t0 = time.time()
                                seed = SPLIT_SEED * 100 + k * 10 + s * 4 + 1
                                model, best, epochs, _ = train(kind, t_items, v_items, store, years, window, device, seed)
                                for qid, correct, conf in predict(model, te, store, years, window, device):
                                    rows.append((design, name, kind, variant, qid, s, correct, conf))
                                print(f"{design} {name} {kind} {variant} {region} 第 {k} 折 种子 {s}：训练查询 "
                                      f"{len(t_items)} 条，{epochs} 轮，{time.time() - t0:.0f} 秒", flush=True)
    out = pd.DataFrame(rows, columns=["design", "direction", "kind", "variant", "query_id", "seed", "correct", "conf"])
    return out.merge(queries, on="query_id"), queries


def c2_mean(frames):
    return float(np.mean([s15.c2(f["conf"], f["correct"]) for f in frames]))


def evaluate(ctrl, queries, quick):
    cols = ["query_id", "method", "correct", "conf"]
    parts = [pd.read_parquet(RESULT_DIR / "classical_scores_v3.parquet")[cols]]
    if (RESULT_DIR / "extra_baselines.parquet").exists():
        parts.append(pd.read_parquet(RESULT_DIR / "extra_baselines.parquet")[cols])
    classical = pd.concat(parts, ignore_index=True)
    classical = classical[classical["method"].isin(s15.POOL)].merge(queries, on="query_id")
    cells = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype={"site": str})[["site", "cell"]]
    seeds = sorted(ctrl["seed"].unique())
    rng = np.random.default_rng(SPLIT_SEED + 27)
    lines, table = [], []
    for design, cfg in DESIGNS.items():
        learned = pd.read_parquet(RESULT_DIR / cfg["learned"])
        for name, _, _ in cfg["directions"]:
            lines.append(f"[{design} {name}]")
            c = s15.a_stratum(ctrl[(ctrl["design"] == design) & (ctrl["direction"] == name)])
            lh = s15.a_stratum(learned[(learned["direction"] == name) & (learned["variant"] == "外推")])
            for (region, length), g in c.groupby(["region", "length"]):
                cv = s15.a_stratum(classical[(classical["split"] == "val") & (classical["region"] == region) &
                                             (classical["length"] == length)])
                best = max(s15.POOL, key=lambda m: s15.c2(cv.loc[cv["method"] == m, "conf"], cv.loc[cv["method"] == m, "correct"]))
                ids = set(g["query_id"]) & set(lh[(lh["region"] == region) & (lh["length"] == length)]["query_id"])
                base = classical[(classical["method"] == best) & classical["query_id"].isin(ids)]
                ids = sorted(ids & set(base["query_id"]))
                base = base.set_index("query_id").loc[ids]
                get = lambda df, s: df[df["seed"] == s].set_index("query_id").reindex(ids)
                sets = {(kind, v): [get(g[(g["kind"] == kind) & (g["variant"] == v)], s) for s in seeds]
                        for kind in KINDS for v in ("外推", "同量随机")}
                sets[("learned", "外推")] = [get(lh, s) for s in seeds]
                if any(f["conf"].isna().any() for fs in sets.values() for f in fs):
                    lines.append(f"  {region} L={length}：有查询缺少预测，跳过")
                    continue
                val = {key: c2_mean(fs) for key, fs in sets.items()}
                cl = s15.c2(base["conf"], base["correct"])
                cell_of = base[["site"]].merge(cells, on="site", how="left")["cell"].to_numpy()
                uniq = np.unique(cell_of)
                pos = {u: np.flatnonzero(cell_of == u) for u in uniq}
                boot = {"combo": [], "deep": []}
                for _ in range(0 if quick else N_BOOT):
                    sel = np.concatenate([pos[u] for u in rng.choice(uniq, size=len(uniq), replace=True)])
                    for kind in KINDS:
                        h = c2_mean([f.iloc[sel] for f in sets[(kind, "外推")]])
                        r = c2_mean([f.iloc[sel] for f in sets[(kind, "同量随机")]])
                        boot[kind].append(h - r)
                ci = {kind: (np.percentile(v, [2.5, 97.5]) if v else (np.nan, np.nan)) for kind, v in boot.items()}
                row = {"design": design, "direction": name, "region": region, "length": length, "n": len(ids),
                       "classical": best, "classical_c2": cl, "learned_h": val[("learned", "外推")],
                       "combo_h": val[("combo", "外推")], "combo_r": val[("combo", "同量随机")],
                       "deep_h": val[("deep", "外推")], "deep_r": val[("deep", "同量随机")]}
                table.append(row)
                lines.append(
                    f"  {region} L={length}（{len(ids)} 条）：C@2% 学习外推 {100 * row['learned_h']:.1f}；组合 外推/同量 "
                    f"{100 * row['combo_h']:.1f}/{100 * row['combo_r']:.1f}，差 {100 * (row['combo_h'] - row['combo_r']):+.1f}"
                    f"（{100 * ci['combo'][0]:+.1f}～{100 * ci['combo'][1]:+.1f}）；只用深度特征 外推/同量 "
                    f"{100 * row['deep_h']:.1f}/{100 * row['deep_r']:.1f}，差 {100 * (row['deep_h'] - row['deep_r']):+.1f}"
                    f"（{100 * ci['deep'][0]:+.1f}～{100 * ci['deep'][1]:+.1f}）；经典 {best} {100 * cl:.1f}")
            lines.append("")
    return pd.DataFrame(table), lines


def judge(t):
    out = ["按事先写定的标准判定（每个区域取 L=50、80，两种设计 × 两个方向，共 8 项）："]
    for region, g in t[t["length"].isin([50, 80])].groupby("region"):
        dc = 100 * (g["combo_h"] - g["combo_r"])
        dd = 100 * (g["deep_h"] - g["deep_r"])
        rule = ((g["combo_h"] >= g["classical_c2"] - 0.02) & (g["combo_h"] >= g["learned_h"])).sum()
        out.append(f"  {region}（{len(g)} 项）：组合 外推减同量中位数 {dc.median():+.1f}（3a 要求 ≥ −3：{'达标' if dc.median() >= -3 else '未达标'}）；"
                   f"只用深度特征 中位数 {dd.median():+.1f}（3b 要求 ≤ −5：{'达标' if dd.median() <= -5 else '未达标'}）；"
                   f"使用规则 {rule}/{len(g)} 项满足（要求至少 6 项：{'支持' if rule >= 6 else '不支持'}）")
    out.append("（白栎只作描述；花旗松的 3b 只作描述）")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="只用第 0 折、一个种子试跑，结果不能用")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ensure_dirs()
    t0 = time.time()
    ctrl, queries = run_training(args.quick)
    if not args.quick:
        ctrl.to_parquet(RESULT_DIR / "holdout_controls_scores.parquet", index=False)
    table, lines = evaluate(ctrl, queries, args.quick)
    head = ["实验 3：组合模型与只用深度特征的模型在时间外推中的表现" + ("（快速试跑，结果不能用）" if args.quick else ""),
            "设计、训练子集、同量随机抽样与随机种子都与第 15、15c 步相同；学习模型的外推结果读自第 15、15c 步；"
            "经典方法在验证集上按 C@2% 选出；针叶树只看不含缺轮的查询，白栎看全部；剔除标注不一致的查询；"
            f"三种模型都为种子平均；差值区间按网格整体重抽样 {N_BOOT} 次", ""]
    text = "\n".join(head + lines + judge(table) + [f"", f"用时 {(time.time() - t0) / 60:.1f} 分钟"])
    if not args.quick:
        table.to_csv(RESULT_DIR / "holdout_controls_summary.csv", index=False, encoding="utf-8-sig")
        (REPORT_DIR / "step27_holdout_controls.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
