import json
import time
import warnings

import numpy as np
import pandas as pd

from config_v4 import DATA_DIR, REPORT_DIR, SPLIT_SEED, TIDY_DIR, ensure_dirs
from step5_preprocess_qc import bp_index
from step6_masters_queries import hollstein, replace_zeros
from step8b_train_eval import CLASSICAL, load_masters
from step9_b_alignment import zscore
from step11_b_v3 import TRANSFORMS
from step16_calibration_v2 import calibration_masters
from step19_a_plus_b import MAX_EDITS, SHIFT, c2, fit_two_part, realign, stratum

RESULT_DIR = DATA_DIR / "results"
TRANSFORM = "BP+HO"
PENALTIES = (8, 16, 24, 32)
TAUS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, np.inf)
SCHEMES = ("学习置信度", "两部分回归")
ZERO_FREE_TOLERANCE = 0.02
POOL6 = CLASSICAL + ("vote", "CDI~")
N_BOOT = 1000
STRATA = ("全部", "不含缺轮", "含缺轮")


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ensure_dirs()
    span = json.loads((TIDY_DIR / "eval_span.json").read_text(encoding="utf-8"))
    years = list(range(span["eval_start"], span["eval_end"] + 1))
    y0, y1 = years[0], years[-1]
    dt = {"site": str, "series": str}

    data = pd.read_parquet(TIDY_DIR / "bp_final.parquet").sort_values(["site", "series", "year"]).reset_index(drop=True)
    filled = data.groupby(["site", "series"], sort=False)["width"].transform(replace_zeros)
    data["ho"] = filled.groupby([data["site"], data["series"]], sort=False).transform(hollstein)
    sites = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype=dt)
    sites = sites[sites["site"].isin(data["site"].unique())].reset_index(drop=True)
    lookup = {k: (g["year"].to_numpy(), g["width"].to_numpy()) for k, g in data.groupby(["site", "series"], sort=False)}
    queries = pd.read_csv(TIDY_DIR / "queries.csv", dtype=dt)
    queries = queries.merge(pd.read_csv(TIDY_DIR / "label_check.csv"), on="query_id", how="left").set_index("query_id")

    store = load_masters()
    cal_store = calibration_masters(data, sites, years)
    chans = TRANSFORMS[TRANSFORM]
    ref_z, qz = {}, {}

    def ref_for(part, row):
        key = ("test" if part == "test" else "val", row["region"], int(row["fold"]), row["site"])
        if key not in ref_z:
            bp, ho = (store if part == "test" else cal_store)[key]
            ref_z[key] = [zscore(bp) if c == "bp" else zscore(ho) for c in chans]
        return ref_z[key]

    def query_z(qid):
        if qid not in qz:
            row = queries.loc[qid]
            yrs, w = lookup[(row["site"], row["series"])]
            x = w[(yrs >= row["first_year"]) & (yrs <= row["end_year"]) & (w > 0)].astype(float)
            qz[qid] = [zscore(bp_index(x)) if c == "bp" else zscore(hollstein(x)) for c in chans]
        return qz[qid]

    calp = pd.read_parquet(RESULT_DIR / "calibrated_predictions_v2.parquet")
    calp = calp[calp["label_ok"] == 1][["query_id", "seed", "part", "pred_end", "correct", "conf_raw", "region", "length",
                                         "n_zero_in_span", "end_year", "site"]].reset_index(drop=True)
    tho = pd.read_parquet(RESULT_DIR / "classical_scores_v3.parquet")
    tho = tho[tho["method"] == "tHO"].set_index("query_id")["pred_end"]

    # 同一条查询、同一个预测年份的对齐结果与种子无关，按（查询、预测年份、惩罚）缓存
    dp_cache = {}

    def raw_features(rows, penalty):
        out = []
        for r in rows.itertuples(index=False):
            key = (r.query_id, int(r.pred_end), penalty, r.part)
            if key not in dp_cache:
                z = query_z(r.query_id)
                dp_cache[key] = realign(z, ref_for(r.part, queries.loc[r.query_id]), y0, y1, int(r.pred_end),
                                        len(z[0]), penalty)
            end, f = dp_cache[key]
            c = float(np.clip(r.conf_raw, 1e-6, 1 - 1e-6))
            t = tho.get(r.query_id, -1)
            out.append({"best_end": end, "moved": f[0], "edits": f[1], "gain": f[2], "margin": f[3],
                        "agree_best": float(end == t), "agree_pred": float(int(r.pred_end) == t),
                        "lc": np.log(c / (1 - c)), "pred_end": int(r.pred_end), "true_end": int(r.end_year)})
        return pd.DataFrame(out, index=rows.index)

    def finalize(F, tau):
        move = (F["moved"].to_numpy() > 0) & (F["gain"].to_numpy() >= tau)
        end = np.where(move, F["best_end"], F["pred_end"])
        correct = (end == F["true_end"].to_numpy()).astype(float)
        agree = np.where(move, F["agree_best"], F["agree_pred"])
        X = np.column_stack([F["lc"], move.astype(float), F["edits"], F["gain"], F["margin"], agree])
        return end, correct, X

    def seed_mean_c2(conf, correct, seeds):
        return float(np.mean([c2(conf[seeds == s], correct[seeds == s]) for s in np.unique(seeds)]))

    lines = [f"A+B v2：学习模型给出最外圈年份后，在前后 {SHIFT} 年内逐个年份做允许最多 {MAX_EDITS} 次漏轮或多轮的动态规划对齐"
             f"（信号变换 {TRANSFORM}），得分最高且编辑增益达到阈值时才改动答案；每种片段长度分别在验证集上选编辑惩罚、"
             "增益阈值（含“不改动”）和置信度方案（沿用学习模型置信度，或两部分逻辑回归），目标为混合样本 C@2%（三个种子平均），"
             "并要求该长度不含缺轮的查询 C@2% 不比学习模型单独使用低 2 个百分点以上；调参用全部三个种子的验证集预测；"
             "测试集只评估一次；剔除标注不一致的查询"]
    results = []
    for region in sorted(calp["region"].unique()):
        cal = calp[(calp["part"] == "cal") & (calp["region"] == region)]
        feats = {}
        for penalty in PENALTIES:
            t0 = time.time()
            feats[penalty] = raw_features(cal, penalty)
            print(f"{region} 验证集对齐：惩罚 {penalty}，{time.time() - t0:.0f} 秒", flush=True)

        chosen = {}
        for length in sorted(cal["length"].unique()):
            m = (cal["length"] == length).to_numpy()
            seeds = cal.loc[m, "seed"].to_numpy()
            zf = (cal.loc[m, "n_zero_in_span"] == 0).to_numpy()
            y0_ = cal.loc[m, "correct"].to_numpy(dtype=float)
            lc0 = np.log(np.clip(cal.loc[m, "conf_raw"].to_numpy(), 1e-6, 1 - 1e-6) /
                         (1 - np.clip(cal.loc[m, "conf_raw"].to_numpy(), 1e-6, 1 - 1e-6)))
            base_mixed = seed_mean_c2(lc0, y0_, seeds)
            base_zf = seed_mean_c2(lc0[zf], y0_[zf], seeds[zf]) if zf.any() else np.nan
            best = None
            for penalty in PENALTIES:
                F = feats[penalty][m]
                for tau in TAUS:
                    end, y, X = finalize(F, tau)
                    for scheme in SCHEMES:
                        model = fit_two_part(X, y) if scheme == "两部分回归" else None
                        conf = model(X) if model is not None else X[:, 0]
                        mixed = seed_mean_c2(conf, y, seeds)
                        zfc = seed_mean_c2(conf[zf], y[zf], seeds[zf]) if zf.any() else np.nan
                        if zf.any() and zfc < base_zf - ZERO_FREE_TOLERANCE:
                            continue
                        if best is None or mixed > best["mixed"]:
                            best = {"penalty": penalty, "tau": tau, "scheme": scheme, "model": model,
                                    "mixed": mixed, "zf": zfc}
            chosen[length] = best
            lines.append(f"[{region} L={length}] 验证集选出：惩罚 {best['penalty']}，增益阈值 {best['tau']}，"
                         f"置信度 {best['scheme']}；验证集混合样本 C@2% {100 * best['mixed']:.1f}（学习模型 {100 * base_mixed:.1f}），"
                         f"不含缺轮 {100 * best['zf']:.1f}（学习模型 {100 * base_zf:.1f}）")

        test = calp[(calp["part"] == "test") & (calp["region"] == region)].copy()
        test["ab_end"], test["ab_correct"], test["ab_conf"] = test["pred_end"], test["correct"], 0.0
        t0 = time.time()
        for length, best in chosen.items():
            m = (test["length"] == length).to_numpy()
            F = raw_features(test[m], best["penalty"])
            end, y, X = finalize(F, best["tau"])
            test.loc[m, "ab_end"], test.loc[m, "ab_correct"] = end, y.astype(int)
            test.loc[m, "ab_conf"] = best["model"](X) if best["model"] is not None else X[:, 0]
        print(f"{region} 测试集完成，{time.time() - t0:.0f} 秒", flush=True)
        results.append(test)

    res = pd.concat(results, ignore_index=True)
    res.to_parquet(RESULT_DIR / "a_plus_b_v2_predictions.parquet", index=False)

    cols = ["query_id", "method", "correct", "conf"]
    cl = pd.concat([pd.read_parquet(RESULT_DIR / "classical_scores_v3.parquet")[cols],
                    pd.read_parquet(RESULT_DIR / "extra_baselines.parquet")[cols]], ignore_index=True)
    cl = cl[cl["method"].isin(POOL6)].join(queries[["split", "region", "length", "n_zero_in_span", "label_ok", "site"]],
                                           on="query_id")
    cl = cl[cl["label_ok"] == 1]
    cells = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype=dt).set_index("site")["cell"]
    rng = np.random.default_rng(SPLIT_SEED + 29)

    lines.append("")
    lines.append("测试集：C@2%（学习模型单独 / A+B v2 / 最好的经典）与准确率；改动的答案中由错改对、由对改错的条数（三个种子合计）；"
                 "A+B v2 减学习模型的 C@2% 区间按网格整体重抽样")
    for (region, length), g in res.groupby(["region", "length"]):
        for st in STRATA:
            s = stratum(g, st)
            if s.empty:
                continue
            cv = stratum(cl[(cl["split"] == "val") & (cl["region"] == region) & (cl["length"] == length)], st)
            bestm = max(POOL6, key=lambda mm: c2(cv.loc[cv["method"] == mm, "conf"], cv.loc[cv["method"] == mm, "correct"]))
            ct = stratum(cl[(cl["split"] == "test") & (cl["region"] == region) & (cl["length"] == length) &
                            (cl["method"] == bestm)], st)
            ct = ct[ct["query_id"].isin(set(s["query_id"]))]
            seeds = sorted(s["seed"].unique())
            per = {sd: s[s["seed"] == sd].set_index("query_id") for sd in seeds}
            ids = sorted(set.intersection(*[set(p.index) for p in per.values()]))
            per = {sd: p.loc[ids] for sd, p in per.items()}
            l_c2 = np.mean([c2(p["conf_raw"], p["correct"]) for p in per.values()])
            ab_c2 = np.mean([c2(p["ab_conf"], p["ab_correct"]) for p in per.values()])
            l_acc = np.mean([p["correct"].mean() for p in per.values()])
            ab_acc = np.mean([p["ab_correct"].mean() for p in per.values()])
            fixed = sum(int(((p["correct"] == 0) & (p["ab_correct"] == 1)).sum()) for p in per.values())
            broken = sum(int(((p["correct"] == 1) & (p["ab_correct"] == 0)).sum()) for p in per.values())
            cell_of = cells.reindex(per[seeds[0]]["site"]).to_numpy()
            uniq = np.unique(cell_of)
            pos = {c: np.flatnonzero(cell_of == c) for c in uniq}
            diffs = []
            for _ in range(N_BOOT):
                sel = np.concatenate([pos[c] for c in rng.choice(uniq, size=len(uniq), replace=True)])
                diffs.append(np.mean([c2(p["ab_conf"].to_numpy()[sel], p["ab_correct"].to_numpy()[sel]) -
                                      c2(p["conf_raw"].to_numpy()[sel], p["correct"].to_numpy()[sel]) for p in per.values()]))
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            lines.append(f"  {region} L={length} {st}（{len(ids)} 条）：C@2% {100 * l_c2:.1f} / {100 * ab_c2:.1f} / "
                         f"{bestm} {100 * c2(ct['conf'], ct['correct']):.1f}，A+B v2 减学习 {100 * (ab_c2 - l_c2):+.1f}"
                         f"（{100 * lo:+.1f}～{100 * hi:+.1f}）；准确率 {100 * l_acc:.1f} → {100 * ab_acc:.1f}；"
                         f"由错改对 {fixed}，由对改错 {broken}")

    text = "\n".join(lines)
    print("\n" + text)
    (REPORT_DIR / "step19_a_plus_b_v2.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step19_a_plus_b_v2.txt 和 data/results/a_plus_b_v2_predictions.parquet")


if __name__ == "__main__":
    main()
