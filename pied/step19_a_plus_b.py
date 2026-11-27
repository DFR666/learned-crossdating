import json
import time
import warnings

import numpy as np
import pandas as pd

from config_v4 import DATA_DIR, REPORT_DIR, SPLIT_SEED, TIDY_DIR, ensure_dirs
from step5_preprocess_qc import bp_index
from step6_masters_queries import hollstein, replace_zeros
from step7_classical_v2 import coverage_at
from step8b_train_eval import CLASSICAL, load_masters
from step9_b_alignment import MAX_EDITS, NEG, zscore
from step11_b_v3 import TRANSFORMS
from step16_calibration_v2 import calibration_masters

RESULT_DIR = DATA_DIR / "results"
SHIFT = 3                       # 在学习模型给出的年份前后各 3 年内重新对齐
PENALTIES = (8, 16)
TRANSFORM_GRID = ("BP", "BP+HO")
TAUS = (0.0, 0.05, 0.1, 0.2, np.inf)   # 只有编辑带来的得分增益（按年轮数平均）不低于该值才改动答案；无穷大即不改动
SCHEMES = ("学习置信度", "两部分回归")
# 选择时的约束：验证集上不含缺轮的查询 C@2% 不得比学习模型单独使用低 2 个百分点以上
ZERO_FREE_TOLERANCE = 0.02
POOL6 = CLASSICAL + ("vote", "CDI~")
TUNE_SEED = 0                   # 验证集上调参只用一个种子的预测，节省时间
N_BOOT = 1000
STRATA = ("全部", "不含缺轮", "含缺轮")


def dp_scores(zc, ref, m0, end, penalty):
    # 以 end 为最外圈年份，允许最多 MAX_EDITS 次漏轮或多轮，返回带编辑的最好得分、不编辑的得分和编辑次数
    n = len(zc[0])
    K = MAX_EDITS
    D = 2 * K + 1
    idx = np.arange(n)
    sims = np.full((n, D), NEG)
    for di in range(D):
        j = end - idx - (di - K) - m0
        ok = (j >= 0) & (j < len(ref[0]))
        val = np.zeros(ok.sum())
        for a, b in zip(zc, ref):
            val += a[n - 1 - idx[ok]] * b[j[ok]]
        sims[ok, di] = val
    score = np.full((D, K + 1), NEG)
    score[K, 0] = sims[0, K]
    for t in range(1, n):
        best = score + sims[t][:, None]
        miss = np.full_like(score, NEG)
        miss[1:, 1:] = score[:-1, :-1] + sims[t][1:, None] - penalty
        extra = np.full_like(score, NEG)
        extra[:-1, 1:] = score[1:, :-1] - penalty
        best = np.maximum(np.maximum(best, miss), extra)
        score = np.where(best > NEG / 2, best, NEG)
    no_edit = float(sims[:, K].sum())
    di, e = np.unravel_index(int(np.argmax(score)), score.shape)
    return float(score[di, e]), no_edit, int(e)


def realign(zc, ref, y0, y1, pred_end, n, penalty):
    # 在 pred_end ± SHIFT 内逐个年份作为最外圈年份对齐，取带编辑得分最高者
    rows = []
    for end in range(pred_end - SHIFT, pred_end + SHIFT + 1):
        if end - n + 1 - MAX_EDITS < y0 or end > y1:
            continue
        best, no_edit, edits = dp_scores(zc, ref, y0, end, penalty)
        rows.append((end, best, no_edit, edits))
    if not rows:
        return pred_end, np.zeros(4)
    rows.sort(key=lambda r: -r[1])
    end, best, no_edit, edits = rows[0]
    second = rows[1][1] if len(rows) > 1 else best
    return end, np.array([float(end != pred_end), edits, (best - no_edit) / n, (best - second) / n])


def fit_lr(X, y, ridge=1e-2, iters=50):
    # 多变量逻辑回归（牛顿法，带少量岭惩罚），输出“答对的概率”
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        H = (Z * (p * (1 - p))[:, None]).T @ Z + ridge * np.eye(Z.shape[1])
        w += np.linalg.solve(H, Z.T @ (y - p) - ridge * w)
    return lambda X2: 1 / (1 + np.exp(-(np.column_stack([np.ones(len(X2)), (X2 - mu) / sd]) @ w)))


NONMOVED_COLS = [0, 2, 5]          # 学习模型置信度（对数几率）、是否检出编辑、是否与 tHO 一致
MOVED_COLS = [0, 2, 3, 4, 5]       # 另加编辑次数、编辑增益、与次优年份的得分差


def nonmoved_x(X):
    return np.column_stack([X[:, 0], (X[:, 2] > 0).astype(float), X[:, 5]])


def fit_two_part(X, y):
    # 没有改动的答案与被改动的答案分开拟合“答对的概率”，再合在一起排序：
    # 没有改动的部分保持学习模型原来的排序（只按是否检出编辑、是否与 tHO 一致分组调整），
    # 被改动的部分只有在验证集上有足够证据时才给出较高的概率，否则排在最后
    moved = X[:, 1] > 0
    parts = {}
    for name, mask, getx in (("keep", ~moved, nonmoved_x), ("moved", moved, lambda Z: Z[:, MOVED_COLS])):
        yy = y[mask]
        if mask.sum() and min(yy.sum(), (1 - yy).sum()) >= 10:
            parts[name] = (getx, fit_lr(getx(X[mask]), yy))
        else:
            parts[name] = None

    def predict(X2):
        mv = X2[:, 1] > 0
        out = np.zeros(len(X2))
        keep = parts["keep"]
        if keep is None:
            out[~mv] = 1 / (1 + np.exp(-X2[~mv, 0]))
        else:
            out[~mv] = keep[1](keep[0](X2[~mv]))
        if parts["moved"] is not None and mv.any():
            out[mv] = parts["moved"][1](parts["moved"][0](X2[mv]))
        return out + 1e-6 * X2[:, 0]
    return predict


def stratum(df, st):
    if st == "不含缺轮":
        return df[df["n_zero_in_span"] == 0]
    if st == "含缺轮":
        return df[df["n_zero_in_span"] > 0]
    return df


def c2(conf, correct):
    return coverage_at(np.asarray(conf, dtype=float), np.asarray(correct, dtype=float), 0.02)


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

    # 参考年表：测试查询用测试参考年表；验证（校准）查询用与第 16 步相同的校准参考年表
    store = load_masters()
    cal_store = calibration_masters(data, sites, years)
    ref_z = {}

    def ref_for(part, row):
        key = ("test" if part == "test" else "val", row["region"], int(row["fold"]), row["site"])
        if key not in ref_z:
            bp, ho = (store if part == "test" else cal_store)[key]
            ref_z[key] = {"bp": zscore(bp), "ho": zscore(ho)}
        return ref_z[key]

    qz = {}

    def query_z(qid):
        if qid not in qz:
            row = queries.loc[qid]
            yrs, w = lookup[(row["site"], row["series"])]
            x = w[(yrs >= row["first_year"]) & (yrs <= row["end_year"]) & (w > 0)].astype(float)
            qz[qid] = {"bp": zscore(bp_index(x)), "ho": zscore(hollstein(x))}
        return qz[qid]

    calp = pd.read_parquet(RESULT_DIR / "calibrated_predictions_v2.parquet")
    calp = calp[calp["label_ok"] == 1][["query_id", "seed", "part", "pred_end", "correct", "conf_raw", "region", "length",
                                         "n_zero_in_span", "end_year", "site"]]
    tho = pd.read_parquet(RESULT_DIR / "classical_scores_v3.parquet")
    tho = tho[tho["method"] == "tHO"].set_index("query_id")["pred_end"]

    def raw_features(rows, transform, penalty):
        out = []
        chans = TRANSFORMS[transform]
        for r in rows.itertuples(index=False):
            qrow = queries.loc[r.query_id]
            z = query_z(r.query_id)
            ref = ref_for(r.part, qrow)
            n = len(z["bp"])
            end, f = realign([z[c] for c in chans], [ref[c] for c in chans], y0, y1, int(r.pred_end), n, penalty)
            c = float(np.clip(r.conf_raw, 1e-6, 1 - 1e-6))
            t = tho.get(r.query_id, -1)
            out.append({"best_end": end, "moved": f[0], "edits": f[1], "gain": f[2], "margin": f[3],
                        "agree_best": float(end == t), "agree_pred": float(int(r.pred_end) == t),
                        "lc": np.log(c / (1 - c)), "pred_end": int(r.pred_end), "true_end": int(r.end_year)})
        return pd.DataFrame(out, index=rows.index)

    def finalize(F, tau):
        # 增益达到阈值才采用重新对齐的年份；返回最终年份、是否答对和置信度模型的特征
        move = (F["moved"].to_numpy() > 0) & (F["gain"].to_numpy() >= tau)
        end = np.where(move, F["best_end"], F["pred_end"])
        correct = (end == F["true_end"].to_numpy()).astype(float)
        agree = np.where(move, F["agree_best"], F["agree_pred"])
        X = np.column_stack([F["lc"], move.astype(float), F["edits"], F["gain"], F["margin"], agree])
        return end, correct, X

    lines = [f"A+B：学习模型给出最外圈年份后，在前后 {SHIFT} 年内逐个年份做允许最多 {MAX_EDITS} 次漏轮或多轮的动态规划对齐，"
             "得分最高且编辑增益达到阈值时才改动答案；置信度有两种方案：沿用学习模型的置信度，或验证集上拟合的两部分逻辑回归"
             "（没有改动的答案保持学习模型原来的排序，只按是否检出编辑、是否与 tHO 一致调整；被改动的答案按编辑次数、增益等特征给概率）；"
             "信号变换、编辑惩罚、增益阈值（含“不改动”）与置信度方案都按各区域验证集混合样本的 C@2% 选取，"
             "并要求验证集上不含缺轮的查询 C@2% 不比学习模型单独使用低 2 个百分点以上；"
             "测试集只评估一次；剔除标注不一致的查询"]
    results = []
    for region in sorted(calp["region"].unique()):
        cal = calp[(calp["part"] == "cal") & (calp["region"] == region) & (calp["seed"] == TUNE_SEED)]
        best, cache = None, {}
        zf_rows = cal[cal["n_zero_in_span"] == 0]
        base_zf = float(np.nanmean([c2(g["conf_raw"], g["correct"]) for _, g in zf_rows.groupby("length")]))
        for transform in TRANSFORM_GRID:
            for penalty in PENALTIES:
                t0 = time.time()
                F = raw_features(cal, transform, penalty)
                cache[(transform, penalty)] = F
                for tau in TAUS:
                    end, y, X = finalize(F, tau)
                    for scheme in SCHEMES:
                        models, score, zf = {}, [], []
                        for length in sorted(cal["length"].unique()):
                            m = (cal["length"] == length).to_numpy()
                            if scheme == "两部分回归":
                                models[length] = fit_two_part(X[m], y[m])
                                conf = models[length](X[m])
                            else:
                                models[length] = None
                                conf = X[m][:, 0]
                            score.append(c2(conf, y[m]))
                            z = (cal.loc[m, "n_zero_in_span"] == 0).to_numpy()
                            zf.append(c2(conf[z], y[m][z]) if z.any() else np.nan)
                        score, zf = float(np.mean(score)), float(np.nanmean(zf))
                        if zf < base_zf - ZERO_FREE_TOLERANCE:
                            continue
                        if best is None or score > best[0]:
                            best = (score, transform, penalty, tau, scheme, models)
                print(f"{region} 验证：变换 {transform}，惩罚 {penalty}，{time.time() - t0:.0f} 秒", flush=True)
        score, transform, penalty, tau, scheme, models = best
        base = float(np.mean([c2(cal.loc[cal["length"] == L, "conf_raw"], cal.loc[cal["length"] == L, "correct"])
                              for L in sorted(cal["length"].unique())]))
        lines.append(f"[{region}] 验证集选出：变换 {transform}，惩罚 {penalty}，增益阈值 {tau}，置信度 {scheme}；"
                     f"验证集混合样本 C@2% 平均 {100 * score:.1f}（学习模型单独 {100 * base:.1f}）")

        test = calp[(calp["part"] == "test") & (calp["region"] == region)].copy()
        t0 = time.time()
        F = raw_features(test, transform, penalty)
        end, y, X = finalize(F, tau)
        test["ab_end"], test["ab_correct"] = end, y.astype(int)
        test["ab_conf"] = X[:, 0]
        for length, model in models.items():
            m = (test["length"] == length).to_numpy()
            if model is not None:
                test.loc[m, "ab_conf"] = model(X[m])
        print(f"{region} 测试集完成，{time.time() - t0:.0f} 秒", flush=True)
        results.append(test)

    res = pd.concat(results, ignore_index=True)
    res.to_parquet(RESULT_DIR / "a_plus_b_predictions.parquet", index=False)

    cols = ["query_id", "method", "correct", "conf"]
    cl = pd.concat([pd.read_parquet(RESULT_DIR / "classical_scores_v3.parquet")[cols],
                    pd.read_parquet(RESULT_DIR / "extra_baselines.parquet")[cols]], ignore_index=True)
    cl = cl[cl["method"].isin(POOL6)].join(queries[["split", "region", "length", "n_zero_in_span", "label_ok", "site"]],
                                           on="query_id")
    cl = cl[cl["label_ok"] == 1]
    cells = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype=dt).set_index("site")["cell"]
    rng = np.random.default_rng(SPLIT_SEED + 19)

    lines.append("")
    lines.append("测试集：C@2%（学习模型单独 / A+B / 最好的经典）与准确率；改动的答案中由错改对、由对改错的条数（三个种子合计）；"
                 "A+B 减学习模型的 C@2% 区间按网格整体重抽样")
    for (region, length), g in res.groupby(["region", "length"]):
        for st in STRATA:
            s = stratum(g, st)
            if s.empty:
                continue
            cv = stratum(cl[(cl["split"] == "val") & (cl["region"] == region) & (cl["length"] == length)], st)
            best = max(POOL6, key=lambda m: c2(cv.loc[cv["method"] == m, "conf"], cv.loc[cv["method"] == m, "correct"]))
            ct = stratum(cl[(cl["split"] == "test") & (cl["region"] == region) & (cl["length"] == length) &
                            (cl["method"] == best)], st)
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
                         f"{best} {100 * c2(ct['conf'], ct['correct']):.1f}，A+B 减学习 {100 * (ab_c2 - l_c2):+.1f}"
                         f"（{100 * lo:+.1f}～{100 * hi:+.1f}）；准确率 {100 * l_acc:.1f} → {100 * ab_acc:.1f}；"
                         f"由错改对 {fixed}，由对改错 {broken}")

    text = "\n".join(lines)
    print("\n" + text)
    (REPORT_DIR / "step19_a_plus_b.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step19_a_plus_b.txt 和 data/results/a_plus_b_predictions.parquet")


if __name__ == "__main__":
    main()
