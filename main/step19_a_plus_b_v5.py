import json
import time
import warnings

import numpy as np
import pandas as pd

from config_v4 import (DATA_DIR, MIN_SERIES_PER_YEAR, MIN_SITES_PER_YEAR, REF_RADIUS_KM, REPORT_DIR, SPLIT_SEED,
                       TIDY_DIR, ensure_dirs)
from step5_preprocess_qc import bp_index, haversine_km
from step6_masters_queries import hollstein, replace_zeros
from step6b_local_masters import site_tables
from step8b_train_eval import CLASSICAL, load_masters
from step9_b_alignment import NEG, zscore
from step16_calibration_v2 import calibration_masters
from step19_a_plus_b import c2, fit_lr, stratum

RESULT_DIR = DATA_DIR / "results"
MAX_SKIPS = 3          # 一个片段内最多补回的缺轮数
SHIFT = 3              # 在学习模型给出的年份前后各 3 年内重新对齐
KAPPAS = (0.5, 1.0, 2.0, 4.0)
TAUS = (0.0, 0.02, 0.05, 0.1, 0.2, 0.3, np.inf)
SCHEMES = ("学习置信度", "两部分回归")
P_FLOOR = 1e-4
MARGIN = 0.01          # 交叉验证的混合样本 C@2% 至少比学习模型高 1 个百分点才采用
ZERO_FREE_TOLERANCE = 0.02
POOL6 = CLASSICAL + ("vote", "CDI~")
N_BOOT = 1000
STRATA = ("全部", "不含缺轮", "含缺轮")


# ---------- 参考树中各年份出现缺轮的比例 ----------

def zero_tables(data, years):
    g = data[data["width"].notna()].assign(zero=lambda d: (d["width"] == 0).astype(int))
    agg = g.groupby(["site", "year"]).agg(n_zero=("zero", "sum"), n_all=("zero", "size")).reset_index()
    z = agg.pivot(index="site", columns="year", values="n_zero").reindex(columns=years).fillna(0)
    t = agg.pivot(index="site", columns="year", values="n_all").reindex(columns=years).fillna(0)
    return z, t


def absent_prob(dist, cand, bp, n, z, tot):
    # 参考站点与局部参考年表完全相同：半径内全部使用，某年样本量不足时按距离往外补；返回每年缺轮序列的比例
    order = np.argsort(dist, kind="stable")
    d, names = dist[order], cand[order]
    B, N = bp.loc[names].to_numpy(), n.loc[names].to_numpy()
    Z, T = z.loc[names].to_numpy(), tot.loc[names].to_numpy()
    has_b = ~np.isnan(B)
    ok = (np.cumsum(has_b, axis=0) >= MIN_SITES_PER_YEAR) & \
         (np.cumsum(np.where(has_b, N, 0), axis=0) >= MIN_SERIES_PER_YEAR)
    n_in = int((d <= REF_RADIUS_KM).sum())
    first_ok = np.where(ok.any(axis=0), ok.argmax(axis=0), len(d) - 1)
    use = np.maximum(first_ok + 1, max(n_in, 1)) - 1
    cols = np.arange(B.shape[1])
    # 与局部参考年表逐年一致：只计入该年有 BP 值（即参与了参考年表）的站点
    cz = np.cumsum(np.where(has_b, Z, 0), axis=0)[use, cols]
    ct = np.cumsum(np.where(has_b, T, 0), axis=0)[use, cols]
    return np.where(ct > 0, cz / np.maximum(ct, 1), 0.0)


# ---------- 只补缺轮、代价随年份变化的对齐 ----------

def dp_skip(zc, ref, m0, end, cost):
    # 第 t 圈（从外往里数）在状态 d（已补回 d 个缺轮）下对应年份 end - t - d；
    # 从第 t-1 圈到第 t 圈一次补回 m 个缺轮，补回的年份为 end-t-d+1 … end-t-d+m，代价为这些年份代价之和
    n = len(zc[0])
    K = MAX_SKIPS
    idx = np.arange(n)
    sims = np.full((n, K + 1), NEG)
    for d in range(K + 1):
        j = end - idx - d - m0
        ok = (j >= 0) & (j < len(ref[0]))
        val = np.zeros(ok.sum())
        for a, b in zip(zc, ref):
            val += a[n - 1 - idx[ok]] * b[j[ok]]
        sims[ok, d] = val
    ccum = np.concatenate([[0.0], np.cumsum(cost)])

    def skip_cost(lo, hi):
        # lo..hi 为年份下标（含两端），越界视为不允许
        if lo < 0 or hi >= len(cost):
            return np.inf
        return ccum[hi + 1] - ccum[lo]

    score = np.full(K + 1, NEG)
    score[0] = sims[0, 0]
    for t in range(1, n):
        new = score + sims[t]
        for d in range(1, K + 1):
            for m in range(1, d + 1):
                if score[d - m] <= NEG / 2:
                    continue
                lo = end - t - d + 1 - m0
                c = skip_cost(lo, lo + m - 1)
                cand = score[d - m] + sims[t, d] - c
                if cand > new[d]:
                    new[d] = cand
        score = np.where(new > NEG / 2, new, NEG)
    no_edit = float(sims[:, 0].sum())
    d_best = int(np.argmax(score))
    return float(score[d_best]), no_edit, d_best


def realign(zc, ref, y0, y1, pred_end, n, cost):
    # 片段内有缺轮时，不考虑缺轮的匹配只会把最外圈年份估得偏早（对上内侧部分时偏早 m 年），不会偏晚，
    # 所以只在 pred_end 及其之后的 SHIFT 年内重新对齐。返回：最好的年份，以及
    # [是否改动, 最好年份处补回的缺轮数, 改动的证据（最好年份与原年份的带补缺得分之差）,
    #  原年份处补回的缺轮数, 原年份处补缺带来的增益, 最好年份与次好年份的得分差]，得分均按年轮数平均
    rows = {}
    for end in range(pred_end, pred_end + SHIFT + 1):
        if end - n + 1 - MAX_SKIPS < y0 or end > y1:
            continue
        rows[end] = dp_skip(zc, ref, y0, end, cost)
    if pred_end not in rows:
        return pred_end, np.zeros(6)
    order = sorted(rows, key=lambda e: -rows[e][0])
    best_end = order[0]
    best, _, best_skips = rows[best_end]
    stay, stay_noedit, stay_skips = rows[pred_end]
    second = rows[order[1]][0] if len(order) > 1 else best
    return best_end, np.array([float(best_end != pred_end), best_skips, (best - stay) / n,
                               stay_skips, (stay - stay_noedit) / n, (best - second) / n])


KEEP_COLS = [0, 2, 3, 6, 5]    # 不改动：学习模型置信度、原年份补回的缺轮数、原年份补缺增益、后面年份更好的程度、是否与 tHO 一致
MOVED_COLS = [0, 2, 3, 4, 5]   # 改动：学习模型置信度、补回的缺轮数、改动的证据、与次好年份的得分差、是否与 tHO 一致


def fit_two_part(X, y):
    # 改动与不改动的答案分开拟合“答对的概率”再合并排序；证据不足（任一类少于 10 条）时，
    # 不改动的部分退回学习模型置信度，改动的部分排在最后
    moved = X[:, 1] > 0
    parts = {}
    for name, mask, cols in (("keep", ~moved, KEEP_COLS), ("moved", moved, MOVED_COLS)):
        yy = y[mask]
        parts[name] = (cols, fit_lr(X[mask][:, cols], yy)) if mask.sum() and min(yy.sum(), (1 - yy).sum()) >= 10 else None

    def predict(X2):
        mv = X2[:, 1] > 0
        out = np.zeros(len(X2))
        if parts["keep"] is None:
            out[~mv] = 1 / (1 + np.exp(-X2[~mv, 0]))
        else:
            out[~mv] = parts["keep"][1](X2[~mv][:, parts["keep"][0]])
        if parts["moved"] is not None and mv.any():
            out[mv] = parts["moved"][1](X2[mv][:, parts["moved"][0]])
        return out + 1e-6 * X2[:, 0]
    return predict


def seed_mean_c2(conf, correct, seeds):
    return float(np.mean([c2(conf[seeds == s], correct[seeds == s]) for s in np.unique(seeds)]))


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
    bp_tab, _, n_tab = site_tables(data, years)
    z_tab, t_tab = zero_tables(data, years)
    sites = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype=dt)
    sites = sites[sites["site"].isin(bp_tab.index)].reset_index(drop=True)
    lookup = {k: (g["year"].to_numpy(), g["width"].to_numpy()) for k, g in data.groupby(["site", "series"], sort=False)}
    queries = pd.read_csv(TIDY_DIR / "queries.csv", dtype=dt)
    queries = queries.merge(pd.read_csv(TIDY_DIR / "label_check.csv"), on="query_id", how="left").set_index("query_id")

    store = load_masters()
    cal_store = calibration_masters(data, sites, years)
    ref_z, qz, prob = {}, {}, {}

    def refs_and_prob(part, row):
        # 测试查询：参考站点为其余各折；验证（校准）查询：除测试折外的全部站点、并排除本站点所在网格
        key = ("test" if part == "test" else "val", row["region"], int(row["fold"]), row["site"])
        if key not in ref_z:
            bp, ho = (store if part == "test" else cal_store)[key]
            ref_z[key] = [zscore(bp), zscore(ho)]
            me = sites[sites["site"] == row["site"]].iloc[0]
            pool = sites[(sites["region"] == row["region"]) & (sites["fold"] != int(row["fold"]))]
            if part != "test":
                pool = pool[pool["cell"] != me["cell"]]
            dist = haversine_km(me["lat"], me["lon"], pool["lat"].to_numpy(), pool["lon"].to_numpy())
            prob[key] = absent_prob(dist, pool["site"].to_numpy(), bp_tab, n_tab, z_tab, t_tab)
        return ref_z[key], prob[key]

    def query_z(qid):
        if qid not in qz:
            row = queries.loc[qid]
            yrs, w = lookup[(row["site"], row["series"])]
            x = w[(yrs >= row["first_year"]) & (yrs <= row["end_year"]) & (w > 0)].astype(float)
            qz[qid] = [zscore(bp_index(x)), zscore(hollstein(x))]
        return qz[qid]

    calp = pd.read_parquet(RESULT_DIR / "calibrated_predictions_v2.parquet")
    calp = calp[calp["label_ok"] == 1][["query_id", "seed", "part", "fold", "pred_end", "correct", "conf_raw", "region",
                                         "length", "n_zero_in_span", "end_year", "site"]].reset_index(drop=True)
    tho = pd.read_parquet(RESULT_DIR / "classical_scores_v3.parquet")
    tho = tho[tho["method"] == "tHO"].set_index("query_id")["pred_end"]
    dp_cache = {}

    def raw_features(rows, kappa):
        out = []
        for r in rows.itertuples(index=False):
            key = (r.query_id, int(r.pred_end), kappa, r.part)
            if key not in dp_cache:
                z = query_z(r.query_id)
                ref, p = refs_and_prob(r.part, queries.loc[r.query_id])
                cost = kappa * -np.log(np.maximum(p, P_FLOOR))
                dp_cache[key] = realign(z, ref, y0, y1, int(r.pred_end), len(z[0]), cost)
            end, f = dp_cache[key]
            c = float(np.clip(r.conf_raw, 1e-6, 1 - 1e-6))
            t = tho.get(r.query_id, -1)
            out.append({"best_end": end, "moved": f[0], "best_skips": f[1], "move_gain": f[2],
                        "stay_skips": f[3], "stay_gain": f[4], "margin": f[5],
                        "agree_best": float(end == t), "agree_pred": float(int(r.pred_end) == t),
                        "lc": np.log(c / (1 - c)), "pred_end": int(r.pred_end), "true_end": int(r.end_year)})
        return pd.DataFrame(out, index=rows.index)

    def finalize(F, tau):
        # 改动的证据达到阈值才改；特征按最终采用的年份取：改动时用最好年份处的值，不改动时用原年份处的值
        move = (F["moved"].to_numpy() > 0) & (F["move_gain"].to_numpy() >= tau)
        end = np.where(move, F["best_end"], F["pred_end"])
        correct = (end == F["true_end"].to_numpy()).astype(float)
        agree = np.where(move, F["agree_best"], F["agree_pred"])
        edits = np.where(move, F["best_skips"], F["stay_skips"])
        gain = np.where(move, F["move_gain"], F["stay_gain"])
        X = np.column_stack([F["lc"], move.astype(float), edits, gain, F["margin"], agree, F["move_gain"]])
        return end, correct, X

    def cv_conf(X, y, folds, scheme):
        # 两部分回归按折交叉拟合：用其余折的验证查询拟合，预测留出折，避免在同一批数据上既拟合又评估
        if scheme == "学习置信度":
            return X[:, 0]
        conf = np.empty(len(y))
        for k in np.unique(folds):
            te = folds == k
            conf[te] = fit_two_part(X[~te], y[~te])(X[te])
        return conf

    lines = [f"A+B v5：学习模型给出最外圈年份后，在该年份及其后 {SHIFT} 年内逐个年份做只补缺轮的动态规划对齐（最多补 {MAX_SKIPS} 个，"
             "信号变换 BP+HO）；补回某一年的代价为 κ×(−ln p)，p 为参考树在该年出现缺轮的比例（参考站点与局部参考年表相同），"
             "因此只在参考树里常见缺轮的年份才容易补；最好年份的带补缺得分比原年份高出阈值以上才改动答案；每种片段长度分别在验证集上选 κ、"
             "增益阈值（含“不改动”）和置信度方案（沿用学习模型置信度，或两部分逻辑回归：不改动的答案还参考“后面某个年份解释得更好”的程度，"
             "用来压低可能偏早的答案的置信度），两部分回归按折交叉拟合，选择依据为交叉验证的混合样本 C@2%（三个种子平均），"
             "必须比学习模型高至少 1 个百分点才采用，且该长度不含缺轮的 C@2% 不比学习模型低 2 个百分点以上；测试集只评估一次；"
             "剔除标注不一致的查询"]
    results = []
    for region in sorted(calp["region"].unique()):
        cal = calp[(calp["part"] == "cal") & (calp["region"] == region)]
        feats = {}
        for kappa in KAPPAS:
            t0 = time.time()
            feats[kappa] = raw_features(cal, kappa)
            print(f"{region} 验证集对齐：κ={kappa}，{time.time() - t0:.0f} 秒", flush=True)

        chosen = {}
        for length in sorted(cal["length"].unique()):
            m = (cal["length"] == length).to_numpy()
            rows = cal[m]
            seeds, folds = rows["seed"].to_numpy(), rows["fold"].to_numpy()
            zf = (rows["n_zero_in_span"] == 0).to_numpy()
            y_base = rows["correct"].to_numpy(dtype=float)
            lc0 = np.log(np.clip(rows["conf_raw"].to_numpy(), 1e-6, 1 - 1e-6) /
                         (1 - np.clip(rows["conf_raw"].to_numpy(), 1e-6, 1 - 1e-6)))
            base_mixed = seed_mean_c2(lc0, y_base, seeds)
            base_zf = seed_mean_c2(lc0[zf], y_base[zf], seeds[zf]) if zf.any() else np.nan
            best = {"kappa": None, "tau": np.inf, "scheme": "学习置信度", "mixed": base_mixed, "zf": base_zf}
            for kappa in KAPPAS:
                F = feats[kappa][m]
                for tau in TAUS:
                    _, y, X = finalize(F, tau)
                    for scheme in SCHEMES:
                        conf = cv_conf(X, y, folds, scheme)
                        mixed = seed_mean_c2(conf, y, seeds)
                        zfc = seed_mean_c2(conf[zf], y[zf], seeds[zf]) if zf.any() else np.nan
                        if zf.any() and zfc < base_zf - ZERO_FREE_TOLERANCE:
                            continue
                        if mixed >= base_mixed + MARGIN and mixed > best["mixed"]:
                            best = {"kappa": kappa, "tau": tau, "scheme": scheme, "mixed": mixed, "zf": zfc}
            if best["kappa"] is not None:
                F = feats[best["kappa"]][m]
                _, y, X = finalize(F, best["tau"])
                best["model"] = fit_two_part(X, y) if best["scheme"] == "两部分回归" else None
            else:
                best["model"] = None
            chosen[length] = best
            desc = ("不改动、沿用学习模型置信度" if best["kappa"] is None else
                    f"κ={best['kappa']}，增益阈值 {best['tau']}，置信度 {best['scheme']}")
            lines.append(f"[{region} L={length}] 验证集（交叉验证）选出：{desc}；混合样本 C@2% {100 * best['mixed']:.1f}"
                         f"（学习模型 {100 * base_mixed:.1f}），不含缺轮 {100 * best['zf']:.1f}（学习模型 {100 * base_zf:.1f}）")

        test = calp[(calp["part"] == "test") & (calp["region"] == region)].copy()
        test["ab_end"], test["ab_correct"], test["ab_conf"] = test["pred_end"], test["correct"], 0.0
        lc_all = np.log(np.clip(test["conf_raw"].to_numpy(), 1e-6, 1 - 1e-6) /
                        (1 - np.clip(test["conf_raw"].to_numpy(), 1e-6, 1 - 1e-6)))
        test["ab_conf"] = lc_all
        t0 = time.time()
        for length, best in chosen.items():
            if best["kappa"] is None:
                continue
            m = (test["length"] == length).to_numpy()
            F = raw_features(test[m], best["kappa"])
            end, y, X = finalize(F, best["tau"])
            test.loc[m, "ab_end"], test.loc[m, "ab_correct"] = end, y.astype(int)
            test.loc[m, "ab_conf"] = best["model"](X) if best["model"] is not None else X[:, 0]
        print(f"{region} 测试集完成，{time.time() - t0:.0f} 秒", flush=True)
        results.append(test)

    res = pd.concat(results, ignore_index=True)
    res.to_parquet(RESULT_DIR / "a_plus_b_v5_predictions.parquet", index=False)

    cols = ["query_id", "method", "correct", "conf"]
    cl = pd.concat([pd.read_parquet(RESULT_DIR / "classical_scores_v3.parquet")[cols],
                    pd.read_parquet(RESULT_DIR / "extra_baselines.parquet")[cols]], ignore_index=True)
    cl = cl[cl["method"].isin(POOL6)].join(queries[["split", "region", "length", "n_zero_in_span", "label_ok", "site"]],
                                           on="query_id")
    cl = cl[cl["label_ok"] == 1]
    cells = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype=dt).set_index("site")["cell"]
    rng = np.random.default_rng(SPLIT_SEED + 39)

    lines.append("")
    lines.append("测试集：C@2%（学习模型单独 / A+B v5 / 最好的经典）与准确率；改动的答案中由错改对、由对改错的条数（三个种子合计）；"
                 "A+B v5 减学习模型的 C@2% 区间按网格整体重抽样")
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
                         f"{bestm} {100 * c2(ct['conf'], ct['correct']):.1f}，A+B v5 减学习 {100 * (ab_c2 - l_c2):+.1f}"
                         f"（{100 * lo:+.1f}～{100 * hi:+.1f}）；准确率 {100 * l_acc:.1f} → {100 * ab_acc:.1f}；"
                         f"由错改对 {fixed}，由对改错 {broken}")

    # 检查前提：含缺轮查询上，学习模型偏差在 3 年以内的错误应当绝大多数是“偏早”
    lines.append("")
    lines.append("前提检查：含缺轮的测试查询中，学习模型偏差在 3 年以内的错误里，预测年份早于真实年份的比例")
    for (region, length), g in res.groupby(["region", "length"]):
        w = g[(g["n_zero_in_span"] > 0) & (g["correct"] == 0)]
        off = (w["pred_end"] - w["end_year"]).to_numpy()
        near = off[np.abs(off) <= SHIFT]
        if len(near):
            lines.append(f"  {region} L={length}：{len(near)} 次，偏早 {100 * np.mean(near < 0):.1f}%")

    text = "\n".join(lines)
    print("\n" + text)
    (REPORT_DIR / "step19_a_plus_b_v5.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step19_a_plus_b_v5.txt 和 data/results/a_plus_b_v5_predictions.parquet")


if __name__ == "__main__":
    main()
