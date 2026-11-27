import json

import numpy as np
import pandas as pd

from config_v4 import N_FOLDS, REPORT_DIR, SPLIT_SEED, TIDY_DIR, ensure_dirs
from step5_preprocess_qc import bp_index
from step9_b_alignment import (EDGE, FA_TARGET, MAX_EDITS, MAX_LAG, N_PER, NEG, SCENARIOS, SEG_LEN,
                               TOL, make_case, matched, segment_ends, sliding_locate, zscore)

PENALTIES = (2, 4, 8, 12, 16, 24)
WINDOWS = (30, 40, 50)
SINGLE = ("real1", "merge1", "split1", "split1_wide")


def dp_align(zc, zm, m0, end, penalty):
    n = len(zc)
    K = MAX_EDITS
    D = 2 * K + 1
    idx = np.arange(n)

    # 预先算好每一圈在各个 d 下的相似度，避免循环里重复计算
    sims = np.full((n, D), NEG)
    for di in range(D):
        j = end - idx - (di - K) - m0
        ok = (j >= 0) & (j < len(zm))
        sims[ok, di] = zc[n - 1 - idx[ok]] * zm[j[ok]]

    score = np.full((D, K + 1), NEG)
    score[K, 0] = sims[0, K]
    move = np.zeros((n, D, K + 1), dtype=np.int8)
    for t in range(1, n):
        stay = score + sims[t][:, None]
        best, mv = stay, np.zeros_like(stay, dtype=np.int8)
        miss = np.full_like(score, NEG)
        miss[1:, 1:] = score[:-1, :-1] + sims[t][1:, None] - penalty     # 两圈之间缺了一个年份
        extra = np.full_like(score, NEG)
        extra[:-1, 1:] = score[1:, :-1] - penalty                        # 这一圈是多出来的
        take = miss > best
        best, mv = np.where(take, miss, best), np.where(take, 1, mv)
        take = extra > best
        best, mv = np.where(take, extra, best), np.where(take, 2, mv)
        score = np.where(best > NEG / 2, best, NEG)
        move[t] = mv
    no_edit = float(sims[:, K].sum())
    di, e = np.unravel_index(int(np.argmax(score)), score.shape)
    gain = float(score[di, e] - no_edit)

    edits = []
    for t in range(n - 1, 0, -1):
        mv = move[t, di, e]
        d = di - K
        if mv == 1:
            edits.append(("missed", int(end - t - d + 1)))
            di, e = di - 1, e - 1
        elif mv == 2:
            edits.append(("false", int(end - t - d)))
            di, e = di + 1, e - 1
    return gain, edits


def sliding_scan(zc, zm, m0, end, win):
    n = len(zc)
    stat, windows = 0.0, []
    t_all = np.arange(n)
    for t0 in range(0, n - win + 1):
        t = t_all[t0:t0 + win]
        a = zc[n - 1 - t]
        if a.std() == 0:
            continue
        r = {}
        for lag in range(-MAX_LAG, MAX_LAG + 1):
            j = end - t - lag - m0
            if j.min() < 0 or j.max() >= len(zm):
                continue
            b = zm[j]
            if b.std() > 0:
                r[lag] = float(np.corrcoef(a, b)[0, 1])
        if 0 not in r:
            continue
        lag = max(r, key=r.get)
        if lag != 0:
            g = r[lag] - r[0]
            windows.append((t0, lag, g))
            stat = max(stat, g)
    return stat, windows


def build_cases(data, masters, sites, y0, y1):
    lo = y0 + MAX_EDITS + MAX_LAG + 2
    cases = []
    for region in sorted(data["region"].unique()):
        rd = data[data["region"] == region]
        groups = {k: (g["year"].to_numpy(), g["width"].to_numpy())
                  for k, g in rd.groupby(["site", "series"], sort=False)}
        for k in range(N_FOLDS):
            v = (k + 1) % N_FOLDS
            for split, q_fold in (("test", k), ("val", v)):
                q_sites = set(sites[(sites["region"] == region) & (sites["fold"] == q_fold)]["site"])
                keys = [key for key in groups if key[0] in q_sites]
                for sc_i, kind in enumerate(SCENARIOS):
                    if kind.startswith("real") and region != "SW":
                        continue
                    rng = np.random.default_rng([SPLIT_SEED, k, sc_i, 0 if split == "test" else 1,
                                                 0 if region == "EA" else 1])
                    n_zero = {"real1": 1, "real2": 2}.get(kind, 0)
                    count = 0
                    for i in rng.permutation(len(keys)):
                        if count >= N_PER[split]:
                            break
                        site, series = keys[i]
                        yrs, w = groups[(site, series)]
                        ends = segment_ends(yrs, w, lo, y1, n_zero, rng)
                        if not ends:
                            continue
                        e = int(rng.choice(ends))
                        case = make_case(kind, yrs, w, e, rng)
                        if case is None:
                            continue
                        c, truth = case
                        cases.append({"region": region, "fold": k, "split": split, "scenario": kind,
                                      "end": e, "truth": truth, "n_err": len(truth),
                                      "zc": zscore(bp_index(c)),
                                      "zm": zscore(masters[(split, region, k, site)])})
                        count += 1
    return pd.DataFrame(cases)


def evaluate(df, stats, preds, thr):
    det = stats > thr
    hits = np.array([matched(p, tr) if d else 0 for p, tr, d in zip(preds, df["truth"], det)])
    n_err = df["n_err"].to_numpy()
    return det, hits == n_err, hits >= 1


def main():
    ensure_dirs()
    span = json.loads((TIDY_DIR / "eval_span.json").read_text(encoding="utf-8"))
    y0, y1 = span["eval_start"], span["eval_end"]
    data = pd.read_parquet(TIDY_DIR / "bp_final.parquet").sort_values(["site", "series", "year"])
    lm = pd.read_parquet(TIDY_DIR / "local_masters.parquet")
    masters = {}
    for (split, region, fold, site), g in lm.groupby(["split", "region", "fold", "site"]):
        masters[(split, region, int(fold), site)] = g.sort_values("year")["bp"].to_numpy()
    sites = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype={"site": str})
    cases = build_cases(data, masters, sites, y0, y1)

    lines = [f"样本：每段 {SEG_LEN} 个日历年、最外圈年份已知；误差离两端至少 {EDGE} 年；"
             f"判定标准：误差类型正确且位置偏差不超过 {TOL} 年；"
             f"检测阈值在验证集干净序列上取，使误报率约为 {int(FA_TARGET * 100)}%；"
             f"编辑惩罚与滑窗长度在验证集上按单处误差的平均定位正确率选取；"
             f"滑窗基线每条序列只拟合一个断点，两处误差时最多对一个"]

    for region, g in cases.groupby("region"):
        val, test = g[g["split"] == "val"], g[g["split"] == "test"]
        single_val = val["scenario"].isin(SINGLE)
        lines.append("")
        lines.append(f"[{region}]")

        def run(df, method, param):
            out = []
            for r in df.itertuples(index=False):
                if method == "dp":
                    out.append(dp_align(r.zc, r.zm, y0, r.end, param))
                else:
                    out.append(sliding_scan(r.zc, r.zm, y0, r.end, param))
            return out

        def locate(df, results, thr):
            preds = []
            for r, (stat, wins) in zip(df.itertuples(index=False), results):
                if wins and stat > thr:
                    lag = max(wins, key=lambda wd: wd[2])[1]
                    preds.append(sliding_locate(r.zc, r.zm, y0, r.end, lag))
                else:
                    preds.append([])
            return preds

        chosen = {}
        for method, grid, name in (("dp", PENALTIES, "编辑惩罚"), ("sl", WINDOWS, "滑窗长度")):
            report = []
            best = None
            for param in grid:
                res_v = run(val, method, param)
                stats = np.array([r[0] for r in res_v])
                clean = stats[(val["scenario"] == "clean").to_numpy()]
                thr = float(np.quantile(clean, 1 - FA_TARGET))
                preds = [r[1] for r in res_v] if method == "dp" else locate(val, res_v, thr)
                _, ok_all, _ = evaluate(val, stats, preds, thr)
                score = float(ok_all[single_val.to_numpy()].mean())
                report.append(f"{param}: {100 * score:.1f}%")
                if best is None or score > best[1]:
                    best = (param, score, thr)
            chosen[method] = best
            lines.append(f"  验证集选{name}（单处误差平均定位正确率）：" + "，".join(report) +
                         f" → 选 {best[0]}")

        res_t = {m: run(test, m, chosen[m][0]) for m in ("dp", "sl")}
        stats_t = {m: np.array([r[0] for r in res_t[m]]) for m in res_t}
        preds_t = {"dp": [r[1] for r in res_t["dp"]],
                   "sl": locate(test, res_t["sl"], chosen["sl"][2])}
        clean_t = (test["scenario"] == "clean").to_numpy()
        for m, name in (("dp", "动态规划对齐"), ("sl", "滑窗最佳滞后")):
            fa = float((stats_t[m][clean_t] > chosen[m][2]).mean())
            lines.append(f"  {name}：阈值 {chosen[m][2]:.3f}，测试集干净序列误报率 {100 * fa:.1f}%"
                         f"（{int(clean_t.sum())} 条）")
        for kind in SCENARIOS[1:]:
            mask = (test["scenario"] == kind).to_numpy()
            if not mask.any():
                continue
            sub = test[mask]
            parts = []
            for m, name in (("dp", "动态规划"), ("sl", "滑窗")):
                det, ok_all, ok_any = evaluate(sub, stats_t[m][mask],
                                               [p for p, k_ in zip(preds_t[m], mask) if k_],
                                               chosen[m][2])
                text = f"{name} 检出 {100 * det.mean():.1f}%，全部定位正确 {100 * ok_all.mean():.1f}%"
                if sub["n_err"].max() > 1:
                    text += f"，至少对一个 {100 * ok_any.mean():.1f}%"
                parts.append(text)
            lines.append(f"  {kind}（{mask.sum()} 条）：" + "；".join(parts))

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "step9_b_alignment_v2.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step9_b_alignment_v2.txt")


if __name__ == "__main__":
    main()
