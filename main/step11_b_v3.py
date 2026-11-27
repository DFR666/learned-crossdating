import json

import numpy as np
import pandas as pd

from config_v4 import N_FOLDS, REPORT_DIR, SPLIT_SEED, TIDY_DIR, ensure_dirs
from step5_preprocess_qc import bp_index
from step6_masters_queries import hollstein
from step9_b_alignment import (EDGE, FA_TARGET, MAX_EDITS, MAX_LAG, N_PER, NEG, SCENARIOS, SEG_LEN,
                               make_case, segment_ends, zscore)

PENALTIES = (2, 4, 8, 12, 16, 24)
WINDOWS = (30, 40, 50)
TRANSFORMS = {"BP": ("bp",), "HO": ("ho",), "BP+HO": ("bp", "ho")}
REFERENCES = ("master", "sibling", "both")
SINGLE = ("real1", "merge1", "split1", "split1_wide")
TOLS = (1, 3, 5, 10)
SIB_MIN_R = 0.6
SIB_MIN_OVERLAP = 60
MIN_SIB_CLEAN = 20   # 验证集里有同树样芯的干净序列太少时，阈值不可靠，跳过这一部分


# ---------- 同一棵树的另一根样芯 ----------

def find_siblings(data):
    # 序列号去掉最后一个字符视为树号；同站点同树号、且 BP 指数相关足够高的另一条序列视为同树样芯
    out = {}
    for site, g in data.groupby("site"):
        mat = g.pivot(index="year", columns="series", values="bp")
        names = [str(c) for c in mat.columns]
        x = mat.to_numpy()
        by_tree = {}
        for i, nm in enumerate(names):
            if len(nm) >= 3:
                by_tree.setdefault(nm[:-1], []).append(i)
        for members in by_tree.values():
            if len(members) < 2:
                continue
            for i in members:
                best = None
                for j in members:
                    if j == i:
                        continue
                    m = ~(np.isnan(x[:, i]) | np.isnan(x[:, j]))
                    if m.sum() < SIB_MIN_OVERLAP:
                        continue
                    r = float(np.corrcoef(x[m, i], x[m, j])[0, 1])
                    if r >= SIB_MIN_R and (best is None or r > best[1]):
                        best = (names[j], r)
                if best:
                    out[(site, names[i])] = best
    return out


def on_grid(g, years, col):
    # 同树样芯只覆盖部分年份，覆盖不到的年份保留为缺测
    x = g.set_index("year")[col].reindex(years).to_numpy()
    v = ~np.isnan(x)
    out = np.full(len(x), np.nan)
    if v.sum() > 1:
        out[v] = (x[v] - x[v].mean()) / (x[v].std() + 1e-9)
    return out


# ---------- 对齐与滑窗（多通道） ----------

def dp_align(zc, ref, m0, end, penalty):
    # zc、ref 为通道列表；相似度为各通道乘积之和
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
    move = np.zeros((n, D, K + 1), dtype=np.int8)
    for t in range(1, n):
        best = score + sims[t][:, None]
        mv = np.zeros_like(best, dtype=np.int8)
        miss = np.full_like(score, NEG)
        miss[1:, 1:] = score[:-1, :-1] + sims[t][1:, None] - penalty
        extra = np.full_like(score, NEG)
        extra[:-1, 1:] = score[1:, :-1] - penalty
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


def rolling_corr(a, b, win):
    # 所有长度为 win 的窗口上 a 与 b 的相关，用累计和一次算完
    def cs(x):
        return np.concatenate([[0.0], np.cumsum(x)])
    sa, sb, saa, sbb, sab = cs(a), cs(b), cs(a * a), cs(b * b), cs(a * b)
    m = len(a) - win + 1
    s_a, s_b = sa[win:win + m] - sa[:m], sb[win:win + m] - sb[:m]
    s_aa, s_bb, s_ab = saa[win:win + m] - saa[:m], sbb[win:win + m] - sbb[:m], sab[win:win + m] - sab[:m]
    cov = s_ab - s_a * s_b / win
    va, vb = s_aa - s_a ** 2 / win, s_bb - s_b ** 2 / win
    return np.where((va > 1e-12) & (vb > 1e-12), cov / np.sqrt(np.maximum(va * vb, 1e-24)), np.nan)


def sliding_scan(zc, ref, m0, end, win):
    n = len(zc[0])
    t = np.arange(n)
    r = {}
    for lag in range(-MAX_LAG, MAX_LAG + 1):
        j = end - t - lag - m0
        if j.min() < 0 or j.max() >= len(ref[0]):
            continue
        rr = [rolling_corr(a[n - 1 - t], b[j], win) for a, b in zip(zc, ref)]
        r[lag] = np.nanmean(np.vstack(rr), axis=0) if len(rr) > 1 else rr[0]
    if 0 not in r or len(r) < 2:
        return 0.0, []
    lags = sorted(r)
    mat = np.vstack([r[k] for k in lags])
    mat = np.where(np.isnan(mat), -np.inf, mat)
    best = np.array(lags)[np.argmax(mat, axis=0)]
    gain = mat.max(axis=0) - np.where(np.isinf(mat[lags.index(0)]), np.nan, mat[lags.index(0)])
    windows = [(int(i), int(best[i]), float(gain[i])) for i in range(len(best))
               if best[i] != 0 and np.isfinite(gain[i])]
    stat = max([w[2] for w in windows], default=0.0)
    return stat, windows


def sliding_locate(zc, ref, m0, end, lag):
    n = len(zc[0])
    t = np.arange(n)
    j0, j1 = end - t - m0, end - t - lag - m0
    ok = (j0 >= 0) & (j0 < len(ref[0])) & (j1 >= 0) & (j1 < len(ref[0]))
    j0c, j1c = np.clip(j0, 0, len(ref[0]) - 1), np.clip(j1, 0, len(ref[0]) - 1)
    s0 = sum(np.where(ok, a[n - 1 - t] * b[j0c], 0.0) for a, b in zip(zc, ref))
    s1 = sum(np.where(ok, a[n - 1 - t] * b[j1c], 0.0) for a, b in zip(zc, ref))
    total = np.cumsum(s0) + (s1.sum() - np.cumsum(s1))
    p = int(np.argmax(total[: n - 1])) + 1
    kind = "missed" if lag > 0 else "false"
    return [(kind, int(end - p + (1 if kind == "missed" else 0)))]


# ---------- 样本 ----------

def build_cases(data, lm, sites, siblings, y0, y1):
    years = list(range(y0, y1 + 1))
    lo = y0 + MAX_EDITS + MAX_LAG + 2
    mref = {}
    for (split, region, fold, site), g in lm.groupby(["split", "region", "fold", "site"]):
        g = g.sort_values("year")
        mref[(split, region, int(fold), site)] = {"bp": zscore(g["bp"].to_numpy()), "ho": zscore(g["ho"].to_numpy())}
    wanted = {(site, v[0]) for (site, _), v in siblings.items()}
    sref = {}
    for key, g in data.groupby(["site", "series"], sort=False):
        if key in wanted:
            sref[key] = {"bp": on_grid(g, years, "bp"), "ho": on_grid(g, years, "ho")}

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
                        sib = siblings.get((site, series))
                        cases.append({
                            "region": region, "fold": k, "split": split, "scenario": kind, "end": e,
                            "truth": truth, "n_err": len(truth),
                            "zc": {"bp": zscore(bp_index(c)), "ho": zscore(hollstein(c))},
                            "master": mref[(split, region, k, site)],
                            "sibling": sref.get((site, sib[0])) if sib else None})
                        count += 1
    return pd.DataFrame(cases)


def reference(case, which, chans):
    # 只用同树样芯时，它没覆盖的年份记 0（不提供信息）；两者结合时，没覆盖的年份退回只用参考年表
    m = case["master"]
    s = case["sibling"]
    if which == "master" or s is None:
        return [m[c] for c in chans]
    if which == "sibling":
        return [np.nan_to_num(s[c]) for c in chans]
    return [np.where(np.isnan(s[c]), m[c], (m[c] + s[c]) / 2) for c in chans]


# ---------- 评估 ----------

def match_errors(pred, truth, tol):
    used, hit = set(), 0
    for kind, year in truth:
        for i, (pk, py) in enumerate(pred):
            if i not in used and pk == kind and abs(py - year) <= tol:
                used.add(i)
                hit += 1
                break
    return hit


def run_method(df, method, chans, param, which, y0):
    out = []
    for case in df.to_dict("records"):
        zc = [case["zc"][c] for c in chans]
        ref = reference(case, which, chans)
        if method == "dp":
            out.append(dp_align(zc, ref, y0, case["end"], param))
        else:
            out.append(sliding_scan(zc, ref, y0, case["end"], param))
    return out


def predictions(df, method, results, thr, chans, which, y0):
    stats = np.array([r[0] for r in results])
    preds = []
    for case, (stat, extra) in zip(df.to_dict("records"), results):
        if stat <= thr:
            preds.append([])
        elif method == "dp":
            preds.append(extra)
        else:
            lag = max(extra, key=lambda wd: wd[2])[1]
            preds.append(sliding_locate([case["zc"][c] for c in chans], reference(case, which, chans),
                                        y0, case["end"], lag))
    return stats, preds


def tune(val, method, refs, y0):
    grid = PENALTIES if method == "dp" else WINDOWS
    single = val["scenario"].isin(SINGLE).to_numpy()
    clean = (val["scenario"] == "clean").to_numpy()
    best = None
    for which in refs:
        for tname, chans in TRANSFORMS.items():
            for param in grid:
                res = run_method(val, method, chans, param, which, y0)
                stats = np.array([r[0] for r in res])
                thr = float(np.quantile(stats[clean], 1 - FA_TARGET))
                _, preds = predictions(val, method, res, thr, chans, which, y0)
                hits = np.array([match_errors(p, tr, 3) for p, tr in zip(preds, val["truth"])])
                score = float((hits == val["n_err"].to_numpy())[single].mean())
                if best is None or score > best["score"]:
                    best = {"which": which, "transform": tname, "param": param, "thr": thr, "score": score}
    return best


def report(test, method, cfg, y0, label):
    chans = TRANSFORMS[cfg["transform"]]
    res = run_method(test, method, chans, cfg["param"], cfg["which"], y0)
    stats, preds = predictions(test, method, res, cfg["thr"], chans, cfg["which"], y0)
    clean = (test["scenario"] == "clean").to_numpy()
    out = [f"    {label}（参考：{cfg['which']}，变换：{cfg['transform']}，"
           f"{'惩罚' if method == 'dp' else '窗口'} {cfg['param']}）：干净序列误报 {100 * (stats[clean] > cfg['thr']).mean():.1f}%"]
    for kind in SCENARIOS[1:]:
        mask = (test["scenario"] == kind).to_numpy()
        if not mask.any():
            continue
        sub_p = [p for p, m in zip(preds, mask) if m]
        sub_t = test["truth"].to_numpy()[mask]
        n_err = test["n_err"].to_numpy()[mask]
        det = (stats[mask] > cfg["thr"]).mean()
        curve = []
        for tol in TOLS:
            hits = np.array([match_errors(p, tr, tol) for p, tr in zip(sub_p, sub_t)])
            curve.append(f"±{tol} 年 {100 * np.mean(hits == n_err):.1f}%")
        out.append(f"      {kind}（{mask.sum()} 条）：检出 {100 * det:.1f}%；全部定位正确 " + "，".join(curve))
    return out


def main():
    ensure_dirs()
    span = json.loads((TIDY_DIR / "eval_span.json").read_text(encoding="utf-8"))
    y0, y1 = span["eval_start"], span["eval_end"]
    data = pd.read_parquet(TIDY_DIR / "bp_final.parquet").sort_values(["site", "series", "year"])
    filled = data["width"].where(data["width"] > 0)
    filled = filled.fillna(data.groupby(["site", "series"])["width"].transform(
        lambda w: 0.5 * w[w > 0].min()))
    data["ho"] = filled.groupby([data["site"], data["series"]], sort=False).transform(
        lambda w: pd.Series(hollstein(w.to_numpy()), index=w.index))
    lm = pd.read_parquet(TIDY_DIR / "local_masters.parquet")
    sites = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype={"site": str})

    siblings = find_siblings(data)
    print(f"同树样芯配对完成：{len(siblings)} 条序列", flush=True)
    cases = build_cases(data, lm, sites, siblings, y0, y1)
    print(f"样本构造完成：{len(cases)} 条", flush=True)
    lines = [f"同树样芯：序列号去掉最后一个字符相同、重叠不少于 {SIB_MIN_OVERLAP} 年且 BP 相关不低于 {SIB_MIN_R}；"
             f"同树样芯用的是已定年的干净序列，结果是上限"]
    for region, g in data.groupby("region"):
        n_all = g.groupby(["site", "series"]).ngroups
        region_sites = set(g["site"].unique())
        n_sib = sum(1 for (s, _) in siblings if s in region_sites)
        lines.append(f"  {region}：{n_all} 条序列中 {n_sib} 条找到同树样芯")

    for region, g in cases.groupby("region"):
        val, test = g[g["split"] == "val"], g[g["split"] == "test"]
        lines.append("")
        lines.append(f"[{region}] 一、所有样本，只用局部参考年表；变换与参数在验证集上选")
        for method, name in (("dp", "动态规划对齐"), ("sl", "滑窗最佳滞后")):
            cfg = tune(val, method, ("master",), y0)
            lines += report(test, method, cfg, y0, name)
            print(f"{region} {name}：所有样本部分完成", flush=True)

        has_sib = g["sibling"].notna()
        val_s, test_s = val[has_sib[val.index]], test[has_sib[test.index]]
        if (val_s["scenario"] == "clean").sum() < MIN_SIB_CLEAN or test_s.empty:
            lines.append(f"[{region}] 二、有同树样芯的样本太少，跳过")
            continue
        lines.append(f"[{region}] 二、有同树样芯的样本（验证 {len(val_s)} 条、测试 {len(test_s)} 条）；"
                     f"参考来源、变换与参数在验证集上选")
        for method, name in (("dp", "动态规划对齐"), ("sl", "滑窗最佳滞后")):
            cfg_m = tune(val_s, method, ("master",), y0)
            lines += report(test_s, method, cfg_m, y0, name + "，只用局部参考年表")
            cfg_s = tune(val_s, method, REFERENCES, y0)
            lines += report(test_s, method, cfg_s, y0, name + "，可用同树样芯")
            print(f"{region} {name}：同树样芯部分完成", flush=True)

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "step11_b_v3.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step11_b_v3.txt")


if __name__ == "__main__":
    main()
