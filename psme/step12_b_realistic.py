import json

import numpy as np
import pandas as pd

from config_v4 import N_FOLDS, REPORT_DIR, SPLIT_SEED, TIDY_DIR, ensure_dirs
from step5_preprocess_qc import bp_index
from step6_masters_queries import hollstein
from step9_b_alignment import (EDGE, FA_TARGET, MAX_EDITS, MAX_LAG, N_PER, SCENARIOS, make_case,
                               segment_ends, zscore)
from step11_b_v3 import TOLS, dp_align, find_siblings, match_errors, sliding_locate, sliding_scan

PENALTIES = (2, 4, 8, 12, 16, 24)
WINDOWS = (30, 40, 50)
TRANSFORMS = {"BP": ("bp",), "HO": ("ho",), "BP+HO": ("bp", "ho")}
REFERENCES = ("master", "sibling", "both")
SINGLE = ("real1", "merge1", "split1", "split1_wide")
P_SIB_ERR = 0.5


def auto_measured(yrs, w, rng):
    # 同树样芯也按自动测量处理：零宽度年轮看不到（直接删掉）；一半的情况下再随机加一处漏检或误检。
    # 最外圈年份已知，按最外圈往里推算年份，不做任何修正
    x = w[w > 0].astype(float)
    n = len(x)
    if n > 2 * EDGE + 2 and rng.random() < P_SIB_ERR:
        if rng.random() < 0.5:
            j = int(rng.integers(EDGE, n - EDGE - 1))
            x = np.concatenate([x[:j], [x[j] + x[j + 1]], x[j + 2:]])
        else:
            i = int(rng.integers(EDGE, n - EDGE))
            a = rng.uniform(0.3, 0.7)
            x = np.concatenate([x[:i], [a * x[i], (1 - a) * x[i]], x[i + 1:]])
    last = int(yrs[-1])
    return np.arange(last - len(x) + 1, last + 1), x


def place(years_grid, yrs, values):
    out = np.full(len(years_grid), np.nan)
    j = yrs - years_grid[0]
    ok = (j >= 0) & (j < len(years_grid))
    out[j[ok]] = values[ok]
    v = ~np.isnan(out)
    if v.sum() > 1:
        out[v] = (out[v] - out[v].mean()) / (out[v].std() + 1e-9)
    return out


def build_cases(data, lm, sites, siblings, y0, y1):
    grid = np.arange(y0, y1 + 1)
    lo = y0 + MAX_EDITS + MAX_LAG + 2
    mref = {}
    for (split, region, fold, site), g in lm.groupby(["split", "region", "fold", "site"]):
        g = g.sort_values("year")
        mref[(split, region, int(fold), site)] = {"bp": zscore(g["bp"].to_numpy()), "ho": zscore(g["ho"].to_numpy())}
    cases = []
    for region in sorted(data["region"].unique()):
        rd = data[data["region"] == region]
        groups = {k: (g["year"].to_numpy(), g["width"].to_numpy())
                  for k, g in rd.groupby(["site", "series"], sort=False)}
        for k in range(N_FOLDS):
            v = (k + 1) % N_FOLDS
            for split, q_fold in (("test", k), ("val", v)):
                q_sites = set(sites[(sites["region"] == region) & (sites["fold"] == q_fold)]["site"])
                keys = [key for key in groups if key[0] in q_sites and key in siblings]
                for sc_i, kind in enumerate(SCENARIOS):
                    if kind.startswith("real") and region != "SW":
                        continue
                    rng = np.random.default_rng([SPLIT_SEED, k, sc_i, 0 if split == "test" else 1,
                                                 0 if region == "EA" else 1, 12])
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
                        sy, sw = groups[(site, siblings[(site, series)][0])]
                        keep = (sy >= y0) & (sy <= y1)
                        sy, sw = sy[keep], sw[keep]
                        if len(sy) < 2 * EDGE + 3:
                            continue
                        ay, ax = auto_measured(sy, sw, rng)
                        shared = any(((sy == yr) & (sw == 0)).any() for _, yr in truth)
                        cases.append({
                            "region": region, "fold": k, "split": split, "scenario": kind, "end": e,
                            "truth": truth, "n_err": len(truth), "shared_zero": bool(shared),
                            "zc": {"bp": zscore(bp_index(c)), "ho": zscore(hollstein(c))},
                            "master": mref[(split, region, k, site)],
                            "sibling": {"bp": place(grid, ay, bp_index(ax)), "ho": place(grid, ay, hollstein(ax))}})
                        count += 1
    return pd.DataFrame(cases)


def reference(case, which, chans):
    m, s = case["master"], case["sibling"]
    if which == "master":
        return [m[c] for c in chans]
    if which == "sibling":
        return [np.nan_to_num(s[c]) for c in chans]
    return [np.where(np.isnan(s[c]), m[c], (m[c] + s[c]) / 2) for c in chans]


def run_method(df, method, chans, param, which, y0):
    out = []
    for case in df.to_dict("records"):
        zc = [case["zc"][c] for c in chans]
        ref = reference(case, which, chans)
        out.append(dp_align(zc, ref, y0, case["end"], param) if method == "dp"
                   else sliding_scan(zc, ref, y0, case["end"], param))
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
        curve = []
        for tol in TOLS:
            hits = np.array([match_errors(p, tr, tol) for p, tr in zip(sub_p, sub_t)])
            curve.append(f"±{tol} 年 {100 * np.mean(hits == n_err):.1f}%")
        out.append(f"      {kind}（{mask.sum()} 条）：检出 {100 * (stats[mask] > cfg['thr']).mean():.1f}%；"
                   f"全部定位正确 " + "，".join(curve))
        if kind == "real1":
            sh = test["shared_zero"].to_numpy()[mask]
            for flag, name in ((True, "同树样芯在同一年也缺轮"), (False, "同树样芯在这一年不缺轮")):
                sel = sh == flag
                if sel.any():
                    hits = np.array([match_errors(p, tr, 3) for p, tr, s_ in zip(sub_p, sub_t, sel) if s_])
                    out.append(f"        其中{name}（{sel.sum()} 条）：±3 年 {100 * np.mean(hits == 1):.1f}%")
    return out


def main():
    ensure_dirs()
    span = json.loads((TIDY_DIR / "eval_span.json").read_text(encoding="utf-8"))
    y0, y1 = span["eval_start"], span["eval_end"]
    data = pd.read_parquet(TIDY_DIR / "bp_final.parquet").sort_values(["site", "series", "year"])
    lm = pd.read_parquet(TIDY_DIR / "local_masters.parquet")
    sites = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype={"site": str})
    siblings = find_siblings(data)
    print(f"同树样芯配对完成：{len(siblings)} 条序列", flush=True)
    cases = build_cases(data, lm, sites, siblings, y0, y1)
    print(f"样本构造完成：{len(cases)} 条", flush=True)

    lines = ["同树样芯也按自动测量处理：零宽度年轮直接删掉，并以 50% 的概率再随机加一处漏检或误检；"
             "按最外圈年份往里推算年份，不做修正。只用有同树样芯的样本；参考来源、变换与参数在验证集上选"]
    for region, g in cases.groupby("region"):
        val, test = g[g["split"] == "val"], g[g["split"] == "test"]
        lines.append("")
        lines.append(f"[{region}]（验证 {len(val)} 条、测试 {len(test)} 条）")
        for method, name in (("dp", "动态规划对齐"), ("sl", "滑窗最佳滞后")):
            cfg_m = tune(val, method, ("master",), y0)
            lines += report(test, method, cfg_m, y0, name + "，只用局部参考年表")
            cfg_s = tune(val, method, REFERENCES, y0)
            lines += report(test, method, cfg_s, y0, name + "，可用自动测量的同树样芯")
            print(f"{region} {name} 完成", flush=True)

    text = "\n".join(lines)
    print("\n" + text)
    (REPORT_DIR / "step12_b_realistic.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step12_b_realistic.txt")


if __name__ == "__main__":
    main()
