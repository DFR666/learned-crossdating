import json

import numpy as np
import pandas as pd

from config_v4 import N_FOLDS, REPORT_DIR, SPLIT_SEED, TIDY_DIR, ensure_dirs
from step5_preprocess_qc import bp_index

SEG_LEN = 120        # 每段样本的日历年数，最外圈年份视为已知（活树）
EDGE = 20            # 误差离两端至少多少个年轮
MAX_EDITS = 3        # 对齐时最多允许的插入/删除次数
EDIT_PENALTY = 2.0
WIN = 40             # 滑窗基线的窗口长度（年轮数）
MAX_LAG = 3
TOL = 3              # 定位误差容许的年数
FA_TARGET = 0.05     # 干净序列上的误报率上限，阈值在验证集上确定
N_PER = {"test": 60, "val": 30}
SCENARIOS = ["clean", "real1", "real2", "merge1", "merge2", "split1", "split1_wide"]
NEG = -1e18


# ---------- 构造样本 ----------

def zscore(x):
    x = np.asarray(x, dtype=float)
    v = ~np.isnan(x)
    out = np.zeros_like(x)
    if v.sum() > 1:
        out[v] = (x[v] - x[v].mean()) / (x[v].std() + 1e-9)
    return out


def segment_ends(yrs, w, lo, hi, n_zero, rng):
    # 找出合适的终止年：整段落在 [lo, hi] 内，段内零宽度个数等于 n_zero，且零离两端至少 EDGE 年
    ends = []
    for e in range(max(int(yrs[0]) + SEG_LEN - 1, lo + SEG_LEN - 1), min(int(yrs[-1]), hi) + 1):
        s = e - SEG_LEN + 1
        sel = (yrs >= s) & (yrs <= e)
        z = yrs[sel][w[sel] == 0]
        if len(z) != n_zero:
            continue
        if n_zero and (z.min() < s + EDGE or z.max() > e - EDGE):
            continue
        ends.append(e)
    return ends


def make_case(kind, yrs, w, e, rng):
    s = e - SEG_LEN + 1
    sel = (yrs >= s) & (yrs <= e)
    y, x = yrs[sel], w[sel].astype(float)
    if kind == "clean":
        return x, []
    if kind in ("real1", "real2"):
        # 自动测量看不到局部缺失的年轮：直接删掉零宽度
        return x[x > 0], [("missed", int(v)) for v in y[x == 0]]
    if kind in ("merge1", "merge2"):
        # 漏检：把相邻、宽度相近的两圈并成一圈
        n = len(x)
        rel = np.abs(x[:-1] - x[1:]) / (x[:-1] + x[1:] + 1e-9)
        ok = np.arange(EDGE, n - EDGE - 1)
        pool = ok[rel[ok] <= np.quantile(rel[ok], 0.3)]
        picks = []
        for _ in range(1 if kind == "merge1" else 2):
            cand = [j for j in pool if all(abs(j - p) >= EDGE for p in picks)]
            if not cand:
                return None
            picks.append(int(rng.choice(cand)))
        out, errs = x.copy(), []
        for j in sorted(picks, reverse=True):
            out = np.concatenate([out[:j], [out[j] + out[j + 1]], out[j + 2:]])
            errs.append(("missed", int(y[j + 1])))
        return out, errs
    if kind in ("split1", "split1_wide"):
        # 误检：一圈被拆成两圈；宽年轮变体只在最宽的 30% 里选位置
        n = len(x)
        ok = np.arange(EDGE, n - EDGE)
        if kind == "split1_wide":
            ok = ok[x[ok] >= np.quantile(x[ok], 0.7)]
        i = int(rng.choice(ok))
        a = rng.uniform(0.3, 0.7)
        out = np.concatenate([x[:i], [a * x[i], (1 - a) * x[i]], x[i + 1:]])
        return out, [("false", int(y[i]))]
    raise ValueError(kind)


# ---------- 方法一：动态规划对齐 ----------

def dp_align(zc, zm, m0, end):
    # 从最外圈往里逐圈对齐。状态 d = 已跳过的年份数 - 多出的年轮数，e = 已用的编辑次数。
    # 第 t 圈（从外往里数，t=0 为最外圈）在状态 d 下对应年份 end - t - d
    n = len(zc)
    K = MAX_EDITS
    D = 2 * K + 1

    def sim(t, d):
        j = end - t - d - m0
        return zc[n - 1 - t] * zm[j] if 0 <= j < len(zm) else NEG

    score = np.full((D, K + 1), NEG)
    score[K, 0] = sim(0, 0)
    move = np.zeros((n, D, K + 1), dtype=np.int8)
    for t in range(1, n):
        new = np.full((D, K + 1), NEG)
        for di in range(D):
            d = di - K
            s_here = sim(t, d)
            for e in range(K + 1):
                best, mv = score[di, e] + s_here, 0
                if e >= 1 and di >= 1 and score[di - 1, e - 1] > NEG / 2:
                    c = score[di - 1, e - 1] + s_here - EDIT_PENALTY      # 两圈之间缺了一个年份
                    if c > best:
                        best, mv = c, 1
                if e >= 1 and di + 1 < D and score[di + 1, e - 1] > NEG / 2:
                    c = score[di + 1, e - 1] - EDIT_PENALTY               # 这一圈是多出来的
                    if c > best:
                        best, mv = c, 2
                new[di, e] = best
                move[t, di, e] = mv
        score = new
    no_edit = sum(sim(t, 0) for t in range(n))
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


# ---------- 方法二：COFECHA 式滑窗最佳滞后 ----------

def window_corr(zc, zm, m0, end, t0, lag):
    # 从外往里数第 t0 圈开始的 WIN 圈，按无误差的年份整体平移 lag 年后与参考年表的相关
    n = len(zc)
    t = np.arange(t0, t0 + WIN)
    j = end - t - lag - m0
    if j.min() < 0 or j.max() >= len(zm):
        return np.nan
    a, b = zc[n - 1 - t], zm[j]
    if a.std() == 0 or b.std() == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


def sliding_scan(zc, zm, m0, end):
    # 返回检测统计量（各窗口里非零最佳滞后带来的最大相关增益）和所有非零滞后窗口
    n = len(zc)
    stat, windows = 0.0, []
    for t0 in range(0, n - WIN + 1):
        r = {lag: window_corr(zc, zm, m0, end, t0, lag) for lag in range(-MAX_LAG, MAX_LAG + 1)}
        r = {k: v for k, v in r.items() if not np.isnan(v)}
        if 0 not in r:
            continue
        lag = max(r, key=r.get)
        if lag != 0:
            g = r[lag] - r[0]
            windows.append((t0, lag, g))
            stat = max(stat, g)
    return stat, windows


def sliding_locate(zc, zm, m0, end, lag):
    # 单断点拟合：断点外侧不平移、内侧整体平移 lag 年，在整条序列上找使总匹配最大的断点。
    # lag 取证据最强的那个窗口的最佳滞后；lag>0 表示内侧年轮的真实年份更早，即外侧漏了年轮
    n = len(zc)
    t = np.arange(n)
    j0 = end - t - m0
    j1 = end - t - lag - m0
    ok = (j0 >= 0) & (j0 < len(zm)) & (j1 >= 0) & (j1 < len(zm))
    s0 = np.where(ok, zc[n - 1 - t] * zm[np.clip(j0, 0, len(zm) - 1)], 0.0)
    s1 = np.where(ok, zc[n - 1 - t] * zm[np.clip(j1, 0, len(zm) - 1)], 0.0)
    total = np.cumsum(s0) + (s1.sum() - np.cumsum(s1))
    p = int(np.argmax(total[: n - 1])) + 1
    kind = "missed" if lag > 0 else "false"
    pos = end - p + (1 if kind == "missed" else 0)
    return [(kind, int(pos))]


# ---------- 评估 ----------

def matched(pred, truth):
    used, hit = set(), 0
    for kind, year in truth:
        for i, (pk, py) in enumerate(pred):
            if i not in used and pk == kind and abs(py - year) <= TOL:
                used.add(i)
                hit += 1
                break
    return hit


def main():
    ensure_dirs()
    span = json.loads((TIDY_DIR / "eval_span.json").read_text(encoding="utf-8"))
    y0, y1 = span["eval_start"], span["eval_end"]
    margin = MAX_EDITS + MAX_LAG + 2
    lo = y0 + margin

    data = pd.read_parquet(TIDY_DIR / "bp_final.parquet").sort_values(["site", "series", "year"])
    lm = pd.read_parquet(TIDY_DIR / "local_masters.parquet")
    masters = {}
    for (split, region, fold, site), g in lm.groupby(["split", "region", "fold", "site"]):
        g = g.sort_values("year")
        masters[(split, region, int(fold), site)] = g["bp"].to_numpy()
    sites = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype={"site": str})

    rows = []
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
                    for idx in rng.permutation(len(keys)):
                        if count >= N_PER[split]:
                            break
                        site, series = keys[idx]
                        yrs, w = groups[(site, series)]
                        ends = segment_ends(yrs, w, lo, y1, n_zero, rng)
                        if not ends:
                            continue
                        e = int(rng.choice(ends))
                        case = make_case(kind, yrs, w, e, rng)
                        if case is None:
                            continue
                        c, truth = case
                        zm_full = masters[(split, region, k, site)]
                        m0 = y0
                        zm = zscore(zm_full)
                        zc = zscore(bp_index(c))
                        gain, dp_edits = dp_align(zc, zm, m0, e)
                        s_stat, s_windows = sliding_scan(zc, zm, m0, e)
                        rows.append({"region": region, "fold": k, "split": split, "scenario": kind,
                                     "site": site, "series": series, "end": e, "n_err": len(truth),
                                     "truth": truth, "dp_stat": gain, "dp_edits": dp_edits,
                                     "sl_stat": s_stat, "sl_windows": s_windows, "zc": zc, "zm": zm})
                        count += 1

    res = pd.DataFrame(rows)
    lines = [f"样本：每段 {SEG_LEN} 个日历年、最外圈年份已知；误差离两端至少 {EDGE} 年；"
             f"判定标准：误差类型正确且位置偏差不超过 {TOL} 年；"
             f"检测阈值在验证集干净序列上取，使误报率约为 {int(FA_TARGET * 100)}%；"
             f"滑窗基线每条序列只拟合一个断点，两处误差时最多对一个"]
    for region, g in res.groupby("region"):
        lines.append("")
        lines.append(f"[{region}]")
        thr = {}
        for m in ("dp", "sl"):
            clean_val = g[(g["split"] == "val") & (g["scenario"] == "clean")][f"{m}_stat"]
            thr[m] = float(np.quantile(clean_val, 1 - FA_TARGET)) if len(clean_val) else np.inf
        test = g[g["split"] == "test"].copy()
        # 滑窗基线：取增益最大的窗口的滞后，再在整条序列上拟合一个断点
        sl_edits = []
        for r in test.itertuples(index=False):
            if r.sl_windows and r.sl_stat > thr["sl"]:
                lag = max(r.sl_windows, key=lambda wd: wd[2])[1]
                sl_edits.append(sliding_locate(r.zc, r.zm, y0, r.end, lag))
            else:
                sl_edits.append([])
        test["sl_edits"] = sl_edits
        for m, name in (("dp", "动态规划对齐"), ("sl", "滑窗最佳滞后")):
            ct = test[test["scenario"] == "clean"]
            fa = float((ct[f"{m}_stat"] > thr[m]).mean()) if len(ct) else np.nan
            lines.append(f"  {name}：阈值 {thr[m]:.3f}，测试集干净序列误报率 {100 * fa:.1f}%（{len(ct)} 条）")
        for kind in SCENARIOS[1:]:
            t = test[test["scenario"] == kind]
            if t.empty:
                continue
            parts = []
            for m, name in (("dp", "动态规划"), ("sl", "滑窗")):
                det = t[f"{m}_stat"] > thr[m]
                hits = np.array([matched(p, tr) if d else 0
                                 for p, tr, d in zip(t[f"{m}_edits"], t["truth"], det)])
                n_err = t["n_err"].to_numpy()
                all_ok = float(np.mean(hits == n_err))
                any_ok = float(np.mean(hits >= 1))
                text = f"{name} 检出 {100 * det.mean():.1f}%，全部定位正确 {100 * all_ok:.1f}%"
                if n_err.max() > 1:
                    text += f"，至少对一个 {100 * any_ok:.1f}%"
                parts.append(text)
            lines.append(f"  {kind}（{len(t)} 条）：" + "；".join(parts))

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "step9_b_alignment.txt").write_text(text, encoding="utf-8")
    (TIDY_DIR.parent / "results").mkdir(parents=True, exist_ok=True)
    res.drop(columns=["truth", "dp_edits", "sl_windows", "zc", "zm"]).to_csv(
        TIDY_DIR.parent / "results" / "b_alignment.csv", index=False)
    print("\n结果已写入 reports/step9_b_alignment.txt")


if __name__ == "__main__":
    main()
