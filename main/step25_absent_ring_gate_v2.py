import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config_v4 import DATA_DIR, N_FOLDS, REF_RADIUS_KM, REPORT_DIR
from step5_preprocess_qc import haversine_km
from step5_preprocess_qc import bp_index
from step6_masters_queries import hollstein, replace_zeros
from step7_classical_v3 import coverage_at, score_query
from step13_supplementary import fit_logistic
from step16_calibration_v2 import calibration_masters

# 实验 1a 第二版：在第一版的特征上，加入参考站点自己记录的缺轮信息（每年出现零宽度年轮的序列比例），其余不变。
# 缺轮比例的站点选取与参考年表一致：测试查询用第 k 折以外的站点；校准查询用第 k 折以外、且不在本站点所在网格的站点
# （与第 16 步校准参考年表的取法相同）；两种情况都不会用到查询自己的序列。
# 以下为第一版的说明。
# 实验 1a：缺轮风险门控（补充实验 1，做法与判定标准见项目文档）。
# 门控只用与方法无关的特征：在某个方法给出的年份上，把片段分成前后两段，让后段向晚移 1–3 年，或让前段向早移 1–3 年，
# 看两段式对齐比整段对齐的 t 值（Baillie-Pilcher）提高多少；同一个逻辑回归分类器给学习模型和经典方法共用，估计片段含缺轮的概率。
# 两种方法的置信度先按折校准成“答对的概率”（学习模型用实验 1c 的不分层校准，经典方法在同一校准集上拟合），再乘以（1 − 缺轮概率）。
# 门控按折交叉拟合：评价某一折时，训练数据不含与这一折查询同站点的校准查询。
# 默认只评价验证集（校准集）；测试集只在方法冻结后加 --test 运行一次。
RISKS = (0.01, 0.02, 0.05)
SHIFTS = (1, 2, 3)
MIN_PIECE = 10
L2 = 1.0
N_BOOT = 2000
PRIOR = ["prior_any", "prior_sum", "prior_max", "prior_outer"]
FEATURES = ["t_one"] + [f"g_out{d}" for d in SHIFTS] + [f"g_in{d}" for d in SHIFTS] + ["len80"] + PRIOR
MIN_SERIES = 10
OUTER = 10
LATE = 3
STRATA = (("混合（全部）", None), ("不含缺轮", False), ("含缺轮", True))


def piece_t(q, comps):
    # q：长度 L 的查询序列（可含缺值）；comps：每行一个与之对齐的参考序列；返回每行的相关 t 值（只用两者都有值的位置）
    w = ~np.isnan(q)[None, :] & ~np.isnan(comps)
    x, y = np.where(w, q[None, :], 0.0), np.where(w, comps, 0.0)
    n = w.sum(axis=1)
    sx, sy = x.sum(axis=1), y.sum(axis=1)
    cov = n * (x * y).sum(axis=1) - sx * sy
    den = np.sqrt(np.maximum(n * (x * x).sum(axis=1) - sx ** 2, 0) * np.maximum(n * (y * y).sum(axis=1) - sy ** 2, 0))
    r = np.clip(np.where(den > 0, cov / np.where(den > 0, den, 1.0), 0.0), -0.999999, 0.999999)
    return r * np.sqrt(np.maximum(n - 2, 1)) / np.sqrt(1 - r ** 2)


def gate_features(q, ref, i):
    length, width = len(q), len(ref)
    t_one = float(piece_t(q, ref[i:i + length][None, :])[0])
    out = {"t_one": t_one, "len80": length / 80}
    ps = np.arange(MIN_PIECE, length - MIN_PIECE + 1)
    cols = np.arange(length)[None, :]
    inner = cols < ps[:, None]
    for d in SHIFTS:
        # 后段向晚移 d 年：前 p 个年轮对应 ref[i : i+p]，其余对应 ref[i+p+d : i+L+d]
        if i + length + d <= width:
            idx = np.where(inner, i + cols, i + d + cols)
            out[f"g_out{d}"] = float(piece_t(q, ref[idx]).max()) - t_one
        else:
            out[f"g_out{d}"] = 0.0
        # 前段向早移 d 年：前 p 个年轮对应 ref[i-d : i-d+p]，其余不动
        if i - d >= 0:
            idx = np.where(inner, i - d + cols, i + cols)
            out[f"g_in{d}"] = float(piece_t(q, ref[idx]).max()) - t_one
        else:
            out[f"g_in{d}"] = 0.0
    return out


def fit_gate(X, y, w):
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-9
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    b = np.zeros(Z.shape[1])
    reg = L2 * np.eye(len(b))
    reg[0, 0] = 0.0
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(Z @ b, -30, 30)))
        g = Z.T @ (w * (y - p)) - reg @ b
        H = (Z * (w * p * (1 - p))[:, None]).T @ Z + reg + 1e-9 * np.eye(len(b))
        step = np.linalg.solve(H, g)
        b += step
        if np.abs(step).max() < 1e-8:
            break
    return lambda Xn: 1 / (1 + np.exp(-np.clip(np.column_stack([np.ones(len(Xn)), (Xn - mu) / sd]) @ b, -30, 30)))


def auc(score, label):
    score, label = np.asarray(score, dtype=float), np.asarray(label, dtype=bool)
    if label.all() or not label.any():
        return float("nan")
    ranks = pd.Series(score).rank().to_numpy()
    n1 = label.sum()
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(label) - n1)))


def load_project(root, parts, quick):
    tidy, res_dir = root / "data" / "tidy", root / "data" / "results"
    span = json.loads((tidy / "eval_span.json").read_text(encoding="utf-8"))
    years = list(range(span["eval_start"], span["eval_end"] + 1))
    data = pd.read_parquet(tidy / "bp_final.parquet").sort_values(["site", "series", "year"]).reset_index(drop=True)
    filled = data.groupby(["site", "series"], sort=False)["width"].transform(replace_zeros)
    data["ho"] = filled.groupby([data["site"], data["series"]], sort=False).transform(hollstein)
    sites = pd.read_csv(tidy / "site_folds.csv", dtype={"site": str})
    sites = sites[sites["site"].isin(data["site"].unique())].reset_index(drop=True)
    lookup = {k: (g["year"].to_numpy(), g["width"].to_numpy()) for k, g in data.groupby(["site", "series"], sort=False)}
    d = data[data["year"].between(years[0], years[-1]) & data["width"].notna()]
    cnt = d.groupby(["site", "year"])["width"].agg(n="count", z=lambda w: int((w == 0).sum())).reset_index()
    n_mat = cnt.pivot(index="site", columns="year", values="n").reindex(index=sites["site"], columns=years).fillna(0).to_numpy()
    z_mat = cnt.pivot(index="site", columns="year", values="z").reindex(index=sites["site"], columns=years).fillna(0).to_numpy()

    store = {}
    lm = pd.read_parquet(tidy / "local_masters.parquet")
    for (region, fold, site), g in lm[lm["split"] == "test"].groupby(["region", "fold", "site"]):
        g = g.set_index("year").reindex(years)
        store[("test", region, int(fold), site)] = (g["bp"].to_numpy(), g["ho"].to_numpy())
    store.update(calibration_masters(data, sites, years))

    lp = pd.read_parquet(res_dir / "mixture_calibrated_predictions.parquet")
    lp = lp[(lp["region"] == "SW") & lp["part"].isin(parts)].copy()
    if quick:
        keep = lp[lp["fold"].isin([0, 1])].drop_duplicates("query_id").groupby(["part", "fold", "length"]).head(120)
        lp = lp[lp["query_id"].isin(keep["query_id"])]
    main = pd.read_csv(res_dir / "tables" / "main_results.csv", encoding="utf-8-sig")
    comparator = {int(r.length): r.best_classical for r in main[(main["region"] == "SW") & (main["stratum"] == "全部")].itertuples()}
    # 投票法需要逐站年表，这里不重算；若被选为对照方法，改用 tHO 并在报告中注明
    comparator = {k: ("tHO" if v == "vote" else v) for k, v in comparator.items()}
    cells = dict(zip(sites["site"], sites["cell"]))
    return dict(years=years, lookup=lookup, store=store, lp=lp, comparator=comparator, cells=cells, res_dir=res_dir,
                sites=sites, n_mat=n_mat, z_mat=z_mat, prev_cache={})


def classical_pick(sc, method):
    if method == "CDI~":
        s = np.maximum(sc["tBP"], 0.0) * np.maximum(100.0 * sc["GLK"] - 50.0, 0.0)
    elif method == "tBP_rel":
        s = sc["tBP"]
        i = int(np.argmax(s))
        rest = np.delete(s, i)
        return i, float((s[i] - rest.mean()) / (rest.std() + 1e-9))
    else:
        s = sc[method]
    i = int(np.argmax(s))
    return i, float(s[i])


def prevalence(proj, site, region, excluded, no_cell):
    # 查询站点 300 km 内、未被排除的参考站点，每年出现零宽度年轮的序列比例；某年不足 10 条序列时改用全区域
    key = (site, region, excluded, no_cell)
    if key in proj["prev_cache"]:
        return proj["prev_cache"][key]
    sites = proj["sites"]
    me = sites[sites["site"] == site].iloc[0]
    allowed = (sites["region"] == region).to_numpy() & ~sites["fold"].isin(excluded).to_numpy() & \
        (sites["site"] != site).to_numpy()
    if no_cell:
        allowed &= (sites["cell"] != me["cell"]).to_numpy()
    near = allowed & (haversine_km(me["lat"], me["lon"], sites["lat"].to_numpy(), sites["lon"].to_numpy()) <= REF_RADIUS_KM)
    n_loc, z_loc = proj["n_mat"][near].sum(axis=0), proj["z_mat"][near].sum(axis=0)
    n_reg, z_reg = proj["n_mat"][allowed].sum(axis=0), proj["z_mat"][allowed].sum(axis=0)
    use_loc = n_loc >= MIN_SERIES
    p = np.where(use_loc, z_loc / np.maximum(n_loc, 1), z_reg / np.maximum(n_reg, 1))
    proj["prev_cache"][key] = p
    return p


def prior_features(p, lo, length):
    # 方法预测的年份跨度 [lo, lo+L−1]，向晚多算 LATE 年（错误几乎都是偏早）；最外侧 OUTER 年单独取最大值
    hi = min(lo + length - 1 + LATE, len(p) - 1)
    span = p[lo:hi + 1]
    outer = p[max(lo, hi - OUTER - LATE + 1):hi + 1]
    return {"prior_any": float(1 - np.prod(1 - np.clip(span, 0, 0.999))), "prior_sum": float(span.sum()),
            "prior_max": float(span.max()), "prior_outer": float(outer.max())}


def build_rows(proj):
    years, store, lp = proj["years"], proj["store"], proj["lp"]
    rows, cache = [], {}
    queries = lp.drop_duplicates("query_id")
    for q in queries.itertuples(index=False):
        yrs, w = proj["lookup"][(q.site, q.series)]
        w = w[(yrs >= q.first_year) & (yrs <= q.end_year) & (w > 0)].astype(float)
        key = ("val" if q.part == "cal" else "test", q.region, int(q.fold), q.site)
        m_bp, m_ho = store[key]
        a = q.window_start - years[0]
        b = a + (q.window_end - q.window_start + 1)
        ref_bp, ref_ho = m_bp[a:b], m_ho[a:b]
        first_end = q.window_start + q.length - 1
        true_i = q.end_year - first_end
        q_bp = bp_index(w)
        prev = prevalence(proj, q.site, q.region, (int(q.fold),), q.part == "cal")

        method = proj["comparator"][int(q.length)]
        sc = score_query(w, ref_bp, ref_ho)
        ci, conf_c = classical_pick(sc, method)
        base = dict(query_id=int(q.query_id), part=q.part, fold=int(q.fold), length=int(q.length),
                    n_zero=int(q.n_zero_in_span), label_ok=int(q.label_ok), cell=proj["cells"].get(q.site))
        preds = [("classical", -1, ci, conf_c, np.nan)]
        for r in lp[lp["query_id"] == q.query_id].itertuples(index=False):
            preds.append(("learned", int(r.seed), int(r.pred_end - first_end), float(r.conf_raw), float(r.conf_mix)))
        for name, seed, i, conf, conf_cal in preds:
            if (q.query_id, i) not in cache:
                cache[(q.query_id, i)] = {**gate_features(q_bp, ref_bp, i), **prior_features(prev, a + i, int(q.length))}
            rows.append({**base, "method": name, "seed": seed, "pred_end": first_end + i, "correct": int(i == true_i),
                         "conf_raw": conf, "conf_cal": conf_cal, "classical_method": method, **cache[(q.query_id, i)]})
    return pd.DataFrame(rows)


def calibrate_classical(df):
    df = df.copy()
    cl = df["method"] == "classical"
    for _, g in df[cl].groupby(["fold", "length"]):
        cal = g[g["part"] == "cal"]
        if cal["correct"].nunique() < 2:
            df.loc[g.index, "conf_cal"] = cal["correct"].mean() if len(cal) else 0.0
            continue
        f = fit_logistic(cal["conf_raw"].to_numpy(dtype=float), cal["correct"].to_numpy(dtype=float))
        df.loc[g.index, "conf_cal"] = f(g["conf_raw"].to_numpy(dtype=float))
    return df


def apply_gate(df, part):
    # 交叉拟合：评价验证集第 k 折时不用第 k 折自己的校准查询；评价测试集第 k 折时，
    # 不用第 k−1 折的校准查询（它们与第 k 折的测试查询来自同一批站点）
    df = df.copy()
    df["p_gap"] = np.nan
    train_all = df[df["part"] == "cal"]
    for k in sorted(df.loc[df["part"] == part, "fold"].unique()):
        excl = k if part == "cal" else (k - 1) % N_FOLDS
        tr = train_all[train_all["fold"] != excl]
        if tr.empty or tr["n_zero"].gt(0).nunique() < 2:
            continue
        weight = np.where(tr["method"] == "learned", 1 / 3, 1.0)
        f = fit_gate(tr[FEATURES].to_numpy(dtype=float), (tr["n_zero"] > 0).to_numpy(dtype=float), weight)
        idx = df.index[(df["part"] == part) & (df["fold"] == k)]
        df.loc[idx, "p_gap"] = f(df.loc[idx, FEATURES].to_numpy(dtype=float))
    df["conf_gate"] = df["conf_cal"] * (1 - df["p_gap"])
    return df


def cov(g, col, risk):
    if g.empty:
        return float("nan")
    if (g["method"] == "learned").all():
        return float(np.mean([coverage_at(d[col].to_numpy(dtype=float), d["correct"].to_numpy(dtype=float), risk)
                              for _, d in g.groupby("seed")]))
    return coverage_at(g[col].to_numpy(dtype=float), g["correct"].to_numpy(dtype=float), risk)


def stratum(g, flag):
    return g if flag is None else g[(g["n_zero"] > 0) == flag]


def evaluate(df, part, name, lines, summary):
    d = df[(df["part"] == part) & (df["label_ok"] == 1) & df["p_gap"].notna()]
    cl = d[d["method"] == "classical"]
    lines.append(f"[{name}] 门控对缺轮的识别 AUC（{'验证' if part == 'cal' else '测试'}，经典方法给出的年份上）："
                 f"{auc(cl['p_gap'], cl['n_zero'] > 0):.3f}")
    for length, gl in d.groupby("length"):
        lines.append(f"  L={length}（经典方法 {gl['classical_method'].iloc[0]}；{gl['query_id'].nunique()} 条查询）")
        for sname, flag in STRATA:
            gs = stratum(gl, flag)
            le, cs = gs[gs["method"] == "learned"], gs[gs["method"] == "classical"]
            vals = {}
            for tag, g, col in (("学习·校准", le, "conf_cal"), ("学习·门控", le, "conf_gate"),
                                ("经典·校准", cs, "conf_cal"), ("经典·门控", cs, "conf_gate")):
                vals[tag] = [cov(g, col, r) for r in RISKS]
            lines.append(f"    {sname}（{gs['query_id'].nunique()} 条）：" + "；".join(
                f"{t} {' / '.join(f'{100 * v:.1f}' for v in vs)}" for t, vs in vals.items()))
            summary.append({"species": name, "length": length, "stratum": sname,
                            **{f"{t}_C@2%": vs[1] for t, vs in vals.items()}})


def bootstrap_diff(g, rng):
    # 学习模型（门控，三个种子平均）减经典方法（门控）的 C@2%，按网格整体重抽样
    cells = g["cell"].unique()
    by_cell = {c: g[g["cell"] == c] for c in cells}
    diffs = []
    for _ in range(N_BOOT):
        pick = rng.choice(cells, size=len(cells), replace=True)
        s = pd.concat([by_cell[c] for c in pick], ignore_index=True)
        le, cs = s[s["method"] == "learned"], s[s["method"] == "classical"]
        diffs.append(cov(le, "conf_gate", 0.02) - cov(cs, "conf_gate", 0.02))
    return np.percentile(diffs, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("psme", help="花旗松项目文件夹，例如 E:\\research3\\dendro_psme")
    ap.add_argument("--test", action="store_true", help="方法冻结后才用：评价测试集（只运行一次）")
    ap.add_argument("--quick", action="store_true", help="只取少量查询试跑，检查能否运行，结果不能用")
    args = ap.parse_args()
    part = "test" if args.test else "cal"
    parts = ["cal", "test"] if args.test else ["cal"]

    lines = ["实验 1a 第二版：缺轮风险门控（加入参考站点记录的缺轮比例）" + ("（快速试跑，结果不能用）" if args.quick else ""),
             "置信度：学习模型用实验 1c 的不分层校准，经典方法在同一校准集上按折拟合；门控版 = 校准后的置信度 ×（1 − 缺轮概率）。",
             "每行依次为学习模型校准、学习模型门控、经典方法校准、经典方法门控的 C@1/2/5%（%）；学习模型为三个种子的平均。", ""]
    summary, all_rows = [], []
    for root, name in ((DATA_DIR.parent, "西黄松 PIPO"), (Path(args.psme), "花旗松 PSME")):
        proj = load_project(root, parts, args.quick)
        df = calibrate_classical(build_rows(proj))
        df = apply_gate(df, part)
        df["species"] = name
        all_rows.append(df)
        cl = df[(df["part"] == "cal") & (df["method"] == "classical")]
        lines.append(f"[{name}] 特征检查（校准集，经典方法给出的年份上，均值：含缺轮 / 不含缺轮）：" + "，".join(
            f"{f} {cl.loc[cl['n_zero'] > 0, f].mean():.2f} / {cl.loc[cl['n_zero'] == 0, f].mean():.2f}"
            for f in ("t_one", "g_out1", "g_in1")))
        if args.test:
            ref = pd.read_parquet(proj["res_dir"] / "classical_scores_v3.parquet")
            t = df[(df["part"] == "test") & (df["method"] == "classical") & df["classical_method"].isin(["tBP", "tHO"])]
            m = t.merge(ref[["query_id", "method", "pred_end", "correct"]],
                        left_on=["query_id", "classical_method"], right_on=["query_id", "method"], suffixes=("", "_ref"))
            lines.append(f"[{name}] 自检：测试集经典方法重算 {len(m)} 条，与第 7 步年份不一致 "
                         f"{int((m['pred_end'] != m['pred_end_ref']).sum())} 条")
        tr = df[(df["part"] == part) & (df["method"] == "classical") & (df["label_ok"] == 1)]
        lines.append(f"[{name}] 只用缺轮先验 prior_any 时的 AUC：{auc(tr['prior_any'], tr['n_zero'] > 0):.3f}；"
                     f"先验特征均值（含缺轮 / 不含缺轮）：" + "，".join(
                         f"{f} {tr.loc[tr['n_zero'] > 0, f].mean():.3f} / {tr.loc[tr['n_zero'] == 0, f].mean():.3f}" for f in PRIOR))
        evaluate(df, part, name, lines, summary)
        lines.append("")

    s = pd.DataFrame(summary)
    key = s[(s["stratum"] == "混合（全部）") & s["length"].isin([50, 80])]
    clean = s[(s["stratum"] == "不含缺轮") & s["length"].isin([50, 80])]
    lines.append("选择指标（混合层 L=50、80 的 C@2%，四项平均）：学习·门控 "
                 f"{100 * key['学习·门控_C@2%'].mean():.1f}，学习·校准 {100 * key['学习·校准_C@2%'].mean():.1f}，"
                 f"经典·门控 {100 * key['经典·门控_C@2%'].mean():.1f}")
    lines.append("不含缺轮层的变化（学习·门控 − 学习·校准，L=50、80）：" + "，".join(
        f"{r.species} L={r.length} {100 * (r['学习·门控_C@2%'] - r['学习·校准_C@2%']):+.1f}"
        for _, r in clean.iterrows()))
    if args.test and not args.quick:
        rng = np.random.default_rng(2026)
        df = pd.concat(all_rows, ignore_index=True)
        lines.append("")
        lines.append("测试集差值（学习·门控 − 经典·门控，C@2%，95% 网格重抽样区间）：")
        for (name, length), g in df[(df["part"] == "test") & (df["label_ok"] == 1)].groupby(["species", "length"]):
            if length not in (50, 80):
                continue
            lo, hi = bootstrap_diff(g, rng)
            point = cov(g[g["method"] == "learned"], "conf_gate", 0.02) - cov(g[g["method"] == "classical"], "conf_gate", 0.02)
            lines.append(f"  {name} L={length} 混合层：{100 * point:+.1f}（{100 * lo:+.1f}～{100 * hi:+.1f}）")
    pd.concat(all_rows, ignore_index=True).to_parquet(DATA_DIR / "results" / f"gate_rows_v2_{part}.parquet", index=False)
    if not args.test:
        lines.append("")
        lines.append("测试集尚未评价：门控在验证集上定型并与 1b 比较之后，再加 --test 运行一次。")
    text = "\n".join(lines)
    if not args.quick:
        (REPORT_DIR / f"step25_absent_ring_gate_v2_{part}.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
