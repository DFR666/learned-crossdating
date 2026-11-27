import json

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from config_v4 import DATA_DIR, REPORT_DIR, SPLIT_SEED, TIDY_DIR, ensure_dirs
from step5_preprocess_qc import bp_index
from step6_masters_queries import hollstein, replace_zeros

RESULT_DIR = DATA_DIR / "results"
METHODS = ["tBP", "tHO", "GLK", "tBP_rel", "random"]
RISKS = (0.01, 0.02, 0.05)
HEADROOM = 0.80
N_BOOT = 1000


def corr_rows(x, X):
    xc = x - x.mean()
    Xc = X - X.mean(axis=1, keepdims=True)
    den = np.sqrt((Xc ** 2).sum(axis=1) * (xc ** 2).sum())
    return np.where(den > 0, Xc @ xc / np.where(den > 0, den, 1.0), 0.0)


def t_from_r(r, n):
    r = np.clip(r, -0.999999, 0.999999)
    return r * np.sqrt(n - 2) / np.sqrt(1 - r ** 2)


def score_query(q_w, m_bp, m_ho):
    length = len(q_w)
    q_bp = bp_index(q_w)
    q_ho = hollstein(q_w)
    Mb = sliding_window_view(m_bp, length)
    Mh = sliding_window_view(m_ho, length)

    vb = ~np.isnan(q_bp)
    t_bp = t_from_r(corr_rows(q_bp[vb], Mb[:, vb]), vb.sum())
    vh = ~np.isnan(q_ho)
    t_ho = t_from_r(corr_rows(q_ho[vh], Mh[:, vh]), vh.sum())
    prod = np.sign(q_ho[vh]) * np.sign(Mh[:, vh])
    glk = ((prod > 0) + 0.5 * (prod == 0)).mean(axis=1)
    return {"tBP": t_bp, "tHO": t_ho, "GLK": glk}


def decide(scores, rng):
    out = {}
    for name in ("tBP", "tHO", "GLK"):
        s = scores[name]
        i = int(np.argmax(s))
        out[name] = (i, float(s[i]))
    # 相对统计量：仍取 t 值最大的位置，置信度改为它相对其余位置的标准分
    s = scores["tBP"]
    i = int(np.argmax(s))
    rest = np.delete(s, i)
    out["tBP_rel"] = (i, float((s[i] - rest.mean()) / (rest.std() + 1e-9)))
    r = rng.random(len(s))
    out["random"] = (int(np.argmax(r)), float(r.max()))
    return out


def coverage_at(conf, correct, risk):
    order = np.argsort(-conf, kind="stable")
    err = np.cumsum(1 - correct[order]) / np.arange(1, len(order) + 1)
    ok = np.flatnonzero(err <= risk)
    return 0.0 if len(ok) == 0 else (ok[-1] + 1) / len(order)


def series_lookup(data):
    out = {}
    for key, g in data.groupby(["site", "series"], sort=False):
        out[key] = (g["year"].to_numpy(), g["width"].to_numpy())
    return out


def query_widths(lookup, row):
    yrs, w = lookup[(row.site, row.series)]
    sel = (yrs >= row.first_year) & (yrs <= row.end_year) & (w > 0)
    return w[sel].astype(float)


def own_site_check(data, queries, lookup, years):
    # 代码自检：参考年表取查询所在站点自己的年表。
    # 含查询序列本身时应几乎全部放回原位；去掉查询序列（留一）时的结果作为同站点交叉定年的上限参考
    lines = []
    y0 = years.start
    q_all = queries[(queries["split"] == "test") & (queries["length"] == 80) &
                    (queries["n_zero_in_span"] == 0)]
    for region, q in q_all.groupby("region"):
        hit_in, hit_loo = [], []
        for site, qs in q.groupby("site"):
            g = data[(data["site"] == site) & (data["year"] >= y0) & (data["year"] < years.stop)]
            pb = g.pivot(index="series", columns="year", values="bp").reindex(columns=years)
            ph = g.pivot(index="series", columns="year", values="ho").reindex(columns=years)
            sb, cb = np.nansum(pb.to_numpy(), axis=0), np.sum(~np.isnan(pb.to_numpy()), axis=0)
            sh, ch = np.nansum(ph.to_numpy(), axis=0), np.sum(~np.isnan(ph.to_numpy()), axis=0)
            for row in qs.itertuples(index=False):
                w = query_widths(lookup, row)
                a = row.window_start - y0
                b = a + (row.window_end - row.window_start + 1)
                true_i = row.end_year - (row.window_start + len(w) - 1)
                xb = np.nan_to_num(pb.loc[row.series].to_numpy())
                xh = np.nan_to_num(ph.loc[row.series].to_numpy())
                hb = ~np.isnan(pb.loc[row.series].to_numpy())
                hh = ~np.isnan(ph.loc[row.series].to_numpy())
                for mb, mh, store in (
                    (sb / np.maximum(cb, 1), sh / np.maximum(ch, 1), hit_in),
                    ((sb - xb) / np.maximum(cb - hb, 1), (sh - xh) / np.maximum(ch - hh, 1), hit_loo),
                ):
                    sc = score_query(w, mb[a:b], mh[a:b])
                    store.append(int(np.argmax(sc["tBP"])) == true_i)
        lines.append(f"  {region}（{len(hit_in)} 条不含缺轮的 80 年片段）：本站点年表含查询序列时放回原位 "
                     f"{100 * np.mean(hit_in):.1f}%；去掉查询序列后 {100 * np.mean(hit_loo):.1f}%")
    return lines


def main():
    ensure_dirs()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    span = json.loads((TIDY_DIR / "eval_span.json").read_text(encoding="utf-8"))
    years = range(span["eval_start"], span["eval_end"] + 1)

    data = pd.read_parquet(TIDY_DIR / "bp_final.parquet")
    data = data.sort_values(["site", "series", "year"]).reset_index(drop=True)
    filled = data.groupby(["site", "series"], sort=False)["width"].transform(replace_zeros)
    data["ho"] = filled.groupby([data["site"], data["series"]], sort=False).transform(hollstein)
    masters = pd.read_parquet(TIDY_DIR / "local_masters.parquet")
    queries = pd.read_csv(TIDY_DIR / "queries.csv", dtype={"site": str, "series": str})
    cells = pd.read_csv(TIDY_DIR / "site_folds.csv")[["site", "cell"]]
    lookup = series_lookup(data)

    mdict = {}
    for key, g in masters.groupby(["region", "fold", "split", "site"]):
        g = g.set_index("year").reindex(years)
        mdict[key] = (g["bp"].to_numpy(), g["ho"].to_numpy())

    rng = np.random.default_rng(SPLIT_SEED)
    rows = []
    for row in queries.itertuples(index=False):
        w = query_widths(lookup, row)
        if len(w) != row.length:
            raise RuntimeError(f"查询 {row.query_id} 的实测年轮数为 {len(w)}，应为 {row.length}")
        m_bp, m_ho = mdict[(row.region, row.fold, row.split, row.site)]
        a = row.window_start - years.start
        b = a + (row.window_end - row.window_start + 1)
        sc = score_query(w, m_bp[a:b], m_ho[a:b])
        first_end = row.window_start + row.length - 1
        true_i = row.end_year - first_end
        for name, (i, conf) in decide(sc, rng).items():
            rank = int((sc["tBP"] > sc["tBP"][true_i]).sum()) + 1 if name == "tBP" else -1
            rows.append((row.query_id, name, first_end + i, int(i == true_i), conf, rank))

    res = pd.DataFrame(rows, columns=["query_id", "method", "pred_end", "correct", "conf", "true_rank_tbp"])
    res = res.merge(queries, on="query_id")
    res.to_parquet(RESULT_DIR / "classical_scores_v3.parquet", index=False)

    lines = ["一、单元检查"]
    lines += own_site_check(data, queries, lookup, years)
    rnd = res[(res["method"] == "random") & (res["split"] == "test")]
    n_cand = rnd["window_end"] - rnd["window_start"] + 1 - rnd["length"] + 1
    chance = (1.0 / n_cand).mean() if len(rnd) else float("nan")
    lines.append(f"  随机打分的准确率 {100 * rnd['correct'].mean():.2f}%，理论值约 {100 * chance:.2f}%")

    lines.append("")
    lines.append("二、测试集结果（准确率 / 误判率 1%、2%、5% 时的覆盖率）")
    res["stratum"] = np.where(res["n_zero_in_span"] > 0, "含缺轮", "不含缺轮")
    for (region, length), g in res[res["split"] == "test"].groupby(["region", "length"]):
        lines.append(f"{region} L={length}（{g['query_id'].nunique()} 条）")
        for name in METHODS[:-1]:
            h = g[g["method"] == name]
            cov = [coverage_at(h["conf"].to_numpy(), h["correct"].to_numpy(), r) for r in RISKS]
            text = f"  {name:8s} 全部：{100 * h['correct'].mean():5.1f}% / " + \
                   " / ".join(f"{100 * c:5.1f}%" for c in cov)
            for st, hs in h.groupby("stratum"):
                c2 = coverage_at(hs["conf"].to_numpy(), hs["correct"].to_numpy(), 0.02)
                text += f"；{st} {len(hs)} 条 准确率 {100 * hs['correct'].mean():.1f}% C@2% {100 * c2:.1f}%"
            lines.append(text)

    lines.append("")
    lines.append(f"三、提升空间（在验证集上按 C@2% 选出最好的经典方法，再看它在测试集上的 C@2%，以 {int(HEADROOM * 100)}% 为参考线）")
    lines.append("  A 的提升空间看“不含缺轮”这一层；“含缺轮”这一层单一偏移的方法本来就难对上，属于 B 和合并方法的范围")
    res = res.merge(cells, on="site", how="left")
    brng = np.random.default_rng(SPLIT_SEED + 1)
    strata = {"全部": None, "不含缺轮": "不含缺轮", "含缺轮": "含缺轮"}
    for (region, length), g in res.groupby(["region", "length"]):
        for label, st in strata.items():
            gs = g if st is None else g[g["stratum"] == st]
            val = gs[gs["split"] == "val"]
            test = gs[gs["split"] == "test"]
            if val.empty or test.empty:
                continue
            best = max(METHODS[:-1], key=lambda m: coverage_at(
                val.loc[val["method"] == m, "conf"].to_numpy(),
                val.loc[val["method"] == m, "correct"].to_numpy(), 0.02))
            t = test[test["method"] == best]
            c2 = coverage_at(t["conf"].to_numpy(), t["correct"].to_numpy(), 0.02)
            parts = {c: (h["conf"].to_numpy(), h["correct"].to_numpy()) for c, h in t.groupby("cell")}
            cell_ids = list(parts)
            boot = []
            for _ in range(N_BOOT):
                pick = brng.choice(len(cell_ids), size=len(cell_ids), replace=True)
                conf = np.concatenate([parts[cell_ids[i]][0] for i in pick])
                corr = np.concatenate([parts[cell_ids[i]][1] for i in pick])
                boot.append(coverage_at(conf, corr, 0.02))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            flag = "有提升空间" if c2 <= HEADROOM else "空间不足"
            lines.append(f"  {region} L={length} {label}（{t['query_id'].nunique()} 条）：最好的经典方法 {best}，"
                         f"测试 C@2% {100 * c2:.1f}%（95% 区间 {100 * lo:.1f}–{100 * hi:.1f}%），{flag}")

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "step7_classical_v3.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step7_classical_v3.txt")


if __name__ == "__main__":
    main()
