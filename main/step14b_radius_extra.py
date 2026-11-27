import json
import time

import numpy as np
import pandas as pd

import step7b_extra_baselines as s7b
from config_v4 import DATA_DIR, REF_RADIUS_KM, REPORT_DIR, TIDY_DIR, ensure_dirs
from step5_preprocess_qc import bp_index
from step6_masters_queries import hollstein, replace_zeros
from step6b_local_masters import site_tables
from step7_classical_v2 import coverage_at, query_widths, score_query, series_lookup
from step8b_train_eval import CLASSICAL
from step14_radius_sensitivity import build_local

RESULT_DIR = DATA_DIR / "results"
RADII = (200, 400)
POOL6 = CLASSICAL + ("vote", "CDI~")


def main():
    ensure_dirs()
    span = json.loads((TIDY_DIR / "eval_span.json").read_text(encoding="utf-8"))
    years = list(range(span["eval_start"], span["eval_end"] + 1))
    data = pd.read_parquet(TIDY_DIR / "bp_final.parquet").sort_values(["site", "series", "year"]).reset_index(drop=True)
    filled = data.groupby(["site", "series"], sort=False)["width"].transform(replace_zeros)
    data["ho"] = filled.groupby([data["site"], data["series"]], sort=False).transform(hollstein)
    bp_tab, _, _ = site_tables(data, years)
    site_bp = {s: bp_tab.loc[s].to_numpy(dtype=float) for s in bp_tab.index}
    sites = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype={"site": str})
    sites = sites[sites["site"].isin(site_bp)].reset_index(drop=True)
    coords = {r.site: (r.lat, r.lon) for r in sites.itertuples(index=False)}
    queries = pd.read_csv(TIDY_DIR / "queries.csv", dtype={"site": str, "series": str})
    queries = queries.merge(pd.read_csv(TIDY_DIR / "label_check.csv"), on="query_id", how="left")
    lookup = series_lookup(data)

    rows = []
    for radius in RADII:
        t0 = time.time()
        store = build_local(data, sites, years, radius)
        s7b.REF_RADIUS_KM = radius          # 投票的参考站点与该半径下的局部参考年表一致
        for row in queries.itertuples(index=False):
            w = query_widths(lookup, row)
            first_end = row.window_start + row.length - 1
            true_i = row.end_year - first_end
            m_bp, m_ho = store[(row.split, row.region, int(row.fold), row.site)]
            c = s7b.cdi_like(score_query(w, m_bp, m_ho))
            i = int(np.argmax(c))
            rows.append((row.query_id, "CDI~", radius, first_end + i, int(i == true_i), float(c[i])))
            names = s7b.voters_for(row, sites, coords)
            votes, tsum, _ = s7b.vote(bp_index(w), row.length, {s: site_bp[s] for s in names}, names)
            if votes.max() > 0:
                score = votes + 1e-3 * tsum / np.maximum(votes, 1)
                i, conf = int(np.argmax(score)), float(score.max())
            else:
                i, conf = int(np.argmax(c)), -1.0
            rows.append((row.query_id, "vote", radius, first_end + i, int(i == true_i), conf))
        s7b.REF_RADIUS_KM = REF_RADIUS_KM
        print(f"{radius} km 完成，{time.time() - t0:.0f} 秒", flush=True)

    extra = pd.DataFrame(rows, columns=["query_id", "method", "radius", "pred_end", "correct", "conf"])
    extra.to_parquet(RESULT_DIR / "radius_extra_scores.parquet", index=False)

    # 六种经典方法在各半径下的最好者（验证集上选）与学习模型对比
    cols = ["query_id", "method", "radius", "correct", "conf"]
    base = pd.read_parquet(RESULT_DIR / "radius_classical_scores.parquet")[cols]
    at300 = pd.read_parquet(RESULT_DIR / "extra_baselines.parquet")[["query_id", "method", "correct", "conf"]].assign(
        radius=REF_RADIUS_KM)
    six = pd.concat([base, extra[cols], at300[cols]], ignore_index=True).merge(queries, on="query_id")
    six = six[six["method"].isin(POOL6) & (six["label_ok"] == 1)]
    six = six[(six["region"] == "EA") | (six["n_zero_in_span"] == 0)]
    le = pd.read_parquet(RESULT_DIR / "radius_learned_scores.parquet").merge(queries, on="query_id")
    le = le[(le["method"] == "learned") & (le["split_pred"] == "test") & (le["label_ok"] == 1)]
    le = le[(le["region"] == "EA") | (le["n_zero_in_span"] == 0)]

    c2 = lambda d: coverage_at(d["conf"].to_numpy(dtype=float), d["correct"].to_numpy(dtype=float), 0.02)
    lines = ["参考半径敏感性（六种经典方法）：近似 CDI 与多参考年表投票在 200、400 km 下重新计算，"
             "其余四种沿用第 14 步；最好的经典方法在同一半径的验证集上按 C@2% 选出；只看东部全部、西部不含缺轮"]
    for (region, length), g in six.groupby(["region", "length"]):
        lines.append(f"{region} L={length}")
        for radius in sorted(g["radius"].unique()):
            gr = g[g["radius"] == radius]
            val, test = gr[gr["split"] == "val"], gr[gr["split"] == "test"]
            best = max(POOL6, key=lambda m: c2(val[val["method"] == m]))
            bt = test[test["method"] == best]
            lr = le[(le["region"] == region) & (le["length"] == length) & (le["radius"] == radius)]
            lc = np.mean([c2(d) for _, d in lr.groupby("seed")])
            lines.append(f"  {radius} km：最好的经典 {best} {100 * c2(bt):.1f}%；学习模型 {100 * lc:.1f}%；"
                         f"学习减经典 {100 * (lc - c2(bt)):+.1f}")
    text = "\n".join(lines)
    print("\n" + text)
    (REPORT_DIR / "step14b_radius_extra.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step14b_radius_extra.txt 和 data/results/radius_extra_scores.parquet")


if __name__ == "__main__":
    main()
