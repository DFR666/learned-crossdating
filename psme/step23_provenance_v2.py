import numpy as np
import pandas as pd
import torch

import step6b_local_masters as s6b
from config_v4 import N_FOLDS, REF_RADIUS_KM, REPORT_DIR, SPLIT_SEED, TIDY_DIR, ensure_dirs
from frozen_eval_v2 import (RESULT_DIR, a_stratum, bootstrap_diff, c2, chosen_classical, classical_predict,
                            learned_predict, load_context)
from step5_preprocess_qc import haversine_km
from step6b_local_masters import local_master, site_tables
from step7_classical_v2 import query_widths
from step8b_train_eval import prepare

SHIFTS_KM = (200, 400)
EARTH_KM = 6371.0
N_BOOT = 1000
MAIN = "本站点 300 km 内（主分析）"
REGIONAL = "整个区域的平均年表"


def displaced(lat, lon, bearing, dist_km):
    # 从 (lat, lon) 沿方位角 bearing（弧度）走 dist_km 后的位置（球面公式）
    p1, l1, d = np.radians(lat), np.radians(lon), dist_km / EARTH_KM
    p2 = np.arcsin(np.sin(p1) * np.cos(d) + np.cos(p1) * np.sin(d) * np.cos(bearing))
    l2 = l1 + np.arctan2(np.sin(bearing) * np.sin(d) * np.cos(p1), np.cos(d) - np.sin(p1) * np.sin(p2))
    return np.degrees(p2), np.degrees(l2)


def main():
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = load_context()
    years, data, sites, queries, lookup, store = (ctx[k] for k in ("years", "data", "sites", "queries", "lookup", "store"))
    best = chosen_classical(queries)
    if any(m == "vote" for m in best.values()):
        raise RuntimeError("主分析选出的经典方法中有投票法，本脚本未实现偏移情形下的投票，需要先补上")
    rng = np.random.default_rng(SPLIT_SEED + 23)
    bp, ho, n = site_tables(data, years)

    # 每个站点一个随机方向；偏移情形同时用这个方向和相反方向，两次结果合并，减少单一方向的偶然性
    bearings = {s: rng.uniform(0, 2 * np.pi) for s in sites["site"]}
    def ref_distance(t, refs, center_dist):
        # 参考年表所用站点（以中心点 300 km 内为准，不足 3 个时取最近 3 个）到真实站点的平均距离
        order = np.argsort(center_dist, kind="stable")
        used = order[:max(int((center_dist <= REF_RADIUS_KM).sum()), 3)]
        true_dist = haversine_km(t.lat, t.lon, refs["lat"].to_numpy(), refs["lon"].to_numpy())
        return float(true_dist[used].mean())

    stores = {MAIN: [((0,), {})]}
    nearest = {MAIN: {}}
    for region, sr in sites.groupby("region"):
        for k in range(N_FOLDS):
            refs = sr[sr["fold"] != k]
            for t in sr[sr["fold"] == k].itertuples(index=False):
                dist = haversine_km(t.lat, t.lon, refs["lat"].to_numpy(), refs["lon"].to_numpy())
                nearest[MAIN][(t.site, 0)] = ref_distance(t, refs, dist)
    for shift in SHIFTS_KM:
        name = f"来源偏移 {shift} km（两个相反方向合并）"
        stores[name], nearest[name] = [], {}
        for d_i, extra in enumerate((0.0, np.pi)):
            sc = {}
            for region, sr in sites.groupby("region"):
                for k in range(N_FOLDS):
                    refs = sr[sr["fold"] != k]
                    for t in sr[sr["fold"] == k].itertuples(index=False):
                        lat, lon = displaced(t.lat, t.lon, bearings[t.site] + extra, shift)
                        dist = haversine_km(lat, lon, refs["lat"].to_numpy(), refs["lon"].to_numpy())
                        m = local_master(dist, refs["site"].to_numpy(), bp, ho, n)
                        sc[("test", region, k, t.site)] = (m["bp"], m["ho"])
                        nearest[name][(t.site, d_i)] = ref_distance(t, refs, dist)
            stores[name].append(((d_i,), sc))
    sc = {}
    nearest[REGIONAL] = {}
    s6b.REF_RADIUS_KM = 1e9
    for region, sr in sites.groupby("region"):
        for k in range(N_FOLDS):
            refs = sr[sr["fold"] != k]
            for t in sr[sr["fold"] == k].itertuples(index=False):
                dist = haversine_km(t.lat, t.lon, refs["lat"].to_numpy(), refs["lon"].to_numpy())
                m = local_master(dist, refs["site"].to_numpy(), bp, ho, n)
                sc[("test", region, k, t.site)] = (m["bp"], m["ho"])
                nearest[REGIONAL][(t.site, 0)] = float(dist.mean())
    s6b.REF_RADIUS_KM = REF_RADIUS_KM
    stores[REGIONAL] = [((0,), sc)]

    test = a_stratum(queries[queries["split"] == "test"])
    items = prepare(test, lookup)
    widths = {row.query_id: query_widths(lookup, row) for row in test.itertuples(index=False)}
    cells = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype={"site": str}).set_index("site")["cell"]

    le_all, cl_all = [], []
    for name, parts in stores.items():
        for (d_i,), sc in parts:
            st = {**store, **sc}
            le_all.append(learned_predict(items, st, years, device).assign(scenario=name, direction=d_i))
            rows = []
            for row in test.itertuples(index=False):
                m_bp, m_ho = st[("test", row.region, int(row.fold), row.site)]
                true_i = row.end_year - (row.window_start + row.length - 1)
                method = best[(row.region, row.length)]
                i, conf = classical_predict(widths[row.query_id], m_bp, m_ho, rng)[method]
                rows.append((row.query_id, method, int(i == true_i), conf))
            cl_all.append(pd.DataFrame(rows, columns=["query_id", "method", "correct", "conf"])
                          .assign(scenario=name, direction=d_i))
        print(f"{name} 完成", flush=True)
    le_all, cl_all = pd.concat(le_all, ignore_index=True), pd.concat(cl_all, ignore_index=True)
    le_all.to_parquet(RESULT_DIR / "provenance_learned_v2.parquet", index=False)
    cl_all.to_parquet(RESULT_DIR / "provenance_classical_v2.parquet", index=False)

    lines = ["来源不确定：同一批测试查询（东部全部、西部不含缺轮，剔除标注不一致），分别用以下参考年表定年——本站点 300 km 内"
             f"（主分析）；假设来源偏移 {'、'.join(str(s) for s in SHIFTS_KM)} km，在偏移点 300 km 内建的局部年表（每个站点取一个随机方向"
             "和它的相反方向，两次结果合并计算）；整个区域的平均年表。参考站点始终不含测试折。学习模型为已冻结的模型（三个种子），"
             "经典方法为主分析在验证集上选出的那一种；差值区间按网格整体重抽样（同一网格的查询及其两个方向一起抽）"]
    # 自检：主分析情形应与已保存的主结果逐条相同
    v2 = RESULT_DIR / "a_full_scores_v2.parquet"
    prev = pd.read_parquet(v2) if v2.exists() else pd.read_parquet(RESULT_DIR / "a_full_scores.parquet")
    if "split_pred" in prev.columns:
        prev = prev[prev["split_pred"] == "test"]
    prev = prev[prev["method"] == "learned"][["query_id", "seed", "correct", "conf"]]
    chk = le_all[le_all["scenario"] == MAIN].merge(prev, on=["query_id", "seed"], suffixes=("", "_main"))
    cols = ["query_id", "method", "correct", "conf"]
    saved = pd.concat([pd.read_parquet(RESULT_DIR / "classical_scores_v3.parquet")[cols],
                       pd.read_parquet(RESULT_DIR / "extra_baselines.parquet")[cols]], ignore_index=True)
    chk_c = cl_all[cl_all["scenario"] == MAIN].merge(saved, on=["query_id", "method"], suffixes=("", "_main"))
    lines.append(f"自检：主分析情形下学习模型与已保存结果比对 {len(chk)} 条，对错不一致 {int((chk['correct'] != chk['correct_main']).sum())} 条，"
                 f"置信度最大差异 {float((chk['conf'] - chk['conf_main']).abs().max()):.1e}；经典方法比对 {len(chk_c)} 条，"
                 f"对错不一致 {int((chk_c['correct'] != chk_c['correct_main']).sum())} 条")
    lines.append("各情形下，参考年表所用站点到真实站点的平均距离（各站点取中位数）：")
    for name, d in nearest.items():
        for region, sr in sites.groupby("region"):
            members = set(sr["site"])
            vals = [v for (site, _), v in d.items() if site in members]
            lines.append(f"  {name} {region}：{np.median(vals):.0f} km")

    lines.append("")
    lines.append("C@2%（学习模型 / 经典）与准确率（学习模型 / 经典），以及学习模型减经典的 C@2%（95% 区间）")
    for (region, length), g in test.groupby(["region", "length"]):
        ids = sorted(g["query_id"])
        site_of = g.set_index("query_id")["site"]
        lines.append(f"  {region} L={length}（{len(ids)} 条，经典方法 {best[(region, length)]}）")
        for name in stores:
            le = le_all[(le_all["scenario"] == name) & le_all["query_id"].isin(ids)]
            cl = cl_all[(cl_all["scenario"] == name) & cl_all["query_id"].isin(ids)]
            units = sorted(set(zip(cl["query_id"], cl["direction"])))
            c = cl.set_index(["query_id", "direction"]).loc[units]
            per = {s: d.set_index(["query_id", "direction"]).loc[units] for s, d in le.groupby("seed")}
            l_c2 = np.mean([c2(p["conf"], p["correct"]) for p in per.values()])
            l_acc = np.mean([p["correct"].mean() for p in per.values()])
            cell_of = cells.reindex([site_of[q] for q, _ in units]).to_numpy()
            lo, hi = bootstrap_diff({s: (p["conf"].to_numpy(), p["correct"].to_numpy()) for s, p in per.items()},
                                    (c["conf"].to_numpy(), c["correct"].to_numpy()), cell_of, rng, N_BOOT)
            lines.append(f"    {name}：C@2% {100 * l_c2:.1f} / {100 * c2(c['conf'], c['correct']):.1f}；"
                         f"准确率 {100 * l_acc:.1f} / {100 * c['correct'].mean():.1f}；"
                         f"差值 {100 * (l_c2 - c2(c['conf'], c['correct'])):+.1f}（{100 * lo:+.1f}～{100 * hi:+.1f}）")

    text = "\n".join(lines)
    print("\n" + text)
    (REPORT_DIR / "step23_provenance_v2.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step23_provenance_v2.txt")


if __name__ == "__main__":
    main()
