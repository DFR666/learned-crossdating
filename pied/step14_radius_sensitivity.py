import json
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch

import step6b_local_masters as s6b
from config_v4 import DATA_DIR, N_FOLDS, REF_RADIUS_KM, REPORT_DIR, SPLIT_SEED, TIDY_DIR, ensure_dirs
from step5_preprocess_qc import haversine_km
from step6_masters_queries import hollstein, replace_zeros
from step7_classical_v2 import coverage_at, decide, query_widths, score_query, series_lookup
from step8b_train_eval import CLASSICAL, load_masters, predict, prepare
from step10_a_full import SEEDS, train

RESULT_DIR = DATA_DIR / "results"
MODEL_DIR = DATA_DIR / "models"
RADII = (200, REF_RADIUS_KM, 400)
KINDS = ("combo", "learned")


def build_local(data, sites, years, radius):
    # 与第 6b 步相同的局部参考年表，只是换一个半径
    s6b.REF_RADIUS_KM = radius
    bp, ho, n = s6b.site_tables(data, years)
    store = {}
    for region, sr in sites.groupby("region"):
        sr = sr.reset_index(drop=True)
        for k in range(N_FOLDS):
            v = (k + 1) % N_FOLDS
            for split, targets, refs in (("test", sr[sr["fold"] == k], sr[sr["fold"] != k]),
                                         ("val", sr[sr["fold"] == v], sr[~sr["fold"].isin([k, v])])):
                for t in targets.itertuples(index=False):
                    dist = haversine_km(t.lat, t.lon, refs["lat"].to_numpy(), refs["lon"].to_numpy())
                    m = s6b.local_master(dist, refs["site"].to_numpy(), bp, ho, n)
                    store[(split, region, k, t.site)] = (m["bp"], m["ho"])
    s6b.REF_RADIUS_KM = REF_RADIUS_KM
    return store


def classical_scores(queries, lookup, store, y0):
    rng = np.random.default_rng(SPLIT_SEED)
    rows = []
    for row in queries.itertuples(index=False):
        w = query_widths(lookup, row)
        m_bp, m_ho = store[(row.split, row.region, int(row.fold), row.site)]
        sc = score_query(w, m_bp, m_ho)
        true_i = row.end_year - (row.window_start + row.length - 1)
        for name, (i, conf) in decide(sc, rng).items():
            if name in CLASSICAL:
                rows.append((row.query_id, name, int(i == true_i), conf))
    return pd.DataFrame(rows, columns=["query_id", "method", "correct", "conf"])


def c2(df):
    return coverage_at(df["conf"].to_numpy(dtype=float), df["correct"].to_numpy(dtype=float), 0.02)


def main():
    ensure_dirs()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    span = json.loads((TIDY_DIR / "eval_span.json").read_text(encoding="utf-8"))
    years = list(range(span["eval_start"], span["eval_end"] + 1))
    y0, window = years[0], len(years)
    dt = {"site": str, "series": str}

    data = pd.read_parquet(TIDY_DIR / "bp_final.parquet")
    data = data.sort_values(["site", "series", "year"]).reset_index(drop=True)
    filled = data.groupby(["site", "series"], sort=False)["width"].transform(replace_zeros)
    data["ho"] = filled.groupby([data["site"], data["series"]], sort=False).transform(hollstein)
    sites = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype={"site": str})
    sites = sites[sites["site"].isin(data["site"].unique())].reset_index(drop=True)
    lookup = series_lookup(data)

    queries = pd.read_csv(TIDY_DIR / "queries.csv", dtype=dt)
    queries = queries.merge(pd.read_csv(TIDY_DIR / "label_check.csv"), on="query_id", how="left")
    train_q = pd.read_csv(TIDY_DIR / "train_queries.csv", dtype=dt)
    train_q = train_q[train_q["label_ok"] == 1]

    base_store = load_masters()          # 训练用参考年表与 300 km 的测试/验证参考年表
    stores = {REF_RADIUS_KM: base_store}
    for r in RADII:
        if r != REF_RADIUS_KM:
            t0 = time.time()
            built = build_local(data, sites, years, r)
            stores[r] = {**base_store, **built}
            print(f"{r} km 参考年表构建完成，{time.time() - t0:.0f} 秒", flush=True)

    # 经典方法：每个半径各算一遍（验证集用来选最好的方法）
    cl = []
    for r in RADII:
        t0 = time.time()
        cl.append(classical_scores(queries, lookup, stores[r], y0).assign(radius=r))
        print(f"{r} km 经典方法打分完成，{time.time() - t0:.0f} 秒", flush=True)
    cl = pd.concat(cl, ignore_index=True).merge(queries, on="query_id")

    # 学习模型与组合模型：与第 10 步相同的训练数据和种子，训练一次，在三个半径的测试参考年表上分别评估
    items = prepare(queries, lookup)
    tr_items = prepare(train_q, lookup)
    by_key, tr_by = {}, {}
    for it in items:
        by_key.setdefault((it["region"], it["fold"], it["split"]), []).append(it)
    for it in tr_items:
        tr_by.setdefault((it["region"], it["fold"]), []).append(it)

    rows = []
    kind_index = {"combo": 0, "learned": 1}
    for region in sorted(queries["region"].unique()):
        for k in range(N_FOLDS):
            tr = tr_by.get((region, k), [])
            va = by_key.get((region, k, "val"), [])
            te = by_key.get((region, k, "test"), [])
            va_fit = [it for it in va if it["label_ok"]]
            for s in SEEDS:
                for kind in KINDS:
                    t0 = time.time()
                    seed = SPLIT_SEED * 100 + k * 10 + s * 4 + kind_index[kind]
                    model, _, epochs, _ = train(kind, tr, va_fit, base_store, years, window, device, seed)
                    torch.save(model.state_dict(), MODEL_DIR / f"{kind}_{region}_fold{k}_seed{s}.pt")
                    for r in RADII:
                        for qid, correct, conf in predict(model, te, stores[r], years, window, device):
                            rows.append((qid, kind, s, r, "test", correct, conf))
                    for qid, correct, conf in predict(model, va, base_store, years, window, device):
                        rows.append((qid, kind, s, REF_RADIUS_KM, "val", correct, conf))
                    print(f"{region} 第 {k} 折 种子 {s} {kind:7s}：{epochs} 轮，{time.time() - t0:.0f} 秒", flush=True)

    le = pd.DataFrame(rows, columns=["query_id", "method", "seed", "radius", "split_pred", "correct", "conf"])
    le.to_parquet(RESULT_DIR / "radius_learned_scores.parquet", index=False)
    cl.to_parquet(RESULT_DIR / "radius_classical_scores.parquet", index=False)
    le = le.merge(queries, on="query_id")

    def a_stratum(df):
        keep = (df["region"] == "EA") | (df["n_zero_in_span"] == 0)
        return df[keep & (df["label_ok"] == 1)]

    cl, le_t = a_stratum(cl), a_stratum(le[le["split_pred"] == "test"])

    lines = ["参考半径敏感性：学习模型和组合模型都用 300 km 的训练数据训练一次（与第 10 步相同的种子），"
             "再分别在 200 / 300 / 400 km 的测试参考年表上评估；经典方法在每个半径下重新打分，"
             "并在同一半径的验证集上按 C@2% 选最好的方法。只看东部全部、西部不含缺轮，剔除标注不一致的查询"]

    # 与第 10 步的一致性：300 km 时学习模型的结果应当重现第 10 步
    prev = pd.read_parquet(RESULT_DIR / "a_full_scores.parquet")
    prev = a_stratum(prev[prev["method"] == "learned"])
    now = le_t[(le_t["method"] == "learned") & (le_t["radius"] == REF_RADIUS_KM)]
    diffs = []
    for (region, length), g in now.groupby(["region", "length"]):
        p = prev[(prev["region"] == region) & (prev["length"] == length)]
        diffs.append(abs(np.mean([c2(g[g["seed"] == s]) for s in SEEDS]) -
                         np.mean([c2(p[p["seed"] == s]) for s in SEEDS])))
    lines.append(f"自检：{REF_RADIUS_KM} km 时学习模型的 C@2% 与第 10 步的最大差异为 {100 * max(diffs):.2f} 个百分点")

    for (region, length), g in cl.groupby(["region", "length"]):
        lines.append("")
        lines.append(f"{region} L={length}")
        for r in RADII:
            gr = g[g["radius"] == r]
            val, test = gr[gr["split"] == "val"], gr[gr["split"] == "test"]
            best = max(CLASSICAL, key=lambda m: c2(val[val["method"] == m]))
            bt = test[test["method"] == best]
            lr = le_t[(le_t["region"] == region) & (le_t["length"] == length) & (le_t["radius"] == r)]
            res = {}
            for kind in KINDS:
                kk = lr[lr["method"] == kind]
                res[kind] = (np.mean([c2(kk[kk["seed"] == s]) for s in SEEDS]), kk["correct"].mean())
            lines.append(f"  {r} km：最好的经典 {best} C@2% {100 * c2(bt):.1f}%（准确率 {100 * bt['correct'].mean():.1f}%）；"
                         f"组合 {100 * res['combo'][0]:.1f}%；学习模型 {100 * res['learned'][0]:.1f}%"
                         f"（准确率 {100 * res['learned'][1]:.1f}%）；学习减经典 {100 * (res['learned'][0] - c2(bt)):+.1f}")

    text = "\n".join(lines)
    print("\n" + text)
    (REPORT_DIR / "step14_radius_sensitivity.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step14_radius_sensitivity.txt；模型权重存在 data/models/")


if __name__ == "__main__":
    main()
