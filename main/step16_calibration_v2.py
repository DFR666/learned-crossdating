import json
import os
import warnings

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from config_v4 import DATA_DIR, N_FOLDS, REPORT_DIR, TIDY_DIR, ensure_dirs
from step5_preprocess_qc import haversine_km
from step6_masters_queries import hollstein, replace_zeros
from step6b_local_masters import local_master, site_tables
from step7_classical_v2 import coverage_at
from step8b_train_eval import Learned, batches, load_masters, prepare
from step10_a_full import SEEDS
from step13_supplementary import fit_logistic

RESULT_DIR = DATA_DIR / "results"
MODEL_DIR = DATA_DIR / "models"
N_BINS = 10
HIGH = 0.9


def calibration_masters(data, sites, years):
    # 校准用参考年表：验证折的查询，参考站点取“除测试折外的全部站点、并排除本站点所在网格”，
    # 参考密度与测试时相当，又不用到测试折的任何数据
    bp, ho, n = site_tables(data, years)
    out = {}
    for region, sr in sites.groupby("region"):
        sr = sr.reset_index(drop=True)
        for k in range(N_FOLDS):
            v = (k + 1) % N_FOLDS
            for t in sr[sr["fold"] == v].itertuples(index=False):
                refs = sr[(sr["fold"] != k) & (sr["cell"] != t.cell)]
                dist = haversine_km(t.lat, t.lon, refs["lat"].to_numpy(), refs["lon"].to_numpy())
                m = local_master(dist, refs["site"].to_numpy(), bp, ho, n)
                out[("val", region, k, t.site)] = (m["bp"], m["ho"])
    return out


def logits_for(model, items, store, years, window, device):
    out = {}
    model.eval()
    with torch.no_grad():
        for ids, qb, qh, mb, mh, tgt in batches(items, store, years, window, device):
            lg = model(qb, qh, mb, mh).double().cpu().numpy()
            for i, q in enumerate(ids):
                out[q] = (lg[i], int(tgt[i]))
    return out


def fit_temperature(logit_map):
    # 只拟合一个温度，使校准集上的平均交叉熵最小；不同长度的片段候选位置数不同，按长度分组求和
    groups = {}
    for lg, y in logit_map.values():
        groups.setdefault(len(lg), ([], []))
        groups[len(lg)][0].append(lg)
        groups[len(lg)][1].append(y)
    tensors = [(torch.tensor(np.stack(a)), torch.tensor(b)) for a, b in groups.values()]
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = sum(F.cross_entropy(L / log_t.exp(), y, reduction="sum") for L, y in tensors)
        loss = loss / sum(len(y) for _, y in tensors)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp().item())


def softmax_max(lg, t):
    z = lg / t
    z = z - z.max()
    p = np.exp(z)
    return float(p.max() / p.sum())


def ece(conf, correct):
    conf, correct = np.asarray(conf, dtype=float), np.asarray(correct, dtype=float)
    idx = np.minimum((conf * N_BINS).astype(int), N_BINS - 1)
    return sum(abs(correct[idx == b].mean() - conf[idx == b].mean()) * (idx == b).mean()
               for b in range(N_BINS) if (idx == b).any())


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    span = json.loads((TIDY_DIR / "eval_span.json").read_text(encoding="utf-8"))
    years = list(range(span["eval_start"], span["eval_end"] + 1))
    window = len(years)
    dt = {"site": str, "series": str}

    data = pd.read_parquet(TIDY_DIR / "bp_final.parquet")
    data = data.sort_values(["site", "series", "year"]).reset_index(drop=True)
    filled = data.groupby(["site", "series"], sort=False)["width"].transform(replace_zeros)
    data["ho"] = filled.groupby([data["site"], data["series"]], sort=False).transform(hollstein)
    sites = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype={"site": str})
    sites = sites[sites["site"].isin(data["site"].unique())].reset_index(drop=True)
    lookup = {k: (g["year"].to_numpy(), g["width"].to_numpy())
              for k, g in data.groupby(["site", "series"], sort=False)}
    queries = pd.read_csv(TIDY_DIR / "queries.csv", dtype=dt)
    queries = queries.merge(pd.read_csv(TIDY_DIR / "label_check.csv"), on="query_id", how="left")

    store = load_masters()
    cal_store = {**store, **calibration_masters(data, sites, years)}
    items = prepare(queries, lookup)
    meta = {it["query_id"]: it for it in items}
    zero_free = set(queries.loc[queries["n_zero_in_span"] == 0, "query_id"])

    rows, temps = [], []
    for region in sorted(queries["region"].unique()):
        for k in range(N_FOLDS):
            te = [it for it in items if it["region"] == region and it["fold"] == k and it["split"] == "test"]
            va = [it for it in items if it["region"] == region and it["fold"] == k and it["split"] == "val"
                  and it["label_ok"]]
            for s in SEEDS:
                model = Learned().to(device)
                path = MODEL_DIR / f"learned_{region}_fold{k}_seed{s}.pt"
                model.load_state_dict(torch.load(path, map_location=device))
                cal = logits_for(model, va, cal_store, years, window, device)
                # 温度只用不含缺轮的校准查询拟合：含缺轮的查询常被“自信地答错”，混在一起会把温度拉向 1
                t = fit_temperature({q: v for q, v in cal.items() if q in zero_free})
                temps.append((region, k, s, t))
                for part, out in (("cal", cal), ("test", logits_for(model, te, store, years, window, device))):
                    for qid, (lg, tgt) in out.items():
                        it = meta[qid]
                        i = int(np.argmax(lg))
                        rows.append((qid, s, part, it["window_start"] + it["length"] - 1 + i, int(i == tgt),
                                     softmax_max(lg, 1.0), softmax_max(lg, t), t))
                print(f"{region} 第 {k} 折 种子 {s}：温度 {t:.2f}", flush=True)

    res = pd.DataFrame(rows, columns=["query_id", "seed", "part", "pred_end", "correct", "conf_raw", "conf_cal", "temp"])
    res = res.merge(queries, on="query_id")

    # 最大概率的单调校准（Platt）：每个区域、每一折、每种长度，在校准集上把最大概率的对数几率映射为“答对的概率”，
    # 再用于同一折的测试集；校准集与测试集来自不同的站点
    res["conf_lr"] = np.nan
    logit = lambda c: np.log(np.clip(c, 1e-6, 1 - 1e-6) / (1 - np.clip(c, 1e-6, 1 - 1e-6)))
    res["has_zero"] = res["n_zero_in_span"] > 0
    for (region, k, length, hz), g in res.groupby(["region", "fold", "length", "has_zero"]):
        cal = g[g["part"] == "cal"]
        if cal["correct"].nunique() < 2:
            # 校准集全对或全错时无法拟合，保留原始概率
            res.loc[g.index, "conf_lr"] = g["conf_raw"].to_numpy()
            continue
        f = fit_logistic(logit(cal["conf_raw"].to_numpy()), cal["correct"].to_numpy(dtype=float))
        res.loc[g.index, "conf_lr"] = f(logit(g["conf_raw"].to_numpy()))
    res.to_parquet(RESULT_DIR / "calibrated_predictions_v2.parquet", index=False)
    cal_part = res[res["part"] == "cal"]
    res = res[res["part"] == "test"]

    lines = ["置信度校准：校准集为验证折的查询（剔除标注不一致），参考年表取除测试折外的全部站点并排除本站点所在网格，"
             "参考密度与测试时相当、不用测试折数据。两种校准：温度校准（每个模型一个温度，只用不含缺轮的校准查询拟合）；"
             "最大概率的单调校准（每个区域、每一折、每种长度，含缺轮与不含缺轮分开，在校准集上拟合，再用于同一折的测试集）"]
    # 自检：原始置信度和对错应与第 10 步保存的结果一致
    v2 = RESULT_DIR / "a_full_scores_v2.parquet"
    prev = pd.read_parquet(v2) if v2.exists() else pd.read_parquet(RESULT_DIR / "a_full_scores.parquet")
    if "split_pred" in prev.columns:
        prev = prev[prev["split_pred"] == "test"]
    prev = prev[prev["method"] == "learned"][["query_id", "seed", "correct", "conf"]].rename(
        columns={"correct": "correct_prev", "conf": "conf_prev"})
    chk = res.merge(prev, on=["query_id", "seed"])
    lines.append(f"自检：与第 10 步保存的结果比对 {len(chk)} 条，对错不一致 {int((chk['correct'] != chk['correct_prev']).sum())} 条，"
                 f"置信度最大差异 {float((chk['conf_raw'] - chk['conf_prev']).abs().max()):.1e}")
    tdf = pd.DataFrame(temps, columns=["region", "fold", "seed", "temp"])
    for region, g in tdf.groupby("region"):
        lines.append(f"  {region} 温度：中位数 {g['temp'].median():.2f}（{g['temp'].min():.2f}–{g['temp'].max():.2f}）"
                     "；小于 1 表示把原来偏保守的概率调高")

    ca = cal_part[(cal_part["region"] == "EA") | (cal_part["n_zero_in_span"] == 0)]
    lines.append("校准集上原始概率的 ECE（东部全部、西部不含缺轮）：" + "，".join(
        f"{r} L={L} {ece(g['conf_raw'], g['correct']):.3f}" for (r, L), g in ca.groupby(["region", "length"])))

    lines.append("")
    lines.append(f"测试集（东部全部、西部不含缺轮；剔除标注不一致；三个种子合并计算）："
                 f"ECE、置信度 ≥{HIGH} 的占比与误判率、C@2%")
    a = res[((res["region"] == "EA") | (res["n_zero_in_span"] == 0)) & (res["label_ok"] == 1)]
    for (region, length), g in a.groupby(["region", "length"]):
        corr = g["correct"].to_numpy()
        txt = []
        for name, col in (("原始", "conf_raw"), ("温度", "conf_cal"), ("单调", "conf_lr")):
            c = g[col].to_numpy()
            hi = c >= HIGH
            c2 = np.mean([coverage_at(d[col].to_numpy(), d["correct"].to_numpy(), 0.02) for _, d in g.groupby("seed")])
            txt.append(f"{name} ECE {ece(c, corr):.3f}，≥{HIGH} 占 {100 * hi.mean():.1f}%、误判 "
                       f"{100 * (1 - corr[hi].mean()) if hi.any() else 0:.1f}%，C@2% {100 * c2:.1f}")
        lines.append(f"  {region} L={length}：" + "；".join(txt))

    # 含缺轮查询上的错误偏移：学习模型与 tHO 各自答错时，预测年份偏离真实年份多少年
    lines.append("")
    lines.append("含缺轮查询的错误偏移（只看西部、剔除标注不一致；答错时预测年份减真实年份；学习模型三个种子合并）")
    cl = pd.read_parquet(RESULT_DIR / "classical_scores_v3.parquet")
    cl = cl[(cl["method"] == "tHO") & (cl["split"] == "test")][["query_id", "pred_end", "correct"]]
    w = res[(res["region"] == "SW") & (res["label_ok"] == 1)]
    for length, g in w.groupby("length"):
        for stratum, sub in (("含缺轮", g[g["n_zero_in_span"] > 0]), ("不含缺轮", g[g["n_zero_in_span"] == 0])):
            parts = []
            for name, df in (("学习模型", sub), ("tHO", cl[cl["query_id"].isin(sub["query_id"])].merge(
                    sub[["query_id", "end_year", "n_zero_in_span"]].drop_duplicates("query_id"), on="query_id"))):
                wrong = df[df["correct"] == 0]
                off = (wrong["pred_end"] - wrong["end_year"]).abs().to_numpy()
                if len(off) == 0:
                    continue
                parts.append(f"{name} 答错 {len(off)} 次，偏移 1 年 {100 * np.mean(off == 1):.0f}%、≤3 年 "
                             f"{100 * np.mean(off <= 3):.0f}%、中位数 {np.median(off):.0f} 年")
            lines.append(f"  SW L={length} {stratum}：" + ("；".join(parts) if parts else "两种方法都没有答错"))

    text = "\n".join(lines)
    print("\n" + text)
    (REPORT_DIR / "step16_calibration_v2.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step16_calibration_v2.txt 和 data/results/calibrated_predictions_v2.parquet")


if __name__ == "__main__":
    main()
