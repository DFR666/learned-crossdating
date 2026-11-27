import warnings

import numpy as np
import pandas as pd

from config_v4 import DATA_DIR, N_FOLDS, REPORT_DIR, SPLIT_SEED, TIDY_DIR, ensure_dirs
from step7_classical_v2 import coverage_at
from step8b_train_eval import CLASSICAL

RESULT_DIR = DATA_DIR / "results"
TABLE_DIR = RESULT_DIR / "tables"
POOL6 = CLASSICAL + ("vote", "CDI~")
PARTNERS = ("tHO", "CDI~")
RISKS = (0.01, 0.02, 0.05)
N_BOOT = 2000
STRATA = ("全部", "不含缺轮", "含缺轮")


def stratum(df, st):
    if st == "不含缺轮":
        return df[df["n_zero_in_span"] == 0]
    if st == "含缺轮":
        return df[df["n_zero_in_span"] > 0]
    return df


def primary(region, st):
    # A 的主要分层：东部全部；西部不含缺轮
    return (region == "EA" and st == "全部") or (region != "EA" and st == "不含缺轮")


def cov(conf, correct, risk=0.02):
    return coverage_at(np.asarray(conf, dtype=float), np.asarray(correct, dtype=float), risk)


def aurc(conf, correct):
    # 风险–覆盖曲线下面积：按置信度从高到低依次给出年份，各覆盖率下误判率的平均值，越小越好
    order = np.argsort(-np.asarray(conf, dtype=float), kind="stable")
    wrong = 1 - np.asarray(correct, dtype=float)[order]
    return float((np.cumsum(wrong) / np.arange(1, len(wrong) + 1)).mean())


def metrics(conf, correct):
    return [cov(conf, correct, r) for r in RISKS] + [float(np.mean(correct)), aurc(conf, correct)]


def main():
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ensure_dirs()
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    dt = {"site": str, "series": str}
    queries = pd.read_csv(TIDY_DIR / "queries.csv", dtype=dt)
    queries = queries.merge(pd.read_csv(TIDY_DIR / "label_check.csv"), on="query_id", how="left")
    cells = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype={"site": str})[["site", "cell"]]

    cols = ["query_id", "method", "pred_end", "correct", "conf"]
    parts = [pd.read_parquet(RESULT_DIR / "classical_scores_v3.parquet")[cols],
             pd.read_parquet(RESULT_DIR / "extra_baselines.parquet")[cols]]
    sig_path = RESULT_DIR / "signature_baselines.parquet"
    if sig_path.exists():
        parts.append(pd.read_parquet(sig_path)[cols])
    classical = pd.concat(parts, ignore_index=True)
    classical = classical[classical["method"] != "random"].merge(queries, on="query_id")
    classical = classical[classical["label_ok"] == 1]

    v2 = RESULT_DIR / "a_full_scores_v2.parquet"
    models = pd.read_parquet(v2) if v2.exists() else pd.read_parquet(RESULT_DIR / "a_full_scores.parquet")
    if "split_pred" in models.columns:
        models = models[models["split_pred"] == "test"]
    models = models[["query_id", "method", "seed", "correct", "conf"]].merge(queries, on="query_id")
    models = models[models["label_ok"] == 1]
    seeds = sorted(models["seed"].unique())
    calp = pd.read_parquet(RESULT_DIR / "calibrated_predictions_v2.parquet")
    calp = calp[calp["label_ok"] == 1]

    lines = ["统计检验与表格（剔除标注不一致的查询；最好的经典方法在六种方法中按验证集 C@2% 选出；"
             "学习、组合、只用深度特征三种模型为各种子的均值；差值区间与 p 值按网格整体重抽样、对各种子取平均；"
             f"重抽样 {N_BOOT} 次）",
             "表中 AURC 为风险–覆盖曲线下面积，越小越好"]
    main_rows, prim_rows, all_rows, rule_rows = [], [], [], []
    rng = np.random.default_rng(SPLIT_SEED + 17)

    for region in sorted(queries["region"].unique()):
        for length in sorted(queries["length"].unique()):
            for st in STRATA:
                cl = stratum(classical[(classical["region"] == region) & (classical["length"] == length)], st)
                md = stratum(models[(models["region"] == region) & (models["length"] == length)], st)
                val, test = cl[cl["split"] == "val"], cl[cl["split"] == "test"]
                if test.empty or md.empty:
                    continue
                best = max(POOL6, key=lambda m: cov(val.loc[val["method"] == m, "conf"], val.loc[val["method"] == m, "correct"]))
                n_seed = md[md["method"] == "learned"].groupby("query_id")["seed"].nunique()
                ids = sorted(set(n_seed[n_seed == len(seeds)].index) & set(test.loc[test["method"] == best, "query_id"]))
                base = test[test["method"] == best].set_index("query_id").loc[ids]

                # 所有方法一览（补充表）
                for m in sorted(test["method"].unique()):
                    t = test[(test["method"] == m) & test["query_id"].isin(ids)]
                    all_rows.append({"region": region, "length": length, "stratum": st, "method": m,
                                     "C@2%": cov(t["conf"], t["correct"]), "accuracy": t["correct"].mean()})

                res = {"best": [metrics(base["conf"], base["correct"])]}
                per = {}
                for kind in ("combo", "deep", "learned"):
                    k_df = md[md["method"] == kind]
                    if k_df.empty:
                        continue
                    per[kind] = {s: k_df[k_df["seed"] == s].set_index("query_id").reindex(ids) for s in seeds}
                    res[kind] = [metrics(per[kind][s]["conf"], per[kind][s]["correct"]) for s in seeds]
                    all_rows.append({"region": region, "length": length, "stratum": st, "method": kind,
                                     "C@2%": np.mean([r[1] for r in res[kind]]),
                                     "accuracy": np.mean([r[3] for r in res[kind]])})

                # 学习模型减最好经典：按网格整体重抽样
                cell_of = base[["site"]].merge(cells, on="site", how="left")["cell"].to_numpy()
                uniq = np.unique(cell_of)
                pos = {c: np.flatnonzero(cell_of == c) for c in uniq}
                bconf, bcorr = base["conf"].to_numpy(), base["correct"].to_numpy()
                lconf = {s: per["learned"][s]["conf"].to_numpy() for s in seeds}
                lcorr = {s: per["learned"][s]["correct"].to_numpy() for s in seeds}
                diffs = []
                for _ in range(N_BOOT):
                    sel = np.concatenate([pos[c] for c in rng.choice(uniq, size=len(uniq), replace=True)])
                    b = cov(bconf[sel], bcorr[sel])
                    diffs.append(np.mean([cov(lconf[s][sel], lcorr[s][sel]) for s in seeds]) - b)
                diffs = np.array(diffs)
                lo, hi = np.percentile(diffs, [2.5, 97.5])
                p = min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
                p = max(p, 1 / N_BOOT)
                d_obs = np.mean([r[1] for r in res["learned"]]) - res["best"][0][1]

                # 15 次运行（5 折 × 各种子）中学习模型占优的次数
                folds = queries.set_index("query_id").loc[ids, "fold"].to_numpy()
                wins = sum(int(cov(lconf[s][folds == k], lcorr[s][folds == k]) > cov(bconf[folds == k], bcorr[folds == k]))
                           for k in range(N_FOLDS) for s in seeds if (folds == k).any())

                row = {"region": region, "length": length, "stratum": st, "n": len(ids), "best_classical": best}
                for name, vals in res.items():
                    arr = np.array(vals)
                    for j, key in enumerate(["C@1%", "C@2%", "C@5%", "accuracy", "AURC"]):
                        row[f"{name}_{key}"] = arr[:, j].mean()
                        if len(arr) > 1:
                            row[f"{name}_{key}_sd"] = arr[:, j].std()
                row.update({"diff_C@2%": d_obs, "ci_low": lo, "ci_high": hi, "p": p, "wins": wins,
                            "runs": len(seeds) * N_FOLDS, "primary": primary(region, st) and length in (50, 80)})
                main_rows.append(row)
                if row["primary"]:
                    prim_rows.append({k: row[k] for k in ("region", "length", "stratum", "best_classical",
                                                           "diff_C@2%", "ci_low", "ci_high", "p", "wins")})

                # 组合规则：学习模型与某个经典方法的最佳位置一致才给出年份；搭档在验证集上按 C@2% 选
                if st != "全部":
                    continue
                lv = calp[(calp["part"] == "cal") & (calp["region"] == region) & (calp["length"] == length)]
                lt = calp[(calp["part"] == "test") & (calp["region"] == region) & (calp["length"] == length)]

                def agree(learn, partner_rows):
                    m = learn.merge(partner_rows[["query_id", "pred_end"]], on="query_id", suffixes=("", "_p"))
                    m["conf_rule"] = np.where(m["pred_end"] == m["pred_end_p"], m["conf_raw"], -1.0)
                    return m

                score = {}
                for partner in PARTNERS:
                    pv = val[val["method"] == partner]
                    score[partner] = np.mean([cov(d["conf_rule"], d["correct"]) for _, d in agree(lv, pv).groupby("seed")])
                partner = max(score, key=score.get)
                rule_t = agree(lt, test[test["method"] == partner])
                for st2 in STRATA:
                    r_sub = stratum(rule_t, st2)
                    c_sub = stratum(test[test["method"] == partner], st2)
                    c_sub = c_sub[c_sub["query_id"].isin(set(r_sub["query_id"]))]
                    if r_sub.empty:
                        continue
                    lr = [cov(d["conf_raw"], d["correct"]) for _, d in r_sub.groupby("seed")]
                    rr = [cov(d["conf_rule"], d["correct"]) for _, d in r_sub.groupby("seed")]
                    ag = [(d["conf_rule"] >= 0).mean() for _, d in r_sub.groupby("seed")]
                    ac = [d.loc[d["conf_rule"] >= 0, "correct"].mean() for _, d in r_sub.groupby("seed")]
                    rule_rows.append({"region": region, "length": length, "stratum": st2, "partner": partner,
                                      "learned_C@2%": np.mean(lr), "rule_C@2%": np.mean(rr),
                                      "partner_C@2%": cov(c_sub["conf"], c_sub["correct"]),
                                      "agree_share": np.mean(ag), "agree_accuracy": np.nanmean(ac)})

    main_df = pd.DataFrame(main_rows)
    main_df.to_csv(TABLE_DIR / "main_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(prim_rows).to_csv(TABLE_DIR / "primary_tests.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(all_rows).to_csv(TABLE_DIR / "all_methods.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rule_rows).to_csv(TABLE_DIR / "agreement_rule.csv", index=False, encoding="utf-8-sig")

    lines.append("")
    lines.append("一、主要分层（东部全部、西部不含缺轮）：C@2%，AURC 在括号内")
    for d in main_df[main_df.apply(lambda x: primary(x["region"], x["stratum"]), axis=1)].to_dict("records"):
        lines.append(f"  {d['region']} L={d['length']}（{d['n']} 条）：经典 {d['best_classical']} {100 * d['best_C@2%']:.1f}"
                     f"（{d['best_AURC']:.3f}）；组合 {100 * d.get('combo_C@2%', np.nan):.1f}；"
                     f"只用深度特征 {100 * d.get('deep_C@2%', np.nan):.1f}；学习 {100 * d['learned_C@2%']:.1f}"
                     f"±{100 * d.get('learned_C@2%_sd', 0):.1f}（{d['learned_AURC']:.3f}）；差值 {100 * d['diff_C@2%']:+.1f}"
                     f"（{100 * d['ci_low']:+.1f}～{100 * d['ci_high']:+.1f}，p={d['p']:.4f}），占优 {d['wins']}/{d['runs']}")
    lines.append("")
    lines.append("二、组合规则（学习模型与搭档经典方法的最佳位置一致才给出年份；搭档在验证集上选）：C@2% 学习 / 规则 / 搭档，及一致的查询占比与其中准确率")
    for r in rule_rows:
        lines.append(f"  {r['region']} L={r['length']} {r['stratum']}（搭档 {r['partner']}）：{100 * r['learned_C@2%']:.1f} / "
                     f"{100 * r['rule_C@2%']:.1f} / {100 * r['partner_C@2%']:.1f}；一致 {100 * r['agree_share']:.1f}%，"
                     f"其中准确率 {100 * r['agree_accuracy']:.1f}%")

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "step17_stats_tables.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step17_stats_tables.txt，表格在 data/results/tables/")


if __name__ == "__main__":
    main()
