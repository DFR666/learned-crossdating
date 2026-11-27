import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config_v4 import DATA_DIR, REPORT_DIR
from step7_classical_v2 import coverage_at
from step13_supplementary import fit_logistic
from step16_calibration_v2 import HIGH, ece

# 实验 1c：最大概率的单调校准不再按“是否含缺轮”分开拟合（对未定年样本无法知道是否含缺轮）。
# 每个区域、每一折、每种长度只拟合一次（校准集与第 16 步相同），再在测试集的混合层、不含缺轮层、含缺轮层分别评价；
# 原始概率和第 16 步的分层校准一并列出作对照。不训练模型，只读取第 16 步保存的预测。
RISKS = (0.01, 0.02, 0.05)
VERSIONS = (("原始", "conf_raw"), ("分层校准（用到缺轮信息，仅作对照）", "conf_lr"), ("不分层校准", "conf_mix"))
STRATUM_KEY = {"混合（全部）": "全部", "全部": "全部", "不含缺轮": "不含缺轮", "含缺轮": "含缺轮"}
# 事先写定的判定标准（项目文档“补充实验 1”）
ECE_MAX, ERR_HI_MAX, MIN_HI = 0.05, 0.10, 30


def logit(c):
    c = np.clip(np.asarray(c, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(c / (1 - c))


def mixture_calibrate(res):
    res = res.copy()
    res["conf_mix"] = np.nan
    for _, g in res.groupby(["region", "fold", "length"]):
        cal = g[g["part"] == "cal"]
        if cal["correct"].nunique() < 2:
            res.loc[g.index, "conf_mix"] = g["conf_raw"].to_numpy()
            continue
        f = fit_logistic(logit(cal["conf_raw"]), cal["correct"].to_numpy(dtype=float))
        res.loc[g.index, "conf_mix"] = f(logit(g["conf_raw"]))
    return res


def metrics(g, col):
    conf, corr = g[col].to_numpy(dtype=float), g["correct"].to_numpy(dtype=float)
    hi = conf >= HIGH
    out = {"n": g["query_id"].nunique(), "ECE": ece(conf, corr), "n_hi": int(hi.sum()), "share_hi": hi.mean(),
           "err_hi": (1 - corr[hi].mean()) if hi.any() else np.nan}
    for r in RISKS:
        out[f"C@{int(r * 100)}%"] = np.mean([coverage_at(d[col].to_numpy(dtype=float), d["correct"].to_numpy(dtype=float), r)
                                            for _, d in g.groupby("seed")])
    return out


def strata(test, region):
    if region == "EA":
        return [("全部", test)]
    return [("混合（全部）", test), ("不含缺轮", test[test["n_zero_in_span"] == 0]),
            ("含缺轮", test[test["n_zero_in_span"] > 0])]


def run_project(data_dir, species, lines, rows, checks):
    res = mixture_calibrate(pd.read_parquet(data_dir / "results" / "calibrated_predictions_v2.parquet"))
    res.to_parquet(data_dir / "results" / "mixture_calibrated_predictions.parquet", index=False)
    main = pd.read_csv(data_dir / "results" / "tables" / "main_results.csv", encoding="utf-8-sig")
    for region, name in species.items():
        sub = res[res["region"] == region]
        if sub.empty:
            continue
        if region == "EA":
            diff = float((sub["conf_mix"] - sub["conf_lr"]).abs().max())
            checks.append(f"{name}：东部没有含缺轮的查询，不分层校准应与分层校准完全相同，最大差异 {diff:.1e}")
        test = sub[(sub["part"] == "test") & (sub["label_ok"] == 1)]
        lines.append(f"[{name}]")
        for length, gl in test.groupby("length"):
            for sname, gs in strata(gl, region):
                lines.append(f"  L={length} {sname}（{gs['query_id'].nunique()} 条）")
                for vname, col in VERSIONS:
                    m = metrics(gs, col)
                    rows.append({"species": name, "length": length, "stratum": sname, "version": vname, **m})
                    err = "无" if np.isnan(m["err_hi"]) else f"{100 * m['err_hi']:.1f}%"
                    lines.append(f"    {vname}：ECE {m['ECE']:.3f}；≥{HIGH} 的 {m['n_hi']} 条（占 {100 * m['share_hi']:.1f}%），"
                                 f"误判 {err}；C@1/2/5% {100 * m['C@1%']:.1f} / {100 * m['C@2%']:.1f} / {100 * m['C@5%']:.1f}")
                    if col == "conf_raw":
                        # 自检：原始概率的结果应与第 17 步主结果表里学习模型的数字一致
                        ref = main[(main["region"] == region) & (main["length"] == length) &
                                   (main["stratum"] == STRATUM_KEY[sname])]
                        if len(ref):
                            r = ref.iloc[0]
                            gap = max(abs(100 * (m[f"C@{k}%"] - r[f"learned_C@{k}%"])) for k in (1, 2, 5))
                            checks.append(f"{name} L={length} {sname}：条数 {m['n']} / 主结果表 {int(r['n'])}，"
                                          f"C@1/2/5% 与主结果表最大相差 {gap:.2f} 个百分点")


def decide(rows):
    df = pd.DataFrame(rows)
    sel = df[(df["version"] == "不分层校准") & (df["stratum"] == "混合（全部）") & (df["length"].isin([50, 80]))]
    out, ok_all = [], True
    for r in sel.to_dict("records"):
        ok_ece = r["ECE"] <= ECE_MAX
        if r["n_hi"] >= MIN_HI:
            ok_hi = r["err_hi"] <= ERR_HI_MAX
            hi_txt = f"≥{HIGH} 的误判 {100 * r['err_hi']:.1f}%（{'达标' if ok_hi else '未达标'}）"
        else:
            ok_hi = True
            hi_txt = f"≥{HIGH} 只有 {r['n_hi']} 条，不足 {MIN_HI} 条，只按 ECE 判定"
        ok_all &= ok_ece and ok_hi
        out.append(f"  {r['species']} L={r['length']} 混合层：ECE {r['ECE']:.3f}（{'达标' if ok_ece else '未达标'}）；{hi_txt}")
    out.append("结论：" + ("四个混合层全部达标，论文改用不分层校准" if ok_all else
                          "未全部达标，论文写明针叶树在不能排除缺轮时，校准后的置信度仍不可靠"))
    return out


def main():
    # 用法：在主项目中运行 python step24_mixture_calibration.py E:\research3\dendro_psme
    lines = ["实验 1c：不分层校准。每个区域、每一折、每种长度在校准集上拟合一次（不区分是否含缺轮），用于同一折的测试集；"
             "测试集剔除标注不一致，三个种子合并计算 ECE 与高置信度统计，C@x 为三个种子的平均。",
             "注意：分层校准在混合层里按是否含缺轮分别调整，相当于用到了推断时不知道的信息，它在混合层的数字只作对照。", ""]
    rows, checks = [], []
    run_project(DATA_DIR, {"SW": "西黄松 PIPO", "EA": "白栎 QUAL"}, lines, rows, checks)
    for other in sys.argv[1:]:
        run_project(Path(other) / "data", {"SW": "花旗松 PSME"}, lines, rows, checks)
    lines += ["", "自检："] + [f"  {c}" for c in checks]
    lines += ["", f"按事先写定的标准判定（混合层 L=50、80：ECE ≤{ECE_MAX}；≥{HIGH} 的查询不少于 {MIN_HI} 条时，"
                  f"其误判率 ≤{int(ERR_HI_MAX * 100)}%）："] + decide(rows)
    pd.DataFrame(rows).to_csv(DATA_DIR / "results" / "mixture_calibration.csv", index=False, encoding="utf-8-sig")
    text = "\n".join(lines)
    (REPORT_DIR / "step24_mixture_calibration.txt").write_text(text, encoding="utf-8")
    print(text)
    print("\n结果已写入 reports/step24_mixture_calibration.txt 和 data/results/mixture_calibration.csv")


if __name__ == "__main__":
    main()
