import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config_v4 import DATA_DIR, REPORT_DIR, ROOT, SPLIT_SEED
from step7_classical_v2 import coverage_at
from step8b_train_eval import CLASSICAL

FIG_DIR = ROOT / "figures"
POOL6 = CLASSICAL + ("vote", "CDI~")
N_BOOT = 500
CODE = {"Pinus ponderosa": "PIPO", "Pseudotsuga menziesii": "PSME", "Quercus alba": "QUAL"}
COLORS = {"learned": "#1f4e79", "classical": "#c0392b", "combo": "#7f8c8d", "raw": "#7f8c8d", "cal": "#1f4e79"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7,
                     "figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False})


class Project:
    # 一个项目文件夹的全部结果；name 为图中显示的树种
    def __init__(self, root, species):
        self.root = Path(root)
        self.species = species
        res = self.root / "data" / "results"
        tidy = self.root / "data" / "tidy"
        self.queries = pd.read_csv(tidy / "queries.csv", dtype={"site": str, "series": str}).merge(
            pd.read_csv(tidy / "label_check.csv"), on="query_id", how="left")
        self.sites = pd.read_csv(tidy / "site_folds.csv", dtype={"site": str})
        cols = ["query_id", "method", "pred_end", "correct", "conf"]
        cl = pd.concat([pd.read_parquet(res / "classical_scores_v3.parquet")[cols],
                        pd.read_parquet(res / "extra_baselines.parquet")[cols]], ignore_index=True)
        self.classical = cl[cl["method"].isin(POOL6)].merge(self.queries, on="query_id")
        v2 = res / "a_full_scores_v2.parquet"
        m = pd.read_parquet(v2) if v2.exists() else pd.read_parquet(res / "a_full_scores.parquet")
        if "split_pred" in m.columns:
            m = m[m["split_pred"] == "test"]
        self.models = m[["query_id", "method", "seed", "correct", "conf"]].merge(self.queries, on="query_id")
        self.calp = pd.read_parquet(res / "calibrated_predictions_v2.parquet")
        self.res = res
        self.reports = self.root / "reports"

    def a_stratum(self, df, region):
        df = df[(df["region"] == region) & (df["label_ok"] == 1)]
        return df if region == "EA" else df[df["n_zero_in_span"] == 0]

    def best_classical(self, region, length):
        v = self.a_stratum(self.classical[(self.classical["split"] == "val") & (self.classical["length"] == length)], region)
        return max(POOL6, key=lambda m: coverage_at(v.loc[v["method"] == m, "conf"].to_numpy(dtype=float),
                                                    v.loc[v["method"] == m, "correct"].to_numpy(dtype=float), 0.02))


def risk_curve(conf, correct, grid):
    order = np.argsort(-np.asarray(conf, dtype=float), kind="stable")
    wrong = 1 - np.asarray(correct, dtype=float)[order]
    n = len(wrong)
    risk = np.cumsum(wrong) / np.arange(1, n + 1)
    idx = np.clip((grid * n).astype(int) - 1, 0, n - 1)
    return risk[idx]


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def panels(projects):
    # 三个树种：(项目, 区域, 名称)
    out = []
    for p in projects:
        for region in sorted(p.queries["region"].unique()):
            if region in p.species:
                out.append((p, region, p.species[region]))
    order = {"Pinus ponderosa": 0, "Pseudotsuga menziesii": 1, "Quercus alba": 2}
    return sorted(out, key=lambda x: order.get(x[2], 9))


def fig_map(projects):
    species_color = {"Pinus ponderosa": "#1f4e79", "Pseudotsuga menziesii": "#e67e22", "Quercus alba": "#27ae60"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, region in zip(axes, ("SW", "EA")):
        for p, r, name in panels(projects):
            if r != region:
                continue
            s = p.sites[p.sites["region"] == r]
            ax.scatter(s["lon"], s["lat"], s=9, color=species_color.get(name, "k"),
                       marker="^" if name == "Pseudotsuga menziesii" else "o", alpha=0.75,
                       label=f"{name} ({len(s)} sites)")
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")
        ax.set_title("Southwest" if region == "SW" else "East")
        ax.legend(loc="lower left", frameon=False)
        ax.set_aspect("equal", adjustable="datalim")
    save(fig, "fig1_sites")


def fig_risk_coverage(projects):
    pl = panels(projects)
    lengths = (30, 50, 80)
    grid = np.linspace(0.01, 1.0, 100)
    fig, axes = plt.subplots(len(pl), 3, figsize=(7.2, 2.0 * len(pl)), sharey=True)
    for i, (p, region, name) in enumerate(pl):
        for j, L in enumerate(lengths):
            ax = axes[i, j]
            best = p.best_classical(region, L)
            ct = p.a_stratum(p.classical[(p.classical["split"] == "test") & (p.classical["method"] == best) &
                                         (p.classical["length"] == L)], region)
            ids = set(ct["query_id"])
            for kind, label in (("learned", "Learned"), ("combo", "Learned combination")):
                md = p.a_stratum(p.models[(p.models["method"] == kind) & (p.models["length"] == L)], region)
                md = md[md["query_id"].isin(ids)]
                curves = [risk_curve(d["conf"], d["correct"], grid) for _, d in md.groupby("seed")]
                ax.plot(grid, np.mean(curves, axis=0), color=COLORS["learned" if kind == "learned" else "combo"],
                        lw=1.4 if kind == "learned" else 1.0, ls="-" if kind == "learned" else "--", label=label)
            ax.plot(grid, risk_curve(ct["conf"], ct["correct"], grid), color=COLORS["classical"], lw=1.2,
                    label="Best classical")
            ax.text(0.98, 0.95, f"classical: {best}", transform=ax.transAxes, ha="right", va="top", fontsize=6)
            ax.axhline(0.02, color="k", lw=0.6, ls=":")
            ax.set_ylim(0, 0.6)
            ax.set_title(f"{name}, L={L}")
            if i == len(pl) - 1:
                ax.set_xlabel("Coverage")
            if j == 0:
                ax.set_ylabel("Error rate")
            if i == 0 and j == 0:
                ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 0.88))
    fig.tight_layout()
    save(fig, "fig2_risk_coverage")


def fig_period(projects):
    pl = panels(projects)
    fig, axes = plt.subplots(len(pl), 2, figsize=(7.2, 2.0 * len(pl)), sharey=True)
    for i, (p, region, name) in enumerate(pl):
        d = pd.read_csv(p.res / "supp_by_period_v2.csv")
        d = d[d["region"] == region]
        for j, L in enumerate((50, 80)):
            ax = axes[i, j]
            g = d[d["length"] == L]
            x = np.arange(len(g))
            ax.plot(x, 100 * g["learned_c2"], "o-", color=COLORS["learned"], ms=3, label="Learned")
            ax.plot(x, 100 * g["classical_c2"], "s-", color=COLORS["classical"], ms=3, label="Best classical")
            ax.set_xticks(x)
            ax.set_xticklabels([s.split("–")[0] for s in g["period"]], rotation=45)
            ax.set_title(f"{name}, L={L}")
            if j == 0:
                ax.set_ylabel("C@2% (%)")
            if i == len(pl) - 1:
                ax.set_xlabel("Start of 50-year bin (outermost ring)")
            ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig3_by_period")


def fig_reliability(projects):
    pl = panels(projects)
    fig, axes = plt.subplots(1, len(pl), figsize=(7.2, 2.5), sharey=True)
    bins = np.linspace(0, 1, 11)
    for ax, (p, region, name) in zip(axes, pl):
        c = p.calp[(p.calp["part"] == "test") & (p.calp["length"] == 80)]
        c = p.a_stratum(c, region)
        for col, label, key in (("conf_raw", "Raw softmax", "raw"), ("conf_lr", "Calibrated", "cal")):
            idx = np.clip(np.digitize(c[col], bins) - 1, 0, 9)
            xs, ys = [], []
            for b in range(10):
                m = idx == b
                if m.sum() >= 20:
                    xs.append(c.loc[m, col].mean())
                    ys.append(c.loc[m, "correct"].mean())
            ax.plot(xs, ys, "o-", ms=3, color=COLORS[key], label=label)
        ax.plot([0, 1], [0, 1], color="k", lw=0.6, ls=":")
        ax.set_title(f"{name}, L=80")
        ax.set_xlabel("Predicted probability")
        ax.legend(frameon=False, loc="upper left")
    axes[0].set_ylabel("Observed accuracy")
    fig.tight_layout()
    save(fig, "fig4_reliability")


def holdout_diffs(p, path, directions):
    # 外推模型减同量随机对照的 C@2%（三个种子平均），按网格整体重抽样给出区间
    d = pd.read_parquet(path)
    cells = p.sites[["site", "cell"]]
    rng = np.random.default_rng(SPLIT_SEED + 18)
    out = []
    for region in sorted(d["region"].unique()):
        for direction in directions:
            for L in (50, 80):
                g = p.a_stratum(d[(d["direction"] == direction) & (d["length"] == L)], region)
                if g.empty:
                    continue
                ids = sorted(set(g["query_id"]))
                seeds = sorted(g["seed"].unique())
                h = {s: g[(g["variant"] == "外推") & (g["seed"] == s)].set_index("query_id").reindex(ids) for s in seeds}
                r = {s: g[(g["variant"] == "同量随机") & (g["seed"] == s)].set_index("query_id").reindex(ids) for s in seeds}
                cell_of = pd.DataFrame({"site": h[seeds[0]]["site"].to_numpy()}).merge(cells, on="site", how="left")["cell"].to_numpy()
                uniq = np.unique(cell_of)
                pos = {c: np.flatnonzero(cell_of == c) for c in uniq}

                def diff(sel):
                    return np.mean([coverage_at(h[s]["conf"].to_numpy()[sel], h[s]["correct"].to_numpy(dtype=float)[sel], 0.02) -
                                    coverage_at(r[s]["conf"].to_numpy()[sel], r[s]["correct"].to_numpy(dtype=float)[sel], 0.02)
                                    for s in seeds])
                obs = diff(np.arange(len(ids)))
                boots = [diff(np.concatenate([pos[c] for c in rng.choice(uniq, size=len(uniq), replace=True)]))
                         for _ in range(N_BOOT)]
                lo, hi = np.percentile(boots, [2.5, 97.5])
                out.append((region, direction, L, obs, lo, hi))
    return out


def fig_robustness(projects):
    pl = panels(projects)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    # (a) 参考半径（只有主项目）
    ax = axes[0]
    for p, region, name in pl:
        rl, rc = p.res / "radius_learned_scores.parquet", p.res / "radius_classical_scores.parquet"
        if not (rl.exists() and rc.exists()):
            continue
        le = pd.read_parquet(rl).merge(p.queries, on="query_id")
        le = p.a_stratum(le[(le["method"] == "learned") & (le["split_pred"] == "test") & (le["length"] == 80)], region)
        cl = p.a_stratum(pd.read_parquet(rc), region)
        cl = cl[cl["length"] == 80]
        radii = sorted(le["radius"].unique())
        lv, cv = [], []
        for rad in radii:
            g = le[le["radius"] == rad]
            lv.append(100 * np.mean([coverage_at(d["conf"].to_numpy(), d["correct"].to_numpy(dtype=float), 0.02)
                                     for _, d in g.groupby("seed")]))
            v, t = cl[(cl["radius"] == rad) & (cl["split"] == "val")], cl[(cl["radius"] == rad) & (cl["split"] == "test")]
            best = max(CLASSICAL, key=lambda m: coverage_at(v.loc[v["method"] == m, "conf"].to_numpy(),
                                                            v.loc[v["method"] == m, "correct"].to_numpy(dtype=float), 0.02))
            tb = t[t["method"] == best]
            cv.append(100 * coverage_at(tb["conf"].to_numpy(), tb["correct"].to_numpy(dtype=float), 0.02))
        line, = ax.plot(radii, lv, "o-", ms=3, label=f"{CODE[name]} learned")
        ax.plot(radii, cv, "s--", ms=3, color=line.get_color(), label=f"{CODE[name]} classical")
    ax.set_xlabel("Reference radius (km)")
    ax.set_ylabel("C@2% (%), L=80")
    ax.set_title("(a) Reference radius")
    ax.legend(frameon=False, fontsize=6)

    # (b)(c) 早晚分割与交替年块：外推减同量随机
    for ax, (fname, dirs, title) in zip(axes[1:], (
            ("temporal_holdout_scores.parquet", ("早训晚测", "晚训早测"), "(b) Early/late split"),
            ("block_holdout_scores.parquet", ("甲训乙测", "乙训甲测"), "(c) Alternating blocks"))):
        labels, vals, los, his = [], [], [], []
        for p, region, name in pl:
            f = p.res / fname
            if not f.exists():
                continue
            for r, direction, L, obs, lo, hi in holdout_diffs(p, f, dirs):
                if r != region:
                    continue
                tag = {"早训晚测": "E→L", "晚训早测": "L→E", "甲训乙测": "A→B", "乙训甲测": "B→A"}[direction]
                labels.append(f"{CODE[name]} L={L} {tag}")
                vals.append(100 * obs)
                los.append(100 * (obs - lo))
                his.append(100 * (hi - obs))
        y = np.arange(len(vals))
        ax.errorbar(vals, y, xerr=[los, his], fmt="o", ms=3, color=COLORS["learned"], ecolor="#95a5a6", capsize=2)
        ax.axvline(0, color="k", lw=0.6, ls=":")
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=6)
        ax.set_xlabel("Δ C@2% vs size-matched control (pp)")
        ax.set_title(title)
    fig.tight_layout()
    save(fig, "fig5_robustness")


def fig_offsets(projects):
    pl = [x for x in panels(projects) if x[1] == "SW"]
    fig, axes = plt.subplots(1, len(pl), figsize=(7.2, 2.4), sharey=True)
    axes = np.atleast_1d(axes)
    edges = [0.5, 1.5, 2.5, 3.5, 5.5, 10.5, 50.5, 1000]
    names = ["1", "2", "3", "4–5", "6–10", "11–50", ">50"]
    for ax, (p, region, name) in zip(axes, pl):
        c = p.calp[(p.calp["part"] == "test") & (p.calp["region"] == region) & (p.calp["label_ok"] == 1) &
                   (p.calp["length"] == 80) & (p.calp["n_zero_in_span"] > 0)]
        wrong = c[c["correct"] == 0]
        lo = np.histogram((wrong["pred_end"] - wrong["end_year"]).abs(), bins=edges)[0]
        t = p.classical[(p.classical["method"] == "tHO") & (p.classical["split"] == "test") &
                        p.classical["query_id"].isin(set(c["query_id"])) & (p.classical["correct"] == 0)]
        th = np.histogram((t["pred_end"] - t["end_year"]).abs(), bins=edges)[0]
        x = np.arange(len(names))
        ax.bar(x - 0.2, lo / max(lo.sum(), 1), width=0.4, color=COLORS["learned"], label="Learned")
        ax.bar(x + 0.2, th / max(th.sum(), 1), width=0.4, color=COLORS["classical"], label="tHO")
        ax.set_xticks(x)
        ax.set_xticklabels(names)
        ax.set_xlabel("|Predicted − true year| of wrong answers")
        ax.set_title(f"{name}, L=80, queries with absent rings")
        ax.legend(frameon=False)
    axes[0].set_ylabel("Share of wrong answers")
    fig.tight_layout()
    save(fig, "fig6_absent_ring_offsets")


def fig_b_tolerance(projects):
    # 从第 11 步的报告中读出定位正确率随容差的变化（主项目，西部真实缺轮一处）
    p = projects[0]
    f = p.reports / "step11_b_v3.txt"
    if not f.exists():
        return
    text = f.read_text(encoding="utf-8")
    curves = {}
    block = None
    for line in text.splitlines():
        if line.startswith("[SW] 一"):
            block = "all"
        elif line.startswith("[SW] 二"):
            block = "sib"
        elif line.startswith("[EA]"):
            block = None
        m = re.match(r"\s+(动态规划对齐|滑窗最佳滞后)(，[^（]*)?（参考：(\w+)", line)
        if m and block:
            current = (block, m.group(1), m.group(3))
        m2 = re.match(r"\s+real1（\d+ 条）：.*全部定位正确 (.*)", line)
        if m2 and block:
            vals = [float(v) for v in re.findall(r"±\d+ 年 ([\d.]+)%", m2.group(1))]
            curves[current] = vals
    if not curves:
        return
    tol = [1, 3, 5, 10]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    style = {("all", "动态规划对齐", "master"): ("DP alignment, reference chronology", COLORS["learned"], "-"),
             ("all", "滑窗最佳滞后", "master"): ("Sliding-lag baseline", COLORS["classical"], "-"),
             ("sib", "动态规划对齐", "sibling"): ("DP + clean sibling core (upper bound)", COLORS["learned"], "--"),
             ("sib", "动态规划对齐", "both"): ("DP + clean sibling core (upper bound)", COLORS["learned"], "--")}
    for key, vals in curves.items():
        if key in style:
            label, color, ls = style[key]
            ax.plot(tol, vals, "o", ls=ls, color=color, ms=3, label=label)
    ax.set_xlabel("Tolerance (years)")
    ax.set_ylabel("Correctly located (%)")
    ax.set_title("One undetected absent ring (P. ponderosa)")
    ax.legend(frameon=False)
    save(fig, "fig7_b_tolerance")


def main():
    # 用法：在主项目中运行 python step18_figures.py E:\research3\dendro_psme
    projects = [Project(ROOT, {"SW": "Pinus ponderosa", "EA": "Quercus alba"})]
    for other in sys.argv[1:]:
        projects.append(Project(other, {"SW": "Pseudotsuga menziesii"}))
    for f in (fig_map, fig_risk_coverage, fig_period, fig_reliability, fig_robustness, fig_offsets, fig_b_tolerance):
        f(projects)
        print(f"{f.__name__} 完成", flush=True)
    print(f"\n图已保存到 {FIG_DIR}（PNG 300 dpi 与 PDF）")


if __name__ == "__main__":
    main()
