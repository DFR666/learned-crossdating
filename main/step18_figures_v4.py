import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np
import pandas as pd

from config_v4 import ROOT
from step7_classical_v2 import coverage_at
from step8b_train_eval import CLASSICAL

FIG_DIR = ROOT / "figures"
BOUNDARIES = Path(__file__).resolve().parent / "na_states_ne50m.geojson"
# 研究区范围（经度最小、最大，纬度最小、最大），与数据下载时的范围一致
BOXES = {"SW": (-115, -102, 31, 42), "EA": (-95, -67, 30, 47)}
# 图中物种名用斜体；SHORT 用于小图标题
FULL = {"Pinus ponderosa": r"$\it{Pinus\ ponderosa}$", "Pseudotsuga menziesii": r"$\it{Pseudotsuga\ menziesii}$",
        "Quercus alba": r"$\it{Quercus\ alba}$"}
SHORT = {"Pinus ponderosa": r"$\it{P.\ ponderosa}$", "Pseudotsuga menziesii": r"$\it{P.\ menziesii}$",
         "Quercus alba": r"$\it{Q.\ alba}$"}
METHOD_NAME = {"CDI~": "CDI-like", "tBP_rel": "tBP relative"}
POOL6 = CLASSICAL + ("vote", "CDI~")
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
        final = set(pd.read_parquet(tidy / "bp_final.parquet", columns=["site"])["site"])
        self.sites_final = self.sites[self.sites["site"].isin(final)]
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


def draw_boundaries(ax):
    if not BOUNDARIES.exists():
        print(f"未找到 {BOUNDARIES.name}，地图不画州界", flush=True)
        return
    data = json.loads(BOUNDARIES.read_text(encoding="utf-8"))
    for f in data["features"]:
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        for poly in polys:
            for ring in poly:
                xy = np.asarray(ring)
                ax.plot(xy[:, 0], xy[:, 1], color="#a6a6a6", lw=0.4, zorder=1)


def fig_map(projects):
    species_color = {"Pinus ponderosa": "#1f4e79", "Pseudotsuga menziesii": "#e67e22", "Quercus alba": "#27ae60"}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), gridspec_kw={"width_ratios": [1, 1.6]})
    for ax, region in zip(axes, ("SW", "EA")):
        x0, x1, y0, y1 = BOXES[region]
        draw_boundaries(ax)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ls="--", lw=0.7, ec="#404040", zorder=2))
        for p, r, name in panels(projects):
            if r != region:
                continue
            s = p.sites_final[p.sites_final["region"] == r]
            ax.scatter(s["lon"], s["lat"], s=9, color=species_color.get(name, "k"),
                       marker="^" if name == "Pseudotsuga menziesii" else "o", alpha=0.8, zorder=3,
                       label=f"{FULL[name]} ({len(s)} sites)")
        ax.set_xlim(x0 - 1, x1 + 1)
        ax.set_ylim(y0 - 1, y1 + 1)
        ax.set_aspect(1 / np.cos(np.deg2rad((y0 + y1) / 2)))
        # 西南小图较窄，刻度每 4° 一个，避免经度标签挤在一起；只显示整数度
        ax.xaxis.set_major_locator(MultipleLocator(4 if region == "SW" else 5))
        ax.yaxis.set_major_locator(MultipleLocator(2 if region == "SW" else 5))
        whole = FuncFormatter(lambda v, _: f"{v:.0f}".replace("-", "\u2212"))
        ax.xaxis.set_major_formatter(whole)
        ax.yaxis.set_major_formatter(whole)
        ax.set_xlabel("Longitude (°)")
        ax.set_ylabel("Latitude (°)")
        ax.set_title("Southwest" if region == "SW" else "East")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), frameon=False)
    fig.tight_layout()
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
            for kind, label in (("learned", "Learned"), ("combo", "Combination control")):
                md = p.a_stratum(p.models[(p.models["method"] == kind) & (p.models["length"] == L)], region)
                md = md[md["query_id"].isin(ids)]
                curves = [risk_curve(d["conf"], d["correct"], grid) for _, d in md.groupby("seed")]
                ax.plot(grid, np.mean(curves, axis=0), color=COLORS["learned" if kind == "learned" else "combo"],
                        lw=1.4 if kind == "learned" else 1.0, ls="-" if kind == "learned" else "--", label=label)
            ax.plot(grid, risk_curve(ct["conf"], ct["correct"], grid), color=COLORS["classical"], lw=1.2,
                    label="Best classical")
            ax.axhline(0.02, color="k", lw=0.6, ls=":", label="2% error")
            ax.set_ylim(0, 0.75)
            ax.set_title(f"{SHORT[name]}, L = {L} ({METHOD_NAME.get(best, best)})")
            if i == len(pl) - 1:
                ax.set_xlabel("Coverage")
            if j == 0:
                ax.set_ylabel("Error rate")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save(fig, "fig3_risk_coverage")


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
            ax.set_title(f"{SHORT[name]}, L = {L}")
            if j == 0:
                ax.set_ylabel("C@2% (%)")
            if i == len(pl) - 1:
                ax.set_xlabel("Start of 50-year bin (outermost ring)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "fig6_by_period")


def fig_reliability(projects):
    pl = panels(projects)
    fig, axes = plt.subplots(1, len(pl), figsize=(7.2, 2.5), sharey=True)
    bins = np.linspace(0, 1, 11)
    for i, (ax, (p, region, name)) in enumerate(zip(axes, pl)):
        c = p.calp[(p.calp["part"] == "test") & (p.calp["length"] == 80)]
        c = p.a_stratum(c, region)
        texts = []
        for col, label, key in (("conf_raw", "Raw softmax", "raw"), ("conf_lr", "Calibrated", "cal")):
            idx = np.clip(np.digitize(c[col], bins) - 1, 0, 9)
            xs, ys, ns = [], [], []
            ece = 0.0
            for b in range(10):
                m = idx == b
                if m.any():
                    ece += abs(c.loc[m, "correct"].mean() - c.loc[m, col].mean()) * m.mean()
                if m.sum() >= 20:
                    xs.append(c.loc[m, col].mean())
                    ys.append(c.loc[m, "correct"].mean())
                    ns.append(m.mean())
            ax.plot(xs, ys, "-", lw=1, color=COLORS[key])
            ax.scatter(xs, ys, s=[8 + 200 * n for n in ns], color=COLORS[key], zorder=3)
            texts.append(f"ECE {ece:.3f}" if key == "raw" else f"→ {ece:.3f}")
        ax.text(0.98, 0.05, " ".join(texts), transform=ax.transAxes, ha="right", fontsize=6)
        ax.plot([0, 1], [0, 1], color="k", lw=0.6, ls=":")
        ax.set_title(f"{SHORT[name]}, L = 80")
        ax.set_xlabel("Predicted probability")
        if i == 0:
            handles = [Line2D([0], [0], color=COLORS["raw"], marker="o", ms=4, lw=1, label="Raw softmax"),
                       Line2D([0], [0], color=COLORS["cal"], marker="o", ms=4, lw=1, label="Calibrated")]
            ax.legend(handles=handles, frameon=False, loc="upper left")
    axes[0].set_ylabel("Observed accuracy")
    fig.tight_layout()
    fig.text(0.5, -0.02, "Marker area is proportional to the share of test queries in each probability bin",
             ha="center", fontsize=6)
    save(fig, "fig4_reliability")


def parse_holdout(report):
    # 直接读取第 15 步、第 15c 步报告中的“外推减同量随机”及其区间，保证图与报告的数字完全一致
    out, direction = [], None
    if not report.exists():
        return out
    for line in report.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\[(.+)\]", line.strip())
        if m:
            direction = m.group(1)
            continue
        m = re.match(r"\s+(\w+) L=(\d+)（.*外推减同量随机 ([+-][\d.]+)（([+-][\d.]+)～([+-][\d.]+)）", line)
        if m and direction:
            out.append((direction, m.group(1), int(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5))))
    return out


def fig_robustness(projects):
    pl = panels(projects)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    # (a) 参考半径（只有主项目）：有第 14b 步结果时用六种经典方法，否则用原来四种
    ax = axes[0]
    pool_note = "four classical statistics"
    for p, region, name in pl:
        rl, rc = p.res / "radius_learned_scores.parquet", p.res / "radius_classical_scores.parquet"
        if not (rl.exists() and rc.exists()):
            continue
        le = pd.read_parquet(rl).merge(p.queries, on="query_id")
        le = p.a_stratum(le[(le["method"] == "learned") & (le["split_pred"] == "test") & (le["length"] == 80)], region)
        cols = ["query_id", "method", "radius", "correct", "conf"]
        parts = [pd.read_parquet(rc)[cols]]
        pool = CLASSICAL
        rx = p.res / "radius_extra_scores.parquet"
        if rx.exists():
            parts.append(pd.read_parquet(rx)[cols])
            parts.append(pd.read_parquet(p.res / "extra_baselines.parquet")[["query_id", "method", "correct", "conf"]]
                         .assign(radius=300)[cols])
            pool, pool_note = POOL6, "six classical methods"
        cl = p.a_stratum(pd.concat(parts, ignore_index=True).merge(p.queries, on="query_id"), region)
        cl = cl[(cl["length"] == 80) & cl["method"].isin(pool)]
        radii = sorted(le["radius"].unique())
        lv, cv = [], []
        for rad in radii:
            g = le[le["radius"] == rad]
            lv.append(100 * np.mean([coverage_at(d["conf"].to_numpy(), d["correct"].to_numpy(dtype=float), 0.02)
                                     for _, d in g.groupby("seed")]))
            v, t = cl[(cl["radius"] == rad) & (cl["split"] == "val")], cl[(cl["radius"] == rad) & (cl["split"] == "test")]
            best = max(pool, key=lambda m: coverage_at(v.loc[v["method"] == m, "conf"].to_numpy(),
                                                       v.loc[v["method"] == m, "correct"].to_numpy(dtype=float), 0.02))
            tb = t[t["method"] == best]
            cv.append(100 * coverage_at(tb["conf"].to_numpy(), tb["correct"].to_numpy(dtype=float), 0.02))
        line, = ax.plot(radii, lv, "o-", ms=3, label=f"{CODE[name]} learned")
        ax.plot(radii, cv, "s--", ms=3, color=line.get_color(), label=f"{CODE[name]} classical")
    ax.set_xlabel("Reference radius (km)")
    ax.set_ylabel("C@2% (%), L=80")
    ax.set_title("(a) Reference radius")
    ax.legend(frameon=False, fontsize=6, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.36),
              title=f"classical = best of {pool_note}", title_fontsize=6)

    # (b)(c) 早晚分割与交替年块：外推减同量随机（数字取自报告）
    tags = {"早训晚测": "E→L", "晚训早测": "L→E", "甲训乙测": "A→B", "乙训甲测": "B→A"}
    for ax, (fname, title) in zip(axes[1:], (("step15_temporal_holdout.txt", "(b) Early/late split"),
                                             ("step15c_block_holdout.txt", "(c) Alternating blocks"))):
        labels, vals, los, his = [], [], [], []
        for p, region, name in pl:
            for direction, r, L, diff, lo, hi in parse_holdout(p.reports / fname):
                if r != region or L not in (50, 80):
                    continue
                labels.append(f"{CODE[name]} L={L} {tags.get(direction, direction)}")
                vals.append(diff)
                los.append(diff - lo)
                his.append(hi - diff)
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
    for i, (ax, (p, region, name)) in enumerate(zip(axes, pl)):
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
        ax.set_title(f"{FULL[name]}, L = 80")
        if i == 0:
            ax.legend(frameon=False)
    axes[0].set_ylabel("Share of wrong answers")
    fig.suptitle("Wrong answers on queries with undetected absent rings", y=1.02)
    fig.tight_layout()
    save(fig, "fig7_absent_ring_offsets")


def fig_b_tolerance(projects):
    # 从第 11 步的报告中读出定位正确率随容差的变化（主项目，西部一处真实缺轮）
    p = projects[0]
    f = p.reports / "step11_b_v3.txt"
    if not f.exists():
        return
    curves, block, current = {}, None, None
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.startswith("[SW] 一"):
            block = "all"
        elif line.startswith("[SW] 二"):
            block = "sib"
        elif line.startswith("[EA]"):
            block = None
        m = re.match(r"\s+(动态规划对齐|滑窗最佳滞后)(，[^（]*)?（参考：(\w+)", line)
        if m and block:
            current = (block, m.group(1), m.group(3))
        m2 = re.match(r"\s+real1（(\d+) 条）：.*全部定位正确 (.*)", line)
        if m2 and block and current:
            vals = [float(v) for v in re.findall(r"±\d+ 年 ([\d.]+)%", m2.group(2))]
            curves[current] = (int(m2.group(1)), vals)
    if not curves:
        return
    tol = [1, 3, 5, 10]
    style = [(("all", "动态规划对齐", "master"), "DP alignment", COLORS["learned"], "-"),
             (("all", "滑窗最佳滞后", "master"), "Sliding-lag baseline", COLORS["classical"], "-"),
             (("sib", "动态规划对齐", "master"), "DP alignment", COLORS["combo"], ":"),
             (("sib", "动态规划对齐", "sibling"), "DP + clean second core, upper bound", COLORS["learned"], "--"),
             (("sib", "动态规划对齐", "both"), "DP + clean second core, upper bound", COLORS["learned"], "--")]
    fig, ax = plt.subplots(figsize=(3.6, 3.0))
    for key, label, color, ls in style:
        if key in curves:
            n, vals = curves[key]
            subset = "all segments" if key[0] == "all" else "segments with a second core"
            ax.plot(tol, vals, "o", ls=ls, color=color, ms=3, label=f"{label} ({subset}, n = {n})")
    ax.set_xlabel("Tolerance (years)")
    ax.set_ylabel("Correctly located (%)")
    ax.set_title(f"One undetected absent ring ({SHORT['Pinus ponderosa']})")
    ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2))
    save(fig, "fig8_b_tolerance")


def main():
    # 用法：在主项目中运行 python step18_figures_v4.py E:\research3\dendro_psme
    projects = [Project(ROOT, {"SW": "Pinus ponderosa", "EA": "Quercus alba"})]
    for other in sys.argv[1:]:
        projects.append(Project(other, {"SW": "Pseudotsuga menziesii"}))
    for f in (fig_map, fig_risk_coverage, fig_period, fig_reliability, fig_robustness, fig_offsets, fig_b_tolerance):
        f(projects)
        print(f"{f.__name__} 完成", flush=True)
    print(f"\n图已保存到 {FIG_DIR}（PNG 300 dpi 与 PDF）")


if __name__ == "__main__":
    main()
