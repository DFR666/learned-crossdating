import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

# 写论文用的材料：从两个重跑文件夹中只读复制最终的报告、汇总表、图、运行记录和少量小型数据文件，
# 另外生成数据概况表（表 1）与站点清单（含 ITRDB 数据贡献者），最后打包成一个 zip。
SPECIES = {("main", "SW"): ("Pinus ponderosa", "PIPO"), ("main", "EA"): ("Quercus alba", "QUAL"),
           ("psme", "SW"): ("Pseudotsuga menziesii", "PSME")}
SMALL_TIDY = ("queries.csv", "label_check.csv", "site_folds.csv", "local_master_summary.csv", "series_qc.csv",
              "site_qc.csv", "eval_span.json", "train_queries.csv", "series_summary.csv")
HEADER_KEYS = ("Investigators", "Study_Name", "Landing_Page", "Online_Resource", "Original_Source_Reference")


def copy_group(src, dest, patterns):
    n = 0
    for pattern in patterns:
        for p in sorted(src.glob(pattern)):
            if p.is_file():
                target = dest / p.relative_to(src)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)
                n += 1
    return n


def header_fields(path):
    out = {k: "" for k in HEADER_KEYS}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"#\s*([A-Za-z_]+)\s*:\s*(.*)$", line)
        if m and m.group(1) in out and not out[m.group(1)]:
            out[m.group(1)] = m.group(2).strip()
    return out


def summarize(project, root):
    tidy, meta = root / "data" / "tidy", root / "data" / "meta"
    sel = pd.read_csv(meta / "selected_sites.csv", dtype={"site": str}).drop_duplicates("site")
    focus = pd.read_csv(tidy / "focus_series.csv", dtype={"site": str, "series": str})
    bp = pd.read_parquet(tidy / "bp_final.parquet", columns=["site", "series", "year", "width", "region"])
    folds = pd.read_csv(tidy / "site_folds.csv", dtype={"site": str})
    queries = pd.read_csv(tidy / "queries.csv", dtype={"site": str, "series": str})
    queries = queries.merge(pd.read_csv(tidy / "label_check.csv"), on="query_id", how="left")
    train = pd.read_csv(tidy / "train_queries.csv", dtype={"site": str, "series": str})
    span = json.loads((tidy / "eval_span.json").read_text(encoding="utf-8"))
    rows = []
    for region in sorted(bp["region"].unique()):
        if (project, region) not in SPECIES:
            continue
        name, code = SPECIES[(project, region)]
        b = bp[bp["region"] == region]
        rings = b["width"].notna()
        fs = folds[(folds["region"] == region) & folds["site"].isin(b["site"].unique())]
        q = queries[queries["region"] == region]
        t = train[train["region"] == region]
        items = [
            ("下载并选入的站点数", int(sel.loc[sel["region"] == region, "site"].nunique())),
            ("质量控制前：站点数 / 序列数", f"{focus.loc[focus['region'] == region, 'site'].nunique()} / "
                                     f"{len(focus[focus['region'] == region])}"),
            ("最终：站点数 / 序列数", f"{b['site'].nunique()} / {b.groupby(['site', 'series']).ngroups}"),
            ("最终：年轮数", int(rings.sum())),
            ("最终：零宽度年轮（缺轮）占比 %", round(100 * float((b.loc[rings, "width"] == 0).mean()), 2)),
            ("最终：数据年份范围", f"{int(b.loc[rings, 'year'].min())}–{int(b.loc[rings, 'year'].max())}"),
            ("评估期", f"{span.get('eval_start')}–{span.get('eval_end')}"),
            ("网格数 / 每折站点数（最少–最多）", f"{fs['cell'].nunique()} / "
                                       f"{fs.groupby('fold').size().min()}–{fs.groupby('fold').size().max()}"),
        ]
        for length, g in q.groupby("length"):
            for split in ("test", "val"):
                s = g[g["split"] == split]
                items.append((f"{split} 查询 L={length}：条数 / 含缺轮 % / 标注不一致 %",
                              f"{len(s)} / {100 * (s['n_zero_in_span'] > 0).mean():.1f} / "
                              f"{100 * (s['label_ok'] == 0).mean():.2f}"))
        for length, g in t.groupby("length"):
            per_fold = g.groupby("fold").size()
            items.append((f"训练查询 L={length}：每折条数（最少–最多）/ 含缺轮 %",
                          f"{per_fold.min()}–{per_fold.max()} / {100 * (g['n_zero_in_span'] > 0).mean():.1f}"))
        rows += [{"树种": f"{name} ({code})", "项目": k, "数值": v} for k, v in items]
    return rows


def site_list(project, root):
    tidy, meta = root / "data" / "tidy", root / "data" / "meta"
    sel = pd.read_csv(meta / "selected_sites.csv", dtype={"site": str}).drop_duplicates("site")
    sm = pd.read_csv(meta / "site_meta.csv", dtype={"site": str})
    final = pd.read_parquet(tidy / "bp_final.parquet", columns=["site", "region"]).drop_duplicates()
    folds = pd.read_csv(tidy / "site_folds.csv", dtype={"site": str})[["site", "fold", "cell"]]
    df = final.merge(sel[["site", "file"]], on="site", how="left")
    keep = ["file", "site_name", "location", "lat", "lon", "elev_m", "species_code", "species_name", "first_year",
            "last_year"]
    df = df.merge(sm[[c for c in keep if c in sm.columns]].drop_duplicates("file"), on="file", how="left").merge(folds, on="site", how="left")
    fields = [header_fields(meta / "headers" / f"{f}.hdr") for f in df["file"].fillna("")]
    df = pd.concat([df.reset_index(drop=True), pd.DataFrame(fields)], axis=1)
    df.insert(0, "species_group", [SPECIES.get((project, r), ("", ""))[1] for r in df["region"]])
    return df.sort_values(["species_group", "site"])


def main():
    ap = argparse.ArgumentParser(description="整理写论文用的全部材料")
    ap.add_argument("main", help="主项目的重跑文件夹，例如 E:\\research3\\rerun\\dendro")
    ap.add_argument("psme", help="花旗松的重跑文件夹，例如 E:\\research3\\rerun\\dendro_psme")
    ap.add_argument("out", help="输出文件夹，例如 E:\\research3\\paper_materials")
    args = ap.parse_args()
    main_root, psme_root, out = Path(args.main).resolve(), Path(args.psme).resolve(), Path(args.out).resolve()
    for r in (main_root, psme_root):
        if not (r / "data_manifest.csv").exists():
            sys.exit(f"{r} 不是重跑文件夹（缺少 data_manifest.csv），请指定 E:\\research3\\rerun 下的两个文件夹")
    if out in (main_root, psme_root) or main_root in out.parents or psme_root in out.parents:
        sys.exit("输出文件夹不能放在重跑文件夹里面，以免改动已核对过的结果")
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} 已存在且不为空，请换一个新的文件夹")
    out.mkdir(parents=True, exist_ok=True)

    lines = ["写论文用的材料（自动整理）", f"主项目：{main_root}", f"花旗松：{psme_root}", ""]
    for tag, root in (("main", main_root), ("psme", psme_root)):
        n1 = copy_group(root, out / tag, ("reports/*.txt", "reports/*.csv"))
        n2 = copy_group(root, out / tag, ("data/results/tables/*.csv", "data/results/*.csv"))
        n3 = copy_group(root, out / tag, tuple(f"data/tidy/{f}" for f in SMALL_TIDY))
        n4 = copy_group(root, out / tag, ("logs/*.txt", "compare_report.txt", "prepare_rerun.txt"))
        lines.append(f"{tag}：报告 {n1} 个，结果表 {n2} 个，小型数据文件 {n3} 个，运行与比对记录 {n4} 个")
    n5 = copy_group(main_root, out, ("figures/*.png", "figures/*.pdf"))
    lines.append(f"图：{n5} 个文件")

    summary = pd.DataFrame(summarize("main", main_root) + summarize("psme", psme_root))
    summary.to_csv(out / "table1_data_summary.csv", index=False, encoding="utf-8-sig")
    sites = pd.concat([site_list("main", main_root), site_list("psme", psme_root)], ignore_index=True)
    sites.to_csv(out / "site_list.csv", index=False, encoding="utf-8-sig")
    lines.append(f"数据概况表：table1_data_summary.csv（{len(summary)} 行）")
    lines.append(f"站点清单：site_list.csv（{len(sites)} 个站点，其中 {int((sites['Investigators'] != '').sum())} 个读到了调查者）")
    lines.append("")
    for species, g in summary.groupby("树种", sort=False):
        lines.append(species)
        lines += [f"  {r['项目']}：{r['数值']}" for _, r in g.iterrows()]
    text = "\n".join(lines)
    (out / "contents.txt").write_text(text, encoding="utf-8")
    archive = shutil.make_archive(str(out), "zip", root_dir=out)
    print(text)
    print(f"\n已打包：{archive}")


if __name__ == "__main__":
    main()
