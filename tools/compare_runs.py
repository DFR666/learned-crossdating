import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# 逐项核对：重跑生成的每个文件都与原项目中的同名文件比较。
# 报告逐行比较（只差数字时给出最大差异；含“秒”“分钟”的耗时行不计）；表格与数据文件按列比较；模型按参数比较。
NUM = re.compile(r"[-+−]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
SKIP_REPORTS = {"step21_inference_time_v2.txt"}          # 耗时随机器负载变化，只看是否生成
TIMING_WORDS = ("秒", "分钟", "小时")
TINY = 1e-6


def to_num(s):
    return float(s.replace("−", "-"))


def compare_text(a, b, roots=()):
    # 报告里如果出现文件夹路径，先统一替换，避免仅因原项目与重跑文件夹不同而被判为不同
    for r in roots:
        for form in {str(r), str(r).replace("\\", "/"), r.as_posix()}:
            a, b = a.replace(form, "<ROOT>"), b.replace(form, "<ROOT>")
    la, lb = a.splitlines(), b.splitlines()
    if la == lb:
        return "相同", ""
    if len(la) != len(lb):
        return "不同", f"行数 {len(la)} 对 {len(lb)}"
    worst, examples = 0.0, []
    for x, y in zip(la, lb):
        if x == y or any(w in x for w in TIMING_WORDS):
            continue
        if NUM.sub("#", x) != NUM.sub("#", y):
            return "不同", f"文字不同：{x[:80]} ｜ {y[:80]}"
        nx, ny = [to_num(v) for v in NUM.findall(x)], [to_num(v) for v in NUM.findall(y)]
        d = max(abs(p - q) for p, q in zip(nx, ny))
        worst = max(worst, d)
        if len(examples) < 2:
            examples.append(f"{x[:70]} ｜ {y[:70]}")
    if worst == 0:
        return "相同", "（只有耗时行不同）"
    return ("数字略有差异" if worst <= 0.1 else "不同"), f"打印数字最大差 {worst:g}；例：" + "；".join(examples)


def compare_frame(a, b):
    if list(a.columns) != list(b.columns):
        return "不同", f"列不同：{list(a.columns)[:6]} ｜ {list(b.columns)[:6]}"
    if len(a) != len(b):
        return "不同", f"行数 {len(a)} 对 {len(b)}"
    worst, bad_text = 0.0, 0
    for c in a.columns:
        x, y = a[c], b[c]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            xv, yv = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
            both_nan = np.isnan(xv) & np.isnan(yv)
            if (np.isnan(xv) != np.isnan(yv)).any():
                return "不同", f"列 {c} 的缺失值位置不同"
            if (~both_nan).any():
                worst = max(worst, float(np.nanmax(np.abs(xv[~both_nan] - yv[~both_nan]))))
        else:
            xs = x.map(lambda v: v.tolist() if isinstance(v, np.ndarray) else v).astype(str)
            ys = y.map(lambda v: v.tolist() if isinstance(v, np.ndarray) else v).astype(str)
            bad_text += int((xs != ys).sum())
    if bad_text:
        return "不同", f"非数值列有 {bad_text} 处不同"
    if worst == 0:
        return "相同", ""
    return ("数字略有差异" if worst <= TINY else "不同"), f"数值最大差 {worst:.3g}"


def compare_model(a, b):
    import torch
    sa, sb = torch.load(a, map_location="cpu"), torch.load(b, map_location="cpu")
    if sa.keys() != sb.keys():
        return "不同", "参数名不同"
    worst = max(float((sa[k].float() - sb[k].float()).abs().max()) if sa[k].numel() else 0.0 for k in sa)
    if worst == 0:
        return "相同", ""
    return ("数字略有差异" if worst <= TINY else "不同"), f"参数最大差 {worst:.3g}"


def main():
    ap = argparse.ArgumentParser(description="核对重跑结果与原项目是否一致")
    ap.add_argument("original", help="原项目文件夹，例如 E:\\research3\\dendro")
    ap.add_argument("rerun", help="重跑文件夹，例如 E:\\research3\\rerun\\dendro")
    ap.add_argument("--skip-models", action="store_true", help="不比较模型文件")
    args = ap.parse_args()
    orig, new = Path(args.original).resolve(), Path(args.rerun).resolve()
    if not (new / "data_manifest.csv").exists() or (orig / "data_manifest.csv").exists():
        sys.exit("参数顺序应为：先原项目文件夹，再重跑文件夹（重跑文件夹里有 data_manifest.csv，原项目里没有）")

    targets = []
    for pattern in ("reports/*.txt", "reports/*.csv", "data/tidy/*", "data/results/*.parquet", "data/results/*.csv",
                    "data/results/tables/*.csv") + (() if args.skip_models else ("data/models/*.pt",)):
        targets += sorted(p for p in new.glob(pattern) if p.is_file())

    rows = []
    for p in targets:
        rel = p.relative_to(new)
        q = orig / rel
        if not q.exists():
            rows.append((rel.as_posix(), "原项目中没有", ""))
            continue
        try:
            if rel.name in SKIP_REPORTS:
                status, note = "不比较", "耗时随机器负载变化"
            elif p.suffix == ".txt":
                status, note = compare_text(q.read_text(encoding="utf-8"), p.read_text(encoding="utf-8"), (orig, new))
            elif p.suffix == ".csv":
                status, note = compare_frame(pd.read_csv(q, low_memory=False), pd.read_csv(p, low_memory=False))
            elif p.suffix == ".parquet":
                status, note = compare_frame(pd.read_parquet(q), pd.read_parquet(p))
            elif p.suffix == ".json":
                same = json.loads(q.read_text(encoding="utf-8")) == json.loads(p.read_text(encoding="utf-8"))
                status, note = ("相同", "") if same else ("不同", "内容不同")
            elif p.suffix == ".pt":
                status, note = compare_model(q, p)
            else:
                status, note = ("相同", "") if q.read_bytes() == p.read_bytes() else ("不同", "字节不同")
        except Exception as e:
            status, note = "无法比较", f"{type(e).__name__}: {e}"
        rows.append((rel.as_posix(), status, note))

    # 原项目中有、重跑没有生成的报告：属于最终流程的（由重跑文件夹里 run_pipeline.py 列出的脚本写出）说明那一步没有完成，
    # 其余是被取代的旧版本或只在可行性阶段用过的脚本的报告，可以忽略
    expected = set()
    runner = new / "run_pipeline.py"
    if runner.exists():
        import importlib.util
        spec = importlib.util.spec_from_file_location("run_pipeline", runner)
        rp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rp)
        for step in {s for steps in rp.PIPELINES.values() for s in steps}:
            if (new / step).exists():
                expected |= set(re.findall(r'REPORT_DIR / "([^"]+\.txt)"', (new / step).read_text(encoding="utf-8")))
    produced = {r[0] for r in rows}
    for q in sorted(orig.glob("reports/*.txt")):
        rel = q.relative_to(orig).as_posix()
        if rel not in produced:
            if q.name in expected:
                rows.append((rel, "最终流程的报告缺失", "这一步应当写出该报告，需要检查日志"))
            else:
                rows.append((rel, "旧版本报告（可忽略）", ""))
    df = pd.DataFrame(rows, columns=["file", "status", "note"])
    df.to_csv(new / "compare_detail.csv", index=False, encoding="utf-8-sig")
    counts = df["status"].value_counts()
    lines = [f"原项目：{orig}", f"重跑：{new}", f"共 {len(df)} 项：" +
             "，".join(f"{k} {v}" for k, v in counts.items())]
    for status in ("不同", "最终流程的报告缺失", "无法比较", "数字略有差异", "原项目中没有", "旧版本报告（可忽略）"):
        sub = df[df["status"] == status]
        if len(sub):
            lines.append("")
            lines.append(f"【{status}】")
            lines += [f"  {r.file}：{r.note}" for r in sub.itertuples(index=False)]
    text = "\n".join(lines)
    print(text)
    (new / "compare_report.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入重跑文件夹的 compare_report.txt 与 compare_detail.csv")
    if df["status"].isin(["不同", "最终流程的报告缺失", "无法比较"]).any():
        sys.exit(1)


if __name__ == "__main__":
    main()
