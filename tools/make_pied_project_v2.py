import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

# 第二版：花旗松项目的 config.py、config_v2–v4 只有一行 from config_psme import *，设置在 config_psme.py 里；
# 第一版按 config_v4.py 的文字核对会误报，这一版改为在新文件夹里实际导入各个配置后核对属与物种。
# 搭建矮松（PIED）确认性检验的项目：脚本取自花旗松项目（同一套步骤与参数），配置里只把属改为松属、物种改为 PIED；
# 原始数据直接复用主项目已下载的西南研究区松属文件，不重新下载，复制后逐个核对 SHA-256。
GENUS = ('"SW": "Pseudotsuga"', '"SW": "Pinus"')
SPECIES = ('"SW": "PSME"', '"SW": "PIED"')
STEPS = [
    "step3_parse_and_check_v3.py", "step3b_diagnose_v2.py", "step4_inventory.py", "step5_preprocess_qc.py",
    "step5b_finalize_v2.py", "step6_masters_queries_v2.py", "step6b_local_masters.py", "step7_classical_v3.py",
    "step7b_extra_baselines.py", "step8a_train_data_v2.py", "step10_a_full_v2.py", "step7c_signature_baselines.py",
    "step13_supplementary_v2.py", "step15_temporal_holdout.py", "step15b_holdout_diagnose.py",
    "step15c_block_holdout.py", "step16_calibration.py", "step16_calibration_v2.py", "step17_stats_tables.py",
]
RUNNER = '''import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# 矮松项目的运行顺序（与花旗松项目相同，去掉了已放弃的 A+B 与两项补充分析）。
# 用法：python run_pied.py            从头跑
#       python run_pied.py 某一步.py  从这一步接着跑
ROOT = Path(__file__).resolve().parent
STEPS = {steps}


def main():
    start = sys.argv[1] if len(sys.argv) > 1 else STEPS[0]
    if start not in STEPS:
        sys.exit(f"没有这一步：{{start}}")
    log = ROOT / "logs" / "pipeline_pied.txt"
    log.parent.mkdir(exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(f"开始：{{datetime.now():%Y-%m-%d %H:%M:%S}}，从 {{start}} 起\\n")
    for step in STEPS[STEPS.index(start):]:
        t0 = time.time()
        print(f"=== {{step}}", flush=True)
        code = subprocess.run([sys.executable, "-u", step], cwd=ROOT).returncode
        with log.open("a", encoding="utf-8") as f:
            f.write(f"{{step}}：{{'完成' if code == 0 else '失败'}}，{{(time.time() - t0) / 60:.1f}} 分钟\\n")
        if code != 0:
            sys.exit(f"{{step}} 运行失败。改好后用 python run_pied.py {{step}} 从这一步接着跑")
    with log.open("a", encoding="utf-8") as f:
        f.write(f"全部完成：{{datetime.now():%Y-%m-%d %H:%M:%S}}\\n")
    print("全部完成")


if __name__ == "__main__":
    main()
'''


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="搭建矮松确认性检验的项目文件夹")
    ap.add_argument("main", help="主项目文件夹，例如 E:\\research3\\dendro")
    ap.add_argument("psme", help="花旗松项目文件夹，例如 E:\\research3\\dendro_psme")
    ap.add_argument("target", help="新建的矮松项目文件夹，例如 E:\\research3\\dendro_pied")
    args = ap.parse_args()
    main_root, psme_root, target = (Path(x).resolve() for x in (args.main, args.psme, args.target))
    if not (main_root / "data" / "meta" / "selected_sites.csv").exists():
        sys.exit(f"{main_root} 里找不到 data\\meta\\selected_sites.csv")
    if not (psme_root / "config_v4.py").exists():
        sys.exit(f"{psme_root} 里找不到 config_v4.py")
    if target in (main_root, psme_root) or main_root in target.parents or psme_root in target.parents:
        sys.exit("矮松项目不能建在主项目或花旗松项目里面")
    if target.exists() and any(target.iterdir()):
        sys.exit(f"{target} 已存在且不为空，请换一个新的文件夹")
    missing = [s for s in STEPS if not (psme_root / s).exists()]
    if missing:
        sys.exit("花旗松项目里缺少这些脚本：" + "，".join(missing))
    target.mkdir(parents=True, exist_ok=True)

    # 1. 脚本：花旗松项目根目录下的全部 .py
    scripts = sorted(psme_root.glob("*.py"))
    for p in scripts:
        shutil.copy2(p, target / p.name)

    # 2. 配置：所有 config*.py 只换属和物种，其余一字不改
    lines = []
    for p in sorted(target.glob("config*.py")):
        text = p.read_text(encoding="utf-8")
        n_genus, n_species = text.count(GENUS[0]), text.count(SPECIES[0])
        text = text.replace(*GENUS).replace(*SPECIES)
        code = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
        if "Pseudotsuga" in code or '"PSME"' in code:
            sys.exit(f"{p.name} 替换后仍有花旗松的设置，请检查（已中止，目标文件夹需删除后重来）")
        p.write_text(text, encoding="utf-8")
        lines.append(f"  {p.name}：换属 {n_genus} 处，换物种 {n_species} 处")
    # 花旗松项目里 config.py、config_v2–v4 只有一行 from config_psme import *，设置都在 config_psme.py，
    # 所以按实际导入后的结果核对，而不是查文本
    for name in ("config", "config_v2", "config_v3", "config_v4"):
        if not (target / f"{name}.py").exists():
            continue
        probe = (f"import {name} as c; print(getattr(c, 'REGION_GENUS', {{}}).get('SW')); "
                 f"print(getattr(c, 'FOCUS_SPECIES', {{'SW': 'PIED'}}).get('SW'))")
        r = subprocess.run([sys.executable, "-c", probe], cwd=target, capture_output=True, text=True)
        got = r.stdout.split()
        if r.returncode != 0 or got != ["Pinus", "PIED"]:
            sys.exit(f"导入 {name} 后的设置不对：{(r.stdout or r.stderr).strip()}（已中止，目标文件夹需删除后重来）")
        lines.append(f"  导入核对 {name}：属 Pinus，物种 PIED")

    # 3. 元数据与原始文件：只取西南研究区（松属）的文件，与西黄松主实验用的是同一批下载
    meta_src, raw_src = main_root / "data" / "meta", main_root / "data" / "raw"
    meta_dst, raw_dst = target / "data" / "meta", target / "data" / "raw"
    (meta_dst / "headers").mkdir(parents=True, exist_ok=True)
    raw_dst.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(meta_src / "selected_sites.csv", dtype={"site": str})
    sel = sel[sel["region"] == "SW"].reset_index(drop=True)
    sel.to_csv(meta_dst / "selected_sites.csv", index=False, encoding="utf-8-sig")
    shutil.copy2(meta_src / "site_meta.csv", meta_dst / "site_meta.csv")
    rows, bad = [], []
    for f in sel["file"]:
        for src, dst in ((raw_src / f, raw_dst / f), (meta_src / "headers" / f"{f}.hdr", meta_dst / "headers" / f"{f}.hdr")):
            if not src.exists():
                bad.append(str(src))
                continue
            shutil.copy2(src, dst)
            h_src, h_dst = sha256(src), sha256(dst)
            if h_src != h_dst:
                bad.append(f"{dst}（复制后校验不一致）")
            rows.append({"path": str(dst.relative_to(target)), "bytes": dst.stat().st_size, "sha256": h_dst})
    pd.DataFrame(rows).to_csv(target / "data_manifest.csv", index=False)
    if bad:
        sys.exit("以下文件缺失或复制出错：\n" + "\n".join(bad[:20]))

    # 4. 运行脚本
    (target / "run_pied.py").write_text(RUNNER.format(steps=repr(STEPS)), encoding="utf-8")

    n_pied = int((sel["species_code"] == "PIED").sum())
    print(f"矮松项目已建好：{target}")
    print(f"脚本 {len(scripts)} 个（取自 {psme_root}），配置修改：")
    print("\n".join(lines))
    print(f"西南研究区松属文件 {len(sel)} 个（其中 PIED {n_pied} 个），原始文件与文件头全部复制并核对 SHA-256，"
          f"清单写在 data_manifest.csv（{len(rows)} 个文件）")
    print("下一步：进入该文件夹，运行 python run_pied.py")


if __name__ == "__main__":
    main()
