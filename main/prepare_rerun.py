import argparse
import hashlib
import shutil
import sys
from pathlib import Path

import pandas as pd

# 复制到新文件夹的内容：全部脚本与配置、软件环境记录、原始数据快照（站点元数据与下载的原始文件）。
# 中间结果（data/tidy、data/results、data/models）、报告和图一律不复制，由重跑重新生成。
DATA_PARTS = ("data/meta", "data/raw")
ENV_FILES = ("environment_dendro.yml", "requirements_lock.txt", "requirements_lock_v2.txt")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def listing(root, rel_paths):
    rows = []
    for rel in rel_paths:
        p = root / rel
        rows.append({"path": rel.as_posix(), "bytes": p.stat().st_size, "sha256": sha256(p)})
    return pd.DataFrame(rows, columns=["path", "bytes", "sha256"])


def main():
    ap = argparse.ArgumentParser(description="建立干净重跑用的文件夹")
    ap.add_argument("dest", help="新文件夹，例如 E:\\research3\\rerun\\dendro")
    args = ap.parse_args()
    src = Path(__file__).resolve().parent
    dest = Path(args.dest).resolve()
    if dest == src or src in dest.parents:
        sys.exit("新文件夹不能是当前项目文件夹或其中的子文件夹，请放在项目文件夹之外，例如 E:\\research3\\rerun\\dendro")
    if dest.exists() and any(dest.iterdir()):
        sys.exit(f"{dest} 已存在且不为空；为避免覆盖，请换一个新的空文件夹")
    code = sorted(p.relative_to(src) for p in src.glob("*.py"))
    env = [Path(f) for f in ENV_FILES if (src / f).exists()]
    data = []
    for part in DATA_PARTS:
        base = src / part
        if not base.exists():
            sys.exit(f"找不到 {base}，原始数据快照不完整，已停止")
        data += sorted(p.relative_to(src) for p in base.rglob("*") if p.is_file())
    dest.mkdir(parents=True, exist_ok=True)

    for rel in code + env + data:
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, dest / rel)

    # 校验：源文件与复制件逐个比对 SHA-256
    src_code, dst_code = listing(src, code + env), listing(dest, code + env)
    src_data, dst_data = listing(src, data), listing(dest, data)
    bad = int((src_code["sha256"] != dst_code["sha256"]).sum() + (src_data["sha256"] != dst_data["sha256"]).sum())
    # 校验不通过时不写 data_manifest.csv，run_pipeline.py 会因此拒绝在这个文件夹里运行
    suffix = "" if bad == 0 else "_FAILED"
    dst_code.to_csv(dest / f"code_manifest{suffix}.csv", index=False)
    dst_data.to_csv(dest / f"data_manifest{suffix}.csv", index=False)
    lines = [f"源文件夹：{src}", f"新文件夹：{dest}",
             f"脚本与环境记录 {len(code) + len(env)} 个，原始数据快照 {len(data)} 个文件（{dst_data['bytes'].sum() / 2**20:.1f} MB）",
             f"SHA-256 校验：不一致 {bad} 个",
             "校验值已写入新文件夹的 code_manifest.csv 与 data_manifest.csv"]
    text = "\n".join(lines)
    print(text)
    (dest / "prepare_rerun.txt").write_text(text, encoding="utf-8")
    if bad:
        sys.exit("复制后的文件与源文件不一致，请检查磁盘后重试")


if __name__ == "__main__":
    main()
