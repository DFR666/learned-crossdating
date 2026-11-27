import argparse
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# 论文实际用到的最终版脚本及运行顺序。被后续版本取代、只作为模块导入或只在可行性阶段用过的脚本不在此列。
# 顺序依据数据依赖：第 7c 步要读第 8a 步的标注检查和第 10 步的结果，所以排在第 10 步之后；
# 第 16 步及以后要用第 14 步（主项目）或第 10 步 v2（花旗松）保存的模型。
PIPELINES = {
    "main": [
        "step3_parse_and_check_v3.py", "step3b_diagnose.py", "step4_inventory.py", "step5_preprocess_qc.py",
        "step5b_finalize.py", "step6_masters_queries_v2.py", "step6b_local_masters.py", "step7_classical_v3.py",
        "step7b_extra_baselines.py", "step8a_train_data_v2.py", "step10_a_full.py", "step7c_signature_baselines.py",
        "step9_b_alignment.py", "step9_b_alignment_v2.py", "step11_b_v3.py", "step12_b_realistic.py",
        "step13_supplementary_v2.py", "step14_radius_sensitivity.py", "step14b_radius_extra.py",
        "step15_temporal_holdout.py", "step15b_holdout_diagnose.py", "step15c_block_holdout.py",
        "step16_calibration.py", "step16_calibration_v2.py", "step17_stats_tables.py",
        "step19_a_plus_b.py", "step19_a_plus_b_v2.py", "step19_a_plus_b_v5.py",
        "step21_inference_time_v2.py", "step22_multi_sample_v2.py", "step23_provenance_v2.py",
    ],
    "psme": [
        "step3_parse_and_check_v3.py", "step3b_diagnose_v2.py", "step4_inventory.py", "step5_preprocess_qc.py",
        "step5b_finalize_v2.py", "step6_masters_queries_v2.py", "step6b_local_masters.py", "step7_classical_v3.py",
        "step7b_extra_baselines.py", "step8a_train_data_v2.py", "step10_a_full_v2.py", "step7c_signature_baselines.py",
        "step13_supplementary_v2.py", "step15_temporal_holdout.py", "step15b_holdout_diagnose.py",
        "step15c_block_holdout.py", "step16_calibration.py", "step16_calibration_v2.py", "step17_stats_tables.py",
        "step19_a_plus_b.py", "step19_a_plus_b_v2.py", "step19_a_plus_b_v5.py",
        "step22_multi_sample_v2.py", "step23_provenance_v2.py",
    ],
    # 需要花旗松结果的两步，在花旗松全部跑完后于主项目中运行
    "main_final": ["step17b_holm.py", "step18_figures_v2.py"],
}


def env_record(root):
    lines = [f"开始时间：{datetime.now():%Y-%m-%d %H:%M:%S}", f"文件夹：{root}",
             f"Python：{sys.version.split()[0]}（{sys.executable}）", f"系统：{platform.platform()}"]
    try:
        import numpy, pandas, torch
        lines.append(f"numpy {numpy.__version__}，pandas {pandas.__version__}，torch {torch.__version__}，"
                     f"CUDA {'可用：' + torch.cuda.get_device_name(0) if torch.cuda.is_available() else '不可用'}")
    except Exception as e:
        lines.append(f"读取依赖版本失败：{e}")
    return lines


def main():
    ap = argparse.ArgumentParser(description="按顺序运行论文用到的全部脚本")
    ap.add_argument("pipeline", choices=sorted(PIPELINES))
    ap.add_argument("--psme", help="花旗松项目文件夹（main_final 需要）")
    ap.add_argument("--start", help="从这一步开始（用于中断后续跑），例如 step14_radius_sensitivity.py")
    ap.add_argument("--list", action="store_true", help="只列出步骤，不运行")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent
    steps = PIPELINES[args.pipeline]
    if args.list:
        print("\n".join(f"{i + 1:2d}. {s}" for i, s in enumerate(steps)))
        return
    if args.pipeline == "main_final" and not args.psme:
        sys.exit("main_final 需要 --psme 指定花旗松项目文件夹")
    # 防止误在原项目文件夹里运行而覆盖原来的结果：只有 prepare_rerun.py 建立的文件夹（有 data_manifest.csv）才允许运行
    if not (root / "data_manifest.csv").exists():
        sys.exit(f"{root} 不是用 prepare_rerun.py 建立的重跑文件夹（缺少 data_manifest.csv）。"
                 "为避免覆盖原项目的结果，已停止；请在重跑文件夹里运行")
    if args.pipeline == "main_final":
        psme = Path(args.psme).resolve()
        if not (psme / "data_manifest.csv").exists():
            sys.exit(f"{psme} 不是花旗松的重跑文件夹（缺少 data_manifest.csv），请指定重跑后的花旗松文件夹")
        done = psme / "logs" / "pipeline_psme.txt"
        if not done.exists() or "步完成" not in done.read_text(encoding="utf-8").splitlines()[-1]:
            sys.exit(f"花旗松的重跑还没有全部完成（{done} 中没有完成记录），请先运行 python run_pipeline.py psme")
    missing = [s for s in steps if not (root / s).exists()]
    if missing:
        sys.exit("缺少脚本：" + "、".join(missing))
    if args.start:
        if args.start not in steps:
            sys.exit(f"{args.start} 不在 {args.pipeline} 的步骤中")
        steps = steps[steps.index(args.start):]

    # 运行前检查：从头开始时原始数据快照必须在；磁盘空间；有训练步骤时提醒是否有 GPU
    if steps[0].startswith("step3_") and not ((root / "data" / "meta" / "selected_sites.csv").exists()
                                              and any((root / "data" / "raw").glob("*"))):
        sys.exit("找不到原始数据快照（data\\meta\\selected_sites.csv 与 data\\raw），请先用 prepare_rerun.py 建立文件夹")
    free_gb = shutil.disk_usage(root).free / 2**30
    if free_gb < 20:
        print(f"提醒：所在磁盘只剩 {free_gb:.0f} GB，完整重跑会生成大量中间文件，建议至少留 20 GB", flush=True)
    trains = {"step10_a_full.py", "step10_a_full_v2.py", "step14_radius_sensitivity.py", "step15_temporal_holdout.py",
              "step15c_block_holdout.py"}
    if trains & set(steps):
        try:
            import torch
            if not torch.cuda.is_available():
                print("提醒：没有检测到 GPU，训练步骤会在 CPU 上运行，耗时会长很多；如不是有意为之，请先检查 conda 环境", flush=True)
        except Exception:
            pass

    log_dir = root / "logs"
    log_dir.mkdir(exist_ok=True)
    summary = log_dir / f"pipeline_{args.pipeline}.txt"
    head = env_record(root)
    with open(summary, "a", encoding="utf-8") as f:
        f.write("\n".join(head) + "\n")
    print("\n".join(head), flush=True)

    # 只把各脚本的屏幕输出按 UTF-8 写入日志；不改变脚本读写文件时的默认编码，与原来逐步运行时完全一致
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    total = time.time()
    for i, step in enumerate(steps, 1):
        cmd = [sys.executable, "-u", step] + ([args.psme] if args.pipeline == "main_final" else [])
        t0 = time.time()
        print(f"[{i}/{len(steps)}] {step} 开始于 {datetime.now():%H:%M:%S}", flush=True)
        with open(log_dir / f"{Path(step).stem}.log", "w", encoding="utf-8") as log:
            code = subprocess.run(cmd, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        msg = f"[{i}/{len(steps)}] {step}：{'完成' if code == 0 else f'失败（退出码 {code}）'}，用时 {(time.time() - t0) / 60:.1f} 分钟"
        print(msg, flush=True)
        with open(summary, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
        if code != 0:
            tail = (log_dir / f"{Path(step).stem}.log").read_text(encoding="utf-8", errors="replace").splitlines()[-15:]
            print("日志最后几行：\n" + "\n".join(tail), flush=True)
            sys.exit(f"已停止。完整日志见 logs\\{Path(step).stem}.log；修好后可用 --start {step} 从这一步继续")
    done = f"全部 {len(steps)} 步完成，共用时 {(time.time() - total) / 3600:.2f} 小时"
    print(done)
    with open(summary, "a", encoding="utf-8") as f:
        f.write(done + "\n")


if __name__ == "__main__":
    main()
