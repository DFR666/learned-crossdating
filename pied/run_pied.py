import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# 矮松项目的运行顺序（与花旗松项目相同，去掉了已放弃的 A+B 与两项补充分析）。
# 用法：python run_pied.py            从头跑
#       python run_pied.py 某一步.py  从这一步接着跑
ROOT = Path(__file__).resolve().parent
STEPS = ['step3_parse_and_check_v3.py', 'step3b_diagnose_v2.py', 'step4_inventory.py', 'step5_preprocess_qc.py', 'step5b_finalize_v2.py', 'step6_masters_queries_v2.py', 'step6b_local_masters.py', 'step7_classical_v3.py', 'step7b_extra_baselines.py', 'step8a_train_data_v2.py', 'step10_a_full_v2.py', 'step7c_signature_baselines.py', 'step13_supplementary_v2.py', 'step15_temporal_holdout.py', 'step15b_holdout_diagnose.py', 'step15c_block_holdout.py', 'step16_calibration.py', 'step16_calibration_v2.py', 'step17_stats_tables.py']


def main():
    start = sys.argv[1] if len(sys.argv) > 1 else STEPS[0]
    if start not in STEPS:
        sys.exit(f"没有这一步：{start}")
    log = ROOT / "logs" / "pipeline_pied.txt"
    log.parent.mkdir(exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(f"开始：{datetime.now():%Y-%m-%d %H:%M:%S}，从 {start} 起\n")
    for step in STEPS[STEPS.index(start):]:
        t0 = time.time()
        print(f"=== {step}", flush=True)
        code = subprocess.run([sys.executable, "-u", step], cwd=ROOT).returncode
        with log.open("a", encoding="utf-8") as f:
            f.write(f"{step}：{'完成' if code == 0 else '失败'}，{(time.time() - t0) / 60:.1f} 分钟\n")
        if code != 0:
            sys.exit(f"{step} 运行失败。改好后用 python run_pied.py {step} 从这一步接着跑")
    with log.open("a", encoding="utf-8") as f:
        f.write(f"全部完成：{datetime.now():%Y-%m-%d %H:%M:%S}\n")
    print("全部完成")


if __name__ == "__main__":
    main()
