import platform
import time

import numpy as np
import torch

from config_v4 import REPORT_DIR, SPLIT_SEED, ensure_dirs
from frozen_eval_v2 import MODEL_DIR, classical_predict, load_context
from step7_classical_v2 import query_widths
from step8b_train_eval import Learned, batches, prepare

N_SAMPLE = 500       # 每个区域、每种长度抽取的测试查询数
REPEATS = 3


def time_learned(model, items, store, years, device):
    window = len(years)
    model.eval()
    best = np.inf
    with torch.no_grad():
        for _, qb, qh, mb, mh, _ in batches(items[:64], store, years, window, device):
            model(qb, qh, mb, mh)                     # 预热：首次调用的初始化开销不计入
        for _ in range(REPEATS):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _, qb, qh, mb, mh, _ in batches(items, store, years, window, device):
                model(qb, qh, mb, mh)
            if device.type == "cuda":
                torch.cuda.synchronize()
            best = min(best, time.perf_counter() - t0)
    return 1000 * best / len(items)


def main():
    ensure_dirs()
    ctx = load_context()
    years, store, lookup = ctx["years"], ctx["store"], ctx["lookup"]
    test = ctx["queries"][ctx["queries"]["split"] == "test"]
    rng = np.random.default_rng(SPLIT_SEED + 21)
    devices = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])

    lines = ["推理耗时：每个区域、每种长度随机抽取测试查询，记录给一条查询打分（在整个评估期内搜索全部候选位置）的平均耗时；"
             f"学习模型按每批 64 条计算，先预热一次，再重复 {REPEATS} 次取最快一次，包含构造参考年表窗口的时间；经典方法为四种统计量加近似 CDI 一起计算",
             f"硬件：CPU {platform.processor() or platform.machine()}，PyTorch 线程数 {torch.get_num_threads()}"
             + (f"，GPU {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "，无 GPU")]
    for (region, length), g in test.groupby(["region", "length"]):
        sample = g.sample(n=min(N_SAMPLE, len(g)), random_state=int(rng.integers(1 << 30)))
        items = prepare(sample, lookup)
        t0 = time.perf_counter()
        for row in sample.itertuples(index=False):
            m_bp, m_ho = store[("test", row.region, int(row.fold), row.site)]
            classical_predict(query_widths(lookup, row), m_bp, m_ho, rng)
        t_classical = 1000 * (time.perf_counter() - t0) / len(sample)
        parts = []
        for device in devices:
            model = Learned().to(device)
            model.load_state_dict(torch.load(MODEL_DIR / f"learned_{region}_fold0_seed0.pt", map_location=device))
            parts.append(f"学习模型 {device.type.upper()} {time_learned(model, items, store, years, device):.2f} 毫秒")
        lines.append(f"  {region} L={length}（{len(sample)} 条）：经典方法 {t_classical:.2f} 毫秒；" + "；".join(parts))

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "step21_inference_time_v2.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step21_inference_time_v2.txt")


if __name__ == "__main__":
    main()
