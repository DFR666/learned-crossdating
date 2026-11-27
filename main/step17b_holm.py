import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config_v4 import DATA_DIR, REPORT_DIR, ROOT

# 树种名称：主项目东部为白栎、西部为西黄松；花旗松文件夹中的西部为花旗松
SPECIES = {("main", "EA"): "白栎 QUAL", ("main", "SW"): "西黄松 PIPO", ("other", "SW"): "花旗松 PSME"}


def holm(p):
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def main():
    # 用法：python step17b_holm.py E:\research3\dendro_psme
    frames = [pd.read_csv(DATA_DIR / "results" / "tables" / "primary_tests.csv").assign(project="main", folder=ROOT.name)]
    for other in sys.argv[1:]:
        f = Path(other) / "data" / "results" / "tables" / "primary_tests.csv"
        frames.append(pd.read_csv(f).assign(project="other", folder=Path(other).name))
    df = pd.concat(frames, ignore_index=True)
    df["species"] = [SPECIES.get((p, r), f"{f} {r}") for p, r, f in zip(df["project"], df["region"], df["folder"])]
    df["p_holm"] = holm(df["p"].to_numpy())
    df.to_csv(DATA_DIR / "results" / "tables" / "primary_tests_holm.csv", index=False, encoding="utf-8-sig")

    lines = [f"主要检验共 {len(df)} 个（各树种的 L=50、L=80，东部全部、西部不含缺轮），Holm 法校正多重比较"]
    for r in df.to_dict("records"):
        lines.append(f"  {r['species']} L={r['length']}：差值 {100 * r['diff_C@2%']:+.1f}（{100 * r['ci_low']:+.1f}～"
                     f"{100 * r['ci_high']:+.1f}），对手 {r['best_classical']}，p={r['p']:.4f}，校正后 p={r['p_holm']:.4f}，"
                     f"占优 {r['wins']}/15，{'显著' if r['p_holm'] < 0.05 else '不显著'}")
    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "step17b_holm.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step17b_holm.txt 和 data/results/tables/primary_tests_holm.csv")


if __name__ == "__main__":
    main()
