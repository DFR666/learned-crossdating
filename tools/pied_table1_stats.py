import sys
from pathlib import Path

import pandas as pd

# 矮松（PIED）表 1 中尚缺的四项：质量控制后的年轮数、零宽度年轮比例、数据年份范围、各长度测试查询的标注不一致比例
# 用法：python pied_table1_stats.py E:\research3\dendro_pied
root = Path(sys.argv[1] if len(sys.argv) > 1 else r"E:\research3\dendro_pied")
tidy = root / "data" / "tidy"
data = pd.read_parquet(tidy / "bp_final.parquet", columns=["site", "series", "year", "width"])
rings = data[data["width"].notna()]
print(f"站点 {rings['site'].nunique()} 个，序列 {rings.groupby(['site', 'series']).ngroups} 条")
print(f"质量控制后的年轮数：{len(rings):,}")
print(f"零宽度年轮比例：{100 * (rings['width'] == 0).mean():.2f}%")
print(f"数据年份范围：{int(rings['year'].min())}–{int(rings['year'].max())}")
q = pd.read_csv(tidy / "queries.csv", dtype={"site": str, "series": str})
q = q.merge(pd.read_csv(tidy / "label_check.csv"), on="query_id", how="left")
t = q[q["split"] == "test"]
for length, g in t.groupby("length"):
    print(f"L={length}：测试查询 {len(g)} 条，标注不一致 {int((g['label_ok'] != 1).sum())} 条（{100 * (g['label_ok'] != 1).mean():.2f}%）")
