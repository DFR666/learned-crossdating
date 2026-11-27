from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
META_DIR = DATA_DIR / "meta"
HEADER_DIR = META_DIR / "headers"
RAW_DIR = DATA_DIR / "raw"
TIDY_DIR = DATA_DIR / "tidy"
REPORT_DIR = ROOT / "reports"

BASE_URL = "https://www.ncei.noaa.gov/pub/data/paleo/treering/measurements/northamerica/usa/"

# 区域范围（经度、纬度，闭区间）
REGIONS = {
    "SW": {"lon": (-115.0, -102.0), "lat": (31.0, 42.0)},
    "EA": {"lon": (-95.0, -67.0), "lat": (30.0, 47.0)},
}

# 每个区域使用的属；None 表示自动选站点数最多的属
REGION_GENUS = {"SW": None, "EA": "Quercus"}

MIN_SITES_PER_REGION = 60

# 主实验使用的树种
FOCUS_SPECIES = {"SW": "PIPO", "EA": "QUAL"}

# 序列中允许的最长连续零宽度，超过即视为缺测而非缺轮，整条序列剔除。
# 西黄松的零集中在大旱年，是真实缺轮；白栎的零多为长串，按缺测处理。
MAX_ZERO_RUN = {"SW": 4, "EA": 0}

# 参考年表中某一年可用的最低样本量
MIN_SERIES_PER_YEAR = 10
MIN_SITES_PER_YEAR = 3
# 5 折交叉验证时，每折参考年表大约只用 4/5 的站点
CV_KEEP_FRACTION = 0.8

QUERY_LENGTHS = (30, 50, 80)
WINDOW_TARGET = 300
BIN_WIDTH = 50
GRID_DEG = 2.0

# 评估年份范围：两区域按 5 折折算后可用跨度的交集
EVAL_YEARS = (1586, 2018)

N_FOLDS = 5
SPLIT_SEED = 2026

# 质量检查：滞后范围、最少重叠年数、判为错位所需的最小相关增益
QC_MAX_LAG = 3
QC_MIN_OVERLAP = 50
QC_MIN_GAIN = 0.1
# 站点级检查时找邻近站点的半径（km）和最少邻居数
QC_RADIUS_KM = 500
QC_MIN_NEIGHBORS = 3

# 参考年表只用查询站点附近的站点：半径内的全部用上，
# 某一年样本量不够时，再按距离由近到远补充站点，直到满足最低样本量
REF_RADIUS_KM = 300

HTTP_TIMEOUT = (15, 90)
HTTP_RETRIES = 4
N_WORKERS = 8
HEADER_MAX_BYTES = 65536


def ensure_dirs():
    for d in (META_DIR, HEADER_DIR, RAW_DIR, TIDY_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)
