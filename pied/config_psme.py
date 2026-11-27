from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
META_DIR = DATA_DIR / "meta"
HEADER_DIR = META_DIR / "headers"
RAW_DIR = DATA_DIR / "raw"
TIDY_DIR = DATA_DIR / "tidy"
REPORT_DIR = ROOT / "reports"

BASE_URL = "https://www.ncei.noaa.gov/pub/data/paleo/treering/measurements/northamerica/usa/"

# 花旗松重复实验：区域与主实验的西部相同，只换树种；分组名沿用 "SW"，各脚本的处理逻辑与西黄松完全一致
REGIONS = {"SW": {"lon": (-115.0, -102.0), "lat": (31.0, 42.0)}}
REGION_GENUS = {"SW": "Pinus"}
FOCUS_SPECIES = {"SW": "PIED"}

MIN_SITES_PER_REGION = 60

# 序列中允许的最长连续零宽度，超过即视为缺测而非缺轮，整条序列剔除（与西黄松相同，诊断后再确认）
MAX_ZERO_RUN = {"SW": 4}

# 参考年表中某一年可用的最低样本量
MIN_SERIES_PER_YEAR = 10
MIN_SITES_PER_YEAR = 3
CV_KEEP_FRACTION = 0.8

QUERY_LENGTHS = (30, 50, 80)
WINDOW_TARGET = 300
BIN_WIDTH = 50
GRID_DEG = 2.0

# 评估期固定为主实验的 1601–2009 年，保证两个研究可以直接比较
EVAL_YEARS = (1601, 2009)
EVAL_FIXED = (1601, 2009)

N_FOLDS = 5
SPLIT_SEED = 2026

QC_MAX_LAG = 3
QC_MIN_OVERLAP = 50
QC_MIN_GAIN = 0.1
QC_RADIUS_KM = 500
QC_MIN_NEIGHBORS = 3

REF_RADIUS_KM = 300

HTTP_TIMEOUT = (15, 90)
HTTP_RETRIES = 4
N_WORKERS = 8
HEADER_MAX_BYTES = 65536


def ensure_dirs():
    for d in (META_DIR, HEADER_DIR, RAW_DIR, TIDY_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)
