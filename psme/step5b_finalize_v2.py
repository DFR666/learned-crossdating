import json

import numpy as np
import pandas as pd

import config_v3
from config_v3 import (BIN_WIDTH, MIN_SERIES_PER_YEAR, MIN_SITES_PER_YEAR, N_FOLDS,
                       REPORT_DIR, TIDY_DIR, WINDOW_TARGET, ensure_dirs)

# 配置里给定 EVAL_FIXED 时，评估期固定为该范围（用于与主实验直接比较）；没有给定时与第 5b 步相同
EVAL_FIXED = getattr(config_v3, "EVAL_FIXED", None)

YEARS = range(1500, 2025)


def coverage_ok(df, folds_used):
    sub = df[df["fold"].isin(folds_used)]
    rep = sub.groupby("year").agg(n_series=("series", "size"), n_sites=("site", "nunique"))
    rep = rep.reindex(YEARS, fill_value=0)
    return ((rep["n_series"] >= MIN_SERIES_PER_YEAR) &
            (rep["n_sites"] >= MIN_SITES_PER_YEAR)).to_numpy()


def ranges(years):
    years = list(years)
    if not years:
        return "无"
    out, start, prev = [], years[0], years[0]
    for y in years[1:]:
        if y != prev + 1:
            out.append(f"{start}" if start == prev else f"{start}–{prev}")
            start = y
        prev = y
    out.append(f"{start}" if start == prev else f"{start}–{prev}")
    return "，".join(out)


def longest_true(mask):
    best, start = (None, None, 0), None
    years = list(YEARS)
    for i, ok in enumerate(mask):
        if ok:
            start = i if start is None else start
            if i - start + 1 > best[2]:
                best = (years[start], years[i], i - start + 1)
        else:
            start = None
    return best


def main():
    ensure_dirs()
    data = pd.read_parquet(TIDY_DIR / "bp_long.parquet")
    sq = pd.read_csv(TIDY_DIR / "series_qc.csv")
    stq = pd.read_csv(TIDY_DIR / "site_qc.csv")
    lines = []

    # 未能完成检查的序列和站点无法确认定年，一并剔除
    unchecked_series = sq.loc[sq["status"] == "unchecked", ["site", "series"]]
    unchecked_sites = set(stq.loc[stq["status"] == "unchecked", "site"])
    data = data.merge(unchecked_series.assign(_u=1), on=["site", "series"], how="left")
    data = data[data["_u"].isna() & ~data["site"].isin(unchecked_sites)].drop(columns="_u")
    data.to_parquet(TIDY_DIR / "bp_final.parquet", index=False)

    lines.append("一、最终数据")
    for region, g in data.groupby("region"):
        n_series = g.groupby(["site", "series"]).ngroups
        lines.append(f"{region}：站点 {g['site'].nunique()} 个，序列 {n_series} 条")
    lines.append(f"另剔除未完成检查的序列 {len(unchecked_series)} 条、站点 {len(unchecked_sites)} 个")

    valid = data[data["bp"].notna()]
    all_test = np.ones(len(YEARS), dtype=bool)
    all_strict = np.ones(len(YEARS), dtype=bool)
    lines.append("")
    lines.append(f"二、逐折覆盖（每年 ≥{MIN_SERIES_PER_YEAR} 条序列且 ≥{MIN_SITES_PER_YEAR} 个站点；只列 1580–2020 年内不达标的年份）")
    for region, g in valid.groupby("region"):
        lines.append(f"{region}：")
        for k in range(N_FOLDS):
            test_ref = [f for f in range(N_FOLDS) if f != k]
            val_ref = [f for f in range(N_FOLDS) if f not in (k, (k + 1) % N_FOLDS)]
            ok_test = coverage_ok(g, test_ref)
            ok_val = coverage_ok(g, val_ref)
            all_test &= ok_test
            all_strict &= ok_test & ok_val
            yrs = np.array(list(YEARS))
            band = (yrs >= 1580) & (yrs <= 2020)
            lines.append(f"  第 {k} 折  测试参考年表不达标：{ranges(yrs[band & ~ok_test])}；"
                         f"验证参考年表不达标：{ranges(yrs[band & ~ok_val])}")

    test_span = longest_true(all_test)
    strict_span = longest_true(all_strict)
    lines.append("")
    lines.append(f"三、所有折、两个区域都达标的最长连续年份")
    lines.append(f"只看测试参考年表：{test_span[0]}–{test_span[1]}（{test_span[2]} 年）")
    lines.append(f"测试和验证参考年表都达标：{strict_span[0]}–{strict_span[1]}（{strict_span[2]} 年）")

    if EVAL_FIXED is not None:
        yrs = np.array(list(YEARS))
        a, b = EVAL_FIXED
        inside = (yrs >= a) & (yrs <= b)
        bad = yrs[inside & ~all_strict]
        lines.append("")
        lines.append(f"四、固定评估期 {a}–{b}：测试或验证参考年表有不达标的年份：{ranges(bad)}")
        if len(bad) == 0:
            span = (a, b, b - a + 1)
        else:
            sub = all_strict & inside
            span = longest_true(sub)
            lines.append(f"固定评估期内有不达标年份，改用其中两者都达标的最长连续年份：{span[0]}–{span[1]}")
        strict_span = span
    else:
        span = strict_span if strict_span[2] >= WINDOW_TARGET + 100 else test_span
    window = WINDOW_TARGET if span[2] >= WINDOW_TARGET + 100 else \
        max(0, (span[2] - 100) // BIN_WIDTH * BIN_WIDTH)
    choice = "两者都达标的跨度" if span is strict_span else "只看测试参考年表的跨度"
    lines.append(f"采用{choice}：{span[0]}–{span[1]}，窗口长度 {window} 年")

    out = {"eval_start": int(span[0]), "eval_end": int(span[1]), "window": int(window),
           "strict": span is strict_span}
    (TIDY_DIR / "eval_span.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                            encoding="utf-8")

    text = "\n".join(lines)
    print(text)
    (REPORT_DIR / "step5b_finalize_v2.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step5b_finalize_v2.txt 和 data/tidy/eval_span.json")


if __name__ == "__main__":
    main()
