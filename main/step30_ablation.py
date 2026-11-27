import argparse
import json
import os
import time
import warnings

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from config_v4 import DATA_DIR, N_FOLDS, REPORT_DIR, SPLIT_SEED, TIDY_DIR, ensure_dirs
import step10_a_full as s10
from step7_classical_v2 import coverage_at
from step8b_train_eval import Encoder, Learned, classical_feats, load_masters, predict, prepare, zscore

# 实验 6（缩减版）：结构消融（判读规则见项目文档“补充实验 6”）。只作敏感性分析，主模型不变。
# 三个变体的训练数据、学习率、轮数、早停、折与种子都与第 10 步的学习模型相同，只训练西部（SW）区域。
# 在西黄松主项目和花旗松项目中分别运行：python step30_ablation.py（加 --quick 只用第 0 折、一个种子试跑，结果不能用）
RESULT_DIR = DATA_DIR / "results"
N_BOOT = 2000


class DeepEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(3, 32, 5, padding=2), nn.GELU(),
            nn.Conv1d(32, 32, 5, padding=2), nn.GELU(),
            nn.Conv1d(32, 32, 5, padding=2), nn.GELU(),
            nn.Conv1d(32, 16, 3, padding=1))

    def forward(self, bp, ho, valid):
        x = torch.stack([zscore(bp, valid), zscore(ho, valid), valid], dim=1)
        return self.net(x) * valid.unsqueeze(1)


class Wide(Learned):
    def __init__(self):
        super().__init__()
        self.enc = Encoder(hidden=64, out=32)


class Deeper(Learned):
    def __init__(self):
        super().__init__()
        self.enc = DeepEncoder()


class MlpHead(Learned):
    # 先算每个通道各自的相关，再用小 MLP 组合，代替主模型里“各通道相关求和”
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, qb, qh, mb, mh):
        t_bp, t_ho, _, glk_z, _ = classical_feats(qb, qh, mb, mh)
        vq = ((~torch.isnan(qb)) & (~torch.isnan(qh))).to(mb.dtype)
        n = vq.sum(1, keepdim=True)
        fq = self.enc(qb, qh, vq)
        fm = self.enc(mb, mh, torch.ones_like(mb))
        b, c, w = fm.shape
        fq = (fq - (fq * vq.unsqueeze(1)).sum(2, keepdim=True) / n.unsqueeze(1)) * vq.unsqueeze(1)
        num = F.conv1d(fm.reshape(1, b * c, w), fq.reshape(b * c, 1, -1), groups=b * c).reshape(b, c, -1)
        kern = vq.repeat_interleave(c, dim=0).unsqueeze(1)
        s1 = F.conv1d(fm.reshape(1, b * c, w), kern, groups=b * c).reshape(b, c, -1)
        s2 = F.conv1d((fm * fm).reshape(1, b * c, w), kern, groups=b * c).reshape(b, c, -1)
        var_m = (s2 - s1 * s1 / n.unsqueeze(1)).clamp_min(0)
        var_q = (fq * fq).sum(2, keepdim=True)
        r = num / torch.sqrt(var_m * var_q + 1e-8)
        x = self.head(r.transpose(1, 2)).squeeze(-1) * torch.sqrt(n)
        return self.alpha * x + self.beta[0] * t_bp + self.beta[1] * t_ho + self.beta[2] * glk_z


VARIANTS = {"wide": Wide, "deeper": Deeper, "mlp_head": MlpHead}
LABEL = {"wide": "加宽", "deeper": "加深", "mlp_head": "MLP 打分头"}
_original = s10.make_model
s10.make_model = lambda kind: VARIANTS[kind]() if kind in VARIANTS else _original(kind)
for _k in VARIANTS:
    s10.HPARAMS[_k] = dict(s10.HPARAMS["learned"])


def c2(df):
    return coverage_at(df["conf"].to_numpy(float), df["correct"].to_numpy(float), 0.02)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ensure_dirs()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    span = json.loads((TIDY_DIR / "eval_span.json").read_text(encoding="utf-8"))
    years = list(range(span["eval_start"], span["eval_end"] + 1))
    window = len(years)
    data = pd.read_parquet(TIDY_DIR / "bp_final.parquet")
    lookup = {k: (g["year"].to_numpy(), g["width"].to_numpy())
              for k, g in data.sort_values("year").groupby(["site", "series"], sort=False)}
    dt = {"site": str, "series": str}
    queries = pd.read_csv(TIDY_DIR / "queries.csv", dtype=dt)
    queries = queries.merge(pd.read_csv(TIDY_DIR / "label_check.csv"), on="query_id", how="left")
    train_q = pd.read_csv(TIDY_DIR / "train_queries.csv", dtype=dt)
    train_q = train_q[(train_q["label_ok"] == 1) & (train_q["region"] == "SW")]
    store = load_masters()
    items = prepare(queries[queries["region"] == "SW"], lookup)
    tr_all = prepare(train_q, lookup)
    folds = [0] if args.quick else list(range(N_FOLDS))
    seeds = s10.SEEDS[:1] if args.quick else s10.SEEDS
    n_params = {k: sum(p.numel() for p in v().parameters()) for k, v in VARIANTS.items()}
    n_params["learned"] = sum(p.numel() for p in Learned().parameters())
    rows = []
    t_all = time.time()
    for k in folds:
        tr = [it for it in tr_all if it["fold"] == k]
        va = [it for it in items if it["fold"] == k and it["split"] == "val" and it["label_ok"]]
        te = [it for it in items if it["fold"] == k and it["split"] == "test"]
        for s in seeds:
            for kind in VARIANTS:
                t0 = time.time()
                seed = SPLIT_SEED * 100 + k * 10 + s * 4 + 1
                model, best, epochs, capped = s10.train(kind, tr, va, store, years, window, device, seed)
                for qid, correct, conf in predict(model, te, store, years, window, device):
                    rows.append((kind, qid, s, correct, conf))
                print(f"{LABEL[kind]} 第 {k} 折 种子 {s}：{epochs} 轮{'（达到上限）' if capped else ''}，"
                      f"验证损失 {best:.3f}，{time.time() - t0:.0f} 秒", flush=True)
    ab = pd.DataFrame(rows, columns=["kind", "query_id", "seed", "correct", "conf"]).merge(queries, on="query_id")
    if not args.quick:
        ab.to_parquet(RESULT_DIR / "ablation_scores.parquet", index=False)

    path = RESULT_DIR / "a_full_scores_v2.parquet"
    md = pd.read_parquet(path if path.exists() else RESULT_DIR / "a_full_scores.parquet")
    if "split_pred" in md.columns:
        md = md[md["split_pred"] == "test"]
    md = md[md["method"] == "learned"][["query_id", "seed", "correct", "conf"]]
    cols = ["query_id", "method", "correct", "conf"]
    cl = pd.concat([pd.read_parquet(RESULT_DIR / "classical_scores_v3.parquet")[cols],
                    pd.read_parquet(RESULT_DIR / "extra_baselines.parquet")[cols]], ignore_index=True)
    main_t = pd.read_csv(RESULT_DIR / "tables" / "main_results.csv", encoding="utf-8-sig")
    cells = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype={"site": str})[["site", "cell"]]
    rng = np.random.default_rng(SPLIT_SEED + 30)
    lines = ["实验 6（缩减版）：结构消融" + ("（快速试跑，结果不能用）" if args.quick else ""),
             "参数个数：" + "，".join(f"{LABEL.get(k, '主模型')} {v:,}" for k, v in n_params.items()),
             "不含缺轮的测试查询（剔除标注不一致）；C@2% 为三个种子的平均；差值为变体减主模型，区间按网格整体重抽样", ""]
    test = queries[(queries["split"] == "test") & (queries["label_ok"] == 1) & (queries["region"] == "SW") &
                   (queries["n_zero_in_span"] == 0) & queries["fold"].isin(folds)]
    for length, gq in test.groupby("length"):
        best = main_t[(main_t["region"] == "SW") & (main_t["length"] == length) & (main_t["stratum"] == "不含缺轮")]["best_classical"].iloc[0]
        ids = sorted(set(gq["query_id"]) & set(cl.loc[cl["method"] == best, "query_id"]))
        base = cl[cl["method"] == best].set_index("query_id").loc[ids]
        main_s = {s: md[md["seed"] == s].set_index("query_id").reindex(ids) for s in seeds}
        cell_of = gq.set_index("query_id").loc[ids, "site"].map(dict(cells.itertuples(index=False))).to_numpy()
        uniq = np.unique(cell_of)
        pos = {u: np.flatnonzero(cell_of == u) for u in uniq}
        m_c2 = np.mean([c2(main_s[s]) for s in seeds])
        parts = [f"主模型 {100 * m_c2:.1f}"]
        for kind in VARIANTS:
            vs = {s: ab[(ab["kind"] == kind) & (ab["seed"] == s)].set_index("query_id").reindex(ids) for s in seeds}
            v_c2 = np.mean([c2(vs[s]) for s in seeds])
            boot = []
            for _ in range(0 if args.quick else N_BOOT):
                sel = np.concatenate([pos[u] for u in rng.choice(uniq, size=len(uniq), replace=True)])
                boot.append(np.mean([c2(vs[s].iloc[sel]) for s in seeds]) - np.mean([c2(main_s[s].iloc[sel]) for s in seeds]))
            lo, hi = np.percentile(boot, [2.5, 97.5]) if boot else (np.nan, np.nan)
            parts.append(f"{LABEL[kind]} {100 * v_c2:.1f}（差 {100 * (v_c2 - m_c2):+.1f}，{100 * lo:+.1f}～{100 * hi:+.1f}）")
        lines.append(f"  L={length}（{len(ids)} 条，经典 {best} {100 * c2(base):.1f}）：" + "；".join(parts))
    lines.append(f"\n用时 {(time.time() - t_all) / 60:.1f} 分钟")
    text = "\n".join(lines)
    if not args.quick:
        (REPORT_DIR / "step30_ablation.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
