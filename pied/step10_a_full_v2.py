import copy
import json
import os
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from config_v4 import DATA_DIR, N_FOLDS, REPORT_DIR, SPLIT_SEED, TIDY_DIR, ensure_dirs
from step7_classical_v2 import coverage_at
from step8b_train_eval import (CLASSICAL, Combo, Encoder, Learned, PriorOnly, batches,
                               classical_feats, feature_check, load_masters, mean_loss,
                               predict, prepare)

RESULT_DIR = DATA_DIR / "results"
MODEL_DIR = DATA_DIR / "models"
SEEDS = (0, 1, 2)
# 经典方法的候选：原来四种加上第 7b 步的两个基线，按验证集 C@2% 选出比较对象
POOL = CLASSICAL + ("vote", "CDI~")
# 只看参考窗口的对照模型：top-1 准确率不超过随机水平的 2 倍视为处于随机水平
PRIOR_LIMIT = 2.0
N_BOOT = 1000
RISKS = (0.01, 0.02, 0.05)
# 组合模型只有 4 个参数，用更大的学习率和更多轮数保证收敛
HPARAMS = {
    "combo": {"lr": 0.05, "epochs": 100, "patience": 10},
    "learned": {"lr": 1e-3, "epochs": 30, "patience": 5},
    "deep": {"lr": 1e-3, "epochs": 30, "patience": 5},
    "prior": {"lr": 1e-3, "epochs": 30, "patience": 5},
}
MODELS = ("combo", "learned", "deep", "prior")


class DeepOnly(nn.Module):
    # 消融：只用学习特征上的相关，不给经典统计量
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.alpha = nn.Parameter(torch.tensor(1.0))

    def forward(self, qb, qh, mb, mh):
        vq = ((~torch.isnan(qb)) & (~torch.isnan(qh))).to(mb.dtype)
        n = vq.sum(1, keepdim=True)
        fq = self.enc(qb, qh, vq)
        fm = self.enc(mb, mh, torch.ones_like(mb))
        b, c, w = fm.shape
        fq = (fq - (fq * vq.unsqueeze(1)).sum(2, keepdim=True) / n.unsqueeze(1)) * vq.unsqueeze(1)
        num = F.conv1d(fm.reshape(1, b * c, w), fq, groups=b).squeeze(0)
        kern = vq.repeat_interleave(c, dim=0).unsqueeze(1)
        s1 = F.conv1d(fm.reshape(1, b * c, w), kern, groups=b * c).reshape(b, c, -1)
        s2 = F.conv1d((fm * fm).reshape(1, b * c, w), kern, groups=b * c).reshape(b, c, -1)
        var_m = (s2 - s1 * s1 / n.unsqueeze(1)).clamp_min(0).sum(1)
        var_q = (fq * fq).sum((1, 2)).unsqueeze(1)
        return self.alpha * num / torch.sqrt(var_m * var_q + 1e-8) * torch.sqrt(n)


def make_model(kind):
    return {"combo": Combo, "learned": Learned, "deep": DeepOnly, "prior": PriorOnly}[kind]()


def train(kind, tr_items, va_items, store, years, window, device, seed):
    hp = HPARAMS[kind]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model(kind).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=1e-4)
    best, best_state, wait, epochs = float("inf"), None, 0, 0
    for epoch in range(hp["epochs"]):
        model.train()
        for _, qb, qh, mb, mh, tgt in batches(tr_items, store, years, window, device, rng):
            loss = F.cross_entropy(model(qb, qh, mb, mh), tgt)
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = mean_loss(model, va_items, store, years, window, device)
        epochs = epoch + 1
        if val < best - 1e-4:
            best, best_state, wait = val, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= hp["patience"]:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best, epochs, epochs >= hp["epochs"]


def c2(df):
    return coverage_at(df["conf"].to_numpy(), df["correct"].to_numpy(), 0.02)


def main():
    ensure_dirs()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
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
    train_q = train_q[train_q["label_ok"] == 1]
    store = load_masters()

    all_items = prepare(queries, lookup)
    worst = feature_check([it for it in all_items if it["split"] == "test"], store, years, window, device)
    lines = [f"设备：{device}；种子 {len(SEEDS)} 个；"
             "批量版经典统计量与 numpy 版的最大差异：" + "，".join(f"{k} {v:.1e}" for k, v in worst.items())]
    if max(worst.values()) > 1e-6:
        raise RuntimeError("批量版经典统计量与 numpy 版不一致")

    items_by = {}
    for it in all_items:
        items_by.setdefault((it["region"], it["fold"], it["split"]), []).append(it)
    tr_by = {}
    for it in prepare(train_q, lookup):
        tr_by.setdefault((it["region"], it["fold"]), []).append(it)

    rows, capped = [], []
    for region in sorted(queries["region"].unique()):
        for k in range(N_FOLDS):
            tr = tr_by.get((region, k), [])
            va = items_by.get((region, k, "val"), [])
            te = items_by.get((region, k, "test"), [])
            va_fit = [it for it in va if it["label_ok"]]
            for s in SEEDS:
                for m_i, kind in enumerate(MODELS):
                    t0 = time.time()
                    seed = SPLIT_SEED * 100 + k * 10 + s * 4 + m_i
                    model, best, epochs, hit_cap = train(kind, tr, va_fit, store, years, window, device, seed)
                    if hit_cap:
                        capped.append(f"{region} 第 {k} 折 种子 {s} {kind}")
                    torch.save(model.state_dict(), MODEL_DIR / f"{kind}_{region}_fold{k}_seed{s}.pt")
                    for split_name, part in (("test", te), ("val", va)):
                        for qid, correct, conf in predict(model, part, store, years, window, device):
                            rows.append((qid, kind, s, split_name, correct, conf))
                    print(f"{region} 第 {k} 折 种子 {s} {kind:7s}：{epochs} 轮，验证损失 {best:.3f}，"
                          f"{time.time() - t0:.0f} 秒", flush=True)

    learned = pd.DataFrame(rows, columns=["query_id", "method", "seed", "split_pred", "correct", "conf"])
    learned = learned.merge(queries, on="query_id")
    learned.to_parquet(RESULT_DIR / "a_full_scores_v2.parquet", index=False)
    learned = learned[learned["split_pred"] == "test"]
    cols = ["query_id", "method", "correct", "conf"]
    classical = pd.concat([pd.read_parquet(RESULT_DIR / "classical_scores_v3.parquet")[cols],
                           pd.read_parquet(RESULT_DIR / "extra_baselines.parquet")[cols]], ignore_index=True)
    classical = classical[classical["method"].isin(POOL)].merge(queries, on="query_id", how="left")
    cells = pd.read_csv(TIDY_DIR / "site_folds.csv", dtype={"site": str})[["site", "cell"]]

    lines.append(f"训练轮数达到上限的模型：{len(capped)} 个" + ("（" + "；".join(capped) + "）" if capped else ""))
    lines.append("")
    lines.append("主结果（剔除标注不一致的查询；最好的经典方法在六种方法中按验证集 C@2% 选出；"
                 "C@2% 为三个种子的均值 ± 标准差；差值区间按网格整体重抽样、对三个种子取平均；15 次运行指 5 折 × 3 种子）")
    brng = np.random.default_rng(SPLIT_SEED + 3)
    judged = {}
    for region in sorted(queries["region"].unique()):
        for length in sorted(queries["length"].unique()):
            for st in ("全部", "不含缺轮", "含缺轮"):
                def pick(df):
                    df = df[(df["region"] == region) & (df["length"] == length) & (df["label_ok"] == 1)]
                    if st == "不含缺轮":
                        df = df[df["n_zero_in_span"] == 0]
                    elif st == "含缺轮":
                        df = df[df["n_zero_in_span"] > 0]
                    return df
                cl, le = pick(classical), pick(learned)
                val, test = cl[cl["split"] == "val"], cl[cl["split"] == "test"]
                if test.empty or val.empty:
                    continue
                best = max(POOL, key=lambda m: c2(val[val["method"] == m]))
                # 只比较三个种子的学习模型都有预测的查询
                have = None
                for s in SEEDS:
                    q = set(le[(le["method"] == "learned") & (le["seed"] == s)]["query_id"])
                    have = q if have is None else have & q
                base = test[(test["method"] == best) & test["query_id"].isin(have)].set_index("query_id")
                if base.empty:
                    continue
                le = le[le["query_id"].isin(base.index)]
                cov = {m: [c2(le[(le["method"] == m) & (le["seed"] == s)]) for s in SEEDS]
                       for m in ("learned", "deep", "combo")}
                base_c2 = c2(base.reset_index())

                # 网格重抽样：每次重抽后，三个种子分别算差值再取平均
                ids = base.index.to_numpy()
                cell_of = base.merge(cells, left_on="site", right_on="site", how="left")["cell"].to_numpy()
                uniq = np.unique(cell_of)
                pos = {c: np.flatnonzero(cell_of == c) for c in uniq}
                per_seed = {s: le[(le["method"] == "learned") & (le["seed"] == s)].set_index("query_id").loc[ids]
                            for s in SEEDS}
                bconf, bcorr = base["conf"].to_numpy(), base["correct"].to_numpy()
                diffs = []
                for _ in range(N_BOOT):
                    sel = np.concatenate([pos[c] for c in brng.choice(uniq, size=len(uniq), replace=True)])
                    b = coverage_at(bconf[sel], bcorr[sel], 0.02)
                    diffs.append(np.mean([coverage_at(per_seed[s]["conf"].to_numpy()[sel],
                                                      per_seed[s]["correct"].to_numpy()[sel], 0.02) - b
                                          for s in SEEDS]))
                lo, hi = np.percentile(diffs, [2.5, 97.5])

                # 15 次运行（5 折 × 3 种子）中学习模型 C@2% 高于最好经典方法的次数
                folds = queries.set_index("query_id").loc[ids, "fold"].to_numpy()
                wins = 0
                for kf in range(N_FOLDS):
                    mk = folds == kf
                    if not mk.any():
                        continue
                    b = coverage_at(bconf[mk], bcorr[mk], 0.02)
                    for s in SEEDS:
                        ls = per_seed[s]
                        wins += int(coverage_at(ls["conf"].to_numpy()[mk], ls["correct"].to_numpy()[mk], 0.02) > b)

                judged[(region, length, st)] = (np.mean(cov["learned"]) - base_c2, lo, hi, wins)
                fmt = lambda v: f"{100 * np.mean(v):.1f}±{100 * np.std(v):.1f}"
                lines.append(
                    f"  {region} L={length} {st}（{len(ids)} 条）：最好的经典 {best} {100 * base_c2:.1f}；"
                    f"组合 {fmt(cov['combo'])}；只用深度特征 {fmt(cov['deep'])}；学习模型 {fmt(cov['learned'])}；"
                    f"学习模型减最好经典 {100 * (np.mean(cov['learned']) - base_c2):+.1f}"
                    f"（95% 区间 {100 * lo:+.1f}～{100 * hi:+.1f}），15 次运行中占优 {wins} 次")

    lines.append("")
    lines.append("只看参考窗口的对照模型（测试集 top-1 准确率，三个种子平均）")
    prior = learned[learned["method"] == "prior"]
    prior_ok = True
    for (region, length), g in prior.groupby(["region", "length"]):
        chance = 1 / (window - length + 1)
        acc = g["correct"].mean()
        prior_ok &= acc <= PRIOR_LIMIT * chance
        lines.append(f"  {region} L={length}：{100 * acc:.2f}%（随机约 {100 * chance:.2f}%）")

    # 预设的通过标准：不含缺轮的 L=50、L=80，学习模型减最好经典的区间下限大于 0，且 15 次中至少 12 次占优；对照模型处于随机水平
    lines.append("")
    lines.append(f"预设通过标准的判定（对照模型的随机水平按不超过理论值的 {PRIOR_LIMIT:g} 倍判定）")
    passed = prior_ok
    for (region, length, st), (diff, lo, hi, wins) in sorted(judged.items()):
        if st != "不含缺轮" or length not in (50, 80):
            continue
        ok = lo > 0 and wins >= 12
        passed &= ok
        lines.append(f"  {region} L={length} 不含缺轮：差值 {100 * diff:+.1f}（区间下限 {100 * lo:+.1f}），"
                     f"占优 {wins}/15 → {'达标' if ok else '未达标'}")
    lines.append(f"  只看参考窗口的对照模型：{'处于随机水平' if prior_ok else '高于随机水平'}")
    lines.append(f"  结论：{'通过' if passed else '未通过'}")

    text = "\n".join(lines)
    print("\n" + text)
    (REPORT_DIR / "step10_a_full_v2.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step10_a_full_v2.txt，模型权重存在 data/models/")


if __name__ == "__main__":
    main()
