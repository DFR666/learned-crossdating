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
from step5_preprocess_qc import bp_index
from step6_masters_queries import hollstein
from step7_classical_v2 import coverage_at

RESULT_DIR = DATA_DIR / "results"
MODEL_DIR = DATA_DIR / "models"
BATCH = 64
MAX_EPOCHS = 30
PATIENCE = 5
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
N_BOOT = 1000
RISKS = (0.01, 0.02, 0.05)
CLASSICAL = ("tBP", "tHO", "GLK", "tBP_rel")
MODELS = ("combo", "learned", "prior")


# ---------- 特征 ----------

def sliding(x, k):
    # x: (B, W)，k: (B, L)，返回 (B, W-L+1)，第 j 列为 sum_t k[:, t] * x[:, t + j]
    return F.conv1d(x.unsqueeze(0), k.unsqueeze(1), groups=x.shape[0]).squeeze(0)


def classical_feats(qb, qh, mb, mh):
    # 与第 7 步 numpy 版本等价的 t 值（BP、Hollstein）和同向率，在 GPU/CPU 上批量计算
    out = []
    for q, m in ((qb, mb), (qh, mh)):
        v = (~torch.isnan(q)).to(m.dtype)
        n = v.sum(1, keepdim=True)
        q0 = torch.nan_to_num(q)
        qc = (q0 - (q0 * v).sum(1, keepdim=True) / n) * v
        s1, s2 = sliding(m, v), sliding(m * m, v)
        num = sliding(m, qc)
        den = torch.sqrt((s2 - s1 * s1 / n).clamp_min(1e-12) * (qc * qc).sum(1, keepdim=True))
        r = (num / den.clamp_min(1e-12)).clamp(-0.999999, 0.999999)
        out.append(r * torch.sqrt(n - 2) / torch.sqrt(1 - r * r))
    t_bp, t_ho = out
    vh = (~torch.isnan(qh)).to(mh.dtype)
    nh = vh.sum(1, keepdim=True)
    glk = 0.5 + sliding(torch.sign(mh), torch.sign(torch.nan_to_num(qh)) * vh) / (2 * nh)
    glk_z = (glk - 0.5) * 2 * torch.sqrt(nh)
    rel = (t_bp - t_bp.mean(1, keepdim=True)) / (t_bp.std(1, keepdim=True) + 1e-6)
    return t_bp, t_ho, glk, glk_z, rel


def zscore(x, valid):
    x0 = torch.nan_to_num(x) * valid
    n = valid.sum(1, keepdim=True).clamp_min(1)
    mean = x0.sum(1, keepdim=True) / n
    var = (((x0 - mean) * valid) ** 2).sum(1, keepdim=True) / n
    return (x0 - mean) / torch.sqrt(var + 1e-8) * valid


# ---------- 模型 ----------

class Encoder(nn.Module):
    def __init__(self, hidden=32, out=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(3, hidden, 5, padding=2), nn.GELU(),
            nn.Conv1d(hidden, hidden, 5, padding=2), nn.GELU(),
            nn.Conv1d(hidden, out, 3, padding=1))

    def forward(self, bp, ho, valid):
        x = torch.stack([zscore(bp, valid), zscore(ho, valid), valid], dim=1)
        return self.net(x) * valid.unsqueeze(1)


class Combo(nn.Module):
    # 对照一：只用经典统计量，学一组线性权重
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor([0.5, 0.5, 0.0, 0.0]))

    def forward(self, qb, qh, mb, mh):
        t_bp, t_ho, _, glk_z, rel = classical_feats(qb, qh, mb, mh)
        return self.w[0] * t_bp + self.w[1] * t_ho + self.w[2] * glk_z + self.w[3] * rel


class Learned(nn.Module):
    # 主模型：查询和参考年表共用编码器，逐位置做特征互相关（相关系数的可学习版本），再加上经典统计量
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.alpha = nn.Parameter(torch.tensor(1.0))
        self.beta = nn.Parameter(torch.tensor([0.5, 0.5, 0.0]))

    def forward(self, qb, qh, mb, mh):
        t_bp, t_ho, _, glk_z, _ = classical_feats(qb, qh, mb, mh)
        vq = ((~torch.isnan(qb)) & (~torch.isnan(qh))).to(mb.dtype)
        n = vq.sum(1, keepdim=True)
        fq = self.enc(qb, qh, vq)
        fm = self.enc(mb, mh, torch.ones_like(mb))
        b, c, w = fm.shape
        length = fq.shape[2]
        # 查询特征按通道去均值；分子因此不含只取决于参考年表的成分，分母用参考窗口内各通道的方差，
        # 整体相当于学习特征上的相关系数，模型无法只凭参考年表本身给某个位置加分
        fq = (fq - (fq * vq.unsqueeze(1)).sum(2, keepdim=True) / n.unsqueeze(1)) * vq.unsqueeze(1)
        num = F.conv1d(fm.reshape(1, b * c, w), fq, groups=b).squeeze(0)
        kern = vq.repeat_interleave(c, dim=0).unsqueeze(1)
        s1 = F.conv1d(fm.reshape(1, b * c, w), kern, groups=b * c).reshape(b, c, -1)
        s2 = F.conv1d((fm * fm).reshape(1, b * c, w), kern, groups=b * c).reshape(b, c, -1)
        var_m = (s2 - s1 * s1 / n.unsqueeze(1)).clamp_min(0).sum(1)
        var_q = (fq * fq).sum((1, 2)).unsqueeze(1)
        corr = num / torch.sqrt(var_m * var_q + 1e-8)
        x = corr * torch.sqrt(n)
        return self.alpha * x + self.beta[0] * t_bp + self.beta[1] * t_ho + self.beta[2] * glk_z


class PriorOnly(nn.Module):
    # 对照二：只看参考窗口、不看查询，用来检查有没有位置捷径
    def __init__(self):
        super().__init__()
        self.enc = Encoder()
        self.head = nn.Linear(16, 1)

    def forward(self, qb, qh, mb, mh):
        fm = self.enc(mb, mh, torch.ones_like(mb))
        b, c, w = fm.shape
        length = qb.shape[1]
        k = torch.full((b * c, 1, length), 1.0 / length, device=fm.device, dtype=fm.dtype)
        pooled = F.conv1d(fm.reshape(1, b * c, w), k, groups=b * c).reshape(b, c, -1)
        return self.head(pooled.transpose(1, 2)).squeeze(-1)


def make_model(kind):
    return {"combo": Combo, "learned": Learned, "prior": PriorOnly}[kind]()


# ---------- 数据 ----------

def load_masters():
    store = {}
    lm = pd.read_parquet(TIDY_DIR / "local_masters.parquet")
    for (split, region, fold, site), g in lm.groupby(["split", "region", "fold", "site"]):
        g = g.sort_values("year")
        store[(split, region, int(fold), site)] = (g["bp"].to_numpy(), g["ho"].to_numpy())
    tm = pd.read_parquet(TIDY_DIR / "train_masters.parquet")
    for (region, fold, site), g in tm.groupby(["region", "fold", "site"]):
        g = g.sort_values("year")
        store[("train", region, int(fold), site)] = (g["bp"].to_numpy(), g["ho"].to_numpy())
    return store


def prepare(queries, lookup):
    items = []
    for row in queries.itertuples(index=False):
        yrs, w = lookup[(row.site, row.series)]
        w = w[(yrs >= row.first_year) & (yrs <= row.end_year) & (w > 0)].astype(float)
        items.append({
            "query_id": int(row.query_id), "split": row.split, "region": row.region,
            "fold": int(row.fold), "site": row.site, "length": int(row.length),
            "first_year": int(row.first_year), "end_year": int(row.end_year),
            "window_start": int(row.window_start),
            "label_ok": bool(getattr(row, "label_ok", 1) == 1),
            "q_bp": bp_index(w).astype(np.float32), "q_ho": hollstein(w).astype(np.float32),
        })
    return items


def batches(items, store, years, window, device, rng=None):
    # 同一批内片段长度相同；训练时打乱顺序
    y0 = years[0]
    by_len = {}
    for it in items:
        by_len.setdefault(it["length"], []).append(it)
    chunks = []
    for group in by_len.values():
        order = rng.permutation(len(group)) if rng is not None else np.arange(len(group))
        for s in range(0, len(group), BATCH):
            chunks.append([group[i] for i in order[s:s + BATCH]])
    if rng is not None:
        chunks = [chunks[i] for i in rng.permutation(len(chunks))]
    for chunk in chunks:
        length = chunk[0]["length"]
        mb = np.empty((len(chunk), window), dtype=np.float32)
        mh = np.empty_like(mb)
        target = np.empty(len(chunk), dtype=np.int64)
        for i, it in enumerate(chunk):
            ws = it["window_start"]
            a = ws - y0
            bp_full, ho_full = store[(it["split"], it["region"], it["fold"], it["site"])]
            mb[i], mh[i] = bp_full[a:a + window], ho_full[a:a + window]
            target[i] = it["end_year"] - (ws + length - 1)
        qb = np.stack([it["q_bp"] for it in chunk])
        qh = np.stack([it["q_ho"] for it in chunk])
        yield ([it["query_id"] for it in chunk],
               torch.from_numpy(qb).to(device), torch.from_numpy(qh).to(device),
               torch.from_numpy(mb).to(device), torch.from_numpy(mh).to(device),
               torch.from_numpy(target).to(device))


# ---------- 训练与预测 ----------

def mean_loss(model, items, store, years, window, device):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for _, qb, qh, mb, mh, tgt in batches(items, store, years, window, device):
            total += F.cross_entropy(model(qb, qh, mb, mh), tgt, reduction="sum").item()
            n += len(tgt)
    return total / max(n, 1)


def train(kind, tr_items, va_items, store, years, window, device, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model(kind).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best, best_state, wait, epochs = float("inf"), None, 0, 0
    for epoch in range(MAX_EPOCHS):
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
            if wait >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best, epochs


def predict(model, items, store, years, window, device):
    model.eval()
    rows = []
    with torch.no_grad():
        for ids, qb, qh, mb, mh, tgt in batches(items, store, years, window, device):
            p = torch.softmax(model(qb, qh, mb, mh), dim=1)
            conf, pred = p.max(dim=1)
            for qid, pr, tg, cf in zip(ids, pred.tolist(), tgt.tolist(), conf.tolist()):
                rows.append((qid, int(pr == tg), cf))
    return rows


# ---------- 检查与统计 ----------

def feature_check(items, store, years, window, device, n_check=300):
    # 自检：批量版经典统计量必须和第 7 步的 numpy 版一致
    rng = np.random.default_rng(SPLIT_SEED)
    pick = [items[i] for i in rng.choice(len(items), size=min(n_check, len(items)), replace=False)]
    worst = {"tBP": 0.0, "tHO": 0.0, "GLK": 0.0}
    for ids, qb, qh, mb, mh, _ in batches(pick, store, years, window, device):
        t_bp, t_ho, glk, _, _ = classical_feats(qb.double(), qh.double(), mb.double(), mh.double())
        for i in range(len(ids)):
            w_bp = mb[i].double().cpu().numpy()
            w_ho = mh[i].double().cpu().numpy()
            # 两种实现使用完全相同的输入
            ref = _numpy_feats(qb[i].double().cpu().numpy(), qh[i].double().cpu().numpy(), w_bp, w_ho)
            worst["tBP"] = max(worst["tBP"], float(np.max(np.abs(ref[0] - t_bp[i].cpu().numpy()))))
            worst["tHO"] = max(worst["tHO"], float(np.max(np.abs(ref[1] - t_ho[i].cpu().numpy()))))
            worst["GLK"] = max(worst["GLK"], float(np.max(np.abs(ref[2] - glk[i].cpu().numpy()))))
    return worst


def _numpy_feats(q_bp, q_ho, m_bp, m_ho):
    from numpy.lib.stride_tricks import sliding_window_view
    from step7_classical_v2 import corr_rows, t_from_r
    length = len(q_bp)
    mb = sliding_window_view(m_bp, length)
    mh = sliding_window_view(m_ho, length)
    vb = ~np.isnan(q_bp)
    vh = ~np.isnan(q_ho)
    t_bp = t_from_r(corr_rows(q_bp[vb], mb[:, vb]), vb.sum())
    t_ho = t_from_r(corr_rows(q_ho[vh], mh[:, vh]), vh.sum())
    prod = np.sign(q_ho[vh]) * np.sign(mh[:, vh])
    glk = ((prod > 0) + 0.5 * (prod == 0)).mean(axis=1)
    return t_bp, t_ho, glk


def boot_diff(a, b, cells, rng):
    # a、b 为同一批查询上两种方法的 (conf, correct)；按网格整体重抽样，返回 C@2% 之差的 95% 区间
    ids = np.unique(cells)
    idx = {c: np.flatnonzero(cells == c) for c in ids}
    diffs = []
    for _ in range(N_BOOT):
        sel = np.concatenate([idx[c] for c in rng.choice(ids, size=len(ids), replace=True)])
        diffs.append(coverage_at(a[0][sel], a[1][sel], 0.02) - coverage_at(b[0][sel], b[1][sel], 0.02))
    return np.percentile(diffs, [2.5, 97.5])


def main():
    ensure_dirs()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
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
    n_train_all = len(train_q)
    train_q = train_q[train_q["label_ok"] == 1]
    store = load_masters()

    lines = [f"设备：{device}；训练查询 {n_train_all} 条，剔除标注不一致后 {len(train_q)} 条"]
    all_items = prepare(queries, lookup)
    worst = feature_check([it for it in all_items if it["split"] == "test"], store, years, window, device)
    lines.append("一、批量版经典统计量与第 7 步 numpy 版的最大差异：" +
                 "，".join(f"{k} {v:.2e}" for k, v in worst.items()))
    if max(worst.values()) > 1e-6:
        raise RuntimeError("批量版经典统计量与 numpy 版不一致：" + str(worst))

    gaps = {key for key, (b, h) in store.items() if np.isnan(b).any() or np.isnan(h).any()}
    lines.append(f"参考年表在评估期内有缺口的：{len(gaps)} 份（用到它们的查询不参与训练和评估）")
    all_items = [it for it in all_items
                 if (it["split"], it["region"], it["fold"], it["site"]) not in gaps]
    items_by = {}
    for it in all_items:
        items_by.setdefault((it["region"], it["fold"], it["split"]), []).append(it)
    tr_items = [it for it in prepare(train_q, lookup)
                if (it["split"], it["region"], it["fold"], it["site"]) not in gaps]
    tr_by = {}
    for it in tr_items:
        tr_by.setdefault((it["region"], it["fold"]), []).append(it)

    pred_rows = []
    lines.append("")
    lines.append("二、训练记录（验证集平均交叉熵越低越好）")
    for region in sorted(queries["region"].unique()):
        for k in range(N_FOLDS):
            tr = tr_by.get((region, k), [])
            va = items_by.get((region, k, "val"), [])
            te = items_by.get((region, k, "test"), [])
            va_fit = [it for it in va if it["label_ok"]]
            for m_i, kind in enumerate(MODELS):
                t0 = time.time()
                seed = SPLIT_SEED * 10 + k * 3 + m_i
                model, best, epochs = train(kind, tr, va_fit, store, years, window, device, seed)
                torch.save(model.state_dict(), MODEL_DIR / f"{kind}_{region}_fold{k}.pt")
                for split, its in (("val", va), ("test", te)):
                    for qid, correct, conf in predict(model, its, store, years, window, device):
                        pred_rows.append((qid, kind, correct, conf))
                lines.append(f"  {region} 第 {k} 折 {kind:7s}：{epochs} 轮，验证损失 {best:.3f}，"
                             f"用时 {time.time() - t0:.0f} 秒")
                print(lines[-1], flush=True)

    learned = pd.DataFrame(pred_rows, columns=["query_id", "method", "correct", "conf"])
    learned = learned.merge(queries, on="query_id")
    classical = pd.read_parquet(RESULT_DIR / "classical_scores_v3.parquet")
    classical = classical[classical["method"].isin(CLASSICAL)]
    classical = classical.merge(queries[["query_id", "label_ok"]], on="query_id", how="left")
    cols = ["query_id", "method", "correct", "conf", "split", "region", "length",
            "n_zero_in_span", "site", "label_ok"]
    res = pd.concat([learned[cols], classical[cols]], ignore_index=True)
    res = res.merge(pd.read_csv(TIDY_DIR / "site_folds.csv", dtype={"site": str})[["site", "cell"]],
                    on="site", how="left")
    res["stratum"] = np.where(res["n_zero_in_span"] > 0, "含缺轮", "不含缺轮")
    res.to_parquet(RESULT_DIR / "learned_scores.parquet", index=False)

    brng = np.random.default_rng(SPLIT_SEED + 2)
    for title, use in (("三、主结果（剔除标注不一致的查询）", res[res["label_ok"] == 1]),
                       ("四、不剔除标注不一致查询时的结果", res)):
        lines.append("")
        lines.append(title)
        lines.append("  C@1/2/5% 为误判率 1%、2%、5% 时能给出年份的比例（%）；最好的经典方法在验证集上按同一分层、"
                     "C@2% 选出；差值为学习模型减最好的经典方法，区间按网格整体重抽样")
        for (region, length), g in use.groupby(["region", "length"]):
            for st in ("全部", "不含缺轮", "含缺轮"):
                gs = g if st == "全部" else g[g["stratum"] == st]
                val, test = gs[gs["split"] == "val"], gs[gs["split"] == "test"]
                if test.empty or val.empty:
                    continue
                best = max(CLASSICAL, key=lambda m: coverage_at(
                    val.loc[val["method"] == m, "conf"].to_numpy(),
                    val.loc[val["method"] == m, "correct"].to_numpy(), 0.02))
                piv_c = test.pivot_table(index="query_id", columns="method", values="conf")
                piv_k = test.pivot_table(index="query_id", columns="method", values="correct")
                need = [best, "combo", "learned"]
                keep = piv_c[need].notna().all(axis=1) & piv_k[need].notna().all(axis=1)
                piv_c, piv_k = piv_c[keep], piv_k[keep]
                cells = test.drop_duplicates("query_id").set_index("query_id").loc[piv_c.index, "cell"].to_numpy()
                cov = {m: [coverage_at(piv_c[m].to_numpy(), piv_k[m].to_numpy(), r) for r in RISKS]
                       for m in need}
                acc = {m: piv_k[m].mean() for m in need}
                lo, hi = boot_diff((piv_c["learned"].to_numpy(), piv_k["learned"].to_numpy()),
                                   (piv_c[best].to_numpy(), piv_k[best].to_numpy()), cells, brng)
                fmt = lambda m: "/".join(f"{100 * c:.1f}" for c in cov[m]) + f"（准确率 {100 * acc[m]:.1f}）"
                lines.append(
                    f"  {region} L={length} {st}（{len(piv_c)} 条）  C@1/2/5%："
                    f"最好的经典 {best} {fmt(best)}；组合 {fmt('combo')}；学习模型 {fmt('learned')}；"
                    f"C@2% 差值 {100 * (cov['learned'][1] - cov[best][1]):+.1f} 个百分点"
                    f"（95% 区间 {100 * lo:+.1f}～{100 * hi:+.1f}）")

    lines.append("")
    lines.append("五、只看参考窗口的对照模型（测试集 top-1 准确率，接近随机才说明没有位置捷径）")
    prior = res[(res["method"] == "prior") & (res["split"] == "test")]
    for (region, length), g in prior.groupby(["region", "length"]):
        lines.append(f"  {region} L={length}：{100 * g['correct'].mean():.2f}%"
                     f"（随机约 {100 / (window - length + 1):.2f}%）")

    text = "\n".join(lines)
    print("\n" + text)
    (REPORT_DIR / "step8b_results.txt").write_text(text, encoding="utf-8")
    print("\n结果已写入 reports/step8b_results.txt")


if __name__ == "__main__":
    main()
