"""1462 自信の値が低い欄を人に回す線を上げ下げすると、人が見る欄の数と、人に回らずに残る誤りの数は、どう引きかわるのか？（架空のデータ）

作成者が置いた架空の紙の伝票（1461 と同じ形：1枚20欄・120文字、欄の値はすべて架空の品番と数字）。
紙 s の1文字を読み違える確率 p_s は、平均1%・そろい方20の 0〜1 の山の形の分布から引く。欄は、その欄の文字を1つでも読み違えたら「誤りの欄」。
読み取りの仕組みは欄ごとに「自信の値」（0〜1）を出す。自信の値は z を 0〜1 に縮めた値 1÷(1＋exp(−z)) で、z は次のように引く。
  正しい欄：平均 MU_C（3.0）−0.3×（紙の読みにくさの標準化した値）、散らばり1
  誤りの欄（ふつう）：平均 MU_C − SEP（基本2.5）、散らばり1
  誤りの欄（自信のある誤り。似た形の字の取り違えなど）：正しい欄と同じ平均 MU_C、散らばり1。誤りの欄のうち C（基本20%）
線より自信の値が低い欄を人に回す。人は誤りの欄の97%を直し、正しい欄の0.2%を誤って書きかえると置く。
基本は2,000枚（4万欄）×10回。数は1万欄あたり。
確かめ：SEP（1.5・2.5・3.5）×C（0・20・40%）の9通り（各2,000枚×5回）。残る誤りを1万欄あたり100・50以下にするのに人に回す欄の割合。
"""
import json
import math
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN

SEED = 1462
SRC = "架空の紙の伝票の読み取り（作成者が置いた読み違えの確率と自信の値の分布からの乱数、seed 1462）"
FIELDS = [("日付", 8)]
for i in range(1, 5):
    FIELDS += [(f"品番{i}", 8), (f"数量{i}", 3), (f"単価{i}", 6), (f"金額{i}", 7)]
FIELDS += [("小計", 7), ("合計", 7), ("枚数", 2)]
LENS = np.array([L for _, L in FIELDS])
NF = len(FIELDS)
N_SLIPS, REPS = 2000, 10
M, KAPPA = 0.01, 20.0
MU_C, GAMMA = 3.0, 0.3
SEP_BASE, C_BASE = 2.5, 0.2
HUMAN_FIX, HUMAN_SPOIL = 0.97, 0.002
THRESH = [0.5, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99]
SEPS, CS = [1.5, 2.5, 3.5], [0.0, 0.2, 0.4]
FINE = np.linspace(0.0, 1.0, 1001)  # 人に回す欄の割合を細かく動かす（自信の値の分位で線を引く）
PER = 10000


def r(x, d=4):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return round(float(x), d) + 0.0


def simulate(rng, n_slips, sep, c):
    p = rng.beta(M * KAPPA, (1 - M) * KAPPA, n_slips)
    lp = np.log(p)
    h = (lp - lp.mean()) / lp.std()
    err_chars = rng.binomial(LENS[None, :], p[:, None])
    is_err = (err_chars > 0).ravel()
    hh = np.repeat(h, NF)
    confident = is_err & (rng.random(is_err.size) < c)
    mu = np.where(~is_err, MU_C - GAMMA * hh, np.where(confident, MU_C, MU_C - sep))
    z = rng.normal(mu, 1.0)
    conf = 1 / (1 + np.exp(-z))
    fix_draw = rng.random(is_err.size)
    spoil_draw = rng.random(is_err.size)
    return {"slip": np.repeat(np.arange(n_slips), NF), "field": np.tile(np.arange(NF), n_slips),
            "err_chars": err_chars.ravel(), "is_err": is_err, "confident": confident, "conf": conf,
            "human_fixes": fix_draw < HUMAN_FIX, "human_spoils": spoil_draw < HUMAN_SPOIL}


def outcome(d, routed):
    e, n = d["is_err"], d["is_err"].size
    auto_err = e & ~routed
    auto_err_conf = auto_err & d["confident"]
    human_miss = e & routed & ~d["human_fixes"]
    human_spoil = ~e & routed & d["human_spoils"]
    k = PER / n
    return {
        "routed_share": routed.mean(),
        "errors_before": e.sum() * k,
        "left_auto_unconfident": (auto_err.sum() - auto_err_conf.sum()) * k,
        "left_auto_confident": auto_err_conf.sum() * k,
        "left_human_missed": human_miss.sum() * k,
        "added_by_human": human_spoil.sum() * k,
        "left_total": (auto_err.sum() + human_miss.sum() + human_spoil.sum()) * k,
    }


def min_routed_for(d, target):
    """人に回す割合を細かく動かし、残る誤りが target 以下になる最小の割合（届かなければ None）"""
    order = np.argsort(d["conf"], kind="stable")
    e = d["is_err"][order]
    fx = d["human_fixes"][order]
    sp = d["human_spoils"][order]
    n = e.size
    k = PER / n
    # 先頭 j 欄を人に回したときの残り：回さなかった誤り＋人の見逃し＋人の書きかえ
    auto_left = e.sum() - np.concatenate([[0], np.cumsum(e)])
    miss = np.concatenate([[0], np.cumsum(e & ~fx)])
    spoil = np.concatenate([[0], np.cumsum(~e & sp)])
    left = (auto_left + miss + spoil) * k
    js = (FINE * n).astype(int)
    ok = np.where(left[js] <= target)[0]
    min_left = left.min()
    return (FINE[ok[0]] if len(ok) else None), min_left, left[js]


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    res = {"seed": SEED, "n_slips": N_SLIPS, "fields_per_slip": NF, "reps": REPS, "per_fields": PER,
           "char_error_mean": M, "kappa": KAPPA, "mu_correct": MU_C, "gamma_hard_paper": GAMMA,
           "sep_base": SEP_BASE, "confident_error_share_base": C_BASE,
           "human_fix": HUMAN_FIX, "human_spoil": HUMAN_SPOIL}

    # 基本：線ごと（10回の平均）。比べとして自信のある誤りなし（C=0）
    tables = {}
    curves = {}
    one = None
    for lab, c in [("base", C_BASE), ("no_confident_errors", 0.0)]:
        rows = []
        curve = []
        for rep in range(REPS):
            d = simulate(rng, N_SLIPS, SEP_BASE, c)
            if rep == 0 and lab == "base":
                one = d
            for t in THRESH:
                rows.append({"threshold": t, "rep": rep, **outcome(d, d["conf"] < t)})
            curve.append(min_routed_for(d, 0)[2])
        df = pd.DataFrame(rows).groupby("threshold").mean().drop(columns="rep").reset_index()
        tables[lab] = df
        curves[lab] = np.mean(curve, axis=0)
    t = tables["base"].copy()
    t["caught_per_100_routed_step"] = np.nan
    prev = None
    for i, row in t.iterrows():
        if prev is not None:
            dr = (row.routed_share - prev.routed_share) * PER
            dl = prev.left_total - row.left_total
            t.loc[i, "caught_per_100_routed_step"] = dl / dr * 100 if dr > 0 else np.nan
        prev = row
    out = t.copy()
    out.insert(1, "routed_per_10000", out.routed_share * PER)
    PERCOLS = ["routed_per_10000", "errors_before", "left_auto_unconfident", "left_auto_confident",
               "left_human_missed", "added_by_human", "left_total", "caught_per_100_routed_step"]
    out = out.round(4)
    out[PERCOLS] = out[PERCOLS].round(2)
    out.to_csv(RES / "by_threshold.csv", index=False)
    t0c = tables["no_confident_errors"].round(4)
    t0c[[c for c in PERCOLS if c in t0c.columns]] = t0c[[c for c in PERCOLS if c in t0c.columns]].round(2)
    t0c.to_csv(RES / "by_threshold_no_confident_errors.csv", index=False)
    t = out
    res["by_threshold"] = [{k: r(v) for k, v in row.items()} for row in out.to_dict("records")]
    res["by_threshold_no_confident_errors"] = [{k: r(v) for k, v in row.items()} for row in t0c.to_dict("records")]
    res["errors_before_per_10000"] = r(t.errors_before.mean(), 2)
    res["confident_errors_before_per_10000"] = r((t.errors_before * C_BASE).mean(), 2)

    # 確かめ：9通り
    grid = []
    for sep in SEPS:
        for c in CS:
            need100, need50, left20, minleft, before = [], [], [], [], []
            for _ in range(5):
                d = simulate(rng, N_SLIPS, sep, c)
                a, ml, lefts = min_routed_for(d, 100)
                b, _, _ = min_routed_for(d, 50)
                need100.append(np.nan if a is None else a)
                need50.append(np.nan if b is None else b)
                left20.append(lefts[200])
                minleft.append(ml)
                before.append(d["is_err"].mean() * PER)
            def m_or_none(v):
                v = np.array(v, float)
                return None if np.isnan(v).any() else r(v.mean())
            grid.append({"sep": sep, "confident_error_share": c, "errors_before": r(np.mean(before), 2),
                         "routed_share_for_left_le_100": m_or_none(need100),
                         "routed_share_for_left_le_50": m_or_none(need50),
                         "left_total_at_routed_20pct": r(np.mean(left20), 2),
                         "min_left_total_any_line": r(np.mean(minleft), 2)})
    g = pd.DataFrame(grid)
    g.to_csv(RES / "grid9.csv", index=False)
    res["grid9"] = grid

    # data：基本の1回目の4万欄
    d = one
    pd.DataFrame({"slip_id": d["slip"] + 1, "field": [FIELDS[i][0] for i in d["field"]], "length": LENS[d["field"]],
                  "n_error_chars": d["err_chars"], "is_error": d["is_err"].astype(int),
                  "confident_error": d["confident"].astype(int), "confidence": np.round(d["conf"], 4)}
                 ).to_csv(DATA / "fields_one_run.csv", index=False)

    # 図1：引きかえの曲線
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    ax.plot(FINE * 100, curves["no_confident_errors"], color=LIGHT, lw=2, label="自信のある誤りなし（比べ）")
    ax.plot(FINE * 100, curves["base"], color=BLUE, lw=2, label="誤りの欄の20%が自信のある誤り（基本）")
    for _, row in t.iterrows():
        if row.threshold in (0.5, 0.8, 0.9, 0.95, 0.98):
            ax.plot(row.routed_share * 100, row.left_total, "o", color=INK, ms=4)
            ax.annotate(f"線{row.threshold:g}", (row.routed_share * 100, row.left_total), xytext=(5, 6),
                        textcoords="offset points", fontsize=8)
    ax.set_xlim(0, 100); ax.set_ylim(0, 560)
    ax.set_xlabel("人に回す欄の割合（%）")
    ax.set_ylabel("残る誤り（1万欄あたり）")
    ax.set_title("自信のある誤りがあると、線を上げても残る誤りが減りにくかった")
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    save(fig, "a1462_tradeoff.png", "出典：" + SRC + "。2,000枚（4万欄）×10回の平均。点は自信の値の線")

    # 図2：残る誤りの中身
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    sel = t[t.threshold.isin([0.5, 0.8, 0.9, 0.95, 0.98, 0.99])]
    xs = np.arange(len(sel))
    parts = [("left_auto_unconfident", "人に回らなかった誤り（ふつう）", LIGHT),
             ("left_auto_confident", "人に回らなかった誤り（自信のある誤り）", BLUE),
             ("left_human_missed", "人が見逃した誤り", ORANGE),
             ("added_by_human", "人が書きかえた正しい欄", GRAY)]
    bottom = np.zeros(len(sel))
    for col, lab, cc in parts:
        ax.bar(xs, sel[col], 0.6, bottom=bottom, color=cc, label=lab)
        bottom += sel[col].values
    for x, v, lt, rs in zip(xs, bottom, sel.left_total, sel.routed_share):
        ax.text(x, v + 4, f"{lt:.2f}\n（人に{rs*100:.2f}%）", ha="center", fontsize=7.5)
    ax.set_xticks(xs); ax.set_xticklabels([f"線{v:g}" for v in sel.threshold])
    ax.set_ylim(0, 450)
    ax.set_ylabel("残る誤り（1万欄あたり）")
    ax.set_title("線を上げるほど、残る誤りは自信のある誤りと人の誤りが中心になった")
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    save(fig, "a1462_left_parts.png", "出典：" + SRC + "。2,000枚（4万欄）×10回の平均")

    # 図3：9通り
    fig, ax = plt.subplots(figsize=(7.6, 4.3))
    w = 0.26
    for i, c in enumerate(CS):
        sub = g[g.confident_error_share == c]
        xs = np.arange(3) + (i - 1) * w
        vals = [np.nan if v is None else v for v in sub.routed_share_for_left_le_100]
        ax.bar(xs, np.nan_to_num(np.array(vals, float), nan=0), w, color=[LIGHT, BLUE, INK][i],
               label=f"自信のある誤り {c*100:.0f}%")
        for xx, v in zip(xs, vals):
            ax.text(xx, (0 if np.isnan(v) else v) + 0.015, "届かない" if np.isnan(v) else f"{v*100:.2f}",
                    ha="center", fontsize=7.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{s:g}" + ("（基本）" if s == SEP_BASE else "") for s in SEPS])
    ax.set_xlabel("自信の値の分かれ方（正しい欄とふつうの誤りの欄の z の平均の差）")
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v*100:.0f}%"))
    ax.set_ylabel("人に回す欄の割合")
    ax.set_title("残る誤りを1万欄あたり100以下にするのに要る、人に回す欄の割合")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    save(fig, "a1462_grid.png", "出典：" + SRC + "。各2,000枚×5回の平均。数字は%", y=-0.07)

    with open(RES / "a1462_main.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(out.round(3).to_string())
    print(t0c.round(3).to_string())
    print(g.to_string())
    print("sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
