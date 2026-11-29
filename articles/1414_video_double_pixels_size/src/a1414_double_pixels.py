"""1414 縦横の画素を2倍にすると、画質を一定にした圧縮で大きさは4倍になるのか、場面の細かさによって何倍になるのか？（架空のデータ）

作成者が置いた架空の動画の場面（1秒24コマ、0.5秒＝12コマ）を、同じ大きな絵から2つの画素の数で写す：
  少ない画素：64×48画素（絵の4×4画素の平均で1画素）
  2倍の画素：128×96画素（絵の2×2画素の平均で1画素。縦横2倍、画素の数4倍）
どちらも作成者が書いた簡単な圧縮の模型（a1414_codec.py）で、同じ刻み Q（画質を一定）で縮め、
2倍の画素の大きさ÷少ない画素の大きさを数える。場面の細かさ（細かい模様の振れ幅）・動きの量・粒・刻みを変える。
似た所を探す広さは、画面の同じ広さになるように、少ない画素で上下左右4画素、2倍の画素で8画素とした。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from a1414_codec import render_segment, add_grain, encode_const

SEED = 1414
SRC = "架空の動画と作成者が書いた簡単な圧縮の模型（作成者が式と乱数で作成、seed 1414）"
H, W = 48, 64           # 少ない画素
N_FR = 12               # 1秒24コマで0.5秒
GOP = 12                # はじめの1コマが全体を持つコマ
R_LO, R_HI = 4, 8
Q_BASE = 6.0
GRAIN = (1.0, 1.0)      # 粒の標準偏差（少ない画素、2倍の画素）
DETAIL = {"なめらか": 0.0, "ふつう": 8.0, "細かい": 20.0}
MOTION = {"止まった": (0.0, 0.0), "ゆっくり": (0.5, 0.4), "速い": (2.0, 1.5)}  # 少ない画素で1コマあたりの画素
N_SCENE = 3
GRID_Q = [3.0, 12.0]
GRID_GRAIN = {"粒なし": (0.0, 0.0), "粒2": (2.0, 2.0), "2倍の画素だけ粒2": (1.0, 2.0)}


def r(x, d=3):
    return round(float(x), d)


def one(rng, detail, motion, q, grain, r_hi=R_HI):
    pan, ob = motion
    d = render_segment(rng, N_FR, H, W, pan, ob, detail, sup=4, out_sups=[2, 4])
    lo = add_grain(rng, d[4], grain[0])
    hi = add_grain(rng, d[2], grain[1])
    bl, el, _ = encode_const(lo, GOP, R_LO, q)
    bh, eh, _ = encode_const(hi, GOP, r_hi, q)
    return {"lo_bits": float(bl.sum()), "hi_bits": float(bh.sum()),
            "lo_full_bits": float(bl[0]), "hi_full_bits": float(bh[0]),
            "lo_diff_bits": float(bl[1:].sum()), "hi_diff_bits": float(bh[1:].sum()),
            "lo_err": float(el.mean()), "hi_err": float(eh.mean())}


def add_ratios(df):
    df["ratio"] = (df.hi_bits / df.lo_bits).round(3)
    df["ratio_full"] = (df.hi_full_bits / df.lo_full_bits).round(3)
    df["ratio_diff"] = (df.hi_diff_bits / df.lo_diff_bits).round(3)
    return df


def main():
    t0 = time.time()
    out = {"setting": {"low": f"{W}x{H}", "high": f"{2 * W}x{2 * H}", "frames": N_FR, "q": Q_BASE,
                       "grain_sd": GRAIN, "search_low": R_LO, "search_high": R_HI,
                       "detail": DETAIL, "motion_pan_obj_low_pixels": MOTION, "scenes_each": N_SCENE}}

    # ---------- 基本：細かさ3 × 動き3 × 場面3 ----------
    rows = []
    for dk, dv in DETAIL.items():
        for mk, mv in MOTION.items():
            for s in range(N_SCENE):
                rng = np.random.default_rng([SEED, list(DETAIL).index(dk), list(MOTION).index(mk), s])
                rows.append({"detail": dk, "motion": mk, "scene": s + 1, **one(rng, dv, mv, Q_BASE, GRAIN)})
    base = add_ratios(pd.DataFrame(rows))
    base.round(3).to_csv(DATA / "scenes_base.csv", index=False)
    agg = base.groupby(["detail", "motion"], sort=False).agg(
        lo_kbits=("lo_bits", "mean"), hi_kbits=("hi_bits", "mean"),
        ratio=("ratio", "mean"), ratio_min=("ratio", "min"), ratio_max=("ratio", "max"),
        ratio_full=("ratio_full", "mean"), ratio_diff=("ratio_diff", "mean"),
        lo_err=("lo_err", "mean"), hi_err=("hi_err", "mean")).reset_index()
    agg["lo_kbits"] /= 1000
    agg["hi_kbits"] /= 1000
    agg = agg.round(3)
    agg.to_csv(RES / "by_detail_motion.csv", index=False)
    out["base"] = {
        "ratio_mean_all": r(base.ratio.mean()), "ratio_min": r(base.ratio.min()), "ratio_max": r(base.ratio.max()),
        "n_scenes": int(len(base)), "n_ratio_ge_4": int((base.ratio >= 4).sum()),
        "ratio_full_min": r(base.ratio_full.min()), "ratio_full_max": r(base.ratio_full.max()),
        "ratio_diff_min": r(base.ratio_diff.min()), "ratio_diff_max": r(base.ratio_diff.max()),
        "err_lo_mean": r(base.lo_err.mean()), "err_hi_mean": r(base.hi_err.mean()),
        "n_hi_err_lower": int((base.hi_err < base.lo_err).sum()),
        "by_detail": {dk: r(base[base.detail == dk].ratio.mean()) for dk in DETAIL},
        "by_motion": {mk: r(base[base.motion == mk].ratio.mean()) for mk in MOTION},
        "by_detail_full": {dk: r(base[base.detail == dk].ratio_full.mean()) for dk in DETAIL},
        "by_detail_diff": {dk: r(base[base.detail == dk].ratio_diff.mean()) for dk in DETAIL},
        "by_motion_diff": {mk: r(base[base.motion == mk].ratio_diff.mean()) for mk in MOTION},
        "cells": agg.to_dict(orient="records"),
    }

    # ---------- 確かめ1：刻み・粒 ----------
    grid = []
    for qv in GRID_Q:
        for dk, dv in DETAIL.items():
            for mk, mv in MOTION.items():
                rng = np.random.default_rng([SEED, 9, int(qv), list(DETAIL).index(dk), list(MOTION).index(mk)])
                grid.append({"check": f"刻み{qv:g}", "q": qv, "grain_low": GRAIN[0], "grain_high": GRAIN[1],
                             "detail": dk, "motion": mk, **one(rng, dv, mv, qv, GRAIN)})
    for gi, (gk, gv) in enumerate(GRID_GRAIN.items()):
        for dk, dv in DETAIL.items():
            for mk, mv in MOTION.items():
                rng = np.random.default_rng([SEED, 8, gi, list(DETAIL).index(dk), list(MOTION).index(mk)])
                grid.append({"check": gk, "q": Q_BASE, "grain_low": gv[0], "grain_high": gv[1],
                             "detail": dk, "motion": mk, **one(rng, dv, mv, Q_BASE, gv)})
    gd = add_ratios(pd.DataFrame(grid))
    gd.round(3).to_csv(RES / "grid.csv", index=False)
    out["grid"] = {}
    for ck, g in gd.groupby("check", sort=False):
        out["grid"][ck] = {"ratio_min": r(g.ratio.min()), "ratio_max": r(g.ratio.max()), "ratio_mean": r(g.ratio.mean()),
                           "by_detail": {dk: r(g[g.detail == dk].ratio.mean()) for dk in DETAIL},
                           "n_ratio_ge_4": int((g.ratio >= 4).sum()), "n": int(len(g)),
                           "err_lo_mean": r(g.lo_err.mean()), "err_hi_mean": r(g.hi_err.mean())}
    out["grid_all"] = {"n": int(len(gd)), "ratio_min": r(gd.ratio.min()), "ratio_max": r(gd.ratio.max()),
                       "n_ratio_ge_4": int((gd.ratio >= 4).sum())}

    # ---------- 確かめ2：2倍の画素でも探す広さを4画素のままにすると（速い場面） ----------
    narrow = []
    for dk, dv in DETAIL.items():
        for s in range(N_SCENE):
            mv = MOTION["速い"]
            rng = np.random.default_rng([SEED, list(DETAIL).index(dk), list(MOTION).index("速い"), s])
            res4 = one(rng, dv, mv, Q_BASE, GRAIN, r_hi=R_LO)
            narrow.append({"detail": dk, "scene": s + 1, **res4})
    nd = add_ratios(pd.DataFrame(narrow))
    nd.round(3).to_csv(RES / "fast_narrow_search.csv", index=False)
    bf = base[base.motion == "速い"].reset_index(drop=True)
    out["narrow_search_fast"] = {
        "ratio_mean_wide": r(bf.ratio.mean()), "ratio_mean_narrow": r(nd.ratio.mean()),
        "ratio_min_narrow": r(nd.ratio.min()), "ratio_max_narrow": r(nd.ratio.max()),
        "same_low_bits": bool(np.allclose(bf.lo_bits.values, nd.lo_bits.values)),
        "by_detail_narrow": {dk: r(nd[nd.detail == dk].ratio.mean()) for dk in DETAIL}}

    # ---------- 図 ----------
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    x = np.arange(len(DETAIL))
    cols = {"止まった": GREEN, "ゆっくり": BLUE, "速い": ORANGE}
    lab = {"止まった": "止まった", "ゆっくり": "ゆっくり動く", "速い": "速く動く"}
    for i, mk in enumerate(MOTION):
        v = [agg[(agg.detail == dk) & (agg.motion == mk)].ratio.iloc[0] for dk in DETAIL]
        ax.bar(x + (i - 1) * 0.26, v, 0.26, color=cols[mk], label=lab[mk])
        for j, vv in enumerate(v):
            ax.text(x[j] + (i - 1) * 0.26, vv, f"{vv:.3f}", ha="center", va="bottom", fontsize=8)
    ax.axhline(4, color=INK, lw=1, ls="--")
    ax.text(len(DETAIL) - 0.5, 4.03, "画素の数の比（4倍）", ha="right", va="bottom", fontsize=9)
    ax.set_xticks(x, [f"{dk}な場面" if dk != "細かい" else "細かい場面" for dk in DETAIL])
    ax.set_ylim(0, 5.0)
    ax.set_ylabel("2倍の画素の大きさ÷少ない画素の大きさ")
    ax.set_title("縦横2倍（画素4倍）で、同じ刻みのときの大きさの比（場面3つの平均）")
    ax.legend(frameon=False, loc="upper left", ncol=3)
    save(fig, "a1414_ratio_by_scene.png", SRC)

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    order = ["刻み3", "刻み12", "粒なし", "粒2", "2倍の画素だけ粒2"]
    labels = ["刻み3\n（細かく）", "刻み12\n（粗く）", "粒なし", "粒2\n（両方）", "2倍の画素\nだけ粒2"]
    base_mean = base.groupby("detail", sort=False).ratio.mean()
    xs = np.arange(len(order) + 1)
    for i, dk in enumerate(DETAIL):
        v = [base_mean[dk]] + [gd[(gd.check == ck) & (gd.detail == dk)].ratio.mean() for ck in order]
        ax.bar(xs + (i - 1) * 0.26, v, 0.26, color=[BLUE, GREEN, ORANGE][i], label=f"{dk}" + ("な場面" if dk != "細かい" else "場面"))
    ax.axhline(4, color=INK, lw=1, ls="--")
    ax.set_xticks(xs, ["基本\n（刻み6・粒1）"] + labels, fontsize=9)
    ax.set_ylim(0, 5.2)
    ax.set_ylabel("大きさの比（動き3通りの平均）")
    ax.set_title("置き方を変えると（破線は画素の数の比4）")
    ax.legend(frameon=False, loc="upper left", fontsize=9, ncol=3)
    save(fig, "a1414_grid.png", SRC)

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    v_full = [base[base.detail == dk].ratio_full.mean() for dk in DETAIL]
    v_diff = [base[base.detail == dk].ratio_diff.mean() for dk in DETAIL]
    ax.bar(x - 0.2, v_full, 0.4, color=BLUE, label="全体を持つコマ（はじめの1コマ）")
    ax.bar(x + 0.2, v_diff, 0.4, color=ORANGE, label="差だけを持つコマ（残りの11コマ）")
    for j in range(len(DETAIL)):
        ax.text(x[j] - 0.2, v_full[j], f"{v_full[j]:.3f}", ha="center", va="bottom", fontsize=9)
        ax.text(x[j] + 0.2, v_diff[j], f"{v_diff[j]:.3f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(4, color=INK, lw=1, ls="--")
    ax.set_xticks(x, [f"{dk}な場面" if dk != "細かい" else "細かい場面" for dk in DETAIL])
    ax.set_ylim(0, 5.2)
    ax.set_ylabel("大きさの比")
    ax.set_title("コマの種類ごとの大きさの比（動き3通り×場面3つの平均）")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "a1414_full_vs_diff.png", SRC)

    with open(RES / "a1414_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"done {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
