"""1415 1秒あたりのコマの数を半分にすると、大きさは半分になるのか、コマどうしの差が大きくなる分、どれだけ残るのか？（架空のデータ）

作成者が置いた架空の動画の場面（64×48画素、4秒）を、1秒30コマで写し、1コマおきに抜いて1秒15コマの動画も作る。
どちらも作成者が書いた簡単な圧縮の模型（a1415_codec.py）で、同じ刻み Q（画質を一定）で縮め、
15コマの大きさ÷30コマの大きさを数える。全体を持つコマは2秒ごと（30コマなら60コマごと、15コマなら30コマごと）。
似た所を探す広さは上下左右8画素（15コマで速く動く場面の1コマあたりの動き6画素が入る広さ）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from a1415_codec import render_segment, add_grain, encode_const

SEED = 1415
SRC = "架空の動画と作成者が書いた簡単な圧縮の模型（作成者が式と乱数で作成、seed 1415）"
H, W = 48, 64
FPS = 30
SEC = 4
GOP_SEC = 2
R = 8
Q_BASE = 6.0
GRAIN = 1.0
MOTION = {"止まった": (0.0, 0.0), "ゆっくり": (1.0, 0.6), "速い": (3.0, 2.5)}  # 1秒30コマで1コマあたりの画素
LAB = {"止まった": "止まった", "ゆっくり": "ゆっくり動く", "速い": "速く動く"}
N_SCENE = 3
CHECKS = [("刻み3", dict(q=3.0)), ("刻み12", dict(q=12.0)), ("粒なし", dict(grain=0.0)), ("粒2.5", dict(grain=2.5)),
          ("探す広さ4画素", dict(r=4)), ("全体を持つコマを60コマごと", dict(gop_frames=60))]


def r(x, d=3):
    return round(float(x), d)


def one(rng, motion, q=Q_BASE, grain=GRAIN, r=R, gop_frames=None):
    pan, ob = motion
    detail = rng.uniform(4, 14)
    fr30 = add_grain(rng, render_segment(rng, FPS * SEC, H, W, pan, ob, detail), grain)
    fr15 = fr30[::2]
    g30 = gop_frames or GOP_SEC * FPS
    g15 = gop_frames or GOP_SEC * FPS // 2
    b30, e30, _ = encode_const(fr30, g30, r, q)
    b15, e15, _ = encode_const(fr15, g15, r, q)
    i30 = np.arange(len(b30)) % g30 == 0
    i15 = np.arange(len(b15)) % g15 == 0
    return {"detail": r_(detail), "bits30": float(b30.sum()), "bits15": float(b15.sum()),
            "full30": float(b30[i30].sum()), "full15": float(b15[i15].sum()),
            "n_full30": int(i30.sum()), "n_full15": int(i15.sum()),
            "diff_per_frame30": float(b30[~i30].mean()), "diff_per_frame15": float(b15[~i15].mean()),
            "err30": float(e30.mean()), "err15": float(e15.mean())}


def r_(x):
    return round(float(x), 3)


def add_cols(df):
    df["ratio"] = (df.bits15 / df.bits30).round(4)
    df["full_share30"] = (df.full30 / df.bits30).round(4)
    df["diff_frame_growth"] = (df.diff_per_frame15 / df.diff_per_frame30).round(3)
    df["full_ratio"] = (df.full15 / df.full30).round(3)
    return df


def main():
    t0 = time.time()
    out = {"setting": {"size": f"{W}x{H}", "fps": [FPS, FPS // 2], "seconds": SEC, "full_frame_every_sec": GOP_SEC,
                       "search": R, "q": Q_BASE, "grain_sd": GRAIN, "motion_pan_obj_at_30": MOTION,
                       "scenes_each": N_SCENE}}
    rows = []
    for mi, (mk, mv) in enumerate(MOTION.items()):
        for s in range(N_SCENE):
            rng = np.random.default_rng([SEED, mi, s])
            rows.append({"motion": mk, "scene": s + 1, **one(rng, mv)})
    base = add_cols(pd.DataFrame(rows))
    base.round(3).to_csv(DATA / "scenes_base.csv", index=False)
    agg = base.groupby("motion", sort=False).agg(
        kbits30=("bits30", "mean"), kbits15=("bits15", "mean"), ratio=("ratio", "mean"),
        ratio_min=("ratio", "min"), ratio_max=("ratio", "max"), full_share30=("full_share30", "mean"),
        full_ratio=("full_ratio", "mean"), diff_frame_growth=("diff_frame_growth", "mean"),
        err30=("err30", "mean"), err15=("err15", "mean")).reset_index()
    agg["kbits30"] /= 1000
    agg["kbits15"] /= 1000
    agg = agg.round(4)
    agg.to_csv(RES / "by_motion.csv", index=False)
    out["base"] = {"ratio_mean": r(base.ratio.mean(), 4), "ratio_min": r(base.ratio.min(), 4),
                   "ratio_max": r(base.ratio.max(), 4), "n": int(len(base)),
                   "n_ratio_le_0_5": int((base.ratio <= 0.5).sum()),
                   "remaining_pct_over_half": {mk: r((agg.set_index("motion").loc[mk, "ratio"] - 0.5) * 100, 2)
                                               for mk in MOTION},
                   "by_motion": agg.to_dict(orient="records")}

    checks = []
    for ci, (ck, kw) in enumerate(CHECKS):
        for mi, (mk, mv) in enumerate(MOTION.items()):
            for s in range(1):
                rng = np.random.default_rng([SEED, 50 + ci, mi, s])
                checks.append({"check": ck, "motion": mk, "scene": s + 1, **one(rng, mv, **kw)})
    cd = add_cols(pd.DataFrame(checks))
    cd.round(4).to_csv(RES / "checks.csv", index=False)
    cs = cd.groupby(["check", "motion"], sort=False).agg(ratio=("ratio", "mean"),
                                                         diff_frame_growth=("diff_frame_growth", "mean"),
                                                         full_share30=("full_share30", "mean"),
                                                         err30=("err30", "mean"), err15=("err15", "mean")).reset_index().round(4)
    cs.to_csv(RES / "checks_summary.csv", index=False)
    out["checks"] = {ck: {mk: {"ratio": r(g[g.motion == mk].ratio.iloc[0], 4),
                               "diff_frame_growth": r(g[g.motion == mk].diff_frame_growth.iloc[0])}
                          for mk in MOTION} for ck, g in cs.groupby("check", sort=False)}
    out["checks_all"] = {"n": int(len(cd)), "ratio_min": r(cd.ratio.min(), 4), "ratio_max": r(cd.ratio.max(), 4),
                         "n_ratio_le_0_5": int((cd.ratio <= 0.5).sum())}
    allr = pd.concat([base.ratio, cd.ratio])
    out["all_scenes"] = {"n": int(len(allr)), "ratio_min": r(allr.min(), 4), "ratio_max": r(allr.max(), 4),
                         "n_ratio_le_0_5": int((allr <= 0.5).sum())}

    # ---------- 図 ----------
    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    x = np.arange(len(MOTION))
    v = agg.ratio.values
    ax.bar(x, v, 0.55, color=BLUE)
    for i in range(len(v)):
        ax.text(x[i], v[i], f"{v[i]:.4f}", ha="center", va="bottom", fontsize=10)
    ax.axhline(0.5, color=INK, lw=1, ls="--", label="コマの数の比（0.5）")
    ax.legend(frameon=False, loc="upper left")
    ax.set_xticks(x, [f"{LAB[mk]}場面" for mk in MOTION])
    ax.set_ylim(0, 1)
    ax.set_ylabel("15コマの大きさ÷30コマの大きさ")
    ax.set_title("1秒30コマ→15コマで、同じ刻みのときの大きさの比（場面3つの平均）")
    save(fig, "a1415_ratio_by_motion.png", SRC)

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    a1 = agg.set_index("motion")
    v1 = [a1.loc[mk, "diff_frame_growth"] for mk in MOTION]
    v2 = [a1.loc[mk, "full_ratio"] for mk in MOTION]
    ax.bar(x - 0.2, v1, 0.4, color=ORANGE, label="差だけを持つコマ1つあたりの量")
    ax.bar(x + 0.2, v2, 0.4, color=GREEN, label="全体を持つコマの量の合計")
    for i in range(len(MOTION)):
        ax.text(x[i] - 0.2, v1[i], f"{v1[i]:.4f}", ha="center", va="bottom", fontsize=9)
        ax.text(x[i] + 0.2, v2[i], f"{v2[i]:.4f}", ha="center", va="bottom", fontsize=9)
    ax.axhline(1, color=GRAY, lw=1)
    ax.set_xticks(x, [f"{LAB[mk]}場面" for mk in MOTION])
    ax.set_ylim(0, max(v1 + v2) * 1.25)
    ax.set_ylabel("15コマ÷30コマ")
    ax.set_title("何が残るか：コマの種類ごとの量（15コマ÷30コマ）")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "a1415_what_remains.png", SRC)

    fig, ax = plt.subplots(figsize=(9.0, 4.4))
    names = ["基本"] + [c for c, _ in CHECKS]
    xs = np.arange(len(names))
    for i, mk in enumerate(MOTION):
        vals = [a1.loc[mk, "ratio"]] + [cs[(cs.check == c) & (cs.motion == mk)].ratio.iloc[0] for c, _ in CHECKS]
        ax.bar(xs + (i - 1) * 0.26, vals, 0.26, color=[GREEN, BLUE, ORANGE][i], label=f"{LAB[mk]}場面")
    ax.axhline(0.5, color=INK, lw=1, ls="--")
    ax.set_xticks(xs, ["基本\n（刻み6・粒1\n・8画素）", "刻み3", "刻み12", "粒なし", "粒2.5", "探す広さ\n4画素",
                       "全体を持つ\nコマを60\nコマごと"], fontsize=8.5)
    ax.set_ylim(0, 1.3)
    ax.set_ylabel("15コマの大きさ÷30コマの大きさ")
    ax.set_title("置き方を変えると（破線はコマの数の比0.5。基本は3場面、ほかは1場面）")
    ax.legend(frameon=False, loc="upper left", ncol=3, fontsize=9)
    save(fig, "a1415_checks.png", SRC, y=-0.1)

    with open(RES / "a1415_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"done {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
