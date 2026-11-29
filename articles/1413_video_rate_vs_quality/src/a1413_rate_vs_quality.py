"""1413 1秒あたりの量を一定にする圧縮と、画質を一定にする圧縮では、同じ平均の量にそろえたとき、
動きの多い場面の画質と、1秒ごとの量の振れはどれだけ違うのか？（架空のデータ）

作成者が置いた架空の動画（64×48画素、1秒24コマ、8秒。1秒の場面8つ。場面ごとに動きの量を
「止まった」「ゆっくり」「速い」から置き、場面の切りかわりで絵が替わる）を、作成者が書いた簡単な圧縮の模型
（a1413_codec.py）で縮める。
  画質を一定にする圧縮：全部のコマを同じ刻み Q で丸める。Q は、合計の量が下の「1秒あたりの量を一定にする圧縮」と
    同じになるように選ぶ（Q を変えて縮めた量から、間をまっすぐ結んで読み、その Q でもう一度縮める）。
  1秒あたりの量を一定にする圧縮：1秒ごとに決まった量（目標の量）を配る。その1秒の残りの量を、残りのコマに
    重み（全体を持つコマ4、差だけを持つコマ1）で分け、そのコマに配られた量に収まるいちばん細かい刻みを選ぶ
    （収まらなければいちばん粗い刻み）。1秒の中で余った量や超えた量は次の1秒に持ち越さない。
元との差は、コマごとの画素の値の差の二乗平均の平方根（0〜255の値で。小さいほど元に近い）。
"""
import json
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from common import RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN
from a1413_codec import render_segment, add_grain, encode, encode_const

SEED = 1413
SRC = "架空の動画と作成者が書いた簡単な圧縮の模型（作成者が式と乱数で作成、seed 1413）"
H, W, FPS = 48, 64, 24
SEG = 24               # 1つの場面のコマ数（1秒）
N_SEG = 8              # 8秒
GOP = 48               # 全体を持つコマを置く間隔（2秒）
R = 4                  # 似た所を探す広さ（上下左右の画素）
GRAIN = 1.0
MOTION = {"止まった": (0.0, 0.0), "ゆっくり": (0.5, 0.4), "速い": (3.0, 2.5)}  # 窓の流れの速さ・丸い板の速さ（1コマあたりの画素）
LEVELS = list(MOTION)
TARGETS = [24, 48, 96]  # 目標の量（千ビット毎秒）
BASE_TARGET = 48
FAST_N = [1, 3, 5]      # 8場面のうち「速い」場面の数
BASE_FAST = 3
GRID_SEEDS = 1
Q_LIST = 2 ** (np.arange(0, 37) / 4)  # 刻みの候補（1〜512）
Q_SWEEP = [2, 5, 12, 30]
W_I = 4.0


def r(x, d=3):
    return round(float(x), d)


def make_clip(rng, n_fast):
    """8場面：速い n_fast、残りを止まった・ゆっくりに交互に分け、順番をでたらめにする"""
    rest = N_SEG - n_fast
    levels = ["速い"] * n_fast + ["止まった"] * ((rest + 1) // 2) + ["ゆっくり"] * (rest // 2)
    levels = list(rng.permutation(levels))
    segs, lab = [], []
    for lv in levels:
        pan, ob = MOTION[lv]
        detail = rng.uniform(4, 14)
        segs.append(render_segment(rng, SEG, H, W, pan, ob, detail))
        lab += [lv] * SEG
    frames = add_grain(rng, np.concatenate(segs), GRAIN)
    return frames, np.array(lab)


def cbr_chooser(target_kbps):
    budget = target_kbps * 1000.0
    state = {"left": 0.0, "sec": -1}

    def choose(t, is_I, bits_by_q):
        sec = t // FPS
        if sec != state["sec"]:
            state["sec"], state["left"] = sec, budget
        rem = [(W_I if (u % GOP == 0) else 1.0) for u in range(t, (sec + 1) * FPS)]
        share = state["left"] * rem[0] / sum(rem)
        ok = np.nonzero(bits_by_q <= share)[0]
        j = int(ok[0]) if len(ok) else len(bits_by_q) - 1
        state["left"] -= bits_by_q[j]
        return j
    return choose


def summarize(bits, err, lab, qs):
    T = len(bits)
    ps_bits = bits.reshape(-1, FPS).sum(axis=1) / 1000.0  # 千ビット
    ps_err = err.reshape(-1, FPS).mean(axis=1)
    out = {"kbps_mean": r(ps_bits.mean(), 2), "kbps_sd": r(ps_bits.std(), 2),
           "kbps_cv": r(ps_bits.std() / ps_bits.mean(), 4),
           "kbps_max": r(ps_bits.max(), 2), "kbps_min": r(ps_bits.min(), 2),
           "kbps_max_over_mean": r(ps_bits.max() / ps_bits.mean(), 3),
           "err_all": r(err.mean()), "err_worst_second": r(ps_err.max()),
           "err_worst_frame": r(err.max())}
    for lv in LEVELS:
        m = lab == lv
        out[f"err_{lv}"] = r(err[m].mean()) if m.any() else None
        out[f"kbits_per_frame_{lv}"] = r(bits[m].mean() / 1000.0) if m.any() else None
        out[f"q_mean_{lv}"] = r(np.exp(np.log(qs[m]).mean()), 2) if m.any() else None
    return out, ps_bits, ps_err


def read_q(qs_, bs_, goal):
    """log の上で、合計の量が goal をはさむ（なければいちばん近い）2点をまっすぐ結んで Q を読む"""
    lq, lb = np.log(np.array(qs_)), np.log(np.array(bs_))
    o = np.argsort(lb)
    lq, lb = lq[o], lb[o]
    x = np.log(goal)
    k = int(np.clip(np.searchsorted(lb, x), 1, len(lb) - 1))
    t = (x - lb[k - 1]) / (lb[k] - lb[k - 1])
    return float(np.exp(lq[k - 1] + t * (lq[k] - lq[k - 1])))


def run_clip(frames, lab, targets):
    """1秒あたりの量を一定にする圧縮を目標ごとに流し、同じ合計の量になる Q を読んで画質を一定にする圧縮を流す。
    Q は、Q を変えて縮めた合計の量から log の上でまっすぐ結んで読み、合計の差が0.5%を超えたら、
    試した点を足して読み直す（4回まで。合計がいちばん近かった Q を使う）"""
    sweep_q, sweep_b = list(Q_SWEEP), []
    for Q in Q_SWEEP:
        b, _, _ = encode_const(frames, GOP, R, Q)
        sweep_b.append(b.sum())
    res = {}
    for tg in targets:
        bc, ec, qc = encode(frames, GOP, R, cbr_chooser(tg), Q_LIST)
        goal = bc.sum()
        qs_, bs_ = list(sweep_q), list(sweep_b)
        best = None
        for _ in range(4):
            Q = read_q(qs_, bs_, goal)
            bq, eq, qq = encode_const(frames, GOP, R, Q)
            gap = abs(bq.sum() / goal - 1)
            if best is None or gap < best[0]:
                best = (gap, Q, (bq, eq, qq))
            if gap <= 0.005:
                break
            qs_.append(Q); bs_.append(bq.sum())
        res[tg] = {"cbr": (bc, ec, qc), "cq": best[2], "Q": best[1]}
    return res


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    out = {"setting": {"size": f"{W}x{H}", "fps": FPS, "seconds": N_SEG * SEG // FPS, "scene_frames": SEG,
                       "full_frame_every_frames": GOP, "search": R, "grain_sd": GRAIN, "motion_pan_obj": MOTION,
                       "targets_kbps": TARGETS, "weight_full_frame": W_I}}

    # ---------- 基本：速い場面3つ（8場面のうち）、目標3通り ----------
    frames, lab = make_clip(rng, BASE_FAST)
    base = run_clip(frames, lab, TARGETS)
    rows, ps_rows, frame_rows = [], [], []
    for tg in TARGETS:
        d = base[tg]
        sc, psb_c, pse_c = summarize(*d["cbr"][:2], lab, d["cbr"][2])
        sq, psb_q, pse_q = summarize(*d["cq"][:2], lab, d["cq"][2])
        rows.append({"target_kbps": tg, "const_q": r(d["Q"], 3),
                     **{f"rate_{k}": v for k, v in sc.items()}, **{f"quality_{k}": v for k, v in sq.items()}})
        if tg == BASE_TARGET:
            for s in range(len(psb_c)):
                lv = pd.Series(lab[s * FPS:(s + 1) * FPS]).value_counts()
                ps_rows.append({"second": s + 1, "fast_frames": int(lv.get("速い", 0)),
                                "rate_kbits": r(psb_c[s], 2), "quality_kbits": r(psb_q[s], 2),
                                "rate_err": r(pse_c[s]), "quality_err": r(pse_q[s])})
            for t in range(len(lab)):
                frame_rows.append({"frame": t, "motion": lab[t], "full_frame": int(t % GOP == 0),
                                   "rate_bits": int(d["cbr"][0][t]), "rate_err": r(d["cbr"][1][t]),
                                   "rate_q": r(d["cbr"][2][t], 3),
                                   "quality_bits": int(d["cq"][0][t]), "quality_err": r(d["cq"][1][t])})
    by_target = pd.DataFrame(rows)
    by_target.to_csv(RES / "by_target.csv", index=False)
    pd.DataFrame(ps_rows).to_csv(DATA / "per_second_base.csv", index=False)
    pd.DataFrame(frame_rows).to_csv(DATA / "per_frame_base.csv", index=False)
    out["base_motion_frames"] = {lv: int((lab == lv).sum()) for lv in LEVELS}
    bt = by_target.set_index("target_kbps")
    out["base"] = {}
    for tg in TARGETS:
        g = bt.loc[tg]
        out["base"][str(tg)] = {
            "const_q": g.const_q,
            "rate": {k[5:]: g[k] for k in g.index if k.startswith("rate_")},
            "quality": {k[8:]: g[k] for k in g.index if k.startswith("quality_")},
            "fast_err_ratio_rate_over_quality": r(g["rate_err_速い"] / g["quality_err_速い"]),
            "still_err_ratio_rate_over_quality": r(g["rate_err_止まった"] / g["quality_err_止まった"]),
            "cv_ratio_quality_over_rate": r(g["quality_kbps_cv"] / g["rate_kbps_cv"], 2),
            "total_bits_diff_pct": r((g["quality_kbps_mean"] / g["rate_kbps_mean"] - 1) * 100, 3),
        }

    # ---------- 確かめ：速い場面の数3通り × 目標3通り × 動画2本 ----------
    grid = []
    for nf in FAST_N:
        for sd in range(GRID_SEEDS):
            g_rng = np.random.default_rng([SEED, nf, sd])
            fr, lb = make_clip(g_rng, nf)
            res = run_clip(fr, lb, TARGETS)
            for tg in TARGETS:
                sc, _, _ = summarize(*res[tg]["cbr"][:2], lb, res[tg]["cbr"][2])
                sq, _, _ = summarize(*res[tg]["cq"][:2], lb, res[tg]["cq"][2])
                grid.append({"fast_scenes": nf, "clip": sd + 1, "target_kbps": tg, "const_q": r(res[tg]["Q"], 3),
                             "rate_kbps_mean": sc["kbps_mean"], "quality_kbps_mean": sq["kbps_mean"],
                             "rate_kbps_cv": sc["kbps_cv"], "quality_kbps_cv": sq["kbps_cv"],
                             "rate_kbps_max_over_mean": sc["kbps_max_over_mean"],
                             "quality_kbps_max_over_mean": sq["kbps_max_over_mean"],
                             "rate_err_fast": sc["err_速い"], "quality_err_fast": sq["err_速い"],
                             "rate_err_still": sc["err_止まった"], "quality_err_still": sq["err_止まった"],
                             "rate_err_all": sc["err_all"], "quality_err_all": sq["err_all"],
                             "rate_err_worst_second": sc["err_worst_second"],
                             "quality_err_worst_second": sq["err_worst_second"]})
    gd = pd.DataFrame(grid)
    gd["fast_err_ratio"] = (gd.rate_err_fast / gd.quality_err_fast).round(3)
    gd["still_err_ratio"] = (gd.rate_err_still / gd.quality_err_still).round(3)
    gd["cv_ratio"] = (gd.quality_kbps_cv / gd.rate_kbps_cv).round(2)
    gd.to_csv(RES / "grid.csv", index=False)
    out["grid"] = {
        "n": int(len(gd)),
        "fast_err_ratio_min": r(gd.fast_err_ratio.min()), "fast_err_ratio_max": r(gd.fast_err_ratio.max()),
        "still_err_ratio_min": r(gd.still_err_ratio.min()), "still_err_ratio_max": r(gd.still_err_ratio.max()),
        "n_fast_worse_in_rate": int((gd.fast_err_ratio > 1).sum()),
        "n_still_better_in_rate": int((gd.still_err_ratio < 1).sum()),
        "rate_cv_min": r(gd.rate_kbps_cv.min(), 4), "rate_cv_max": r(gd.rate_kbps_cv.max(), 4),
        "quality_cv_min": r(gd.quality_kbps_cv.min(), 4), "quality_cv_max": r(gd.quality_kbps_cv.max(), 4),
        "quality_max_over_mean_min": r(gd.quality_kbps_max_over_mean.min()),
        "quality_max_over_mean_max": r(gd.quality_kbps_max_over_mean.max()),
        "rate_max_over_mean_max": r(gd.rate_kbps_max_over_mean.max()),
        "n_all_err_lower_in_quality": int((gd.quality_err_all < gd.rate_err_all).sum()),
        "all_err_ratio_min": r((gd.rate_err_all / gd.quality_err_all).min()),
        "all_err_ratio_max": r((gd.rate_err_all / gd.quality_err_all).max()),
        "mean_diff_pct_max_abs": r(((gd.quality_kbps_mean / gd.rate_kbps_mean - 1).abs() * 100).max(), 3),
        "by_fast_scenes": {str(nf): {"fast_err_ratio_mean": r(gd[gd.fast_scenes == nf].fast_err_ratio.mean()),
                                     "still_err_ratio_mean": r(gd[gd.fast_scenes == nf].still_err_ratio.mean()),
                                     "quality_cv_mean": r(gd[gd.fast_scenes == nf].quality_kbps_cv.mean(), 4)}
                           for nf in FAST_N},
    }

    # ---------- 図 ----------
    ps = pd.DataFrame(ps_rows)
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    for s, row in ps.iterrows():
        if row.fast_frames > 0:
            ax.axvspan(row.second - 0.5, row.second + 0.5, color=LIGHT, alpha=0.6, lw=0)
    ax.plot(ps.second, ps.rate_kbits, "-o", color=BLUE, label="1秒あたりの量を一定")
    ax.plot(ps.second, ps.quality_kbits, "-s", color=ORANGE, label="画質を一定")
    ax.axhline(BASE_TARGET, color=GRAY, lw=1, ls="--")
    ax.set_ylim(0, max(ps.quality_kbits.max(), ps.rate_kbits.max()) * 1.12)
    ax.set_xlabel("秒（色の帯は速く動く場面の1秒）")
    ax.set_ylabel("1秒ごとの量（千ビット）")
    ax.set_title(f"同じ合計の量で、1秒ごとの量（目標{BASE_TARGET}千ビット毎秒）")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "a1413_per_second.png", SRC)

    b = out["base"][str(BASE_TARGET)]
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = np.arange(len(LEVELS))
    v1 = [b["rate"][f"err_{lv}"] for lv in LEVELS]
    v2 = [b["quality"][f"err_{lv}"] for lv in LEVELS]
    ax.bar(x - 0.2, v1, 0.4, color=BLUE, label="1秒あたりの量を一定")
    ax.bar(x + 0.2, v2, 0.4, color=ORANGE, label="画質を一定")
    for i in range(len(LEVELS)):
        ax.text(x[i] - 0.2, v1[i], f"{v1[i]:.3f}", ha="center", va="bottom", fontsize=9)
        ax.text(x[i] + 0.2, v2[i], f"{v2[i]:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, ["止まった場面", "ゆっくり動く場面", "速く動く場面"])
    ax.set_ylim(0, max(v1 + v2) * 1.18)
    ax.set_ylabel("元との差（画素の値の二乗平均の平方根）")
    ax.set_title(f"場面の動きごとの元との差（目標{BASE_TARGET}千ビット毎秒、小さいほど元に近い）")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "a1413_err_by_motion.png", SRC)

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    mk = {24: "o", 48: "s", 96: "^"}
    for tg in TARGETS:
        g = gd[gd.target_kbps == tg].groupby("fast_scenes").agg(f=("fast_err_ratio", "mean"),
                                                                 s=("still_err_ratio", "mean")).reset_index()
        axes[0].plot(g.fast_scenes, g.f, "-" + mk[tg], color=BLUE, label=f"速い場面・{tg}千ビット毎秒")
        axes[0].plot(g.fast_scenes, g.s, "--" + mk[tg], color=GREEN, label=f"止まった場面・{tg}千ビット毎秒")
    axes[0].axhline(1, color=GRAY, lw=1)
    axes[0].set_xticks(FAST_N, [f"{n}/8" for n in FAST_N])
    axes[0].set_xlabel("「速い」場面の数（8場面のうち）")
    axes[0].set_ylabel("元との差の比（量を一定÷画質を一定）")
    axes[0].set_title("元との差の比（1より上は量を一定のほうが悪い）", fontsize=11)
    axes[0].legend(frameon=False, fontsize=7.5)
    for tg in TARGETS:
        g = gd[gd.target_kbps == tg].groupby("fast_scenes").agg(c=("quality_kbps_cv", "mean"),
                                                                 c2=("rate_kbps_cv", "mean")).reset_index()
        axes[1].plot(g.fast_scenes, g.c, "-" + mk[tg], color=ORANGE, label=f"画質を一定・{tg}")
        axes[1].plot(g.fast_scenes, g.c2, "--" + mk[tg], color=BLUE, label=f"量を一定・{tg}")
    axes[1].set_ylim(0, None)
    axes[1].set_xticks(FAST_N, [f"{n}/8" for n in FAST_N])
    axes[1].set_xlabel("「速い」場面の数（8場面のうち）")
    axes[1].set_ylabel("1秒ごとの量の振れ（標準偏差÷平均）")
    axes[1].set_title("1秒ごとの量の振れ（数字は千ビット毎秒）", fontsize=11)
    axes[1].legend(frameon=False, fontsize=7.5)
    fig.suptitle("置き方を変えると（速い場面の数ごとに動画1本）", fontsize=12)
    fig.tight_layout()
    save(fig, "a1413_grid.png", SRC)

    with open(RES / "a1413_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"done {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
