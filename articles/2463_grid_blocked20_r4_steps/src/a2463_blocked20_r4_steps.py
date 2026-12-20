"""2463 マスの2割をふさいだ盤で、縦横4方向の歩数は、ふさがない盤より平均何%増えるのか？（マス目の距離）

企画139の共通の場（場の種2457）のふさいだ盤（60×60、200枚、1枚5か所の出発のマス、p＝0.2、r4）を使う。
数える量（主）：数える組（出発のマスから届く通れるマス、出発のマス自身は除く）の、ふさいだ盤の歩数の平均÷同じ組のふさいでいない盤の歩数の平均−1。
並べる量：組ごとの比−1 の平均。届かないマスは組から外し、外した割合を書く。
確かめ：p＝0.1・0.3（同じ u）、ふさいでいない盤の歩数の帯ごとの増え、場を作り直す5通り（make_field(seed=246301〜246305)）。
この場面は場面の乱数を使わない（場面の種2463は場を作り直す確かめの種 246301〜246305 にだけ使う）。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, blocked_stats, field_check, q_inv, FIELD_EXPECTED, N_STARTS, RES, DATA, save,
                    BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

SRC = "出典：作成者が置いた架空のデータ（記事2463、企画139の共通の場）"
BANDS = [(1, 5), (6, 10), (11, 20), (21, 40), (41, 60), (61, 118)]


def core(s):
    free = s["free"]
    nfree = free.reshape(free.shape[0], -1).sum(axis=1)
    possible = int(((nfree - 1) * N_STARTS).sum())          # 出発のマスから見た、自分以外の通れるマスの組
    db, do = s["dist"][s["mask"]], s["open"][s["mask"]]
    extra = db - do
    return {"mean_blocked": float(s["mean_blocked"]), "mean_open": float(s["mean_open"]),
            "ratio_pct": float(100 * s["ratio"]), "ratio_pair_pct": float(100 * s["ratio_pair"]),
            "n_pairs": int(s["n_pairs"]), "n_possible": possible,
            "excluded_share_pct": float(100 * (1 - s["n_pairs"] / possible)),
            "reach_share": float(s["reach_share"]),
            "extra_steps_mean": float(extra.mean()),
            "pairs_extra0_pct": float(100 * np.mean(extra == 0)),
            "extra_q50": float(q_inv(extra, 0.5)), "extra_q90": float(q_inv(extra, 0.9)), "extra_max": float(extra.max())}


def by_band(s):
    db, do = s["dist"][s["mask"]], s["open"][s["mask"]]
    rows = []
    for lo, hi in BANDS:
        m = (do >= lo) & (do <= hi)
        b, o = db[m], do[m]
        rows.append({"band": f"{lo}〜{hi}", "lo": lo, "hi": hi, "n_pairs": int(m.sum()),
                     "mean_open": float(o.mean()), "mean_blocked": float(b.mean()),
                     "ratio_pct": float(100 * (b.mean() / o.mean() - 1)), "ratio_pair_pct": float(100 * (b / o - 1).mean()),
                     "extra_steps_mean": float((b - o).mean()), "pairs_extra0_pct": float(100 * np.mean(b == o))})
    return rows


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    print("field_check", got == FIELD_EXPECTED, round(time.time() - t0, 1))

    u, perm, _ = make_field()
    s = blocked_stats(u, perm, p=0.2, rule="r4")
    out["main"] = core(s)
    out["by_band"] = by_band(s)
    # 1か所ごとの増え（出発のマスごとの平均どうしの比−1）
    B, K = s["starts"].shape
    per_start = []
    for b in range(B):
        for k in range(K):
            m = s["mask"][b, k]
            per_start.append(100 * (s["dist"][b, k][m].mean() / s["open"][b, k][m].mean() - 1))
    per_start = np.array(per_start)
    out["per_start_ratio_pct"] = {"mean": float(per_start.mean()), "q10": float(q_inv(per_start, 0.1)),
                                  "q50": float(q_inv(per_start, 0.5)), "q90": float(q_inv(per_start, 0.9)),
                                  "min": float(per_start.min()), "max": float(per_start.max())}
    # 帯ごとの細かい並び（図2のもと）：ふさいでいない盤の歩数 1〜118 ごと
    db, do = s["dist"][s["mask"]], s["open"][s["mask"]]
    fine = []
    for v in range(1, 119):
        m = do == v
        if m.sum() >= 200:
            fine.append((v, int(m.sum()), float(db[m].mean()), float(100 * (db[m].mean() / v - 1))))
    del s, db, do
    print("main", round(time.time() - t0, 1))

    by_p = []
    for p in (0.1, 0.2, 0.3):
        if p == 0.2:
            r = dict(out["main"])
        else:
            sp = blocked_stats(u, perm, p=p, rule="r4")
            r = core(sp)
            del sp
        r["p"] = p
        by_p.append(r)
    out["by_p"] = by_p
    print("by_p", round(time.time() - t0, 1))

    by_seed = []
    for k in range(1, 6):
        seed = 2463 * 100 + k
        uu, pp, _ = make_field(seed=seed)
        sp = blocked_stats(uu, pp, p=0.2, rule="r4")
        r = core(sp); r["seed"] = seed
        by_seed.append(r)
        del sp, uu, pp
    out["by_seed"] = by_seed
    out["by_seed_range"] = {"ratio_pct": [min(r["ratio_pct"] for r in by_seed), max(r["ratio_pct"] for r in by_seed)],
                            "ratio_pair_pct": [min(r["ratio_pair_pct"] for r in by_seed), max(r["ratio_pair_pct"] for r in by_seed)]}
    print("by_seed", round(time.time() - t0, 1))

    # ---- 書き出し ----
    with open(RES / "a2463_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    cols = ["mean_blocked", "mean_open", "ratio_pct", "ratio_pair_pct", "n_pairs", "excluded_share_pct", "reach_share",
            "extra_steps_mean", "pairs_extra0_pct"]
    with open(RES / "by_p.csv", "w", encoding="utf-8") as f:
        f.write("p," + ",".join(cols) + "\n")
        for r in by_p:
            f.write(f"{r['p']}," + ",".join(f"{r[c]}" for c in cols) + "\n")
    with open(RES / "by_seed.csv", "w", encoding="utf-8") as f:
        f.write("seed," + ",".join(cols) + "\n")
        for r in [dict(out["main"], seed=2457)] + by_seed:
            f.write(f"{r['seed']}," + ",".join(f"{r[c]}" for c in cols) + "\n")
    with open(RES / "by_band.csv", "w", encoding="utf-8") as f:
        bc = ["band", "n_pairs", "mean_open", "mean_blocked", "ratio_pct", "ratio_pair_pct", "extra_steps_mean", "pairs_extra0_pct"]
        f.write(",".join(bc) + "\n")
        for r in out["by_band"]:
            f.write(",".join(f"{r[c]}" for c in bc) + "\n")
    with open(DATA / "by_open_steps.csv", "w", encoding="utf-8") as f:
        f.write("open_steps,n_pairs,mean_blocked,ratio_pct\n")
        for v, n, mb, rp in fine:
            f.write(f"{v},{n},{mb:.6f},{rp:.6f}\n")

    # ---- 図1：ふさぐ割合ごとの増え ----
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    x = np.arange(3); w = 0.36
    a = [r["ratio_pct"] for r in by_p]; b = [r["ratio_pair_pct"] for r in by_p]
    ax.bar(x - w / 2, a, w, color=BLUE, label="平均どうしの比−1（主）")
    ax.bar(x + w / 2, b, w, color=LIGHT, label="組ごとの比−1 の平均")
    for xi, v in zip(x - w / 2, a):
        ax.text(xi, v + 0.4, f"{v:.3f}%", ha="center", fontsize=9, color=INK)
    for xi, v in zip(x + w / 2, b):
        ax.text(xi, v + 0.4, f"{v:.3f}%", ha="center", fontsize=9, color=INK)
    ax.set_xticks(x); ax.set_xticklabels(["1割（確かめ）", "2割（共通の場）", "3割（確かめ）"])
    ax.set_ylabel("ふさがない盤からの歩数の増え（%）")
    ax.set_ylim(0, max(b) * 1.18)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    ax.set_title("ふさぐ割合ごとの、縦横4方向の歩数の増え（同じ乱数 u）", fontsize=12)
    save(fig, "a2463_by_p.png", SRC, y=-0.03)

    # ---- 図2：ふさいでいない盤の歩数ごとの増え ----
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    vv = np.array([f_[0] for f_ in fine]); rr = np.array([f_[3] for f_ in fine])
    ax.plot(vv, rr, color=BLUE, lw=1.5)
    ax.axhline(out["main"]["ratio_pct"], color=ORANGE, lw=1, ls="--")
    ax.text(vv.max() * 0.62, out["main"]["ratio_pct"] + 0.6, f"全部の組の平均どうし {out['main']['ratio_pct']:.3f}%",
            fontsize=9, color=ORANGE)
    ax.set_xlabel("ふさいでいない盤の歩数（＝縦横の差の合計）")
    ax.set_ylabel("同じ歩数の組の増え（%）")
    ax.set_xlim(0, vv.max() + 2)
    ax.set_ylim(0, rr.max() * 1.12)
    ax.set_title("近い組ほど増えの割合が大きい（p＝0.2、組が200以上の歩数だけ）", fontsize=12)
    save(fig, "a2463_by_open_steps.png", SRC, y=-0.03)

    # ---- 図3：場を作り直した5通り ----
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    seeds = ["2457\n（共通の場）"] + [str(r["seed"]) for r in by_seed]
    ra = [out["main"]["ratio_pct"]] + [r["ratio_pct"] for r in by_seed]
    rb = [out["main"]["ratio_pair_pct"]] + [r["ratio_pair_pct"] for r in by_seed]
    x = np.arange(len(seeds))
    ax.plot(x, ra, "o", color=BLUE, label="平均どうしの比−1（主）")
    ax.plot(x, rb, "s", color=GRAY, label="組ごとの比−1 の平均")
    for xi, v in zip(x, ra):
        ax.text(xi, v - 0.55, f"{v:.3f}", ha="center", fontsize=8, color=BLUE)
    for xi, v in zip(x, rb):
        ax.text(xi, v + 0.3, f"{v:.3f}", ha="center", fontsize=8, color=GRAY)
    ax.set_xticks(x); ax.set_xticklabels(seeds, fontsize=9)
    ax.set_ylim(0, max(rb) * 1.3)
    ax.set_xlabel("場の種")
    ax.set_ylabel("歩数の増え（%）")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.set_title("場を作り直しても増えはほぼ同じ（p＝0.2、r4）", fontsize=12)
    save(fig, "a2463_by_seed.png", SRC, y=-0.06)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
