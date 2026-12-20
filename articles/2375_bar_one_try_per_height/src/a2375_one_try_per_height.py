"""2375 1つの高さで試せる回数を3回から1回にすると、記録は平均何cm下がり、本当の力の順と記録の順はどれだけ合うのか？（跳ぶ高さ）

企画132の共通の場（場の種2373）の乱数をそのまま使う。1つの高さで試せる回数（tries）を3回と1回にし、
記録の平均、記録−本当の力 b の平均（記録なしは除く）、記録なしの人数、
本当の力の順と順位①〜③の合い方（pair_agree：276組のうち力の強い方が上の組の割合、同じ順位は0.5）の1,000大会の平均を数える。
1回だと「1回失敗で終わり」になる。
確かめ：tries＝2、刻み2・5cm、順位を記録だけで並べた場合。
この場面は場面の乱数を使わない。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, heights, simulate, ranks, pair_agree, field_check, FIELD_EXPECTED, START, q_inv,
                    RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN)

NO = 2375
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。架空の跳ぶ競技、共通の場（24人・1,000大会、乱数 seed 2373）"


def measure(b, d, e, tries, step=3, keep=False):
    r = simulate(b, d, e, hs=heights(START, step), tries=tries)
    ok = ~np.isnan(r["rec"])
    pa = pair_agree(b, ranks(r))
    pa0 = pair_agree(b, ranks(r, tiebreak=False))
    out = {"tries": tries, "step": step,
           "mean_rec": float(r["rec"][ok].mean()), "rec_minus_b": float((r["rec"] - b)[ok].mean()),
           "no_rec": int((~ok).sum()), "no_rec_jumpers": sorted({f"J{i + 1:02d}" for i in np.nonzero(~ok)[1]}),
           "pair_agree": float(pa.mean()), "pair_agree_q10": float(q_inv(pa, 0.1)), "pair_agree_q90": float(q_inv(pa, 0.9)),
           "pair_agree_rec_only": float(pa0.mean()),
           "att_per_jumper": float(r["att"].mean()), "fails_per_jumper": float(r["fails"].mean())}
    return (out, r, pa) if keep else out


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    b, d, e = make_field()

    m3, r3, pa3 = measure(b, d, e, 3, keep=True)
    m1, r1, pa1 = measure(b, d, e, 1, keep=True)
    m2 = measure(b, d, e, 2)
    out["main"] = {"tries3": m3, "tries1": m1,
                   "drop_mean_rec": m3["mean_rec"] - m1["mean_rec"],
                   "drop_rec_minus_b": m3["rec_minus_b"] - m1["rec_minus_b"],
                   "drop_pair_agree": m3["pair_agree"] - m1["pair_agree"],
                   "meets_pair_agree_lower_with_1_pct": float(100 * np.mean(pa1 < pa3)),
                   "meets_pair_agree_equal_pct": float(100 * np.mean(pa1 == pa3))}
    # 人ごとの記録−b（記録なしは除く）
    per = []
    for i in np.argsort(-b):
        g3 = (r3["rec"][:, i] - b[i]); g1 = (r1["rec"][:, i] - b[i])
        per.append({"jumper": f"J{i + 1:02d}", "b": float(b[i]),
                    "rec_minus_b_tries3": float(np.nanmean(g3)), "rec_minus_b_tries1": float(np.nanmean(g1)),
                    "no_rec_tries3": int(np.isnan(g3).sum()), "no_rec_tries1": int(np.isnan(g1).sum())})
    out["per_jumper"] = per
    print("main", round(time.time() - t0, 1))

    rob = [m3, m2, m1]
    for s in (2, 5):
        for t in (3, 2, 1):
            rob.append(measure(b, d, e, t, step=s))
    out["robust"] = rob
    print("robust", round(time.time() - t0, 1))

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    def wcsv(path, rows):
        with open(path, "w", encoding="utf-8") as f:
            ks = [k for k in rows[0].keys() if k != "no_rec_jumpers"]; f.write(",".join(ks) + "\n")
            for x in rows:
                f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")
    wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "per_jumper_rec_minus_b.csv", per)
    with open(DATA / "pair_agree_per_meet.csv", "w", encoding="utf-8") as f:
        f.write("meet,pair_agree_tries3,pair_agree_tries1\n")
        for m in range(len(pa3)):
            f.write(f"{m + 1},{pa3[m]:.6f},{pa1[m]:.6f}\n")

    # ---- 図1：試せる回数3・2・1回の記録−b と合う割合 ----
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    tt = [3, 2, 1]; cols = [BLUE, LIGHT, ORANGE]
    v1 = [x["rec_minus_b"] for x in (m3, m2, m1)]
    v2 = [100 * x["pair_agree"] for x in (m3, m2, m1)]
    ax = axes[0]
    ax.bar(range(3), v1, color=cols, width=0.55)
    for i, v in enumerate(v1):
        ax.text(i, v - 0.08, f"{v:+.3f}cm", ha="center", va="top", fontsize=9)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_ylim(min(v1) * 1.25, 0.4)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{t}回" for t in tt])
    ax.set_xlabel("1つの高さで試せる回数"); ax.set_ylabel("記録−本当の力 の平均（cm）"); ax.set_title("記録は本当の力より低く出る", fontsize=12)
    ax = axes[1]
    ax.bar(range(3), v2, color=cols, width=0.55)
    for i, v in enumerate(v2):
        ax.text(i, v + 0.15, f"{v:.2f}%", ha="center", va="bottom", fontsize=9)
    ax.set_ylim(80, 90)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{t}回" for t in tt])
    ax.set_xlabel("1つの高さで試せる回数"); ax.set_ylabel("力の強い方が上の順位にいる組の割合（%）")
    ax.set_title("力の順との合い方（縦軸は80%から）", fontsize=12)
    fig.suptitle("1つの高さで試せる回数を減らす（24人・1,000大会の平均）", y=1.02)
    save(fig, f"a{NO}_tries_rec_and_agree.png", SRC + "。合い方は276組のうち力の強い方が上の組の割合（同じ順位は0.5）")

    # ---- 図2：人ごとの記録−b（3回と1回） ----
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    bx = np.array([p["b"] for p in per])
    ax.plot(bx, [p["rec_minus_b_tries3"] for p in per], "o", color=BLUE, label="3回")
    ax.plot(bx, [p["rec_minus_b_tries1"] for p in per], "s", color=ORANGE, label="1回")
    for p in per:
        ax.plot([p["b"]] * 2, [p["rec_minus_b_tries3"], p["rec_minus_b_tries1"]], color=GRAY, lw=0.8, zorder=0)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xlabel("本当の力（cm）"); ax.set_ylabel("記録−本当の力 の平均（cm、1,000大会）")
    ax.legend(frameon=False, fontsize=9, title="1つの高さで試せる回数", title_fontsize=9)
    ax.set_title("24人とも、1回にすると記録が本当の力から下へ離れる")
    save(fig, f"a{NO}_per_jumper.png", SRC + "。記録なしの大会は除く")

    # ---- 図3：大会ごとの合う割合 ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bins = np.arange(np.floor(100 * min(pa1.min(), pa3.min())), np.ceil(100 * max(pa1.max(), pa3.max())) + 1.01, 1.0)
    ax.hist(100 * pa3, bins=bins, color=BLUE, histtype="step", lw=1.8, label="3回")
    ax.hist(100 * pa1, bins=bins, color=ORANGE, histtype="step", lw=1.8, label="1回")
    ax.axvline(100 * m3["pair_agree"], color=BLUE, ls="--", lw=1)
    ax.axvline(100 * m1["pair_agree"], color=ORANGE, ls="--", lw=1)
    ax.set_xlabel("力の強い方が上の順位にいる組の割合（%、1大会）"); ax.set_ylabel("大会の数（1,000大会のうち）")
    ax.legend(frameon=False, fontsize=9, title="1つの高さで試せる回数", title_fontsize=9, loc="upper left")
    ax.set_title("大会ごとの合い方の散らばり（点線は平均）")
    save(fig, f"a{NO}_pair_agree_hist.png", SRC)
    print("done", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
