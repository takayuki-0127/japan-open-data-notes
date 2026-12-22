"""2658 見られた数の多い上位1%の投稿に、誤って隠した数の何割が集まるのか？（通報の数）

企画155の共通の場（場の種2649）のまま。上位1%＝見られる数 V の大きい順（同じ V は番号の小さい順）に1,000件。
線3件（すぐ隠す）で誤って隠した外れない投稿のうち、上位1% に入る件数の割合を数える。
この場面は新しい乱数を使わない（場面の種2658 は場の作り直し 265801〜265805 にだけ使う）。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, hide_count, tally, field_check, FIELD_EXPECTED, round_half_up,
                    RES, DATA, save, BLUE, ORANGE, GRAY, GREEN, INK, LIGHT)

NO = 2658
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。企画155の共通の場（乱数 seed 2649）"
LINES = (3, 10, 30)
TOPS = (0.001, 0.01, 0.1)


def r4(x):
    return round_half_up(x, 4)


def top_mask(V, frac):
    N = len(V)
    order = np.lexsort((np.arange(N), -V))
    m = np.zeros(N, bool); m[order[:int(round(N * frac))]] = True
    return m, order


def share_rows(F, lines=LINES, tops=TOPS):
    V, bad = F["V"], F["bad"]
    rows = []
    for n in lines:
        fh = hide_count(F, n)[0] & ~bad
        for fr in tops:
            tm, _ = top_mask(V, fr)
            rows.append({"line": n, "top_pct": fr * 100, "top_posts": int(tm.sum()), "top_min_V": int(V[tm].min()),
                         "false_hide": int(fh.sum()), "false_in_top": int((fh & tm).sum()),
                         "share_pct": r4((fh & tm).sum() / fh.sum() * 100),
                         "good_in_top": int((tm & ~bad).sum()),
                         "top_good_hidden_rate_pct": r4((fh & tm).sum() / (tm & ~bad).sum() * 100),
                         "views_share_pct": r4(V[tm].sum() / V.sum() * 100)})
    return rows


def main():
    t0 = time.time()
    got = field_check()
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    F = make_field()
    V, bad = F["V"], F["bad"]
    N = len(V)
    rows = share_rows(F)
    out["by_line_top"] = rows
    main = {}
    for rw in rows:
        if rw["top_pct"] == 1.0:
            main[f"line{rw['line']}"] = rw
    tm, order = top_mask(V, 0.01)
    # 上位1% の中身（外れる・外れない）
    main["top1_bad_posts"] = int((tm & bad).sum())
    main["top1_good_posts"] = int((tm & ~bad).sum())
    main["top1_min_V"] = int(V[tm].min())
    main["top1_views_share_pct"] = r4(V[tm].sum() / V.sum() * 100)
    # 外れない投稿の中で見た上位（参考）：誤って隠した数のうち、外れない投稿の V 上位1%（990件）に入る割合
    good_idx = np.flatnonzero(~bad)
    og = good_idx[np.lexsort((good_idx, -V[good_idx]))]
    gm = np.zeros(N, bool); gm[og[:int(round(len(og) * 0.01))]] = True
    fh3 = hide_count(F, 3)[0] & ~bad
    main["good_top1_posts"] = int(gm.sum())
    main["good_top1_share_line3_pct"] = r4((fh3 & gm).sum() / fh3.sum() * 100)
    out["main"] = main

    # 線1〜30件の、上位1% に集まる割合（図1のもと）
    curve = []
    for n in range(1, 31):
        fh = hide_count(F, n)[0] & ~bad
        curve.append({"line": n, "false_hide": int(fh.sum()), "false_in_top1": int((fh & tm).sum()),
                      "share_top1_pct": r4((fh & tm).sum() / fh.sum() * 100)})
    out["curve_line1_30"] = curve

    # 集まり方の曲線：見られる数の大きい順に上位 x% の投稿が、誤って隠した数の何% を持つか（図2のもと）
    conc = []
    pts = [0.1, 0.2, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 100]
    for n in LINES:
        fh = hide_count(F, n)[0] & ~bad
        cum = np.cumsum(fh[order]) / fh.sum() * 100
        for x in pts:
            k = int(round(N * x / 100))
            conc.append({"line": n, "top_pct": x, "false_share_pct": r4(cum[k - 1])})
    cumv = np.cumsum(V[order]) / V.sum() * 100
    for x in pts:
        k = int(round(N * x / 100))
        conc.append({"line": 0, "top_pct": x, "false_share_pct": r4(cumv[k - 1])})  # line 0＝見られた数の合計の割合

    # 場を作り直す
    ref = []
    for k in range(1, 6):
        Fk = make_field(seed=NO * 100 + k)
        rk = [rw for rw in share_rows(Fk, tops=(0.01,))]
        ref.append({"seed": NO * 100 + k, **{f"share_line{rw['line']}_pct": rw["share_pct"] for rw in rk},
                    **{f"false_line{rw['line']}": rw["false_hide"] for rw in rk}, "top_min_V": rk[0]["top_min_V"],
                    "views_share_pct": rk[0]["views_share_pct"]})
    out["refield"] = ref
    out["refield_range"] = {f"share_line{n}_pct": [min(x[f"share_line{n}_pct"] for x in ref), max(x[f"share_line{n}_pct"] for x in ref)]
                            for n in LINES}

    def wcsv(path, rws):
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rws[0].keys())); w.writeheader(); w.writerows(rws)
    wcsv(RES / "by_line_top.csv", rows)
    wcsv(RES / "refield.csv", ref)
    wcsv(DATA / "curve_line1_30.csv", curve)
    wcsv(DATA / "concentration.csv", conc)

    # 図1：線3・10・30件の、上位1% に入る誤って隠した数と、それ以外
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = np.arange(len(LINES))
    top = [main[f"line{n}"]["false_in_top"] for n in LINES]
    rest = [main[f"line{n}"]["false_hide"] - main[f"line{n}"]["false_in_top"] for n in LINES]
    ax.bar(x, top, 0.55, color=ORANGE, label="見られる数の上位1%（1,000件）")
    ax.bar(x, rest, 0.55, bottom=top, color=LIGHT, label="それ以外（99,000件）")
    for i, n in enumerate(LINES):
        tot = top[i] + rest[i]
        ax.text(i, tot + 80, f"{tot:,}件のうち{top[i]:,}件\n（{main[f'line{n}']['share_pct']:.3f}%）", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([f"線{n}件" for n in LINES])
    ax.set_ylabel("誤って隠した数（件）"); ax.set_ylim(0, max(t + r for t, r in zip(top, rest)) * 1.22)
    ax.set_title("誤って隠した数のうち上位1%の投稿の分")
    ax.legend(frameon=False, loc="upper right")
    save(fig, f"a{NO}_top1_share_by_line.png", SRC)

    # 図2：集まり方の曲線
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    cols = {0: GRAY, 3: BLUE, 10: GREEN, 30: ORANGE}
    labs = {0: "見られた数の合計", 3: "誤って隠した数（線3件）", 10: "誤って隠した数（線10件）", 30: "誤って隠した数（線30件）"}
    for n in (30, 10, 3, 0):
        rr = [c for c in conc if c["line"] == n]
        ax.plot([c["top_pct"] for c in rr], [c["false_share_pct"] for c in rr], marker="o", ms=3.5, color=cols[n],
                ls="--" if n == 0 else "-", label=labs[n])
    ax.axvline(1, color=GRAY, lw=0.8, ls=":")
    ax.set_xscale("log"); ax.set_xlim(0.08, 120)
    ax.set_xticks([0.1, 1, 10, 100]); ax.set_xticklabels(["0.1%", "1%", "10%", "100%"])
    ax.set_xlabel("見られる数の大きい順に上位から取った投稿の割合（対数の目盛り）")
    ax.set_ylabel("その投稿が持つ割合（%）"); ax.set_ylim(0, 103)
    ax.set_title("上位の投稿にどれだけ集まるか")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    save(fig, f"a{NO}_concentration.png", SRC + "。もとの数は data/concentration.csv")

    # 図3：線1〜30件で、上位1% に集まる割合
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.plot([c["line"] for c in curve], [c["share_top1_pct"] for c in curve], color=ORANGE, marker="o", ms=3.5)
    for n in LINES:
        c = curve[n - 1]
        ax.annotate(f"{c['share_top1_pct']:.3f}%", (n, c["share_top1_pct"]), textcoords="offset points",
                    xytext=(6, -14), fontsize=9)
    ax.set_xlabel("隠す線（通報の件数）"); ax.set_ylabel("上位1%に集まる割合（%）"); ax.set_ylim(0, 105)
    ax.set_title("線を上げるほど、誤って隠す投稿は上位1%に集まる")
    save(fig, f"a{NO}_share_by_line_curve.png", SRC + "。もとの数は data/curve_line1_30.csv")

    with open(RES / f"a{NO}_main.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out["main"], ensure_ascii=False, indent=1))
    print(json.dumps(out["refield_range"]), "all_equal", out["field_check"]["all_equal"], "sec", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
