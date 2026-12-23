"""3308 入れる・切るの装置で、入れかえる線に上下3の幅を持たせると、測りのぶれ1の場で、遅れ0刻みと3刻みとでは、入れかえの回数は何%ずつ減り、値の上下の幅は何%ずつ広がるのか？（遅れて効くつまみ）

入れると60へ、切ると20へ、1刻みに残りの1割ずつ近づく装置に、共通の場（場の種3297）の測りのぶれ1を足す。
線の幅なし（40の1本）と、37より小さければ入れ・43より大きければ切る決まりを、同じ回で比べる。場面の種は使っていない。
"""
import json
import numpy as np
from common import (make_noise, switch, span, mean_band, ratio_band, field_check, rounded, round_half_up, FIELD_EXPECTED, AIM, SLOW,
                    RES, DATA, save, plt, BROWN, INK)

SRC = "出典：作成者が置いた架空の装置（記事3308。乱数の種 3297）"
SEEDS = range(329701, 329706)
GAP = 3.0                                # 入れかえる線の幅（上下）


def band(v, k=1.0):
    """回ごとの値なら平均と幅、3つ組ならそのまま。k を掛けて［値・下・上］で返す"""
    a, lo, hi = v if isinstance(v, tuple) else mean_band(v)
    return [k * a, min(k * lo, k * hi), max(k * lo, k * hi)]


def wcsv(path, rows):
    """値・幅の下・幅の上の並びは、csv の3列に開く。値のない所は空にする"""
    flat = []
    for r in rows:
        d = {}
        for k, v in r.items():
            if isinstance(v, list):
                d[k], d[k + "_low"], d[k + "_high"] = v
            else:
                d[k] = v
        flat.append(d)
    with open(path, "w", encoding="utf-8") as f:
        ks = list(flat[0]); f.write(",".join(ks) + "\n")
        for d in flat:
            f.write(",".join("" if d[k] is None else f"{d[k]:.6f}" if isinstance(d[k], float) else str(d[k]) for k in ks) + "\n")


def lab(v, nd=2):
    """図の数字：四捨五入で小数 nd 桁。負の符号は−"""
    return f"{round_half_up(round(v, 9), nd):.{nd}f}".replace("-", "−")


def bars(ax, x, trio):
    """幅［値・下・上］を細い線で描く"""
    v, lo, hi = trio
    ax.errorbar(x, v, [[v - lo], [hi - v]], color=INK, lw=1, capsize=3, zorder=5)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def dump(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def pair(z, delay, gap=GAP, speed=SLOW):
    """101〜300刻み目の200刻みで、入れかえの回数と上下の幅を、線の幅なしと±gap とで比べる"""
    A, B = (switch(z, delay, g, speed=speed) for g in (0, gap)); n, m = (R["moved"][100:].sum(0) for R in (A, B)); a, c = span(A["value"]), span(B["value"])
    r, w = ratio_band(m, n), ratio_band(c, a)
    return {"moves_none": band(n), "moves_band": band(m), "fewer_pct": [100 * (1 - r[0]), 100 * (1 - r[2]), 100 * (1 - r[1])], "fewer_count": band(n - m),
            "span_none": band(a), "span_band": band(c), "wider_pct": [100 * (v - 1) for v in w], "wider_size": band(c - a),
            "sd_none": float(A["value"][101:].std()), "sd_band": float(B["value"][101:].std())}


def main():
    out = {"field_check": checked()}; z = make_noise()
    rows = [{"delay": d, **pair(z, d)} for d in (0, 1, 2, 3, 4, 6, 10)]; out["by_delay"] = rows; wcsv(RES / "by_delay.csv", rows)
    out["main"] = {f"delay{d}": {k: v for k, v in next(r for r in rows if r["delay"] == d).items() if k != "delay"} for d in (0, 3)}
    rows = [{"gap": float(g), "delay": d, **(pair(z, d, g) if g != 3 else out["main"][f"delay{d}"])} for g in (.5, 1, 2, 3, 5, 8) for d in (0, 3)]
    out["by_gap"] = rows; wcsv(RES / "by_gap.csv", rows)
    rows = [{"noise": float(s), "delay": d, **(pair(s * z, d) if s != 1 else out["main"][f"delay{d}"])} for s in (.5, 1, 1.5, 2, 2.5, 3) for d in (0, 3)]
    out["by_noise"] = rows; wcsv(RES / "by_noise.csv", rows)
    rows = [{"speed_pct": int(round(100 * s)), "delay": d, **(pair(z, d, speed=s) if s != SLOW else out["main"][f"delay{d}"])} for s in (.05, .1, .2, .5) for d in (0, 3)]
    out["by_speed"] = rows; wcsv(RES / "by_speed.csv", rows)
    # 数える刻みの数を変える（主な場）
    rows = []
    for d in (0, 3):
        A, B = switch(z, d)["value"], switch(z, d, GAP)["value"]
        for end in (125, 150, 200, 300):
            a, c = span(A[:end + 1]), span(B[:end + 1]); rows.append({"delay": d, "ticks": end - 100, "span_none": band(a), "span_band": band(c), "wider_pct": [100 * (v - 1) for v in ratio_band(c, a)]})
        if d == 0:
            keep = {"delay0_none": A[:, 0], "delay0_band": B[:, 0]}
        else:
            keep.update({"delay3_none": A[:, 0], "delay3_band": B[:, 0]})
    del A, B; out["by_window"] = rows; wcsv(RES / "by_window.csv", rows)
    out["remake"] = []
    for s in SEEDS:
        x = make_noise(s); r = {"seed": s}
        for d in (0, 3):
            p = pair(x, d); r[f"fewer_pct{d}"], r[f"wider_pct{d}"] = p["fewer_pct"], p["wider_pct"]
        out["remake"].append(r)
    dump("a3308_main.json", out)
    wcsv(DATA / "run1_paths.csv", [{"tick": t, **{k: float(v[t]) for k, v in keep.items()}} for t in range(301)])

    none, wide = dict(color=BROWN, edgecolor=BROWN), dict(color="white", edgecolor=BROWN, lw=1.6)
    pick = [r for r in out["by_delay"] if r["delay"] in (0, 1, 3, 6, 10)]
    # ---- 図1 ----
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.5)); w = .38
    for a, ks, yl, top, tt in ((ax[0], ("moves_none", "moves_band"), "入れかえの回数（200刻み）", 185, "入れかえの回数"), (ax[1], ("span_none", "span_band"), "値の上下の幅（200刻みの最大−最小）", 35, "値の上下の幅")):
        for i, r in enumerate(pick):
            for k, dx, st, nm in ((ks[0], -w / 2, none, "線の幅なし"), (ks[1], w / 2, wide, "線の幅±3")):
                a.bar(i + dx, r[k][0], w * .92, label=nm if i == 0 else None, **st); bars(a, i + dx, r[k]); a.text(i + dx, r[k][0] + top * .015, lab(r[k][0], 1), ha="center", fontsize=9)
        a.set_xticks(range(len(pick))); a.set_xticklabels([str(r["delay"]) for r in pick]); a.set_xlabel("遅れ（刻み）"); a.set_ylabel(yl); a.set_ylim(0, top); a.set_title(tt, fontsize=12)
    ax[0].legend(frameon=False, fontsize=10, loc="upper right"); fig.suptitle("線に±3の幅を持たせたときの変わり方は、遅れが長いほど小さい（ぶれ1）", y=1.0, fontsize=12.5); fig.tight_layout()
    save(fig, "a3308_counts_and_spans.png", SRC)
    # ---- 図2 ----
    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.3)); st = {0: dict(ls="--", marker="s", mfc="white"), 3: dict(ls="-", marker="o")}
    for a, k, yl, tt, top in ((ax[0], "fewer_pct", "入れかえが減る割合（%）", "減る割合は、ぶれ2と2.5の間で順が入れかわる", 80), (ax[1], "wider_pct", "上下の幅が広がる割合（%）", "広がる割合の順は、試した範囲では変わらない", 100)):
        for d in (0, 3):
            r = [x for x in out["by_noise"] if x["delay"] == d]; a.plot([x["noise"] for x in r], [x[k][0] for x in r], color=INK, lw=1.5, ms=6.5, label=f"遅れ{d}刻み", **st[d])
            for x in r:
                bars(a, x["noise"], x[k])
        a.set_xlabel("測りのぶれ（標準偏差）"); a.set_ylabel(yl); a.set_ylim(0, top); a.set_xlim(.3, 3.2); a.set_xticks((.5, 1, 1.5, 2, 2.5, 3)); a.set_title(tt, fontsize=11.5)
    ax[0].legend(frameon=False, fontsize=10, loc="lower right"); fig.tight_layout()
    save(fig, "a3308_by_noise.png", SRC)
    # ---- 図3 ----
    fig, ax = plt.subplots(2, 1, figsize=(9.6, 5.4), sharex=True, sharey=True); t = np.arange(101, 201)
    for a, d in zip(ax, (0, 3)):
        a.plot(t, keep[f"delay{d}_none"][101:201], color=BROWN, lw=1.9, label="線の幅なし"); a.plot(t, keep[f"delay{d}_band"][101:201], "o-", color=BROWN, lw=.9, ms=3.6, mfc="white", mew=.9, label="線の幅±3")
        for y in (37, 43):
            a.axhline(y, color=INK, ls=":", lw=1, label="幅±3の線（37と43）" if y == 37 else None)
        a.set_ylabel("値"); a.set_title(f"遅れ{d}刻み", fontsize=11, loc="left"); a.set_ylim(27, 53); a.set_xlim(101, 200)
    ax[1].set_xlabel("刻み"); ax[0].legend(frameon=False, fontsize=9.5, ncol=3, loc="upper right", bbox_to_anchor=(1, 1.2))
    fig.suptitle("遅れ3刻みでは、線の幅なしでも値が37と43の外まで上下している（1回目）", y=.99, fontsize=12.5); fig.tight_layout()
    save(fig, "a3308_paths.png", SRC, y=0.0)


if __name__ == "__main__":
    main()
