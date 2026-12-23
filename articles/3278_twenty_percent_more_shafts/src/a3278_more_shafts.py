"""記事3278：軸を2割多く用意したときの、残る穴と残る軸"""
import csv, json, resource, time
from common import *

SRC = "出典：作成者が置いた架空の穴と軸（乱数の種 3273）"
SEEDS = [327301, 327302, 327303, 327304, 327305]
OUT = {}


def pack(t):
    """値・幅の下・幅の上を並べて残す"""
    return [float(x) for x in t]


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n"); w.writeheader()
        for x in rows:
            w.writerow({k: repr(round(v, 6)) if isinstance(v, float) else v for k, v in x.items()})


def check():
    got = rounded(field_check())
    OUT["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    print("共通の場の確かめ", got == FIELD_EXPECTED, flush=True)


def finish(name, t0):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(OUT, f, ensure_ascii=False, indent=1)
    print("%.0f秒 最大%dMB" % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024))


def remake(rows):
    """作り直しの値と、いちばん小さい値・大きい値"""
    OUT["remake"] = {"runs": rows, "range": {k: [min(x[k] for x in rows), max(x[k] for x in rows)] for k in list(rows[0])[1:]}}


def say(x, nd):
    """図の中の数字（四捨五入）"""
    return "%.*f" % (nd, round_half_up(x, nd))


def even(H, A, g=MAIN, reach=REACH):
    """等しい幅の g 組に分け、同じ番号どうしで組む"""
    c = even_cuts(g, reach); return pair_up(H, A, by_cuts(H, c), by_cuts(A, c), g)


def sd(P):
    return sd_of(*[x.sum() for x in gap_sums(P)])


def left(P):
    return float(left_pct(P).mean())


def formula(g=MAIN, reach=REACH, sd_shaft=SD_SHAFT, blur=0.0, more=1.0):
    """個数がとても多いときの、すき間の散らばりと残る穴の割合（%）。
    測った値＝本当の寸法＋ぶれ（標準偏差 blur）で組に分ける。more は穴1個あたりの軸の数"""
    cuts = even_cuts(g, reach); dens = lambda z: math.exp(-z * z / 2) / math.sqrt(2 * math.pi)

    def part(s):
        S = math.hypot(s, blur); b = (s / S) ** 2; z = [-math.inf] + [x / S for x in cuts] + [math.inf]; out = []
        for lo, hi in zip(z[:-1], z[1:]):
            p = below(hi) - below(lo); d0, d1 = dens(lo), dens(hi); m = (d0 - d1) / p
            q = 1 + ((lo * d0 if d0 else 0) - (hi * d1 if d1 else 0)) / p
            out.append((p, b * S * m, b * b * S * S * (q - m * m) + s * s * (1 - b)))   # 割合・本当の寸法の平均・分散
        return np.array(out).T
    (ph, mh, vh), (pa, ma, va) = part(SD_HOLE), part(sd_shaft); w = np.minimum(ph, more * pa); m = mh - ma; mean = (w * m).sum() / w.sum()
    return {"sd": float(math.sqrt((w * (vh + va + (m - mean) ** 2)).sum() / w.sum())), "left_pct": float(100 * (ph - w).sum())}

MORE = 200


def with_more(A, A2, k):
    """場の軸1,000本に、足す軸の頭の k 本を足す"""
    return np.concatenate([A, A2[:, :k]], 1)


def left_shafts(P):
    """残る軸の本数（回ごと）"""
    return P["na"].sum(1) - P["made"].sum(1)


def times(a, b):
    return a / b


def main():
    t0 = time.time(); check(); H, A = make_field(); A2 = more_parts()[1]; P = even(H, A); p0 = left_pct(P)
    # ---- 足す本数 ----
    rows = []; ks = (0, 100, 127, 200, 300, 400, 500)
    for k in ks:
        Q = even(H, with_more(A, A2, k)); v = left_pct(Q); q = formula(more=1 + k / PARTS); h = mean_band(v); s = mean_band(left_shafts(Q))
        rows.append({"more_shafts": k, "left_holes_pct": h[0], "low": h[1], "high": h[2], "left_holes_pct_formula": q["left_pct"], "left_shafts": s[0], "sd": sd(Q), "sd_formula": q["sd"], "lots_no_hole_left_pct": float(100 * (v == 0).mean())})
        if k in (0, 127, MORE):
            nh, nm, na = [Q[c].mean(0).tolist() for c in ("nh", "made", "na")]
            OUT["by_group_%d" % k] = {"holes": nh, "shafts": na, "made": nm, "left_holes": [x - y for x, y in zip(nh, nm)], "left_shafts": [x - y for x, y in zip(na, nm)]}
        if k == MORE:
            OUT["main"] = {"left_holes_before": pack(mean_band(p0)), "left_holes_after": pack(h), "one_over": pack(boot_band(times, p0, v)), "left_shafts_before": pack(mean_band(left_shafts(P))), "left_shafts_after": pack(s),
                           "left_shafts_more": pack(mean_band(left_shafts(Q) - left_shafts(P))), "left_holes_fewer": pack(mean_band(10 * (p0 - v))), "sd_before": pack(boot_band(sd_of, *gap_sums(P))), "sd_after": pack(boot_band(sd_of, *gap_sums(Q)))}
            write_csv(DATA / "left_by_lot.csv", [{"lot": i + 1, "left_holes_before": int(a), "left_holes_after": int(b)} for i, (a, b) in enumerate(zip(P["nh"].sum(1) - P["made"].sum(1), Q["nh"].sum(1) - Q["made"].sum(1)))])
    OUT["by_more"] = rows; write_csv(RES / "by_more_shafts.csv", rows)
    c = even_cuts(); r = share_in(c, SD_HOLE) / share_in(c, SD_SHAFT)
    a, b = formula()["left_pct"], formula(more=1.2)["left_pct"]
    OUT["formula"] = {"left_before": a, "left_after": b, "one_over": a / b, "more_shafts_for_zero": float(PARTS * (r.max() - 1)), "chance_part_before": OUT["main"]["left_holes_before"][0] - a, "chance_part_after": OUT["main"]["left_holes_after"][0] - b}
    print("主", round(time.time() - t0), flush=True)
    # ---- 置き方を変える ----
    B = with_more(A, A2, MORE); cs = []
    for nm, w, sa in [("3組", dict(g=3), 1.3), ("10組", dict(g=10), 1.3)] + [("等分する範囲±%g" % x, dict(reach=x), 1.3) for x in (1.5, 2.5, 3, 4)] + [("軸の散らばり1.0", {}, 1.0)]:
        x, y = [left(even(H, u * (sa / SD_SHAFT), **w)) for u in (A, B)]; f = [formula(more=q, sd_shaft=sa, **w)["left_pct"] for q in (1, 1.2)]
        cs.append({"case": nm, "before": x, "after": y, "one_over": x / y, "before_formula": f[0], "after_formula": f[1]})
    OUT["cases"] = cs; write_csv(RES / "cases.csv", cs); re = []; del B
    for s in SEEDS:
        H, A = make_field(s); A2 = more_parts(s)[1]; x, Q = left(even(H, A)), even(H, with_more(A, A2, MORE)); y = left(Q)
        re.append({"seed": s, "left_before": x, "left_after": y, "one_over": x / y, "left_shafts_more": float(left_shafts(Q).mean() - 10 * x)})
    remake(re); m = OUT["main"]
    # ---- 図1：残る穴と残る軸 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.9)); w = dict(color="w", edgecolor=BLUE, lw=1.6)
    for x, v, mk in ((0, 10 * np.array(m["left_holes_before"]), "o"), (1, 10 * np.array(m["left_holes_after"]), "o"), (2.6, m["left_shafts_before"], "s"), (3.6, m["left_shafts_after"], "s")):
        ax.bar(x, v[0], .62, **w); ax.errorbar(x, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], marker=mk, ms=9, mfc="w", mec=BLUE, mew=1.6, ecolor=INK, elinewidth=1, capsize=3, zorder=4); ax.text(x, v[0] + 9, say(v[0], 1) + ("個" if mk == "o" else "本"), ha="center")
    ax.set_xticks([0, 1, 2.6, 3.6], ["軸1,000本", "軸1,200本"] * 2); ax.set(ylim=(0, 275), ylabel="相手がなくて残る数（1回あたり）")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], ls="none", marker=k, ms=9, mfc="w", mec=BLUE, mew=1.6, label=l) for k, l in (("o", "残る穴（1,000個のうち）"), ("s", "残る軸"))], frameon=False, loc="upper left")
    ax.set_title("軸を200本足すと、残る穴は減り、残る軸は増える"); save(fig, "a3278_holes_and_shafts.png", SRC + "。−2〜+2を等分した5組、4,000回の平均。白抜きは残る部品")
    # ---- 図2：足す本数 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.9)); X = [r["more_shafts"] for r in rows]; Y = [r["left_holes_pct"] for r in rows]
    n = np.arange(0, 501, 5); ax.plot(n, [formula(more=1 + k / PARTS)["left_pct"] for k in n], color=GRAY, lw=2, label="式の残り（個数がとても多いとき）")
    ax.plot(X, Y, ls="none", marker="o", ms=9, mfc="w", mec=BLUE, mew=1.8, label="数えた残り", zorder=4, clip_on=False)
    for p, q in zip(X, Y): ax.text(p + 9, q + .3, "%d本：%s%%" % (p, say(q, 2)) if p else "足さない：%s%%" % say(q, 2), fontsize=10)
    ax.set(ylim=(0, 14.5), xlim=(-12, 590), xlabel="足す軸の本数（1,000本に足す分）", ylabel="残る穴の割合（%）"); ax.legend(frameon=False)
    ax.set_title("足りない127本を足しても、残る穴はなくならない"); save(fig, "a3278_by_more.png", SRC + "。−2〜+2を等分した5組、4,000回の平均")
    # ---- 図3：組ごとの内わけ ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True); x = np.arange(5)
    for z, k, tt in zip(ax, (0, MORE), ("軸1,000本", "軸1,200本")):
        d = OUT["by_group_%d" % k]
        for off, lf, mk in ((-.2, "left_holes", "o"), (.2, "left_shafts", "s")):
            z.bar(x + off, d["made"], .36, color=BLUE); z.bar(x + off, d[lf], .36, bottom=d["made"], **w); z.plot(x + off, np.array(d["made"]) + d[lf] + 9, ls="none", marker=mk, ms=6, mfc="w", mec=BLUE, mew=1.4)
        z.set_xticks(x, ["組%d" % (i + 1) for i in x]); z.set_title(tt); z.set_ylim(0, 370)
    from matplotlib.patches import Patch
    ax[0].set_ylabel("1回あたりの数")
    fig.legend(handles=[Patch(color=BLUE, label="組んだ分"), Patch(fc="w", ec=BLUE, lw=1.6, label="残る分")] + [Line2D([], [], ls="none", marker=k, ms=7, mfc="w", mec=BLUE, mew=1.4, label=l) for k, l in (("o", "左の棒：穴"), ("s", "右の棒：軸"))], frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.05))
    fig.suptitle("残る穴は真ん中の3組、残る軸は両端の組から出る（軸1,000本のとき）", fontsize=12.5); fig.tight_layout(); save(fig, "a3278_by_group.png", SRC + "。組1は寸法が小さい側、組5は大きい側。4,000回の平均", y=-.06)
    finish("a3278_main.json", t0)


if __name__ == "__main__":
    main()
