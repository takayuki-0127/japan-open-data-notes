"""3833 1枚ずつきっちり交互に23回切るともとに戻る48枚で、交互の順を2%・5%の割合で入れ違えると、残る隣は何組か（札の切り混ぜ）

24枚ずつに分け、上の山の1枚目がいちばん上に残る切り方。上と下の1枚ずつを1組とし、組の中の上下が決めた割合で逆になる。
"""
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (left_neighbours, new_decks, rng_of, mean_band, q_inv, random_neighbours, riffle, cut_many, field_check, rounded, round_half_up,
                    FIELD_EXPECTED, RUNS, CARDS, RES, DATA, save, BLUE, PURPLE, GRAY, INK, LIGHT)

NO = 3833
TIMES = 23
RATES = (.02, .05)
SRC = f"出典：作成者が置いた架空の絵札48枚（記事{NO}）。"


def band(b, nd=4):
    """(値, 幅の下, 幅の上) を四捨五入"""
    return [round_half_up(v, nd) for v in b]


def dump(out):
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **out}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def wcsv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(list(rows[0]))
        w.writerows(list(r.values()) for r in rows)


def random_decks(part, runs=RUNS, n=CARDS):
    """でたらめな山"""
    return np.argsort(rng_of(NO, part).random((runs, n)), 1)


def weave(up, low):
    """上の山と下の山を1枚ずつ交互に。上の山の1枚目がいちばん上"""
    e = np.empty((len(up), up.shape[1] * 2), up.dtype); e[:, 0::2], e[:, 1::2] = up, low
    return e


def shifted(kind, n=CARDS):
    """分け目が1枚ずれた回の並べ方（もとの場所の番号）"""
    h = n // 2; a = np.arange(n)
    if kind == "25枚と23枚・余りはいちばん下":
        return np.r_[np.c_[a[:h - 1], a[h + 1:]].ravel(), h - 1, h]
    if kind == "25枚と23枚・余りはいちばん上":
        return np.r_[0, 1, np.c_[a[2:h + 1], a[h + 1:]].ravel()]
    return np.r_[np.c_[a[:h - 1], a[h - 1:n - 2]].ravel(), n - 2, n - 1]      # 23枚と25枚・余りはいちばん下


def slip_cuts(seed, part, rate, times=TIMES, runs=RUNS, how="pair", n=CARDS, look=None):
    """交互に times 回切る。how：pair＝1組ごとに上下が逆、hand＝4回に1回だけ4倍の割合で逆、
    clump＝2組（4枚）ごとに、上2枚・下2枚とかたまる、分け目のずれ方の名前＝1回ごとに分け目がずれる。返り値：山、乱れた所の数"""
    g = rng_of(seed, part); d = new_decks(runs, n); h = n // 2; slips = np.zeros(runs, int)
    for t in range(times):
        up, low = d[:, :h], d[:, h:]
        if how in ("pair", "hand"):
            p = np.where(g.random(runs) < .25, 4 * rate, 0)[:, None] if how == "hand" else rate
            sw = g.random((runs, h)) < p; d = weave(np.where(sw, low, up), np.where(sw, up, low))
        elif how == "clump":
            sw = g.random((runs, h // 2)) < rate; e = weave(up, low); q = e.copy()
            q[:, 1::4], q[:, 2::4] = np.where(sw, e[:, 2::4], e[:, 1::4]), np.where(sw, e[:, 1::4], e[:, 2::4]); d = q
        else:
            sw = g.random((runs, 1)) < rate; d = np.where(sw, d[:, shifted(how, n)], weave(up, low))
        slips += sw.sum(1)
        if look is not None:
            look.append(left_neighbours(d))
    return d, slips


def summary(x):
    return {"left_pairs": band(mean_band(x)), "p10": int(q_inv(x, .1)), "p50": int(q_inv(x, .5)), "p90": int(q_inv(x, .9))}


def back_after(n):
    """入れ違えなしで、もとの並びに戻る回数"""
    d = new_decks(1, n); k = 0
    while True:
        d = weave(d[:, :n // 2], d[:, n // 2:]); k += 1
        if (d[0] == np.arange(n)).all():
            return k


def one_slip():
    """552組のうち1か所だけ入れ違えた全部の場合の、23回のあとの残る隣"""
    out = []
    for t in range(TIMES):
        for i in range(CARDS // 2):
            d = new_decks(1)
            for k in range(TIMES):
                d = weave(d[:, :24], d[:, 24:])
                if k == t:
                    d[0, [2 * i, 2 * i + 1]] = d[0, [2 * i + 1, 2 * i]]
            out.append(int(left_neighbours(d)[0]))
    return np.array(out)


def by_hand(rate, runs):
    """別の作り：山を1つずつ、1枚ずつ動かす"""
    g = rng_of(NO, 900); out = []
    for _ in range(runs):
        d = list(range(48))
        for _ in range(TIMES):
            o = []
            for x, y in zip(d[:24], d[24:]):
                o += [y, x] if g.random() < rate else [x, y]
            d = o
        out.append(sum(abs(x - y) == 1 for x, y in zip(d, d[1:])))
    return np.array(out)


def main():
    look = [[], []]; res = [slip_cuts(NO, i, p, look=look[i]) for i, p in enumerate(RATES)]; left = [left_neighbours(d) for d, _ in res]
    out = {"pairs_at_start": 47, "slots": TIMES * 24, "random_deck_formula": random_neighbours(), "main": []}
    for (d, s), x, p in zip(res, left, RATES):
        out["main"].append({"rate_pct": 100 * p, **summary(x), "slips_mean_formula": round(TIMES * 24 * p, 4), "slips_mean": band(mean_band(s)),
                            "all_47_decks": int((x == 47).sum()), "at_most_2_pct": round(100 * float((x <= 2).mean()), 4), "same_place_cards": band(mean_band((d == np.arange(48)).sum(1)))})
    re = np.array([[left_neighbours(slip_cuts(NO * 100 + j, i, p)[0]).mean() for i, p in enumerate(RATES)] for j in range(1, 6)])
    out["remake"] = [{"rate_pct": 100 * p, "low": round_half_up(re[:, i].min(), 4), "high": round_half_up(re[:, i].max(), 4)} for i, p in enumerate(RATES)]
    ps = (0, .001, .0025, .005, .01, .02, .03, .05, .1, .2, .5)
    rate_rows = [{"rate_pct": 100 * p, "left_pairs": b[0], "band_low": b[1], "band_high": b[2]} for i, p in enumerate(ps) for b in [band(mean_band(left_neighbours(slip_cuts(NO, 10 + i, p)[0])))]]
    ways = [("1組ごとに上下が逆（主な場）", None, None)] + [("4回に1回だけ乱れる（合計は同じ）", "hand", 30), ("きっちり2枚ずつかたまる（4枚ごとに同じ割合）", "clump", 100), ("きっちり2枚ずつかたまる（かたまりの数を主な場とそろえる）", "clump", 110),
            ("分け目がずれる：25枚と23枚・余りはいちばん下", "25枚と23枚・余りはいちばん下", 40), ("分け目がずれる：25枚と23枚・余りはいちばん上", "25枚と23枚・余りはいちばん上", 120), ("分け目がずれる：23枚と25枚・余りはいちばん下", "23枚と25枚・余りはいちばん下", 130)]
    way_rows = []
    for name, how, part in ways:
        r = {"way": name}
        for i, p in enumerate(RATES):
            x, s = (left[i], res[i][1]) if how is None else slip_cuts(NO, part + i, p * (2 if part == 110 else 1), how=how)
            b = band(mean_band(x if how is None else left_neighbours(x))); r |= {f"left_{int(100 * p)}pct": b[0], f"low_{int(100 * p)}pct": b[1], f"high_{int(100 * p)}pct": b[2], f"slips_{int(100 * p)}pct": round_half_up(s.mean(), 4)}
        way_rows.append(r)
    out["shift_10pct"] = band(mean_band(left_neighbours(slip_cuts(NO, 42, .1, how=ways[4][1])[0])))
    sizes = []
    for n in (46, 48, 50, 52, 54, 64):
        k = back_after(n); r = {"cards": n, "back_after": k, "slots": k * n // 2}
        for i, p in enumerate(RATES):
            b = band(mean_band(left[i] if n == 48 else left_neighbours(slip_cuts(NO, 70 + n + i, p, k, n=n)[0]))); r |= {f"left_{int(100 * p)}pct": b[0], f"low_{int(100 * p)}pct": b[1], f"high_{int(100 * p)}pct": b[2]}
        sizes.append(r)
    look0 = []; slip_cuts(NO, 0, 0, runs=1, look=look0)
    step = [{"cuts": k, "no_slip": 47 if k == 0 else int(look0[k - 1][0]), **{f"left_{int(100 * p)}pct": 47 if k == 0 else round_half_up(look[i][k - 1].mean(), 4) for i, p in enumerate(RATES)}} for k in range(TIMES + 1)]
    one = one_slip(); s2 = res[0][1]
    out["zero_at_22_pct"] = [round(100 * float((v[21] == 0).mean()), 4) for v in look]
    out["one_slip_all_552"] = {"mean": round_half_up(one.mean(), 4), "min": int(one.min()), "max": int(one.max()), "counts": {int(k): int((one == k).sum()) for k in np.unique(one)}}
    by_slips = [{"slips": int(k), "decks": int((s2 == k).sum()), "left_pairs": round_half_up(left[0][s2 == k].mean(), 4)} for k in range(int(s2.max()) + 1) if (s2 == k).sum() >= 100]
    out["plain_riffle_23"] = band(mean_band(left_neighbours(cut_many(new_decks(), rng_of(NO, 140), riffle, TIMES))))
    out["other_way_2pct_3000"] = band(mean_band(by_hand(.02, 3000)))
    out |= {"rates": rate_rows, "ways": way_rows, "sizes": sizes, "by_step": step, "by_slips_2pct": by_slips}
    dump(out)
    wcsv(RES / "rates.csv", rate_rows); wcsv(RES / "ways.csv", way_rows); wcsv(RES / "sizes.csv", sizes); wcsv(RES / "by_step.csv", step); wcsv(RES / "by_slips_2pct.csv", by_slips)
    wcsv(DATA / "left_pairs_counts.csv", [{"left_pairs": k, "decks_2pct": int((left[0] == k).sum()), "decks_5pct": int((left[1] == k).sum())} for k in range(48)])

    # ---- 図1：23回のあとの並び ----
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True)
    pick = [0] + [int(np.nonzero(x == int(round_half_up(x.mean(), 0)))[0][0]) for x in left]
    decks = [np.arange(48), res[0][0][pick[1]], res[1][0][pick[2]]]
    for ax, d, t, e in zip(axs, decks, ("入れ違えなし", "2%で入れ違え", "5%で入れ違え"), (True, True, False)):
        j = np.nonzero(np.abs(np.diff(d.astype(int))) == 1)[0]
        ax.plot(np.arange(1, 49), d + 1, "o", ms=5.5, color=LIGHT if e else "white", mec=BLUE, mew=1.1, zorder=2)
        for a in j:
            ax.plot([a + 1, a + 2], [d[a] + 1, d[a + 1] + 1], color=INK, lw=2.2, zorder=3)
        ax.set_title(f"{t}：残る隣{len(j)}組", fontsize=12); ax.set_xlabel("上から何枚目か")
    axs[0].set_ylabel("札の番号（始めの場所）"); fig.subplots_adjust(wspace=.08, top=.8)
    fig.suptitle("きっちり交互に23回切ったあとの並び（黒い線：残る隣）", y=.95)
    save(fig, f"a{NO}_order_after_23.png", SRC + "2%・5%は、残る隣が平均にいちばん近い組数の山のうち、番号のいちばん若いもの", y=-.03)

    # ---- 図2：回ごとの残る隣 ----
    fig, ax = plt.subplots(figsize=(9, 4.4)); k = np.arange(24)
    ax.plot(k, [r["no_slip"] for r in step], color=GRAY, lw=1.4, marker="s", ms=5, label="入れ違えなし（作りどおり）")
    ax.plot(k, [r["left_2pct"] for r in step], color=BLUE, marker="o", ms=6, lw=1.6, label="2%で入れ違え")
    ax.plot(k, [r["left_5pct"] for r in step], color=BLUE, marker="o", mfc="white", ms=6, lw=1.6, label="5%で入れ違え")
    ax.axhline(random_neighbours(), color=INK, ls=":", lw=1.2, label="でたらめな山の平均 1.96組（式）")
    for key in ("left_2pct", "left_5pct"):
        ax.text(23.35, step[-1][key] - .8, f"{step[-1][key]:.1f}", fontsize=10)
    ax.text(23.35, 46.2, "47", fontsize=10); ax.set_xlim(-.7, 25)
    ax.set_xticks(range(0, 24, 2)); ax.set_ylim(-1, 50); ax.set_xlabel("切った回数（回）"); ax.set_ylabel("残る隣の平均（組）"); ax.legend(frameon=False, fontsize=9.5, loc="upper center")
    ax.set_title("22回目までは残る隣がほとんどなく、23回目に戻る")
    save(fig, f"a{NO}_by_step.png", SRC + "20,000回の平均")

    # ---- 図3：割合と乱れ方 ----
    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.05], "wspace": .75})
    ax = axs[0]; rr = rate_rows[1:-1]; x = [r["rate_pct"] for r in rr]
    ax.plot(x, [r["left_pairs"] for r in rr], color=BLUE, marker="o", lw=1.6); ax.set_xscale("log"); ax.set_xticks([.1, .25, .5, 1, 2, 5, 10, 20]); ax.set_xticklabels(["0.1", "0.25", "0.5", "1", "2", "5", "10", "20"], fontsize=9); ax.minorticks_off()
    ax.axhline(random_neighbours(), color=INK, ls=":", lw=1.2); ax.text(.1, 3, "でたらめな山 1.96組（式）", fontsize=9)
    for r in rr:
        if r["rate_pct"] in (2, 5):
            ax.annotate(f'{r["left_pairs"]:.1f}組', (r["rate_pct"], r["left_pairs"]), (8, 6), textcoords="offset points", fontsize=10)
    ax.set_ylim(0, 50); ax.set_xlabel("1組ごとに入れ違える割合（%）"); ax.set_ylabel("23回のあとの残る隣の平均（組）"); ax.set_title("入れ違えの割合", fontsize=12)
    ax = axs[1]; y = np.arange(len(way_rows))[::-1]
    short = ["1組ごとに上下が逆（主な場）", "4回に1回だけ乱れる", "きっちり2枚ずつかたまる\n（4枚ごとに同じ割合）", "きっちり2枚ずつかたまる\n（乱れの数をそろえる）", "分け目が25・23枚\n（余りは下）", "分け目が25・23枚\n（余りは上）", "分け目が23・25枚\n（余りは下）"]
    for yy, r, nm in zip(y, way_rows, short):
        c = BLUE if "主な場" in nm else PURPLE if "かたまる" in nm else GRAY
        ax.barh(yy + .2, r["left_2pct"], .36, color=c, ec=c); ax.barh(yy - .2, r["left_5pct"], .36, color="white", ec=c, lw=1.3)
        ax.text(r["left_2pct"] + .5, yy + .2, f'{r["left_2pct"]:.1f}', va="center", fontsize=9); ax.text(r["left_5pct"] + .5, yy - .2, f'{r["left_5pct"]:.1f}', va="center", fontsize=9)
    ax.axvline(random_neighbours(), color=INK, ls=":", lw=1.2)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax.legend(handles=[Patch(fc=INK, ec=INK, label="2%"), Patch(fc="white", ec=INK, label="5%"), Line2D([], [], color=INK, ls=":", label="でたらめな山")], frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3)
    ax.set_yticks(y); ax.set_yticklabels(short, fontsize=9.5); ax.set_xlim(0, 47); ax.set_xlabel("23回のあとの残る隣の平均（組）"); ax.set_title("乱れ方の決まり（同じ2%・5%）", fontsize=12)
    save(fig, f"a{NO}_rates_and_ways.png", SRC + "20,000回の平均", y=-.1)


if __name__ == "__main__":
    main()
