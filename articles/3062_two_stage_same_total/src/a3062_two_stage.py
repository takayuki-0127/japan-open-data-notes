"""3062 30mおきに掘って物が出た穴の周りを細かく掘る2段の掘り方は、穴の合計が同じ1回だけの等間隔の掘り方より、見つかる場所の数が何%多いのか少ないのか？（試し掘りの間隔）

共通の場（場の種3057、5,000回）で、30mおきの144個を掘り、物が出た穴のまわり8か所を10mおきに掘る。
1回だけの方は、穴の合計の平均が同じになる間隔で四角く並べる。場所を土地に均しく置いたときと、4か所に集めたときを並べて数える。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3062
SRC = "出典：作成者が置いた架空のデータ（記事3062、乱数の種 3057）"
REMAKE = tuple(range(306201, 306206))      # 場を作り直す確かめの種
SPREADS = (40., 20., 10.)                  # 場所の集まりのずれ（標準偏差、m）
N1 = int(round((LAND / 30) ** 2))          # 1段目の穴の数


def m3(v):
    """回ごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def b3(fn, *cols):
    """平均どうしから fn で出す値と、回を束にした引き直しの幅"""
    return list(boot_band(fn, *cols))


def swing(v):
    """1回の振れ：10%点と90%点"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def pct(f):
    """1回ごとの割合（%）"""
    return 100. * f.mean(-1)


def rng(*k):
    return np.random.default_rng(list(k))


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（平均・下・上）、振れは2列に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list) and len(v) == 3:
                o[k], o[k + "_low"], o[k + "_high"] = v
            elif isinstance(v, list):
                o[k + "_p10"], o[k + "_p90"] = v
            else:
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(out[0]) + "\n")
        for o in out:
            f.write(",".join(f"{v:.6f}" if isinstance(v, float) else str(v) for v in o.values()) + "\n")


def err(rows, key):
    """図に付ける幅（平均と、平均からの下・上の長さ）"""
    a = np.array([r[key] for r in rows]); return a[:, 0], np.stack([a[:, 0] - a[:, 1], a[:, 2] - a[:, 0]])


def t(x, nd=2):
    return f"{round_half_up(x, nd):.{nd}f}"


def sg(x, nd=1):
    """符号つきの表示"""
    v = round_half_up(x, nd); return ("+" if v > 0 else "−" if v < 0 else "") + f"{abs(v):.{nd}f}"


EB = {"ecolor": INK, "elinewidth": 1}

def more(x, y):
    """x が y より何%多いか"""
    return 100 * (x / y - 1)


def two_stage(xy, d, u1, u2, p=OUT, ring=8):
    """30mおきの1段目と、物が出た穴のまわり10mおきの2段目（ring=8 まわり8つ、4 上下左右だけ）。
    返す値：1段目・2段目までで見つかったか［回×場所］、2段目の穴の数［回］、場所ごとの物が出た穴の数［回×場所］、2段目を掘った所［回×12×12］"""
    R, S = xy.shape[:2]; M = int(LAND / 10); d = np.broadcast_to(np.asarray(d, float), (S,))
    dx, dy, i, j = holes_near(xy, 10., d.max() / 2); hit = dx ** 2 + dy ** 2 < (d[:, None] / 2) ** 2; i, j = i % M, j % M
    co = (i % 3 == 1) & (j % 3 == 1); f1 = found_by_hole(hit & co, u1, p); r = np.broadcast_to(np.arange(R)[:, None, None], i.shape)
    on = np.zeros((R, M // 3, M // 3), bool); on[r[f1], i[f1] // 3, j[f1] // 3] = True
    fine = ~co & on[r, i // 3, j // 3]
    if ring == 4: fine &= (i % 3 == 1) | (j % 3 == 1)
    f2 = found_by_hole(hit & fine, u2, p)
    return f1.any(-1), (f1 | f2).any(-1), on.sum((1, 2)) * ring, (f1 | f2).sum(-1), on


def one(nm, xy, d, u1, u2, o, p=OUT, ring=8, full=True):
    """2段と、穴の合計の平均が同じ1回だけを、同じ場所で比べる"""
    a, b, ex, n2, _ = two_stage(xy, d, u1, u2, p, ring); s = float(LAND / np.sqrt(N1 + ex.mean()))
    n = hit_count(xy, d, s, shift=o); f = found_by_count(n, u1, p); A, B, C = a.sum(1), b.sum(1), f.sum(1)
    r = {"place": nm, "out_pct": 100 * p, "ring": ring, "holes_total": m3(N1 + ex), "one_pass_step_m": s, "two_stage_sites": m3(B), "one_pass_sites": m3(C), "diff_pct": b3(more, B, C)}
    if not full: return r
    n1 = ((u1 < p) & (np.arange(MAX_HIT) < n[..., None])).sum(-1)
    return {**r, "first_stage_sites": m3(A), "first_stage_pct": m3(pct(a)), "two_stage_pct": m3(pct(b)), "one_pass_pct": m3(pct(f)),
            "two_stage_holes_per_found": b3(lambda x, y: x / y, n2.sum(1), B), "one_pass_holes_per_found": b3(lambda x, y: x / y, n1.sum(1), C),
            "two_stage_sites_2up": m3((n2 > 1).sum(1)), "one_pass_sites_2up": m3((n1 > 1).sum(1)),
            "first_per100": m3(100 * A / N1), "second_new_per100": b3(lambda x, y: 100 * x / y, B - A, ex), "one_pass_per100": m3(100 * C / (LAND / s) ** 2)}


def extras(seed, F):
    """場面で足した乱数：2段目の穴の値、1回だけの並びの始まり、集まりの真ん中、集まりの中のずれ"""
    return (rng(seed, 4).random(F["u"].shape), rng(seed, 5).random((RUNS, 1, 2)), rng(seed, 6).random((RUNS, 4, 2)) * LAND, rng(seed, 7).standard_normal((RUNS, SITES, 2)))


def gathered(c, g, sd):
    """20か所を5か所ずつ、4つの集まりの真ん中のまわりに置く"""
    return (c[:, np.arange(SITES) % 4] + sd * g) % LAND


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    F = make_field(); u1, XY, D = F["u"], F["xy"], F["d"]; u2, o, c, g = extras(NO, F); DM = D[rng(1).permutation(SITES)]
    EVEN = "土地に均しく"; near = lambda sd: f"4か所に集まる・ずれ{int(sd)}m"
    res["main"] = [one(EVEN, XY, D, u1, u2, o)] + [one(near(sd), gathered(c, g, sd), DM, u1, u2, o) for sd in SPREADS]
    res["by_diam"] = [{"diam_m": d, **one(nm, xy, d, u1, u2, o, full=False)} for nm, xy in [(EVEN, XY)] + [(near(sd), gathered(c, g, sd)) for sd in SPREADS] for d in (10., 15., 20., 30., 40.)]
    res["other"] = [one(EVEN, XY, D, u1, u2, o, p, k) for p, k in ((.5, 4), (.2, 8), (1., 8))]
    XG = gathered(c, g, 20.)
    res["other_gathered20"] = [one(near(20.), XG, DM, u1, u2, o, p, k) for p, k in ((.5, 4), (.2, 8), (1., 8))]
    res["remake"] = []
    for sd in REMAKE:
        G = make_field(sd); v, q, c2, g2 = extras(sd, G); r = {"seed": sd, "even": one(EVEN, G["xy"], D, G["u"], v, q, full=False)["diff_pct"], "even_15m": one(EVEN, G["xy"], 15., G["u"], v, q, full=False)["diff_pct"], "even_10m": one(EVEN, G["xy"], 10., G["u"], v, q, full=False)["diff_pct"]}
        for s in SPREADS: r[f"gathered_{int(s)}m"] = one(near(s), gathered(c2, g2, s), DM, G["u"], v, q, full=False)["diff_pct"]
        res["remake"].append(r)
    json.dump(res, open(RES / "a3062_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_place.csv", res["main"]); write_csv(RES / "by_diam.csv", res["by_diam"]); write_csv(RES / "other_settings.csv", res["other"] + res["other_gathered20"])
    write_csv(DATA / "remake.csv", [{k: v for k, v in r.items()} for r in res["remake"]])

    X = np.arange(4); LB = ["土地に\n均しく", "4か所に集まる\nずれ40m", "4か所に集まる\nずれ20m", "4か所に集まる\nずれ10m"]
    # 図1：見つかる数
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for dx, k, col, h, lb in ((-.2, "two_stage_sites", PURPLE, "", "2段（30mおき＋物が出た穴のまわり8か所）"), (.2, "one_pass_sites", BLUE, "", "1回だけ（穴の合計の平均が同じ）")):
        v, e = err(res["main"], k); ax.bar(X + dx, v, .38, yerr=e, color=col, error_kw=EB, label=lb)
        for i, z in zip(X, v): ax.text(i + dx, z + .15, t(z), ha="center", fontsize=9.5)
    for i, r in enumerate(res["main"]): ax.text(i, 12.5, f"差 {sg(r['diff_pct'][0])}%" + ("\n（幅に0が入る）" if r["diff_pct"][1] <= 0 <= r["diff_pct"][2] else ""), ha="center", fontsize=11)
    ax.set_xticks(X); ax.set_xticklabels(LB); ax.set_ylim(0, 16.5); ax.set_yticks(range(0, 13, 2)); ax.set_ylabel("見つかる場所の数（20か所のうち）"); ax.set_xlabel("場所の置き方")
    ax.set_title("同じ2段でも、場所の置き方で多くも少なくもなる"); ax.legend(frameon=False, loc="upper left")
    save(fig, "a3062_two_placements.png", SRC + "。物の出る割合50%。差は2段の、1回だけとの差。縦の細い線は5,000回の平均の幅", y=-.06)

    # 図2：径ごとの差
    fig, axes = plt.subplots(1, 4, figsize=(11, 4.3), sharey=True); K = np.arange(5)
    for ax, nm, tt in zip(axes, [r["place"] for r in res["main"]], LB):
        r = [z for z in res["by_diam"] if z["place"] == nm]; v, e = err(r, "diff_pct"); ax.bar(K, v, .7, yerr=e, color=PURPLE, error_kw=EB, label="2段の、1回だけとの差")
        for i, z in enumerate(r): ax.text(i, max(z["diff_pct"][2], 0) + 2.5, sg(z["diff_pct"][0]), ha="center", fontsize=8)
        ax.axhline(0, color=INK, ls=":", lw=1.2); ax.set_xticks(K); ax.set_xticklabels(["10", "15", "20", "30", "40"]); ax.set_xlabel("場所の径（m）"); ax.set_title(tt, fontsize=11)
    axes[0].set_ylabel("見つかる数の差（2段の、1回だけとの差、%）"); axes[0].legend(frameon=False, loc="upper left", fontsize=9); axes[0].set_ylim(-19, 110)
    fig.suptitle("場所の置き方と径ごとの、2段と1回だけの差", fontsize=13); fig.tight_layout()
    save(fig, "a3062_by_diameter.png", SRC + "。20か所とも同じ径。物の出る割合50%。縦の細い線は引き直しの幅")

    # 図3：1回目の土地
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.7))
    for ax, xy, d, tt in ((axes[0], XY, D, "土地に均しく"), (axes[1], XG, DM, "4か所に集まる（ずれ20m）")):
        _, b, ex, _, on = two_stage(xy, d, u1, u2)
        for k in range(SITES):
            for ox in (-LAND, 0, LAND):
                for oy in (-LAND, 0, LAND): ax.add_patch(plt.Circle(xy[0, k] + (ox, oy), d[k] / 2, fc=PURPLE if b[0, k] else "none", ec=PURPLE, alpha=.55 if b[0, k] else 1, lw=1.1))
        q = np.arange(12) * 30 + 15; ax.scatter(*np.meshgrid(q, q), s=9, color=INK, zorder=3)
        i, j = np.nonzero(on[0]); R = [(x, y) for x in (-10, 0, 10) for y in (-10, 0, 10) if x or y]
        P = np.array([(30 * a + 15 + x, 30 * c0 + 15 + y) for a, c0 in zip(i, j) for x, y in R]); ax.scatter(P[:, 0], P[:, 1], s=9, facecolors="white", edgecolors=INK, linewidths=.7, zorder=3)
        ax.set_xlim(0, LAND); ax.set_ylim(0, LAND); ax.set_aspect("equal"); ax.set_xticks(range(0, 361, 60)); ax.set_yticks(range(0, 361, 60)); ax.set_xlabel("m"); ax.set_title(f"{tt}：2段目{int(ex[0])}個、見つかった{int(b[0].sum())}か所", fontsize=11)
    H = [plt.Line2D([], [], ls="none", marker="o", ms=11, mfc=PURPLE, mec=PURPLE, alpha=.55, label="見つかった場所"), plt.Line2D([], [], ls="none", marker="o", ms=11, mfc="none", mec=PURPLE, label="見落とした場所"),
         plt.Line2D([], [], ls="none", marker="o", ms=4, color=INK, label="1段目の穴"), plt.Line2D([], [], ls="none", marker="o", ms=4, mfc="white", mec=INK, label="2段目の穴")]
    fig.legend(handles=H, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.02)); fig.suptitle("2段の掘り方の例（1回目の土地。1つの例なので、多い少ないは読めない）", fontsize=13); fig.tight_layout(rect=(0, .06, 1, 1))
    save(fig, "a3062_land_example.png", SRC + "。360m四方。物の出る割合50%", y=-.04)

    # 図4：100個あたり
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for dx, k, col, h, lb in ((-.27, "first_per100", PURPLE, "", "2段の1段目（30mおき）"), (0, "second_new_per100", PURPLE, "//", "2段の2段目で新しく見つかった分"), (.27, "one_pass_per100", BLUE, "", "1回だけ")):
        v, e = err(res["main"], k); ax.bar(X + dx, v, .26, yerr=e, color=col, hatch=h, edgecolor="white", error_kw=EB, label=lb)
        for i, z in zip(X, v): ax.text(i + dx, z + .3, t(z), ha="center", fontsize=9)
    ax.set_xticks(X); ax.set_xticklabels(LB); ax.set_ylim(0, 15); ax.set_ylabel("穴100個あたりの見つかる場所の数"); ax.set_xlabel("場所の置き方"); ax.set_title("2段目で新しく見つかる数は、場所の置き方で変わる"); ax.legend(frameon=False, loc="upper left")
    save(fig, "a3062_per_100_holes.png", SRC + "。物の出る割合50%。縦の細い線は5,000回の平均の幅", y=-.06)
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
