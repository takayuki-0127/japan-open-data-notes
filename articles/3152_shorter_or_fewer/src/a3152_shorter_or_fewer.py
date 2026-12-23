"""3152 線の長さの合計が短くなるように入れかえると、交差を直接減らしたときより、残る交差は何か所多いのか？（図の線の交差）

共通の場（場の種3141）で、同じ始めの並び・同じ2つの丸を、交差で決める入れかえと長さで決める入れかえに使う。作り直しの種は 314101〜314105。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import BLUE, ORANGE, INK, PURPLE, DATA, RES, save

R = c.round_half_up
REDO = (314101, 314102, 314103, 314104, 314105)


def B(v, nd=4):
    """図ごとの値の平均と幅［平均, 下, 上］"""
    return [R(z, nd) for z in c.mean_band(v)]


def P(a, b, nd=4):
    """合計どうしの割合（%）と幅［値, 下, 上］"""
    return [R(100 * z, nd) for z in c.ratio_band(a, b)]


def swing(v, nd=4):
    """1枚ごとの散らばり（10%点・真ん中・90%点・最小・最大）"""
    return dict(zip(("q10", "median", "q90", "min", "max"), [R(z, nd) for z in (c.q_inv(v, .1), c.q_inv(v, .5), c.q_inv(v, .9), np.min(v), np.max(v))]))


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(head) + "\n")
        for r in rows:
            f.write(",".join(str(z) for z in r) + "\n")


def check():
    got = c.rounded(c.field_check())
    assert got == c.FIELD_EXPECTED
    return {"expected": c.FIELD_EXPECTED, "got": got, "all_equal": got == c.FIELD_EXPECTED}


SRC = "出典：作成者が置いた架空のデータ（記事3152）。乱数の種 3141"
MORE = 903141                                    # 長さで入れかえた後、続けて試す2つの丸の種


def draw(ax, S, E, place, color, bold=None, lw=1.0):
    """1枚の図を描く。bold は太い線にする、2つの丸の組。その線の上の交差に×を付け、付けた数を返す"""
    X = S / c.UNIT; q = X[place]
    for u, v in E:
        if bold is None or {int(u), int(v)} != set(map(int, bold)):
            ax.plot(*q[[u, v]].T, color=color, lw=lw, zorder=1)
    n = 0
    if bold is not None:
        a, b = q[bold[0]], q[bold[1]]; ax.plot(*np.stack([a, b]).T, color=INK, lw=2.6, zorder=2)
        for u, v in E:
            side = np.stack([b - a, q[u] - q[v]], 1)
            if len({int(u), int(v), int(bold[0]), int(bold[1])}) == 4 and abs(np.linalg.det(side)) > 1e-9:      # 平行な線は交わらない
                s, t = np.linalg.solve(side, q[u] - a)
                if 1e-6 < s < 1 - 1e-6 and 1e-6 < t < 1 - 1e-6:
                    n += 1; ax.plot(*(a + s * (b - a)), "x", color=INK, ms=7, mew=1.6, zorder=4)
    ax.plot(*q.T, "o", color=INK, ms=5.5, zorder=3); ax.set_aspect("equal"); ax.axis("off")
    return n


def field(m=40, kind="random", S=None, seed=c.FIELD_SEED, moves=1500):
    """つながり・始めの並び・表・試す2つの丸"""
    if kind == "columns":
        return c.links_columns(m, seed=seed), c.start_columns(seed=seed), c.make_table(c.spots_columns()), c.tries(moves=moves, seed=seed, columns=True)
    E = {"random": lambda: c.links_random(m, seed=seed), "groups": lambda: c.links_groups(m=m, seed=seed), "center": lambda: c.links_center(m=m, seed=seed)}[kind]()
    return E, c.start_places(seed=seed), c.make_table(c.spots_circle() if S is None else S), c.tries(moves=moves, seed=seed)


def both(E, p, T, ab, marks=(1500,), TL=None):
    """同じ始めの並び・同じ2つの丸で、交差で決めた並びと、長さで決めた並び"""
    return c.improve(E, p, T, *ab, goal="cross", marks=marks), c.improve(E, p, TL or T, *ab, goal="length", marks=marks)


def compare(x, y):
    """x＝交差で決めた後の交差、y＝長さで決めた後の交差（図ごと）"""
    return {"by_crossings": B(x), "by_length": B(y), "difference": B(y - x), "more_pct": [R(100 * (z - 1), 4) for z in c.ratio_band(y, x)], "figures_more_same_fewer_pct": [R(100 * v.mean(), 4) for v in (y > x, y == x, y < x)]}


def naive(E, p, T, ab, q, figs=3):
    """確かめ：頭の3枚を、線の長さを1本ずつ足し直す素朴な作りで1,500回入れかえ、並びが同じか"""
    S = c.spots_circle(); L = lambda z, e: sum(int(np.rint(np.hypot(*((S[z[u]] - S[z[v]]) / c.UNIT)) * c.UNIT)) for u, v in e)
    for f in range(figs):
        z = p[f].copy(); now = L(z, E[f])
        for s in range(1500):
            y = z.copy(); i, j = ab[0][s, f], ab[1][s, f]; y[i], y[j] = z[j], z[i]; w = L(y, E[f])
            if w <= now:
                z, now = y, w
        assert (z == q[f]).all()
    return figs


def main():
    t0 = time.time(); out = {"field_check": check()}; marks = (100, 300, 1500, 3000, 6000); E, p, T, ab = field(moves=6000); X, Y = both(E, p, T, ab, marks); start = c.crossings(E, p, T)
    x, y = ({t: c.crossings(E, q[t], T) for t in marks} for q in (X, Y)); x0, y0 = x[1500], y[1500]; out["checked_by_recount_figures"] = naive(E, p, T, ab, Y[1500])
    out["main"] = {**compare(x0, y0), "start": B(start), "removed_pct_by_crossings": [R(100 - z, 4) for z in np.array(P(x0, start))[[0, 2, 1]]], "removed_pct_by_length": [R(100 - z, 4) for z in np.array(P(y0, start))[[0, 2, 1]]], "difference_swing": swing((y0 - x0).astype(float))}
    out["better_of_two"] = {"by_crossings_minus_better": B(x0 - np.minimum(x0, y0)), "better": B(np.minimum(x0, y0))}
    ab2 = c.tries(seed=MORE); z = c.crossings(E, c.improve(E, Y[1500], T, *ab2, marks=(1500,))[1500], T); out["length_then_crossings"] = {"crossings": B(z), "minus_3000_by_crossings": B(z - x[3000]), "crossings_by_crossings_3000": B(x[3000])}
    rows = [[t] + compare(x[t], y[t])["by_crossings"] + compare(x[t], y[t])["by_length"] + compare(x[t], y[t])["difference"] + compare(x[t], y[t])["figures_more_same_fewer_pct"] for t in marks]
    head = ["%s_%s" % (a, b) for a in ("by_crossings", "by_length", "difference") for b in ("mean", "low", "high")] + ["figures_more_pct", "figures_same_pct", "figures_fewer_pct"]; wcsv(RES / "by_moves.csv", ["moves"] + head, rows)
    pr = c.pairs_of(20); d = pr[:, 1] - pr[:, 0]; step = dict(T, size=np.minimum(d, 20 - d)); sets = []
    for name, kw in (("円・40本", {}), ("円・40本（長さを輪の上の個数で測る）", None), ("円・20本", dict(m=20)), ("円・60本", dict(m=60)), ("組に分かれる", dict(kind="groups")), ("中心に集まる", dict(kind="center")), ("格子・40本", dict(S=c.spots_grid())), ("2列・40本", dict(kind="columns"))):
        if kw == {}:
            a, b = x0, y0
        else:
            e, q, t2, s2 = field(**(kw or {})); u, v = both(e, q, t2, s2, TL=step if kw is None else None); a, b = c.crossings(e, u[1500], t2), c.crossings(e, v[1500], t2)
        r = compare(a, b); sets.append([name] + r["by_crossings"] + r["by_length"] + r["difference"] + r["figures_more_same_fewer_pct"] + r["more_pct"])
    wcsv(RES / "settings.csv", ["setting"] + head + ["more_pct", "more_low", "more_high"], sets)
    out["settings"] = {r[0]: {"by_crossings": r[1], "by_length": r[4], "difference": r[7:10], "figures_more_same_fewer_pct": r[10:13], "more_pct": r[13:16]} for r in sets}
    redo = []
    for s in REDO:
        e, q, t2, s2 = field(seed=s); u, v = both(e, q, t2, s2); r = compare(c.crossings(e, u[1500], t2), c.crossings(e, v[1500], t2)); redo.append([s, r["by_crossings"][0], r["by_length"][0]] + r["difference"] + r["figures_more_same_fewer_pct"])
    wcsv(RES / "redo.csv", ["seed", "by_crossings", "by_length", "difference", "low", "high", "figures_more_pct", "figures_same_pct", "figures_fewer_pct"], redo)
    out["redo"] = {"difference": [min(r[3] for r in redo), max(r[3] for r in redo)], "figures_fewer_pct": [min(r[8] for r in redo), max(r[8] for r in redo)]}
    (RES / "a3152_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    wcsv(DATA / "figures_crossings.csv", ["figure", "start", "by_crossings_1500", "by_length_1500"], [[i + 1, int(start[i]), int(x0[i]), int(y0[i])] for i in range(c.FIGS)])

    # ---- 図1：図ごとの差 ----
    g = y0 - x0; k = np.arange(g.min(), g.max() + 1); fig, ax = plt.subplots(figsize=(8.8, 4.6)); h = np.array([(g == v).sum() for v in k]); ax.bar(k, h, .85, color="white", edgecolor=INK, lw=.8)
    ax.axvline(0, color=INK, ls=":", lw=1.4); w = out["main"]["figures_more_same_fewer_pct"]; top = h.max() * 1.3; ax.set_ylim(0, top); lim = max(-k[0], k[-1]) + 1; ax.set_xlim(-lim, lim)
    ax.text(-lim * .95, top * .93, "長さで決めた方が少ない\n%.1f%%の図" % w[2], va="top", fontsize=11); ax.text(lim * .95, top * .93, "長さで決めた方が多い\n%.1f%%の図" % w[0], va="top", ha="right", fontsize=11); ax.text(lim * .03, top * .985, "同じ %.1f%%" % w[1], va="top", fontsize=10)
    ax.set_xlabel("長さで決めた後の交差 − 交差で決めた後の交差（か所）"); ax.set_ylabel("図の枚数（1,000枚のうち）"); ax.set_title("平均では長さの方が%.2fか所多いが、逆の図も3割あまりある" % R(g.mean(), 2)); save(fig, "a3152_difference.png", SRC)

    # ---- 図2：置き方を変える ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 5), sharey=True, gridspec_kw={"width_ratios": [1.5, 1]}); v = np.arange(len(sets)); plt.subplots_adjust(wspace=.06)
    ax[0].barh(v - .19, [r[1] for r in sets], .36, color=BLUE, label="交差で決めて1,500回"); ax[0].barh(v + .19, [r[4] for r in sets], .36, color=PURPLE, label="長さで決めて1,500回")
    for i, r in enumerate(sets):
        ax[0].text(r[1] + 2, i - .19, "%.1f" % R(r[1], 1), va="center", fontsize=9); ax[0].text(r[4] + 2, i + .19, "%.1f" % R(r[4], 1), va="center", fontsize=9)
    ax[0].set_yticks(v); ax[0].set_yticklabels([r[0].replace("（", "\n（") for r in sets], fontsize=10, linespacing=1.5); ax[0].invert_yaxis(); ax[0].set_xlim(0, 225); ax[0].set_xlabel("残る交差（か所、1,000枚の平均）"); ax[0].legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2)
    ax[1].errorbar([r[7] for r in sets], v, xerr=[[r[7] - r[8] for r in sets], [r[9] - r[7] for r in sets]], fmt="o", color=INK, mfc="white", capsize=3, ms=7); ax[1].axvline(0, color=INK, ls=":", lw=1.2); ax[1].set_xlim(-1, 22.5); ax[1].set_xlabel("長さで決めた方が何か所多いか（平均と幅）")
    for i, r in enumerate(sets):
        ax[1].text(r[9] + .6, i, "%.2f" % R(r[7], 2), va="center", fontsize=9.5)
    fig.suptitle("差は、円に置いたでたらめなつながりで小さく、格子と2列では大きい", y=.95); save(fig, "a3152_settings.png", SRC, y=-.06)

    # ---- 図3：差の向きが違う2枚 ----
    i, j = int(np.argmax(g == np.ceil(np.median(g[g > 0])))), int(np.argmax(g == np.floor(np.median(g[g < 0])))); fig, ax = plt.subplots(2, 2, figsize=(8.4, 8.8))
    for r, f in enumerate((i, j)):
        for s, (q, col, name, n) in enumerate(((X, BLUE, "交差で決めて", x0), (Y, PURPLE, "長さで決めて", y0))):
            draw(ax[r, s], c.spots_circle(), E[f], q[1500][f], col); ax[r, s].set_title("%d枚目・%s1,500回：交差%dか所" % (f + 1, name, n[f]), fontsize=11.5)
    fig.suptitle("上は長さで決めた方が多い図、下は少ない図（左右は同じつながり）", y=.95, fontsize=12.5); save(fig, "a3152_drawings.png", SRC, y=.08)
    print("%.1f秒" % (time.time() - t0))


if __name__ == "__main__":
    main()
