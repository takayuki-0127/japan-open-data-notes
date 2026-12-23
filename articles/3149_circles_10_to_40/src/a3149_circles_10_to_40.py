"""3149 線を40本のまま、丸を10個から40個に増やして円の上に並べると、交差は減るのか、増えるのか、何割なのか？（図の線の交差）

共通の場（場の種3141）で、丸の数ごとに始めの並びと1,500回入れかえた後の交差を数える。作り直しの種は 314101〜314105。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import BLUE, ORANGE, GRAY, INK, DATA, RES, save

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


SRC = "出典：作成者が置いた架空のデータ（記事3149）。乱数の種 3141"
SIZES = (10, 15, 20, 30, 40)
GRIDS = ((10, 2, 5), (20, 4, 5), (40, 5, 8))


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


def formula(n, m=40):
    """円の上のでたらめな並びの交差の平均。m 本の線の組のうち、丸を共有しない組の3分の1"""
    k = n * (n - 1) // 2; apart = (n - 2) * (n - 3) // 2      # ある線と丸を共有しない組の数
    return m * (m - 1) / 2 * apart / (k - 1) / 3


def field(n, m=40, seed=c.FIELD_SEED, S=None, marks=(1500,)):
    """始めの図と、入れかえた後の図の、図ごとの交差の数"""
    E, p, T = c.links_random(m, n, seed), c.start_places(n, seed), c.make_table(c.spots_circle(n) if S is None else S)
    q = c.improve(E, p, T, *c.tries(n, max(marks), seed), marks=marks)
    return {0: c.crossings(E, p, T), **{t: c.crossings(E, q[t], T) for t in marks}}, E, {0: p, **q}


def change(x, y):
    """別々のつながりの図どうしで、x は y より何%多いか（少なければ負）と幅。2つの平均の幅を合わせる"""
    r = x.mean() / y.mean(); h = 1.96 * r * np.hypot(x.std(ddof=1) / x.mean(), y.std(ddof=1) / y.mean()) / len(x) ** .5
    return [R(100 * z, 4) for z in (r - 1, r - 1 - h, r - 1 + h)]


def apart_pairs(E):
    """図ごとの、丸を共有しない線の組の数"""
    m = E.shape[1]; i, j = np.triu_indices(m, 1); a, b = E[:, i], E[:, j]
    return (~(a[..., :, None] == b[..., None, :]).any((2, 3))).sum(1)


def main():
    t0 = time.time(); out = {"field_check": check()}; V, L, Q, rows = {}, {}, {}, []
    for n in SIZES:
        V[n], L[n], Q[n] = field(n, marks=(1500, 6000) if n in (10, 40) else (1500,))
        s, z, ap = V[n][0], V[n][1500], apart_pairs(L[n])
        rows.append([n, R(80 / n, 4), R(formula(n), 4)] + B(s) + B(z) + P(z, s) + [R(ap.mean(), 4), R(100 * s.sum() / ap.sum(), 4), R(100 * z.sum() / ap.sum(), 4)])
    wcsv(RES / "by_circles.csv", ["circles", "lines_per_circle", "formula_start", "start", "start_low", "start_high", "after1500", "after_low", "after_high", "after_pct_of_start", "pct_low", "pct_high", "pairs_apart", "crossing_pct_of_apart_start", "crossing_pct_of_apart_after"], rows)
    out["by_circles"] = {r[0]: {"start": r[3:6], "formula": r[2], "after1500": r[6:9], "after_pct_of_start": r[9:12], "swing_start": swing(V[r[0]][0]), "swing_after": swing(V[r[0]][1500])} for r in rows}
    f = {n: formula(n) for n in SIZES}
    out["main"] = {"start_40_vs_10_pct": change(V[40][0], V[10][0]), "formula_40_vs_10_pct": R(100 * (f[40] / f[10] - 1), 4), "after_40_vs_10_pct": change(V[40][1500], V[10][1500]),
                   "start_20_vs_10_pct": change(V[20][0], V[10][0]), "start_40_vs_20_pct": change(V[40][0], V[20][0]), "formula_100_circles": R(formula(100), 4), "formula_limit": 260}
    out["moves_6000"] = {n: B(V[n][6000]) for n in (10, 40)}; out["moves_6000"]["40_vs_10_pct"] = change(V[40][6000], V[10][6000])
    redo = []
    for s in REDO:
        a, b = field(10, seed=s)[0], field(40, seed=s)[0]
        redo.append([s] + [R(x.mean(), 4) for x in (a[0], b[0], a[1500], b[1500])] + change(b[0], a[0]) + change(b[1500], a[1500]))
    wcsv(RES / "redo.csv", ["seed", "start_10", "start_40", "after_10", "after_40", "start_change_pct", "start_low", "start_high", "after_change_pct", "after_low", "after_high"], redo)
    out["redo"] = {"start_change_pct": [min(r[5] for r in redo), max(r[5] for r in redo)], "after_change_pct": [min(r[8] for r in redo), max(r[8] for r in redo)]}
    sets = [["circle", 40] + [R(V[n][t].mean(), 4) for t in (0, 1500) for n in (10, 20, 40)] + out["main"]["start_40_vs_10_pct"] + out["main"]["after_40_vs_10_pct"]]
    for name, m in (("circle", 20), ("circle", 30), ("grid", 40)):
        v = {n: field(n, m, S=c.spots_grid(r, k) if name == "grid" else None)[0] for n, r, k in GRIDS}
        sets.append([name, m] + [R(v[n][t].mean(), 4) for t in (0, 1500) for n in (10, 20, 40)] + change(v[40][0], v[10][0]) + change(v[40][1500], v[10][1500]))
    wcsv(RES / "settings.csv", ["layout", "lines", "start_10", "start_20", "start_40", "after_10", "after_20", "after_40", "start_change_pct", "start_low", "start_high", "after_change_pct", "after_low", "after_high"], sets)
    out["settings"] = {"%s_%d" % (r[0], r[1]): {"start_10_20_40": r[2:5], "after_10_20_40": r[5:8], "start_change_pct": r[8:11], "after_change_pct": r[11:14]} for r in sets}
    (RES / "a3149_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    wcsv(DATA / "figures_crossings.csv", ["figure"] + ["%s_%d" % (k, n) for n in SIZES for k in ("start", "after1500")], [[i + 1] + [int(V[n][t][i]) for n in SIZES for t in (0, 1500)] for i in range(c.FIGS)])

    # ---- 図1：丸の数と交差 ----
    fig, ax = plt.subplots(figsize=(8.6, 4.9)); x = np.arange(10, 41)
    ax.plot(x, [formula(n) for n in x], color=GRAY, ls="--", lw=1.6, label="式（でたらめな並び）", zorder=1)
    for t, col, name, dy in ((0, ORANGE, "でたらめな始めの並び", 9), (1500, BLUE, "1,500回入れかえた後", 9)):
        y = [V[n][t].mean() for n in SIZES]; ax.plot(SIZES, y, "o" if t == 0 else "o-", color=col, ms=8, lw=1.8, label=name)
        for n, v in zip(SIZES, y):
            ax.text(n, v + dy, "%.1f" % R(v, 1), ha="center", fontsize=10)
    ax.set_xticks(SIZES); ax.set_xlim(8, 42); ax.set_ylim(0, 270); ax.set_xlabel("円の上に並べた丸の数（線はどれも40本）"); ax.set_ylabel("交差の数（か所、1,000枚の平均）")
    ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3); ax.set_title("始めの並びでは丸が多いほど増え、入れかえた後では逆に減る"); save(fig, "a3149_by_circles.png", SRC, y=-.09)

    # ---- 図2：1枚目の図 ----
    fig, ax = plt.subplots(2, 2, figsize=(8.4, 8.8))
    for i, n in enumerate((10, 40)):
        for j, (t, col, name) in enumerate(((0, ORANGE, "始めの並び"), (1500, BLUE, "1,500回入れかえた後"))):
            draw(ax[i, j], c.spots_circle(n), L[n][0], Q[n][t][0], col); ax[i, j].set_title("丸%d個・%s：交差%dか所" % (n, name, V[n][t][0]), fontsize=11.5)
    fig.suptitle("線は4枚とも40本（それぞれ1枚目の図）", y=.95); save(fig, "a3149_drawings.png", SRC, y=.08)

    # ---- 図3：40個は10個より何%多いか ----
    names = ["円・40本", "円・20本", "円・30本", "格子・40本"]; fig, ax = plt.subplots(figsize=(8.8, 4.6)); X = np.arange(4)
    for d, k, col, name in ((-.2, 8, ORANGE, "でたらめな始めの並び"), (.2, 11, BLUE, "1,500回入れかえた後")):
        y = np.array([r[k:k + 3] for r in sets], float); ax.bar(X + d, y[:, 0], .38, color=col, label=name)
        ax.errorbar(X + d, y[:, 0], yerr=[y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], fmt="none", ecolor=INK, capsize=3, lw=1.1)
        for a, v in zip(X + d, y[:, 0]):
            ax.text(a, v + (5 if v > 0 else -5), "%+.1f%%" % R(v, 1), ha="center", va="bottom" if v > 0 else "top", fontsize=10)
    ax.axhline(0, color=INK, ls=":", lw=1.2); ax.set_xticks(X); ax.set_xticklabels(names); ax.set_ylim(-118, 98); ax.set_ylabel("丸40個の交差は10個より何%多いか"); ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(.5, -.1), ncol=2)
    ax.set_title("置いた4通りとも、始めは増え、入れかえた後は減る"); save(fig, "a3149_direction.png", SRC, y=-.08)
    print("%.1f秒" % (time.time() - t0))


if __name__ == "__main__":
    main()
