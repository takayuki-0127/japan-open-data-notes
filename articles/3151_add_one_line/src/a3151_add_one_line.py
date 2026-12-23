"""3151 入れかえて交差を減らした図に線を1本足すと、増える交差は、でたらめな並びの図に足すときの何割なのか？（図の線の交差）

共通の場（場の種3141）で、まだ結んでいない組すべてについて、線を1本足したとき増える交差を数える。作り直しの種は 314101〜314105。
"""
import json
import time
import numpy as np
import matplotlib.pyplot as plt
import common as c
from common import BLUE, ORANGE, INK, DATA, RES, save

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


SRC = "出典：作成者が置いた架空のデータ（記事3151）。乱数の種 3141"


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


def field(m=40, kind="random", S=None, seed=c.FIELD_SEED):
    """つながり・表と、始め（0）と1,500回入れかえた後（1500）の並び"""
    E = c.links_random(m, seed=seed) if kind == "random" else c.links_groups(m=m, seed=seed)
    p, T = c.start_places(seed=seed), c.make_table(c.spots_circle() if S is None else S)
    return E, T, {0: p, **c.improve(E, p, T, *c.tries(seed=seed), marks=(1500,))}


def added(E, T, place):
    """まだ結んでいない組それぞれに線を1本足したとき増える交差［図×組］。結んである組は空（NaN）"""
    k = c.codes(E, place, T); f = T["cross"][k].sum(1).astype(float); f[np.arange(len(E))[:, None], k] = np.nan
    return f


def one(E, T, Q):
    f = {t: added(E, T, Q[t]) for t in (0, 1500)}; g = {t: np.nanmean(f[t], 1) for t in f}; base = {t: c.crossings(E, Q[t], T) for t in f}
    return f, g, base


def naive(E, T, place, f, figs=20):
    """確かめ：頭の20枚で、足した図を作って交差を数え直し、増えた数が f と全部同じか"""
    ok = 0
    for i in range(figs):
        have = {tuple(sorted(z)) for z in E[i].tolist()}; new = [z for z in c.pairs_of(20).tolist() if tuple(z) not in have]
        e = np.stack([np.concatenate([E[i], [z]]) for z in new]); p = np.broadcast_to(place[i], (len(new), 20)); up = c.crossings(e, p, T) - c.crossings(E[i:i + 1], place[i:i + 1], T)[0]
        k = [T["no"][place[i, a], place[i, b]] for a, b in new]; assert (f[i, k] == up).all(); ok += len(new)
    return ok


def main():
    t0 = time.time(); out = {"field_check": check()}; E, T, Q = field(); f, g, base = one(E, T, Q)
    out["checked_by_recount"] = {name: naive(E, T, Q[t], f[t]) for t, name in ((0, "start"), (1500, "after1500"))}
    for t, name in ((0, "start"), (1500, "after1500")):
        z = f[t][np.isfinite(f[t])]
        out[name] = {"crossings": B(base[t]), "added": B(g[t]), "added_pct_of_crossings": P(g[t], base[t]), "average_existing_line": R(2 * base[t].mean() / 40, 4), "smallest_in_figure": R(np.nanmin(f[t], 1).mean(), 4), "largest_in_figure": R(np.nanmax(f[t], 1).mean(), 4),
                     "zero_pairs_pct": R(100 * (z == 0).mean(), 4), "over20_pairs_pct": R(100 * (z >= 20).mean(), 4), "pairs": int(len(z)), "pairs_swing": swing(z)}
    out["main"] = {"added_after_pct_of_start": P(g[1500], g[0]), "crossings_after_pct_of_start": P(base[1500], base[0]), "figures_added_smaller_after_pct": R(100 * (g[1500] < g[0]).mean(), 4)}
    # 次の線（同じ引き方の41本目）を足して、また入れかえる
    e = c.links_random(41); assert (e[:, :40] == E).all(); a, b = c.tries(moves=3000); a, b = a[1500:], b[1500:]; q = Q[1500]
    again = c.crossings(e, c.improve(e, q, T, a, b, marks=(1500,))[1500], T); keep = c.crossings(E, c.improve(E, q, T, a, b, marks=(1500,))[1500], T)
    n0, n1 = c.crossings(e, Q[0], T) - base[0], c.crossings(e, q, T) - base[1500]
    out["next_line"] = {"start": B(n0), "after1500": B(n1), "figures_after_more_same_fewer_pct": [R(100 * v.mean(), 4) for v in (n1 > n0, n1 == n0, n1 < n0)], "after1500_then_1500_more": B(again - keep), "crossings_41_then_1500_more": B(again), "crossings_40_then_1500_more": B(keep)}
    sets = []
    for name, kw in (("円・40本", {}), ("円・20本", dict(m=20)), ("円・60本", dict(m=60)), ("格子・40本", dict(S=c.spots_grid())), ("組に分かれる", dict(kind="groups"))):
        _, g2, b2 = one(*(field(**kw) if kw else (E, T, Q))); sets.append([name] + [R(z.mean(), 4) for z in (b2[0], b2[1500], g2[0], g2[1500])] + P(b2[1500], b2[0]) + P(g2[1500], g2[0]))
    wcsv(RES / "settings.csv", ["setting", "crossings_start", "crossings_after1500", "added_start", "added_after1500", "crossings_pct", "crossings_low", "crossings_high", "added_pct", "added_low", "added_high"], sets)
    out["settings"] = {r[0]: {"crossings": r[1:3], "added": r[3:5], "crossings_pct": r[5:8], "added_pct": r[8:11]} for r in sets}
    redo = []
    for s in REDO:
        _, g2, b2 = one(*field(seed=s)); redo.append([s, R(g2[0].mean(), 4), R(g2[1500].mean(), 4)] + P(g2[1500], g2[0]))
    wcsv(RES / "redo.csv", ["seed", "added_start", "added_after1500", "added_pct", "low", "high"], redo); out["redo"] = {"added_pct": [min(r[3] for r in redo), max(r[3] for r in redo)]}
    H = {t: np.bincount(f[t][np.isfinite(f[t])].astype(int), minlength=41) / np.isfinite(f[t]).sum() * 100 for t in f}
    wcsv(RES / "added_distribution.csv", ["added_crossings", "start_pct", "after1500_pct"], [[i, R(H[0][i], 4), R(H[1500][i], 4)] for i in range(max(len(h) for h in H.values()))])
    wcsv(DATA / "figures_added.csv", ["figure", "crossings_start", "crossings_after1500", "added_start", "added_after1500"], [[i + 1, int(base[0][i]), int(base[1500][i]), R(g[0][i], 4), R(g[1500][i], 4)] for i in range(c.FIGS)])

    # ---- 図1：残る交差と、足す1本の増え ----
    fig, ax = plt.subplots(1, 3, figsize=(10.4, 4.5)); plt.subplots_adjust(wspace=.38)
    for z, v, name, top in ((ax[0], [base[t].mean() for t in (0, 1500)], "図にある交差（か所）", 250), (ax[1], [2 * base[t].mean() / 40 for t in (0, 1500)], "今ある線1本の交差（か所）", 13), (ax[2], [g[t].mean() for t in (0, 1500)], "線を1本足すと増える交差（か所）", 13)):
        z.bar([0, 1], v, .6, color=[ORANGE, BLUE]); z.set_xticks([0, 1]); z.set_xticklabels(["始めの\n並び", "1,500回\n入れかえた後"]); z.set_ylim(0, top); z.set_title(name, fontsize=11)
        for i, y in enumerate(v):
            z.text(i, y + top * .015, "%.2f%s" % (R(y, 2), "" if i == 0 else "\n（始めの%.1f%%）" % R(100 * v[1] / v[0], 1)), ha="center", fontsize=10)
    fig.suptitle("交差は約4分の1になっても、次に足す1本の増えは約6割までしか減らない", y=1.03); save(fig, "a3151_existing_and_added.png", SRC)

    # ---- 図2：足す組ごとの増え ----
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); x = np.arange(28)
    for t, col, name, d in ((0, ORANGE, "始めの並び", -.21), (1500, BLUE, "1,500回入れかえた後", .21)):
        ax.bar(x + d, H[t][:28], .42, color=col, label="%s（平均%.2fか所）" % (name, R(g[t].mean(), 2)))
    ax.set_xlim(-.7, 27.7); ax.set_xlabel("線を1本足すと増える交差（か所）"); ax.set_ylabel("まだ結んでいない組のうち（%）"); ax.legend(frameon=False, fontsize=10)
    ax.set_title("入れかえた後は20か所以上増える組が減るが、0か所ですむ組も減る"); save(fig, "a3151_distribution.png", SRC); assert H[0][28:].sum() == H[1500][28:].sum() == 0

    # ---- 図3：次の線を足す（増えが2つとも平均に近い、最初の1枚） ----
    w = int(np.argmax((n0 == R(n0.mean(), 0)) & (n1 == R(n1.mean(), 0)))); out["drawing"] = {"figure": w + 1}
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 5.2))
    for z, t, col, name in ((ax[0], 0, ORANGE, "始めの並び"), (ax[1], 1500, BLUE, "1,500回入れかえた後")):
        n = draw(z, c.spots_circle(), E[w], Q[t][w], col, bold=e[w, 40]); assert n == (n0 if t == 0 else n1)[w]; out["drawing"][t] = [int(base[t][w]), n]
        z.set_title("%s\n交差%dか所に、太い線を足すと%dか所増える" % (name, base[t][w], n), fontsize=11.5, linespacing=1.5)
    fig.suptitle("太い線＝次に足す線、×＝増える交差（%d枚目の図。左右で同じ丸どうしを結ぶ）" % (w + 1), y=1.02, fontsize=12); save(fig, "a3151_drawings.png", SRC, y=.06)

    # ---- 図4：置き方を変える ----
    fig, ax = plt.subplots(figsize=(8.6, 4.3)); y = np.arange(len(sets))
    ax.barh(y, [r[8] for r in sets], .55, color=BLUE, label="足す1本の増え"); ax.errorbar([r[8] for r in sets], y, xerr=[[r[8] - r[9] for r in sets], [r[10] - r[8] for r in sets]], fmt="none", ecolor=INK, capsize=3, lw=1.1)
    ax.plot([r[5] for r in sets], y, "D", mfc="white", mec=INK, ms=7, label="図にある交差")
    for i, r in enumerate(sets):
        ax.text(r[10] + 1.2, i, "%.1f%%" % R(r[8], 1), va="center", fontsize=10)
    ax.axvline(100, color=INK, ls=":", lw=1.2); ax.set_yticks(y); ax.set_yticklabels([r[0] for r in sets]); ax.invert_yaxis(); ax.set_xlim(0, 105); ax.set_xlabel("1,500回入れかえた後は、始めの並びの何%か（点線は始めと同じ）"); ax.legend(frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(.5, -.16), ncol=2)
    ax.set_title("置いた5通りとも、足す1本の増えは、図にある交差ほどは減らない"); save(fig, "a3151_settings.png", SRC, y=-.12)
    (RES / "a3151_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("%.1f秒" % (time.time() - t0))


if __name__ == "__main__":
    main()
