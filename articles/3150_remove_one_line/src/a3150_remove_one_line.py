"""3150 交差をいちばん多く作っている線を1本消すと、線は40本のうちの1本なのに、交差は何%減るのか？（図の線の交差）

共通の場（場の種3141）で、線ごとの交差を数え、いちばん多い線を消した図を数え直す。作り直しの種は 314101〜314105。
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


SRC = "出典：作成者が置いた架空のデータ（記事3150）。乱数の種 3141"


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
    E = {"random": lambda: c.links_random(m, seed=seed), "groups": lambda: c.links_groups(m=m, seed=seed), "center": lambda: c.links_center(m=m, seed=seed)}[kind]()
    p, T = c.start_places(seed=seed), c.make_table(c.spots_circle() if S is None else S)
    return E, T, {0: p, **c.improve(E, p, T, *c.tries(seed=seed), marks=(1500,))}


def without(E, i):
    """図ごとに i 番目の線を消したつながり"""
    keep = np.arange(E.shape[1])[None, :] != i[:, None]
    return E[keep].reshape(len(E), -1, 2)


def remove(E, T, place):
    """交差がいちばん多い線を1本消し、続けて残りでいちばん多い線も消す。消したつながりで交差を数え直す"""
    l = c.per_line(E, place, T); i = l.argmax(1); base = c.crossings(E, place, T)      # 同じ数なら番号の小さい線
    E1 = without(E, i); one = c.crossings(E1, place, T); l1 = c.per_line(E1, place, T); two = c.crossings(without(E1, l1.argmax(1)), place, T)
    assert (l.sum(1) == 2 * base).all() and (base - one == l.max(1)).all()
    k = base > 0
    return {"line": l, "which": i, "base": base, "less": base - one, "less2": base - two, "k": k}


def summary(r):
    k = r["k"]; s = np.sort(r["line"], 1)[:, ::-1]; m = s.shape[1]
    return {"crossings": B(r["base"]), "zero_figures": int((~k).sum()), "removed": B(r["less"]), "removed_pct": P(r["less"][k], r["base"][k]), "removed_pct_swing": swing(100 * r["less"][k] / r["base"][k]),
            "removed2_pct": P(r["less2"][k], r["base"][k]), "average_line": R(2 * r["base"].mean() / m, 4), "average_line_pct_formula": 200 / m, "max_over_average": R(r["less"].sum() / (2 * r["base"].sum() / m), 4),
            "lines_without_crossing": R((r["line"] == 0).sum(1).mean(), 4), "rank_mean": [R(z, 4) for z in s.mean(0)]}


def ring(E, place, n=20):
    """線の両端が、輪の上で近い回りに数えて何個分離れているか"""
    r = np.arange(len(E))[:, None]; d = np.abs(place[r, E[..., 0]] - place[r, E[..., 1]])
    return np.minimum(d, n - d)


def main():
    t0 = time.time(); out = {"field_check": check()}; E, T, Q = field(); M = {t: remove(E, T, Q[t]) for t in (0, 1500)}
    for t, name in ((0, "start"), (1500, "after1500")):
        out[name] = summary(M[t]); d = ring(E, Q[t]); out[name]["ring_distance"] = {"max_line": R(d[np.arange(c.FIGS), M[t]["which"]].mean(), 4), "all_lines": R(d.mean(), 4)}
    out["same_line_in_both_figures"] = int((M[0]["which"] == M[1500]["which"]).sum())
    wcsv(RES / "by_rank.csv", ["rank", "start", "after1500"], [[i + 1, out["start"]["rank_mean"][i], out["after1500"]["rank_mean"][i]] for i in range(40)])
    sets = []
    for name, kw in (("円・40本", {}), ("円・20本", dict(m=20)), ("円・60本", dict(m=60)), ("格子・40本", dict(S=c.spots_grid())), ("組に分かれる", dict(kind="groups")), ("中心に集まる", dict(kind="center"))):
        e, tt, q = (E, T, Q) if not kw else field(**kw); row = [name, e.shape[1]]
        for t in (0, 1500):
            s = summary(remove(e, tt, q[t])); row += [s["crossings"][0], s["removed"][0]] + s["removed_pct"] + [s["zero_figures"]]
        sets.append(row)
    wcsv(RES / "settings.csv", ["setting", "lines"] + ["%s_%s" % (a, b) for a in ("start", "after1500") for b in ("crossings", "removed", "pct", "pct_low", "pct_high", "zero_figures")], sets)
    out["settings"] = {r[0]: {"start_pct": r[4:7], "after1500_pct": r[10:13], "start_removed": r[3], "after1500_removed": r[9], "after1500_crossings": r[8], "after1500_zero_figures": r[13]} for r in sets}
    redo = []
    for s in REDO:
        e, tt, q = field(seed=s); a, b = (summary(remove(e, tt, q[t])) for t in (0, 1500)); redo.append([s] + a["removed_pct"] + b["removed_pct"])
    wcsv(RES / "redo.csv", ["seed", "start_pct", "start_low", "start_high", "after1500_pct", "after_low", "after_high"], redo)
    out["redo"] = {"start_pct": [min(r[1] for r in redo), max(r[1] for r in redo)], "after1500_pct": [min(r[4] for r in redo), max(r[4] for r in redo)]}
    (RES / "a3150_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    wcsv(DATA / "figures_removed.csv", ["figure"] + ["%s_%s" % (a, b) for a in ("start", "after1500") for b in ("crossings", "line_no", "removed", "removed_two")], [[i + 1] + [int(z) for t in (0, 1500) for z in (M[t]["base"][i], M[t]["which"][i] + 1, M[t]["less"][i], M[t]["less2"][i])] for i in range(c.FIGS)])

    # ---- 図1：1枚目の図と、いちばん多く交わる線 ----
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 5.2))
    for a, t, col, name in ((ax[0], 0, ORANGE, "始めの並び"), (ax[1], 1500, BLUE, "1,500回入れかえた後")):
        r = M[t]; n = draw(a, c.spots_circle(), E[0], Q[t][0], col, bold=E[0, r["which"][0]]); assert n == r["less"][0]
        a.set_title("%s\n交差%dか所のうち、太い線の上に%dか所" % (name, r["base"][0], n), fontsize=11.5, linespacing=1.5)
    fig.suptitle("太い線＝交差をいちばん多く作っている線、×＝その線の上の交差（1枚目の図）", y=1.02, fontsize=12); save(fig, "a3150_drawings.png", SRC, y=.06)

    # ---- 図2：多い順に並べた、線1本の交差 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.7)); x = np.arange(1, 41)
    for t, col, name, mk in ((0, ORANGE, "でたらめな始めの並び", "s"), (1500, BLUE, "1,500回入れかえた後", "o")):
        y = np.sort(M[t]["line"], 1)[:, ::-1].mean(0); ax.plot(x, y, mk + "-", color=col, ms=4.5, lw=1.5, label=name); ax.annotate("%.2fか所" % R(y[0], 2), (1, y[0]), xytext=(10, 4), textcoords="offset points", fontsize=10)
    ax.set_xlim(0, 41); ax.set_ylim(0, 22); ax.set_yticks(range(0, 21, 5)); ax.set_xticks([1, 10, 20, 30, 40]); ax.set_xlabel("交差の多い順に並べた線（何本目か）"); ax.set_ylabel("線1本の交差の数（か所、1,000枚の平均）")
    ax.legend(frameon=False, fontsize=10); ax.set_title("入れかえた後は、交差が上のほうの線に寄り、交差のない線が増える"); save(fig, "a3150_by_rank.png", SRC)

    # ---- 図3：置き方を変える ----
    fig, ax = plt.subplots(figsize=(9.4, 4.7)); X = np.arange(len(sets))
    for d, k, col, name in ((-.2, 4, ORANGE, "始めの並びで消す"), (.2, 10, BLUE, "1,500回入れかえた後の図で消す")):
        y = np.array([r[k:k + 3] for r in sets], float); ax.bar(X + d, y[:, 0], .38, color=col, label=name)
        ax.errorbar(X + d, y[:, 0], yerr=[y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], fmt="none", ecolor=INK, capsize=3, lw=1.1)
        for a, v in zip(X + d, y):
            ax.text(a, v[2] + 1.3, "%.1f" % R(v[0], 1), ha="center", fontsize=9.5)
    for i, r in enumerate(sets):
        ax.plot([i - .42, i + .42], [200 / r[1]] * 2, color=GRAY, lw=2.4, label="でたらめに選んだ1本の平均（式）" if i == 0 else None)
    ax.set_xticks(X); ax.set_xticklabels([r[0] + ("\n残る交差\n%.2fか所" % R(r[8], 2)) for r in sets], fontsize=9.5); ax.set_ylim(0, 85); ax.set_ylabel("1本消して減る交差（%）"); ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("1本で減る割合は、線の数とつながり方で大きく違う")
    save(fig, "a3150_settings.png", SRC + "。「残る交差」は1,500回入れかえた後の、消す前の数。割合は交差が0か所の図を除いた値")
    print("%.1f秒" % (time.time() - t0))


if __name__ == "__main__":
    main()
