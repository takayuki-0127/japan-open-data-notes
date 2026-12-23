"""3145 格子の並びで交差を減らす入れかえをすると、線がつながりのない丸の上を通る所は、増えるのか、減るのか、1枚に何か所なのか？（図の線の交差）

共通の場（場の種3141、図1,000枚、丸20個、線40本）を縦4×横5の格子に置き、交差を減らす入れかえを1,500回する前と後で、
丸の上を通る所を数える。数え方と、入れかえで減らすものを替えて、増減の向きが変わるかも数える。
"""
import csv
import json
import time
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3145
SEEDS = (314101, 314102, 314103, 314104, 314105)     # 場を作り直す確かめの種
SRC = "出典：作成者が置いた架空のつながり%s（記事%d、乱数の種 3141）"


def avg(v):
    """図ごとの値の平均と幅［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def less(new, old):
    """old より new が何%少ないか（1,000枚の合計どうし）と幅"""
    r, lo, hi = ratio_band(new, old)
    return [100 * (1 - r), 100 * (1 - hi), 100 * (1 - lo)]


def check_field():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def write_csv(path, rows):
    """幅つきの値は3列（平均・下・上）に広げて書く"""
    out = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, (list, tuple)):
                o.update({k: v[0], k + "_low": v[1], k + "_high": v[2]})
            else:
                o[k] = v
        out.append(o)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]), lineterminator="\n"); w.writeheader(); w.writerows(out)


def err(v):
    """[平均, 下, 上] の並びを、棒の高さと誤差の形にする"""
    v = np.array(v, float)
    return v[:, 0], np.stack([v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]])


def t(x, nd=1):
    """図の中の数字（四捨五入）"""
    return f"{round_half_up(x, nd):,.{nd}f}"


def moved_grid(shift=.05):
    """格子の丸を、縦横に最大 shift だけでたらめにずらした場所（3144 と同じずらし方）"""
    u = np.random.default_rng([3144, int(shift * 100)]).random((NODES, 2))
    return spots_grid() + np.rint((u - .5) * 2 * shift * UNIT).astype(np.int64)


def count(E, place, T):
    """図ごとの、交差・丸の上・重なり"""
    c = codes(E, place, T)
    return count_pairs(c, T["cross"]), T["over"][c].sum(1), count_pairs(c, T["lap"])


def row(name, E, p, q, T):
    """始めの並び p と後の並び q を、表 T の決まりで数える"""
    (x0, o0, l0), (x1, o1, l1) = count(E, p, T), count(E, q, T); r, lo, hi = ratio_band(o1, o0)
    return {"way": name, "cross_before": avg(x0), "cross_after": avg(x1), "over_before": avg(o0), "over_after": avg(o1), "over_change": avg(o1 - o0),
            "over_change_pct": [100 * (z - 1) for z in (r, lo, hi)], "lap_before": avg(l0), "lap_after": avg(l1),
            "figs_more_pct": 100 * float((o1 > o0).mean()), "figs_same_pct": 100 * float((o1 == o0).mean()), "figs_less_pct": 100 * float((o1 < o0).mean())}


def by_place(E, p, q, T):
    """丸の上を通る所を、線の引かれ方（外まわりの辺に沿う・内の縦横・ななめ）で分ける"""
    S = spots_grid() // UNIT; P = pairs_of(NODES); A, B = S[P[:, 0]], S[P[:, 1]]; d = np.abs(A - B); straight = d.min(1) == 0
    edge = ((A[:, 0] == B[:, 0]) & np.isin(A[:, 0], (0, 4))) | ((A[:, 1] == B[:, 1]) & np.isin(A[:, 1], (0, 3)))
    c0, c1 = codes(E, p, T), codes(E, q, T); out = []
    for nm, k in (("外まわりの辺に沿う線", edge), ("内の縦横の線", straight & ~edge), ("ななめの線", ~straight)):
        out.append({"lines": nm, "possible_pairs": int(k.sum()), "count_before": avg(k[c0].sum(1)), "count_after": avg(k[c1].sum(1)),
                    "over_before": avg((T["over"] * k)[c0].sum(1)), "over_after": avg((T["over"] * k)[c1].sum(1))})
    return out


def ways(seed, full):
    """置き方ごとの増減。full=False は作り直しの確かめ（主と、逆になる例だけ）"""
    E, p, G = links_random(seed=seed), start_places(seed=seed), make_table(spots_grid()); a, b = tries(seed=seed)
    go = lambda T, goal="cross", e=E: improve(e, p, T, a, b, goal, (MOVES,))[MOVES]
    q = go(G); rows = [row("主：中心から0.15以内、重なりは交差に数えない", E, p, q, G)]
    for near in ((.21, .25, .28, .32) if full else (.32,)):
        rows.append(row(f"丸の上とみなす近さを{near}にする", E, p, q, make_table(spots_grid(), near)))
    rows.append(row("重なりも交差に数えて減らす", E, p, go(dict(G, cross=G["cross"] | G["lap"])), G))
    rows.append(row("交差と丸の上の合計を減らす", E, p, go(G, "both"), G))
    for w in ((.05, .1, .2) if full else (.05,)):
        J = make_table(moved_grid(w)); rows.append(row(f"丸を縦横に最大{w}ずらす", E, p, go(J), J))
    if full:
        for m in (20, 60):
            e = links_random(m); rows.append(row(f"線を{m}本にする", e, p, go(G, e=e), G))
        W = make_table(spots_grid(2, 10)); rows.append(row("縦2×横10の格子にする", E, p, go(W), W))
    return rows, (E, p, q, G)


def draw(ax, E, place, T, S, color, title):
    """見本の図：線と丸。丸の中の数字は、その丸の上を通る線の数（つながりのない線だけ）"""
    P = S / UNIT; A, B = place[E[:, 0]], place[E[:, 1]]; hits = np.zeros(len(S), int)
    for x, y in zip(A, B):
        ax.plot(*P[[x, y]].T, color=color, lw=1.3, alpha=.75, zorder=1); d = P[y] - P[x]
        for s in range(len(S)):
            z = P[s] - P[x]; u = z @ d
            if s not in (x, y) and 0 < u < d @ d and abs(d[0] * z[1] - d[1] * z[0]) / np.hypot(*d) <= .15:
                hits[s] += 1
    ax.scatter(*P.T, s=300, color=INK, zorder=2)
    for s in range(len(S)):
        if hits[s]:
            ax.text(*P[s], str(hits[s]), color="white", ha="center", va="center", fontsize=10, zorder=3)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-.3, 4.3); ax.set_ylim(-.3, 3.3); ax.set_title(title, fontsize=11.5)
    return int(hits.sum())


def main():
    t0 = time.time(); res = {"field_check": check_field()}
    rows, (E, p, q, G) = ways(FIELD_SEED, True); M = rows[0]; k = len(G["cross"]); n2 = LINES * (LINES - 1) / 2
    res["main"] = M
    res["formula_before"] = {"cross": n2 * float(G["cross"].sum()) / (k * (k - 1)), "over": LINES * float(G["over"].mean()), "lap": n2 * float(G["lap"].sum()) / (k * (k - 1))}
    c0, c1 = codes(E, p, G), codes(E, q, G)
    res["line_length_mean"] = {"before": float((G["size"][c0] / UNIT).mean()), "after": float((G["size"][c1] / UNIT).mean())}
    o0, o1 = G["over"][c0], G["over"][c1]; res["lines_over_a_circle"] = {"before": avg((o0 > 0).sum(1)), "after": avg((o1 > 0).sum(1))}
    res["ways"] = rows; res["by_place"] = by_place(E, p, q, G)
    ds = {}                                          # 中心を通らない線が、端でない丸にいちばん近づく距離
    for near in np.arange(1, 50) / 100: ds[float(near)] = int(make_table(spots_grid(), near)["over"].sum())
    res["over_places_by_near"] = ds
    res["remake"] = []
    for sd in SEEDS:
        w = ways(sd, False)[0]; res["remake"].append({"seed": sd, "main": w[0], "ways": {r["way"]: r["over_change"] for r in w}})
    # 見本：始めと後の交差・丸の上が、平均にいちばん近い図
    X = np.stack([*count(E, p, G)[:2], *count(E, q, G)[:2]], 1).astype(float); i = int((np.abs(X - X.mean(0)) / X.std(0)).sum(1).argmin())
    res["example_fig"] = {"fig": i + 1, "cross_before": int(X[i, 0]), "over_before": int(X[i, 1]), "cross_after": int(X[i, 2]), "over_after": int(X[i, 3])}
    write_csv(RES / "ways.csv", rows); write_csv(DATA / "by_place.csv", res["by_place"])
    a0, a1 = count(E, p, G), count(E, q, G)
    write_csv(DATA / "figs.csv", [{"fig": f + 1, "cross_before": int(a0[0][f]), "cross_after": int(a1[0][f]), "over_before": int(a0[1][f]), "over_after": int(a1[1][f]), "lap_before": int(a0[2][f]), "lap_after": int(a1[2][f])} for f in range(FIGS)])
    src = SRC % ("1,000枚", NO)

    # 図1：交差・丸の上・重なりの、始めと後
    fig, axs = plt.subplots(1, 3, figsize=(10, 4.2))
    for ax, key, nm in zip(axs, ("cross", "over", "lap"), ("交差", "丸の上を通る所", "重なり（交差に数えない）")):
        y, e = err([M[key + "_before"], M[key + "_after"]])
        ax.bar([0, 1], y, .6, yerr=e, color=[ORANGE, BLUE], error_kw={"ecolor": INK, "elinewidth": 1.2, "capsize": 3})
        for x in (0, 1): ax.text(x, y[x] + e[1][x] + y.max() * .02, t(y[x], 2), ha="center", fontsize=10.5)
        ax.set_xticks([0, 1], ["始め", "1,500回後"]); ax.set_title(nm, fontsize=12); ax.set_ylim(0, y.max() * 1.14); ax.set_xlim(-.6, 1.6)
    axs[0].set_ylabel("1枚の平均（か所）"); h = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (ORANGE, BLUE)]
    fig.legend(h, ["でたらめな始めの並び", "交差を減らす入れかえを1,500回した後"], frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.08), fontsize=10)
    fig.suptitle("重なりを交差に数えない格子では、交差が減り、丸の上と重なりが増えた", fontsize=13); fig.tight_layout()
    save(fig, "a3145_before_after.png", src + "。縦の目盛りは3つの図で違う。細い線は平均の幅", y=-.1)

    # 図2：置き方ごとの増減
    R = rows; y, e = err([r["over_change"] for r in R]); z = np.arange(len(R))[::-1]
    fig, ax = plt.subplots(figsize=(9.6, 5.6)); ax.barh(z, y, .62, xerr=e, color="white", edgecolor=INK, lw=1.2, error_kw={"ecolor": INK, "elinewidth": 1.2, "capsize": 3}, label="丸の上を通る所の増減（1,500回後−始め）")
    ax.axvline(0, color=INK, ls=":", lw=1.4, label="増減なし")
    for v, w, el in zip(y, z, e.T): ax.text(v + (el[1] + .35 if v > 0 else -el[0] - .35), w, ("+" if v > 0 else "−") + t(abs(v), 2), va="center", ha="left" if v > 0 else "right", fontsize=10)
    ax.set_yticks(z, [r["way"] for r in R], fontsize=10); ax.set_xlim(-18, 24); ax.set_xlabel("1枚の平均の増減（か所）。左が減った、右が増えた"); ax.legend(frameon=False, fontsize=9.5, loc="lower center", bbox_to_anchor=(.4, -.27), ncol=2)
    ax.set_title("丸の上を通る所は、数え方と減らすものの決め方で、増えも減りもする"); save(fig, "a3145_ways.png", src + "。細い線は平均の幅", y=-.09)

    # 図3：どの線が丸の上を通るか
    B = res["by_place"]; fig, axs = plt.subplots(1, 2, figsize=(10, 4.3)); x = np.arange(3)
    for ax, key, nm in zip(axs, ("count", "over"), ("線の数（本）", "丸の上を通る所（か所）")):
        for dx, s, c, lb in ((-.19, "before", ORANGE, "でたらめな始めの並び"), (.19, "after", BLUE, "交差を減らす入れかえを1,500回した後")):
            y, e = err([r[f"{key}_{s}"] for r in B]); ax.bar(x + dx, y, .36, yerr=e, color=c, label=lb, error_kw={"ecolor": INK, "elinewidth": 1})
            for u, v, w in zip(x, y, e[1]): ax.text(u + dx, v + w + .2, t(v), ha="center", fontsize=10)
        ax.set_xticks(x, ["外まわりの\n辺に沿う線", "内の\n縦横の線", "ななめの線"]); ax.set_title(nm, fontsize=12); ax.margins(y=.1)
    axs[0].set_ylabel("1枚の平均"); h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(.5, -.08), fontsize=10)
    fig.suptitle("入れかえた後は、外まわりの辺に沿う線と、その途中の丸の上を通る所が増えた", fontsize=13); fig.tight_layout()
    save(fig, "a3145_by_place.png", src + "。縦の目盛りは左右で違う。細い線は平均の幅", y=-.1)

    # 図4：見本の1枚
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.6)); g = res["example_fig"]; S = spots_grid(); n = []
    for ax, pl, c, s, nm in zip(axs, (p, q), (ORANGE, BLUE), ("before", "after"), ("始め", "1,500回後")):
        n.append(draw(ax, E[i], pl[i], G, S, c, f"{nm}：交差{g['cross_' + s]}か所、丸の上{g['over_' + s]}か所"))
    g["drawn_numbers_sum"] = n; assert n == [g["over_before"], g["over_after"]]
    fig.suptitle(f"見本の1枚（{i + 1}枚目）。丸の中の数字は、その丸の上を通る、つながりのない線の数", fontsize=12); fig.tight_layout()
    save(fig, "a3145_example.png", src + "。同じ直線の上の線は重なって1本に見える")
    json.dump(res, open(RES / "a3145_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("all_equal", res["field_check"]["all_equal"], "秒", round(time.time() - t0, 1), "CPU", round(time.process_time(), 1))


if __name__ == "__main__":
    main()
