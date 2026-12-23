"""3373 見る範囲を0.5から1、1から2へと倍にすると、ぶれ4割のそろい具合は、1回目の倍と2回目の倍とでどちらがいくつ多く上がるのか？（群れの動き）

共通の場（場の種3369）を使う。ぶれ4割・100個・7×7で、見る範囲だけを0.5・1・2に変え、同じ回どうしで比べる。場面の乱数は使わない。
"""
import csv, json
from common import *
from matplotlib.patches import Patch

SRC = "出典：作成者が置いた架空の広場の点（乱数の種 3369）"
REMAKES = (336901, 336902, 336903, 336904, 336905)


def r4(v, nd=4):
    """四捨五入。並びなら1つずつ"""
    return [r4(z, nd) for z in v] if isinstance(v, (list, tuple, np.ndarray)) else round_half_up(v, nd)


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow(["/".join(map(str, v)) if isinstance(v, list) else v for v in r.values()])


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def differ(a, b):
    """同じ回どうしの差 a−b の平均と幅（回の数が違うときは、頭からそろう回だけ）"""
    n = min(len(a), len(b)); return r4(mean_band(a[:n] - b[:n]))


def span(v): return [min(v), max(v)]


def whisk(ax, x, bands):
    b = np.array(bands); ax.vlines(x, b[:, 1], b[:, 2], color=INK, lw=1.2, zorder=5)


def order(noise, sight, **kw):
    """回ごとのそろい具合（後ろの300刻みの平均）"""
    return tail(flock(noise, sight=sight, **kw)["order"])


def compare(a, b, c):
    """範囲0.5・1・2の回ごとの値から、2回の倍の上がりと、その差を出す"""
    n = min(map(len, (a, b, c))); a0, b0, c0 = a[:n], b[:n], c[:n]
    return {"order": [r4(mean_band(v)) for v in (a, b, c)], "gain1": differ(b, a), "gain2": differ(c, b),
            "gain1_minus_gain2": r4(mean_band(2 * b0 - a0 - c0)), "runs_gain1_larger_pct": r4(100 * float((2 * b0 - a0 - c0 > 0).mean())), "runs": n}


def main():
    out = {"field_check": checked()}; keep = {}; mates = []
    for s in (.5, 1., 2.):
        f = flock(.4, sight=s, mates=True, keep=True); keep[s] = (tail(f["order"]), f["end"][0]); mates.append(r4(mean_band(tail(f["mates"]))))
    a, b, c = (keep[s][0] for s in (.5, 1., 2.)); m = compare(a, b, c)
    top = ceiling(.4)
    m["ceiling_formula"] = r4(top); m["room_to_ceiling"] = r4([top - v.mean() for v in (a, b, c)])
    m["mates"] = mates; m["mates_random_formula"] = r4([99 * np.pi * s * s / 49 for s in (.5, 1., 2.)])
    m["mates_ratio"] = [r4(mates[1][0] / mates[0][0]), r4(mates[2][0] / mates[1][0])]
    m["order_sight4"] = r4(mean_band(order(.4, 4., runs=50))); out["main"] = m

    rows = []
    for q in (.2, .3, .4, .5, .6, .7):
        v = m if q == .4 else compare(order(q, .5, runs=50), order(q, 1., runs=100 if q in (.3, .5) else 50), order(q, 2., runs=50))
        rows.append(dict(place="ぶれ%d割" % round(q * 10), noise=q, ceiling=r4(ceiling(q)), **{k: v[k] for k in ("order", "gain1", "gain2", "gain1_minus_gain2", "runs_gain1_larger_pct", "runs")}))
    other = []
    for name, kw in (("50個", dict(n=50, runs=50)), ("200個", dict(n=200, runs=40)), ("1,200刻み", dict(steps=1200, runs=50)),
                     ("始めの向きをそろえる", dict(same_start=True, runs=50)), ("山の形のぶれ", dict(shape="peak", runs=50))):
        v = compare(*(order(.4, s, **kw) for s in (.5, 1., 2.)))
        other.append(dict(place=name, noise=.4, ceiling="" if "山" in name else r4(top), **{k: v[k] for k in ("order", "gain1", "gain2", "gain1_minus_gain2", "runs_gain1_larger_pct", "runs")}))
    out["by_noise"] = rows; out["by_place"] = other; write(RES / "by_place.csv", rows + other)

    redo = []
    for sd in REMAKES:
        v = [order(.4, s, seed=sd).mean() for s in (.5, 1., 2.)]
        redo.append({"seed": sd, "order": r4(v), "gain1": r4(v[1] - v[0]), "gain2": r4(v[2] - v[1]), "gain1_minus_gain2": r4(2 * v[1] - v[0] - v[2])})
    out["remake"] = {"rows": redo, "span": {k: span([r[k] for r in redo]) for k in ("gain1", "gain2", "gain1_minus_gain2")}}
    dump(out, "a3373_main.json")
    write(DATA / "runs_order.csv", [{"run": i + 1, "sight05": r4(a[i]), "sight1": r4(b[i]), "sight2": r4(c[i])} for i in range(len(a))])

    # 図1：3つの範囲のそろい具合と天井
    fig, ax = plt.subplots(figsize=(7.4, 4.4)); v = [z[0] for z in m["order"]]
    ax.bar(range(3), v, color=[ORANGE, BLUE, ORANGE], width=.55); whisk(ax, range(3), m["order"])
    for i, z in enumerate(v): ax.text(i, z - .055, f"{z:.4f}", ha="center", fontsize=10.5, color="white")
    ax.axhline(top, color=GRAY, ls="--", lw=1.6)
    for i, g in ((0, m["gain1"]), (1, m["gain2"])):
        ax.text(i + .5, .9, f"倍にして +{g[0]:.4f}", ha="center", fontsize=10.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(["範囲0.5", "範囲1", "範囲2"]); ax.set_ylim(0, 1); ax.set_ylabel("そろい具合")
    ax.legend(handles=[Patch(color=BLUE, label="範囲1（基本）"), Patch(color=ORANGE, label="範囲0.5・2"), plt.Line2D([], [], color=GRAY, ls="--", label=f"ぶれ4割の天井（式）{top:.4f}")],
              frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1.0, 1))
    ax.set_title("ぶれ4割では、1回目の倍の方が多く上がる（100個・7×7）", fontsize=12)
    save(fig, "a3373_three_sights.png", SRC + "。100回の平均。縦の細い線は95%の幅")

    # 図2：ぶれの割合ごとの2回の上がり
    fig, ax = plt.subplots(figsize=(7.8, 4.4)); x = np.arange(len(rows))
    for d, k, h in ((-.19, "gain1", None), (.19, "gain2", "///")):
        ax.bar(x + d, [r[k][0] for r in rows], width=.36, color="white", edgecolor=INK, hatch=h, lw=1); whisk(ax, x + d, [r[k] for r in rows])
        for i, r in enumerate(rows): ax.text(i + d, r[k][2] + .008, f"{r[k][0]:.4f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels([r["place"] for r in rows]); ax.set_ylabel("そろい具合の上がり"); ax.set_ylim(0, .47)
    ax.legend(handles=[Patch(facecolor="white", edgecolor=INK, label="1回目の倍（0.5→1）"), Patch(facecolor="white", edgecolor=INK, hatch="///", label="2回目の倍（1→2）")], frameon=False, fontsize=9)
    ax.set_title("ぶれ6割・7割では、2回目の倍の方が多く上がる（100個・7×7）", fontsize=12)
    save(fig, "a3373_by_noise.png", SRC + "。4割は100回、ほかは50回の平均。縦の細い線は95%の幅")

    # 図3：1回目の終わりの広場
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.9))
    for ax, s, col in zip(axes, (.5, 1., 2.), (ORANGE, BLUE, ORANGE)):
        px, py, h = keep[s][1]
        ax.quiver(px, py, np.cos(h), np.sin(h), color=col, angles="xy", scale_units="xy", scale=2.2, width=.007)
        ax.add_patch(plt.Circle((1.0, 6.0) if s < 2 else (2.2, 4.8), s, fill=False, color=GRAY, ls="--", lw=1.2))
        ax.set_xlim(0, SIDE); ax.set_ylim(0, SIDE); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for z in ax.spines.values(): z.set_visible(True); z.set_color(INK); z.set_linewidth(.8)
        ax.set_title(f"範囲{s:g}（1回目の終わり {float(np.hypot(np.cos(h).mean(), np.sin(h).mean())):.2f}）", fontsize=11)
    fig.suptitle("600刻み目の点と向き。破線の丸は見る範囲の大きさ", fontsize=12, y=.98)
    save(fig, "a3373_sample.png", SRC + "。ぶれ4割・100個・7×7、1回目。かっこの中は最後の刻みのそろい具合", y=.06)


if __name__ == "__main__":
    main()
