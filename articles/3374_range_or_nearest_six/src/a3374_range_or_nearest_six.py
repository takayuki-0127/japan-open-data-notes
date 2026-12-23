"""3374 範囲1の中の全員を見る決まりと、近い6個だけを見る決まりとで、ぶれ4割のそろい具合はいくつ違うのか？（群れの動き）

共通の場（場の種3369）を使う。ぶれ4割・100個・7×7で、見る相手の決め方だけを変え、同じ回どうしで比べる。近い6個は、自分のほかに6個。場面の乱数は使わない。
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


def pair(noise, k=6, **kw):
    """範囲1と近いk個の、回ごとのそろい具合と相手の数"""
    a = flock(noise, mates=True, **kw); b = flock(noise, nearest=k, **kw)
    return tail(a["order"]), tail(b["order"]), tail(a["mates"])


def show(name, a, b, m):
    n = min(len(a), len(b))
    return {"place": name, "sight1": r4(mean_band(a)), "nearest6": r4(mean_band(b)), "diff": differ(b, a), "sight1_mates": r4(mean_band(m)),
            "runs_nearest6_higher_pct": r4(100 * float((b[:n] > a[:n]).mean())), "runs": n}


def links(x, y, k=6):
    """近い k 個の相手の表［点×点］（自分は入れない）"""
    dx, dy = np.abs(x[:, None] - x[None]), np.abs(y[:, None] - y[None])
    d = np.hypot(np.minimum(dx, SIDE - dx), np.minimum(dy, SIDE - dy)); np.fill_diagonal(d, 99)
    see = np.zeros(d.shape, bool); np.put_along_axis(see, np.argsort(d, 1, kind="stable")[:, :k], True, 1)
    return see


def main():
    out = {"field_check": checked()}
    fa = flock(.4, mates=True, keep=True); fb = flock(.4, nearest=6, mates=True, keep=True)
    a, b, m = tail(fa["order"]), tail(fb["order"]), tail(fa["mates"])
    out["main"] = show("100個・7×7", a, b, m); out["main"]["nearest6_mates"] = r4(mean_band(tail(fb["mates"])))
    one = []                                         # 近い6個の相手のうち、向こうからは見られていないもの
    for x, y, h in fb["end"]:
        s = links(x, y); one.append(100 * float((s & ~s.T).sum() / s.sum()))
    out["main"]["one_way_pct"] = r4(mean_band(one))

    by_k = []
    for k in (3, 6, 9, 12):
        v = b if k == 6 else tail(flock(.4, nearest=k, runs=50)["order"])
        by_k.append({"nearest": k, "order": r4(mean_band(v)), "diff_from_sight1": differ(v, a), "runs": len(v)})
    out["by_number"] = by_k; write(DATA / "by_number.csv", by_k)

    place = [out["main"]] + [show(nm, *pair(.4, **kw)) for nm, kw in (("100個・5×5", dict(side=5., runs=50)), ("200個・7×7", dict(n=200, runs=40)), ("50個・7×7", dict(n=50, runs=50)),
             ("100個・14×14", dict(side=14., runs=50)), ("100個・14×14・1,200刻み", dict(side=14., steps=1200, runs=50)), ("始めの向きをそろえる", dict(same_start=True, runs=50)))]
    noise = [show("ぶれ%d割" % round(10 * q), *pair(q, runs=50)) for q in (.1, .2, .3, .5, .6)]
    out["by_place"] = place; out["by_noise"] = noise
    ks = ("place", "sight1", "nearest6", "diff", "sight1_mates", "runs_nearest6_higher_pct", "runs")
    write(RES / "by_place.csv", [{k: r[k] for k in ks} for r in place + noise])

    redo = []
    for sd in REMAKES:
        u, v = tail(flock(.4, seed=sd)["order"]).mean(), tail(flock(.4, nearest=6, seed=sd)["order"]).mean()
        redo.append({"seed": sd, "sight1": r4(u), "nearest6": r4(v), "diff": r4(v - u)})
    out["remake"] = {"rows": redo, "span": {k: span([r[k] for r in redo]) for k in ("sight1", "nearest6", "diff")}}
    dump(out, "a3374_main.json")
    write(DATA / "runs_order.csv", [{"run": i + 1, "sight1": r4(a[i]), "nearest6": r4(b[i])} for i in range(len(a))])

    # 図1：1個の点が見ている相手（同じ広場の同じ点で、2つの決まり）
    x, y, h = fa["end"][0]; 
    dx, dy = np.abs(x[:, None] - x[None]), np.abs(y[:, None] - y[None]); mine = (np.hypot(np.minimum(dx, SIDE - dx), np.minimum(dy, SIDE - dy)) <= 1).sum(1) - 1
    pick = int(np.argmin(np.hypot(x - 3.5, y - 3.5) + 99 * (mine != 9)))     # 相手がちょうど9個（平均に近い）の点のうち、真ん中にいちばん近いもの
    ddx, ddy = np.abs(x - x[pick]), np.abs(y - y[pick]); d = np.hypot(np.minimum(ddx, SIDE - ddx), np.minimum(ddy, SIDE - ddy)); d[pick] = 99
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.9))
    for ax, see, col, name in ((axes[0], d <= 1, BLUE, "範囲1の中の全員"), (axes[1], links(x, y)[pick], ORANGE, "近い6個だけ")):
        rest = ~see; rest[pick] = False
        for w, c, z in ((rest, GRAY, 2), (see, col, 3)):
            ax.quiver(x[w], y[w], np.cos(h[w]), np.sin(h[w]), color=c, angles="xy", scale_units="xy", scale=2.4, width=.006, zorder=z)
        ax.plot(x[pick], y[pick], "o", color=INK, ms=6, zorder=4)
        if col == BLUE: ax.add_patch(plt.Circle((x[pick], y[pick]), 1, fill=False, color=BLUE, ls="--"))
        ax.set_xlim(0, SIDE); ax.set_ylim(0, SIDE); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for z in ax.spines.values(): z.set_visible(True); z.set_color(INK); z.set_linewidth(.8)
        ax.set_title(f"{name}（相手は{int(see.sum())}個）", fontsize=11.5)
    fig.suptitle("黒い点から見える相手（色つき）と、見ない点（灰色）", fontsize=12.5, y=.99)
    save(fig, "a3374_who_is_seen.png", SRC + "。範囲1・ぶれ4割・100個・7×7、1回目の600刻み目。矢の根元が点の場所。範囲1の相手が9個の点を選んだ", y=.03)

    # 図2：置き方ごとの差
    five = place[:5]; fig, ax = plt.subplots(figsize=(8.4, 4.4)); x5 = np.arange(5)
    ax.bar(x5, [r["diff"][0] for r in five], color="white", edgecolor=INK, width=.55); whisk(ax, x5, [r["diff"] for r in five])
    for i, r in enumerate(five):
        g = r["diff"]; ax.text(i, g[2] + .015 if g[0] > 0 else g[1] - .015, f"{g[0]:+.4f}".replace("-", "−"), ha="center", va="bottom" if g[0] > 0 else "top", fontsize=9.5)
    ax.axhline(0, color=INK, ls=":", lw=1.2); ax.set_xticks(x5); ax.set_ylim(-.42, .3)
    ax.set_xticklabels([f"{r['place']}\n範囲1の相手{r['sight1_mates'][0]:.1f}個" for r in five], fontsize=8.8)
    ax.set_ylabel("近い6個 − 範囲1（そろい具合の差）", fontsize=10); ax.set_title("点がまばらな2つの置き方では、近い6個の方が高い（ぶれ4割）", fontsize=12)
    ax.legend(handles=[Patch(facecolor="white", edgecolor=INK, label="差（0より上なら近い6個の方が高い）"), plt.Line2D([], [], color=INK, ls=":", label="差0")], frameon=False, fontsize=9, loc="upper left")
    save(fig, "a3374_by_place.png", SRC + "。100回（200個は40回、50個・5×5・14×14は50回）の平均。縦の細い線は95%の幅", y=-.04)

    # 図3：見る数とそろい具合
    fig, ax = plt.subplots(figsize=(7.6, 4.4)); k = [r["nearest"] for r in by_k]
    ax.plot(k, [r["order"][0] for r in by_k], "o-", color=ORANGE, label="近い k 個を見る"); whisk(ax, k, [r["order"] for r in by_k])
    for r in by_k: ax.text(r["nearest"] - .15, r["order"][0] + .03, f"{r['order'][0]:.4f}", fontsize=9.5, color=INK, ha="right")
    q = out["main"]; ax.plot(q["sight1_mates"][0], q["sight1"][0], "s", color=BLUE, ms=9, label="範囲1の中の全員を見る", zorder=6)
    ax.annotate(f"{q['sight1'][0]:.4f}（相手は平均{q['sight1_mates'][0]:.1f}個）", (q["sight1_mates"][0], q["sight1"][0]), (9.9, .5), fontsize=9.5, arrowprops=dict(arrowstyle="-", color=INK, lw=.7))
    ax.set_xlim(0, 14.5); ax.set_ylim(0, 1); ax.set_xticks([0, 3, 6, 9, 12]); ax.set_xlabel("見る相手の数（自分のほかに）"); ax.set_ylabel("そろい具合")
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("見る数をそろえると、2つの決まりは近い（ぶれ4割・100個・7×7）", fontsize=12)
    save(fig, "a3374_by_number.png", SRC + "。範囲1と6個は100回、ほかは50回の平均。縦の細い線は95%の幅")


if __name__ == "__main__":
    main()
