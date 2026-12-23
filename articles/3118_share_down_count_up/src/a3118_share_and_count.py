"""3118 点を100個から300個に増やすと、入る名前の割合は下がるのに、図に入る名前の本数は何本増えるか（地図の文字）

100個の図に点を足して200個・300個にするので、同じ図どうしで比べられる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_even, make_cluster, make_rank, place, boxes, share_in, mean_band, boot_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, W, H, SIZE, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 3118
REMAKE = (311701, 311702, 311703, 311704, 311705)      # 場を作り直すときの種
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"


def show(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def band(v):
    """図ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def swing(v):
    """1枚ごとの振れ［10%点, 90%点］"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def ratio_band(a, b):
    """平均どうしの比 a÷b と、図を束にした引き直しの幅"""
    return list(boot_band(lambda p, q: p / q, a, b))


def span(v):
    """作り直した場の値の［いちばん小さい, いちばん大きい］"""
    return [min(v), max(v)]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値（場の種3117）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def field(kind, n, seed=FIELD_SEED, **kw):
    """点の場所と入れる順。300個用意したうちの初めの n 個"""
    x, y = (make_even if kind == "even" else make_cluster)(seed, **kw)
    return x[:, :n], y[:, :n], make_rank(seed)[:, :n]


def bad_boxes(x, y, pos, w=W, dirs=4):
    """置き終わった四角を全部の組で見直す：重なった組の数と、図の外へ出た名前の数（どちらも0になるはず）"""
    w = np.broadcast_to(np.asarray(w, float), x.shape); bx, by = boxes(x, y, pos, w, dirs); hit = 0
    for r in range(len(x)):
        i = np.nonzero(pos[r] >= 0)[0]; a, b, c = bx[r, i], by[r, i], w[r, i]
        h = (a[:, None] < a + c) & (a < (a + c)[:, None]) & (np.abs(b[:, None] - b) < H); hit += (int(h.sum()) - len(i)) // 2
    return {"overlapping_pairs": hit, "outside": int(((bx < 0) | (by < 0) | (bx + w > SIZE) | (by + H > SIZE)).sum())}


def draw_map(ax, x, y, pos, color, w=W, dirs=4):
    """1枚の図の例。入った名前は四角と黒い点、抜けた名前は灰色の点だけ"""
    w = np.broadcast_to(np.asarray(w, float), x.shape); bx, by = boxes(x[None], y[None], pos[None], w[None], dirs)
    for i in np.nonzero(pos >= 0)[0]:
        c = color[i] if isinstance(color, list) else color
        ax.add_patch(plt.Rectangle((bx[0, i], by[0, i]), w[i], H, facecolor=to_rgba(c, .35 if c != LIGHT else .9), edgecolor=INK if c == LIGHT else c, lw=.6 if c == LIGHT else .9))
    m = pos >= 0; ax.plot(x[m], y[m], "o", ms=2.2, color=INK); ax.plot(x[~m], y[~m], "o", ms=4, color=GRAY)
    ax.set_xlim(0, SIZE); ax.set_ylim(0, SIZE); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_color(INK)


def map_legend(fig, items, y=.0):
    """図の例の凡例（図の下に横1列）"""
    h = [Patch(facecolor=to_rgba(c, .35 if c != LIGHT else .9), edgecolor=INK if c == LIGHT else c, label=t) for c, t in items]
    h += [Line2D([], [], marker="o", ls="", ms=3, color=INK, label="名前の入った点"), Line2D([], [], marker="o", ls="", ms=5, color=GRAY, label="名前の抜けた点")]
    fig.legend(handles=h, frameon=False, fontsize=9.5, loc="lower center", ncol=len(h), bbox_to_anchor=(.5, y))


COUNTS = (100, 200, 300)
MORE = (50, 100, 200, 300, 400, 600, 1000, 1500)       # 点をもっと増やす確かめ
MORE_SEED, MORE_RUNS = 903117, 200


def names(m):
    """図ごとの、印の付いた名前の本数"""
    return m.sum(1).astype(float)


def compare(kind, seed=FIELD_SEED, **kw):
    """点の数ごとの割合と本数、同じ図どうしの差"""
    m = {n: place(*field(kind, n, seed), **kw) >= 0 for n in COUNTS}; c = {n: names(m[n]) for n in COUNTS}; s = {n: 100 * m[n].mean(1) for n in COUNTS}
    old, now = m[100], m[300][:, :100]
    return {"share": {str(n): band(s[n]) for n in COUNTS}, "count": {str(n): band(c[n]) for n in COUNTS}, "share_swing": {str(n): swing(s[n]) for n in COUNTS}, "count_swing": {str(n): swing(c[n]) for n in COUNTS},
            "count_gain": band(c[300] - c[100]), "count_gain_swing": swing(c[300] - c[100]), "gain_100_to_200": band(c[200] - c[100]), "gain_200_to_300": band(c[300] - c[200]), "share_change": band(s[300] - s[100]), "times": ratio_band(c[300], c[100]),
            "maps_count_not_up": int((c[300] <= c[100]).sum()), "maps_share_not_down": int((s[300] >= s[100]).sum()),
            "first100": {"share_in_300": band(100. * now.mean(1)), "vanished": band(names(old & ~now)), "newly_in": band(names(~old & now))}}


def main():
    out = {"field_check": check_field(), "main": compare("even")}
    out["recheck"] = {str(n): bad_boxes(*field("even", n)[:2], place(*field("even", n))) for n in COUNTS}
    out["cluster"] = compare("cluster"); out["places"] = {str(d): compare("even", dirs=d) for d in (1, 8)}
    more = []
    for n in MORE:
        a = names(place(*make_even(MORE_SEED, MORE_RUNS, n), make_rank(MORE_SEED, MORE_RUNS, n)) >= 0); b = band(a)
        more.append({"points": n, **flat("count", b), "share": 100 * b[0] / n, "area_pct": b[0] * W * H / SIZE ** 2 * 100})
    out["more_points"] = {"seed": MORE_SEED, "maps": MORE_RUNS, "rows": more}
    out["remake"] = []
    for s in REMAKE:
        e = compare("even", s); out["remake"].append({"seed": s, "share_100": e["share"]["100"][0], "share_300": e["share"]["300"][0], "count_gain": e["count_gain"][0], "times": e["times"][0], "first100_vanished": e["first100"]["vanished"][0]})
    out["remake_range"] = {q: span([e[q] for e in out["remake"]]) for q in out["remake"][0] if q != "seed"}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    rows = [("even_4", out["main"]), ("cluster_4", out["cluster"]), ("even_1", out["places"]["1"]), ("even_8", out["places"]["8"])]
    write_csv(RES / "cases.csv", [{"case": n, **{f"share_{c}": v["share"][str(c)][0] for c in COUNTS}, **{f"count_{c}": v["count"][str(c)][0] for c in COUNTS}, **flat("count_gain", v["count_gain"]), **flat("times", v["times"])} for n, v in rows])
    write_csv(DATA / "more_points.csv", more)

    # ---- 図1：1枚目の図の例 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 6.0))
    for ax, n in zip(axes, (100, 300)):
        x, y, k = field("even", n); p = place(x, y, k)[0]; draw_map(ax, x[0], y[0], p, BLUE); c = int((p >= 0).sum()); ax.set_title(f"点{n}個：{c}本入る（{show(100 * c / n, 1)}%）")
    fig.suptitle("100個の図に、点を200個足した1枚", y=1.0, fontsize=13); fig.subplots_adjust(left=.01, right=.99, wspace=.04, bottom=.08, top=.9); map_legend(fig, [(BLUE, "入った名前")]); save(fig, f"a{NO}_map_example.png", SRC + "四角は名前の入る場所（幅8・高さ2）")

    # ---- 図2：割合と本数 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.7))
    for v, c, t, mk, ls, up in ((out["main"], BLUE, "でたらめに散らばる点", "o", "-", 1), (out["cluster"], ORANGE, "かたまって散らばる点", "s", "--", -1)):
        for ax, q, nd, h, u in ((axes[0], "share", 1, 5, "%"), (axes[1], "count", 1, 12, "本")):
            b = np.array([v[q][str(n)] for n in COUNTS]); ax.plot(COUNTS, b[:, 0], color=c, marker=mk, ls=ls, lw=2, ms=7, label=t); ax.vlines(COUNTS, b[:, 1], b[:, 2], color=INK, lw=1.4, zorder=1)
            for n, z in zip(COUNTS, b[:, 0]): ax.text(n, z + up * h, show(z, nd) + u, ha="center", va="center", fontsize=10)
    axes[0].set_ylim(0, 108); axes[0].set_ylabel("入る名前の割合（%）"); axes[0].set_title("割合は下がる"); axes[1].set_ylim(0, 232); axes[1].set_ylabel("入る名前の本数（1枚あたり）"); axes[1].set_title("本数は増える")
    for ax in axes: ax.set_xticks(COUNTS); ax.set_xlim(70, 330); ax.set_xlabel("点の数（個）")
    axes[0].legend(frameon=False, fontsize=10, loc="lower left"); fig.tight_layout(); save(fig, f"a{NO}_share_and_count.png", SRC + "500枚の平均。95%の幅は印に隠れるほど狭い")

    # ---- 図3：点をもっと増やす ----
    fig, ax = plt.subplots(figsize=(8.4, 4.8)); n = [r["points"] for r in more]; c = [r["count"] for r in more]
    ax.plot(n, c, color=BLUE, marker="o", lw=2, label="入った名前の本数"); ax.plot([0, 330], [0, 330], color=GRAY, ls="--", lw=1.8, label="全部の名前が入るときの本数")
    for a, b in zip(n, c):
        if a >= 200: ax.text(a + 12, b - 15, show(b, 1), fontsize=10, ha="left")
    ax.set_xlim(0, 1620); ax.set_ylim(0, 340); ax.set_xlabel("点の数（個）"); ax.set_ylabel("入る名前の本数（1枚あたり）"); ax.legend(frameon=False, fontsize=10, loc="lower right"); ax.set_title("点を1,500個まで増やしたとき（でたらめに散らばる点）")
    save(fig, f"a{NO}_more_points.png", SRC + "別に引いた200枚の平均", y=-.03)


if __name__ == "__main__":
    main()
