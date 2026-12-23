"""3122 置ける場所の残りが少ない点から先に入れると、でたらめな順より入る割合は何ポイント増えるか（地図の文字）

1本置くたびに残りを数え直す順と、はじめに決めてしまう順を、同じ図で比べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from common import (make_even, make_cluster, make_rank, place, boxes, share_in, mean_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, RUNS, SIZE, W, H, DATA, RES, BLUE, ORANGE, GRAY, INK, GREEN)

NO = 3122
REMAKE = (311701, 311702, 311703, 311704, 311705)      # 場を作り直すときの種
NEAR = 10.0                                 # まわりの点を数える距離
REDRAW = 10                                 # でたらめな順を引き直す回数
SRC = f"出典：作成者が置いた架空のデータ（記事{NO}）。"


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def signed(v, nd=1):
    """図の数字（符号つき）"""
    return ("+" if v > 0 else "−" if v < 0 else "") + show(abs(v), nd)


def band(v):
    """図ごとの値の［平均, 幅の下, 幅の上］"""
    return list(mean_band(v))


def swing(v):
    """1枚ごとの振れ［10%点, 90%点］"""
    return [float(q_inv(v, .1)), float(q_inv(v, .9))]


def span(rows):
    """作り直した場の値の［いちばん小さい, いちばん大きい］"""
    return [min(rows), max(rows)]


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


def field(kind, n, seed=FIELD_SEED):
    """点の場所と入れる順。kind は even（でたらめに散らばる）か cluster（かたまる）。n 個の図は用意した300個の初めの n 個"""
    x, y = (make_even if kind == "even" else make_cluster)(seed)
    return x[:, :n], y[:, :n], make_rank(seed)[:, :n]


def draw_boxes(ax, bx, by, w, color, **kw):
    """名前の四角を、薄い塗りと濃い縁で描く"""
    for a, b, c in zip(bx, by, np.broadcast_to(w, bx.shape)):
        if not np.isnan(a):
            ax.add_patch(Rectangle((a, b), c, H, facecolor=color + "55", edgecolor=color, lw=.9, **kw))


def map_axes(ax, size=SIZE):
    """図の例の枠"""
    ax.set_xlim(0, size); ax.set_ylim(0, size); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)


def near(x, y, r=NEAR):
    """距離 r より近くにある、ほかの点の数"""
    return ((x[:, :, None] - x[:, None]) ** 2 + (y[:, :, None] - y[:, None]) ** 2 < r * r).sum(2) - 1


def compare(x, y, k, **kw):
    """でたらめな順と、残りの少ない順を同じ図で比べる"""
    a, c = place(x, y, k, **kw), place(x, y, k, how="fewest", **kw); p, q = share_in(a), share_in(c); d = q - p
    return {"random": band(p), "fewest": band(q), "diff": band(d), "diff_swing": swing(d), "names": band(d * x.shape[1] / 100), "maps_up_same_down": [int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())]}, a, c


def orders(x, y, k, a):
    """はじめに決めた順と、でたらめな順の引き直し。a はでたらめな順での図ごとの入る割合"""
    q = near(x, y); z = np.stack([share_in(place(x, y, np.random.default_rng([NO, 4, j]).random(x.shape))) for j in range(REDRAW)])
    return {"crowded_first": band(share_in(place(x, y, k - q)) - a), "sparse_first": band(share_in(place(x, y, k + q)) - a), "best_of_10": band(z.max(0) - a), "redraw_gap": band(z.max(0) - z.min(0))}


def main():
    out = {"field_check": check_field()}
    x, y, k = field("even", 200); u, v, r = field("cluster", 200)
    out["main"], a, c = compare(x, y, k); out["cluster"], a2, c2 = compare(u, v, r)
    out["points"] = {str(n): compare(*field("even", n))[0] for n in (100, 300)}
    out["places"] = {str(d): compare(x, y, k, dirs=d)[0] for d in (1, 8)}
    out["same_result_1place"] = bool((place(x, y, k, dirs=1) == place(x, y, k, dirs=1, how="fewest")).all())
    out["orders"] = {"even": orders(x, y, k, share_in(a)), "cluster": orders(u, v, r, share_in(a2))}
    out["remake"] = []
    for s in REMAKE:
        e = {"seed": s}
        for kd in ("even", "cluster"):
            p, q, z = field(kd, 200, s); g, b, _ = compare(p, q, z); e[kd] = g["diff"][0]; e[kd + "_crowded_first"] = float((share_in(place(p, q, z - near(p, q))) - share_in(b)).mean())
        out["remake"].append(e)
    out["remake_range"] = {t: span([e[t] for e in out["remake"]]) for t in out["remake"][0] if t != "seed"}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    cases = [("even200_4places", out["main"]), ("cluster200_4places", out["cluster"])] + [(f"even{n}_4places", g) for n, g in out["points"].items()] + [(f"even200_{d}places", g) for d, g in out["places"].items()]
    write_csv(RES / "cases.csv", [{"case": nm, **flat("random", g["random"]), **flat("fewest", g["fewest"]), **flat("diff", g["diff"]), "diff_p10": g["diff_swing"][0], "diff_p90": g["diff_swing"][1], "maps_up": g["maps_up_same_down"][0], "maps_same": g["maps_up_same_down"][1], "maps_down": g["maps_up_same_down"][2]} for nm, g in cases])
    write_csv(RES / "orders.csv", [{"field": kd, "order": nm, **flat("diff", b)} for kd, g in (("even", out["main"]), ("cluster", out["cluster"])) for nm, b in [("fewest", g["diff"])] + [(t, out["orders"][kd][t]) for t in ("best_of_10", "crowded_first", "sparse_first")]])
    s = [share_in(p) for p in (a, c, a2, c2)]
    write_csv(DATA / "maps.csv", [{"map": i + 1, "even_random": float(s[0][i]), "even_fewest": float(s[1][i]), "cluster_random": float(s[2][i]), "cluster_fewest": float(s[3][i])} for i in range(RUNS)])

    # ---- 図1：順の決め方ごとの増え ----
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.9), sharey=True); names = ("残りの少ない順\n（置くたびに\n数え直す）", "でたらめな順を\n10回引いて\nいちばん多い順", "混んだ順\n（はじめに\n決める）", "すいた順\n（はじめに\n決める）")
    for ax, kd, g, nm in ((axs[0], "even", out["main"], "でたらめに散らばる200個"), (axs[1], "cluster", out["cluster"], "かたまって散らばる200個")):
        for i, b in enumerate([g["diff"]] + [out["orders"][kd][t] for t in ("best_of_10", "crowded_first", "sparse_first")]):
            ax.bar(i, b[0], width=.62, color=GREEN if i == 0 else "white", edgecolor=GREEN, hatch=None if i == 0 else "///", lw=1.2); ax.plot([i, i], b[1:], color=INK, lw=1.4)
            ax.text(i, b[2] + .12 if b[0] > 0 else b[1] - .12, signed(b[0], 2), ha="center", va="bottom" if b[0] > 0 else "top", fontsize=11)
        ax.axhline(0, color=INK, ls=":", lw=1.4); ax.set_xticks(range(4)); ax.set_xticklabels(names, fontsize=9.5); ax.set_title(nm, fontsize=12)
    axs[0].set_ylim(-2.6, 6.6); axs[0].set_ylabel("でたらめな順からの増え（ポイント）")
    axs[1].legend(handles=[Patch(facecolor=GREEN, edgecolor=GREEN, label="置くたびに残りを数え直す"), Patch(facecolor="white", edgecolor=GREEN, hatch="///", label="数え直さない")], frameon=False, fontsize=10, loc="upper right")
    fig.suptitle("はじめに決めた混んだ順は、点の散らばり方で効き目が大きく違う", fontsize=13, y=1.0); fig.subplots_adjust(wspace=.06, top=.87)
    save(fig, f"a{NO}_orders.png", SRC + "4か所、500枚の平均。細い縦線は95%の幅。横の点線はでたらめな順", y=-.09)

    # ---- 図2：置ける位置の数・点の数 ----
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 4.7), sharey=True)
    for ax, rows, lab in ((axs[0], [("1か所", out["places"]["1"]), ("4か所（主）", out["main"]), ("8か所", out["places"]["8"])], "置ける位置の数（点200個）"), (axs[1], [("100個", out["points"]["100"]), ("200個（主）", out["main"]), ("300個", out["points"]["300"])], "点の数（4か所）")):
        for i, (nm, g) in enumerate(rows):
            for d, t, col, lb in ((-.2, "random", BLUE, "でたらめな順"), (.2, "fewest", GREEN, "残りの少ない順")):
                b = g[t]; ax.bar(i + d, b[0], width=.38, color=col, label=lb if i == 0 else None); ax.plot([i + d] * 2, b[1:], color=INK, lw=1.4); ax.text(i + d, b[2] + 1, show(b[0]), ha="center", fontsize=10)
            z = g["diff"][0]; ax.text(i, g["fewest"][2] + 6.5, ("同じ（0）" if z == 0 else signed(z)), ha="center", fontsize=11.5, fontweight="bold")
        ax.set_xticks(range(3)); ax.set_xticklabels([q[0] for q in rows]); ax.set_xlabel(lab)
    axs[0].set_ylim(0, 118); axs[0].set_yticks(range(0, 101, 20)); axs[0].set_ylabel("名前が入る割合（%）"); axs[0].legend(frameon=False, fontsize=10, loc="upper left", ncol=2)
    fig.suptitle("置ける位置が1か所なら差は出ず、4か所と8か所でも効き目は違う", fontsize=13, y=.97)
    save(fig, f"a{NO}_places_and_points.png", SRC + "でたらめに散らばる点、500枚の平均。太字は差（ポイント）。細い縦線は95%の幅", y=-.03)

    # ---- 図3：1枚目の図 ----
    fig, axs = plt.subplots(1, 2, figsize=(11.2, 6))
    for ax, p, nm, col in ((axs[0], a, "でたらめな順", BLUE), (axs[1], c, "残りの少ない順", GREEN)):
        bx, by = boxes(x, y, p); m = p[0] >= 0; map_axes(ax); draw_boxes(ax, bx[0], by[0], W, col)
        ax.plot(x[0][m], y[0][m], "o", ms=2.6, color=INK); ax.plot(x[0][~m], y[0][~m], "o", ms=3.4, color=GRAY); ax.set_title(f"{nm}：200個のうち{int(m.sum())}本が入る", fontsize=11.5)
    fig.legend(handles=[Patch(facecolor=BLUE + "55", edgecolor=BLUE, label="でたらめな順で置いた名前"), Patch(facecolor=GREEN + "55", edgecolor=GREEN, label="残りの少ない順で置いた名前"), Line2D([], [], marker="o", ls="", ms=4, color=INK, label="名前が入った点"), Line2D([], [], marker="o", ls="", ms=4, color=GRAY, label="名前が抜けた点")],
               frameon=False, fontsize=10, ncol=4, loc="lower center", bbox_to_anchor=(.5, .0))
    fig.subplots_adjust(wspace=.05, bottom=.08)
    save(fig, f"a{NO}_map1.png", SRC + "500枚のうちの1枚目。四角が名前の置かれた所", y=-.01)
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
