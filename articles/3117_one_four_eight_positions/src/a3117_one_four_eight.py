"""3117 100個の点に名前を入れるとき、置ける向きを1か所から4か所、4か所から8か所に増やすと、入る名前の割合は何ポイントずつ増えるか（地図の文字）

同じ点・同じ順のまま、試してよい位置の数だけを変える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_even, make_cluster, make_rank, place, boxes, share_in, mean_band, boot_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, W, H, SIZE, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT)

NO = 3117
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


PLACES = (1, 2, 4, 8)


def compare(x, y, k, **kw):
    """置ける位置の数ごとの入る割合と、同じ図どうしの増え"""
    v = {d: share_in(place(x, y, k, dirs=d, **kw)) for d in PLACES}; a, b = v[4] - v[1], v[8] - v[4]
    return {"share": {str(d): band(q) for d, q in v.items()}, "swing": {str(d): swing(q) for d, q in v.items()}, "gain_1_to_4": band(a), "gain_4_to_8": band(b), "gain_1_to_2": band(v[2] - v[1]), "gain_2_to_4": band(v[4] - v[2]),
            "times": ratio_band(a, b), "maps_first_gain_larger": int((a > b).sum()), "maps_4_to_8_up_same_down": [int((b > 0).sum()), int((b == 0).sum()), int((b < 0).sum())]}


def main():
    out = {"field_check": check_field()}
    x, y, k = field("even", 100); out["main"] = compare(x, y, k)
    out["recheck"] = {str(d): bad_boxes(x, y, place(x, y, k, dirs=d), dirs=d) for d in PLACES}
    out["points"] = {str(n): compare(*field("even", n)) for n in (50, 200, 300)}
    out["cluster200"] = compare(*field("cluster", 200))
    out["gap"] = {str(g): compare(x, y, k, gap=g) for g in (0., 1.)}
    out["may_go_outside"] = compare(x, y, k, keep_in=False)
    out["remake"] = []
    for s in REMAKE:
        e = compare(*field("even", 100, s)); out["remake"].append({"seed": s, "share_1": e["share"]["1"][0], "share_4": e["share"]["4"][0], "share_8": e["share"]["8"][0], "gain_1_to_4": e["gain_1_to_4"][0], "gain_4_to_8": e["gain_4_to_8"][0], "times": e["times"][0]})
    out["remake_range"] = {q: span([e[q] for e in out["remake"]]) for q in out["remake"][0] if q != "seed"}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    P = out["points"]
    cases = [("でたらめ50個", P["50"], BLUE), ("でたらめ100個（主）", out["main"], BLUE), ("でたらめ200個", P["200"], BLUE), ("でたらめ300個", P["300"], BLUE), ("かたまる200個", out["cluster200"], ORANGE),
             ("100個・すき間0", out["gap"]["0.0"], BLUE), ("100個・すき間1", out["gap"]["1.0"], BLUE), ("100個・図の外へ出てよい", out["may_go_outside"], BLUE)]
    write_csv(RES / "cases.csv", [{"case": n, **{f"share_{d}": v["share"][str(d)][0] for d in PLACES}, **flat("gain_1_to_4", v["gain_1_to_4"]), **flat("gain_4_to_8", v["gain_4_to_8"]), **flat("times", v["times"])} for n, v, _ in cases])
    S = [share_in(place(x, y, k, dirs=d)) for d in PLACES]
    write_csv(DATA / "share_by_map.csv", [{"map": i + 1, **{f"share_{d}": float(S[j][i]) for j, d in enumerate(PLACES)}} for i in range(len(x))])

    # ---- 図1：1枚目の図の例 ----
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.0))
    for ax, d in zip(axes, (1, 4, 8)):
        p = place(x, y, k, dirs=d)[0]; draw_map(ax, x[0], y[0], p, BLUE, dirs=d); ax.set_title(f"{d}か所まで試す：{int((p >= 0).sum())}本入る")
    fig.suptitle("同じ100個の点・同じ順で、置ける位置の数だけを変えた1枚", y=.98, fontsize=13); fig.subplots_adjust(left=.01, right=.99, wspace=.04, bottom=.08, top=.87); map_legend(fig, [(BLUE, "入った名前")])
    save(fig, f"a{NO}_map_example.png", SRC + "四角は名前の入る場所（幅8・高さ2）")

    # ---- 図2：位置の数ごとの入る割合 ----
    M = out["main"]; fig, ax = plt.subplots(figsize=(8, 4.8))
    for i, d in enumerate(PLACES):
        b = M["share"][str(d)]; ax.bar(i, b[0], width=.56, color=BLUE); ax.plot([i, i], b[1:], color=INK, lw=1.6); ax.text(i, b[0] + 2, show(b[0]) + "%", ha="center", fontsize=11)
    for a, b, h, t in ((0, 2, 103, "gain_1_to_4"), (2, 3, 103, "gain_4_to_8")):
        ax.annotate("", (b - .04, h), (a + .04, h), arrowprops=dict(arrowstyle="->", color=INK, lw=1.3)); ax.text((a + b) / 2, h + 1.5, f"+{show(M[t][0])}ポイント", ha="center", fontsize=11)
    ax.set_xticks(range(4)); ax.set_xticklabels(("1か所\n（右上だけ）", "2か所\n（左上も）", "4か所\n（右下・左下も）", "8か所\n（右・左・上・下も）")); ax.set_ylim(0, 116); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("入る名前の割合（%）"); ax.set_xlabel("試してよい位置の数")
    ax.set_title("でたらめに散らばる100個の点で、入る名前の割合"); save(fig, f"a{NO}_share_by_places.png", SRC + "500枚の平均。細い縦線は95%の幅", y=-.04)

    # ---- 図3：置き方を変えたときの2つの増え ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0), sharey=True, sharex=True); yy = np.arange(len(cases))[::-1]
    for ax, q, t in zip(axes, ("gain_1_to_4", "gain_4_to_8"), ("1か所から4か所へ", "4か所から8か所へ")):
        for i, (n, v, c) in zip(yy, cases):
            b = v[q]; ax.barh(i, b[0], height=.6, color=c); ax.plot(b[1:], [i, i], color=INK, lw=1.5); ax.text(b[2] + .5, i, "+" + show(b[0]), va="center", fontsize=10)
        ax.set_title(t); ax.set_xlabel("入る割合の増え（ポイント）"); ax.set_xlim(0, 31)
    axes[0].set_yticks(yy); axes[0].set_yticklabels([n for n, _, _ in cases]); axes[1].legend(handles=[Patch(color=BLUE, label="でたらめに散らばる点"), Patch(color=ORANGE, label="かたまって散らばる点")], frameon=False, fontsize=10, loc="lower right")
    fig.suptitle("試した8通りの置き方での2つの増え", y=1.0, fontsize=13); fig.tight_layout(); save(fig, f"a{NO}_two_gains.png", SRC + "500枚の平均。細い横線は95%の幅")


if __name__ == "__main__":
    main()
