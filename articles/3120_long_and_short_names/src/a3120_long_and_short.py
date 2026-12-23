"""3120 長い名前（幅14）と短い名前（幅4）が半分ずつまざる図で、長い名前が抜ける割合は短い名前の何倍か（地図の文字）

どの図も長い名前と短い名前をちょうど半分ずつにし、同じでたらめな順で入れる。確かめに、長い順・短い順でも入れる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from common import (make_even, make_cluster, make_rank, place, boxes, share_in, mean_band, boot_band, q_inv, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, W, H, SIZE, DATA, RES, BLUE, ORANGE, GRAY, INK, LIGHT, PURPLE, RUNS)

NO = 3120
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


LONG, SHORT = 14., 4.


def widths(n, seed=FIELD_SEED, long=LONG, short=SHORT):
    """どの点が長い名前か［図×点］と、名前の幅。どの図もちょうど半分"""
    q = np.random.default_rng([NO, 4] if seed == FIELD_SEED else [NO, 4, seed]).random((RUNS, n)); g = np.argsort(np.argsort(q, 1), 1) < n // 2
    return g, np.where(g, long, short)


def compare(x, y, k, g, w, **kw):
    """長い名前・短い名前それぞれの抜ける割合と、その比"""
    p = place(x, y, k, w=w, **kw); m = p < 0; a, b = 100 - share_in(p, g), 100 - share_in(p, ~g)
    return {"long_out": band(a), "short_out": band(b), "times": ratio_band(a, b), "long_minus_short": band(a - b), "all_in": band(share_in(p)), "long_share_of_out": [100 * z for z in ratio_band((m & g).sum(1), m.sum(1))],
            "long_out_swing": swing(a), "short_out_swing": swing(b), "maps_long_higher_same_lower": [int((a > b).sum()), int((a == b).sum()), int((a < b).sum())]}


def main():
    out = {"field_check": check_field()}
    x, y, k = field("even", 200); g, w = widths(200); out["main"] = compare(x, y, k, g, w); out["recheck"] = bad_boxes(x, y, place(x, y, k, w=w), w)
    first = {"long_first": k - 2 * g, "short_first": k + 2 * g}      # 仲間の中はでたらめな順のまま
    out["order"] = {t: compare(x, y, q, g, w) for t, q in first.items()}
    out["recheck_order"] = {t: bad_boxes(x, y, place(x, y, q, w=w), w) for t, q in first.items()}
    out["one_width"] = {str(int(z)): band(100 - share_in(place(x, y, k, w=z))) for z in (LONG, SHORT)}
    mix = place(x, y, k, w=w); out["mixed_minus_one_width"] = {"long": band(100 - share_in(mix, g) - (100 - share_in(place(x, y, k, w=LONG)))), "short": band(100 - share_in(mix, ~g) - (100 - share_in(place(x, y, k, w=SHORT))))}
    out["places"] = {str(d): compare(x, y, k, g, w, dirs=d) for d in (1, 8)}; out["may_go_outside"] = compare(x, y, k, g, w, keep_in=False)
    out["points"] = {str(n): compare(*field("even", n), *widths(n)) for n in (100, 300)}; out["cluster200"] = compare(*field("cluster", 200), g, w); out["width_10_6"] = compare(x, y, k, *widths(200, long=10., short=6.))
    out["remake"] = []
    for s in REMAKE:
        u, v, r = field("even", 200, s); h, z = widths(200, s); e, f, q = compare(u, v, r, h, z), compare(u, v, r - 2 * h, h, z), compare(u, v, r + 2 * h, h, z)
        out["remake"].append({"seed": s, **{t: e[t][0] for t in ("long_out", "short_out", "times")}, "times_long_first": f["times"][0], "times_short_first": q["times"][0]})
    out["remake_range"] = {q: span([e[q] for e in out["remake"]]) for q in out["remake"][0] if q != "seed"}
    (RES / f"a{NO}_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    M, O = out["main"], out["order"]
    cases = [("でたらめ200個（主）", M, BLUE), ("でたらめ100個", out["points"]["100"], BLUE), ("でたらめ300個", out["points"]["300"], BLUE), ("かたまる200個", out["cluster200"], ORANGE), ("1か所", out["places"]["1"], BLUE), ("8か所", out["places"]["8"], BLUE),
             ("図の外へ出てよい", out["may_go_outside"], BLUE), ("幅10と6", out["width_10_6"], BLUE), ("長い名前から先に入れる", O["long_first"], BLUE), ("短い名前から先に入れる", O["short_first"], BLUE)]
    write_csv(RES / "cases.csv", [{"case": n, **flat("long_out", v["long_out"]), **flat("short_out", v["short_out"]), **flat("times", v["times"]), **flat("all_in", v["all_in"])} for n, v, _ in cases])
    write_csv(DATA / "out_by_map.csv", [{"map": i + 1, "long_out": int(((mix < 0) & g)[i].sum()), "short_out": int(((mix < 0) & ~g)[i].sum())} for i in range(RUNS)])

    # ---- 図1：1枚目の図の例 ----
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 6.0)); col = [PURPLE if z else LIGHT for z in g[0]]
    for ax, r, t in zip(axes, (k, first["long_first"]), ("でたらめな順", "長い名前から先")):
        p = place(x, y, r, w=w)[0]; draw_map(ax, x[0], y[0], p, col, w[0]); ax.set_title(f"{t}：抜けは長い{int(((p < 0) & g[0]).sum())}本・短い{int(((p < 0) & ~g[0]).sum())}本")
    fig.suptitle("同じ200個の点で、入れる順だけを変えた1枚", y=1.0, fontsize=13); fig.subplots_adjust(left=.01, right=.99, wspace=.04, bottom=.08, top=.9)
    map_legend(fig, [(PURPLE, "長い名前（幅14）"), (LIGHT, "短い名前（幅4）")]); save(fig, f"a{NO}_map_example.png", SRC + "長い名前と短い名前は100本ずつ")

    # ---- 図2：入れる順で向きが変わる ----
    fig, ax = plt.subplots(figsize=(8.6, 4.9)); z = (("でたらめな順（主）", M), ("長い名前から先", O["long_first"]), ("短い名前から先", O["short_first"]))
    for i, (t, v) in enumerate(z):
        for d, q, c, n in ((-.19, "long_out", PURPLE, "長い名前（幅14）"), (.19, "short_out", LIGHT, "短い名前（幅4）")):
            b = v[q]; ax.bar(i + d, b[0], width=.36, color=c, edgecolor=INK if c == LIGHT else c, lw=.8, label=n if i == 0 else None); ax.plot([i + d] * 2, b[1:], color=INK, lw=1.6); ax.text(i + d, b[2] + 1, show(b[0], 1) + "%", ha="center", fontsize=10.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{t}\n長い÷短い＝{show(v['times'][0])}倍" for t, v in z]); ax.set_ylim(0, 54); ax.set_ylabel("抜ける割合（%）"); ax.legend(frameon=False, fontsize=10, loc="upper left"); ax.set_title("入れる順を変えると、多く抜ける側が入れかわることがある")
    save(fig, f"a{NO}_by_order.png", SRC + "でたらめに散らばる200個、500枚の平均。細い縦線は95%の幅", y=-.03)

    # ---- 図3：置き方ごとの倍率 ----
    fig, ax = plt.subplots(figsize=(9, 5.2)); yy = np.arange(len(cases))[::-1]
    for i, (t, v, c) in zip(yy, cases):
        b = v["times"]; ax.plot(b[1:], [i, i], color=INK, lw=1.6); ax.plot(b[0], i, "s" if c == ORANGE else "o", color=c, ms=8); ax.text(b[2] * 1.07, i, show(b[0]) + "倍", va="center", fontsize=10.5)
    ax.axvline(1, color=INK, ls=":", lw=1.4); ax.set_xscale("log"); ax.set_xlim(.5, 28); ax.set_xticks((.5, 1, 2, 5, 10, 20)); ax.set_xticklabels(("0.5", "1", "2", "5", "10", "20")); ax.minorticks_off()
    ax.set_yticks(yy); ax.set_yticklabels([t for t, _, _ in cases]); ax.set_xlabel("長い名前の抜ける割合は、短い名前の何倍か（目もりは等しい比の間隔）"); ax.set_title("置き方ごとの倍率")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, ms=8, label="でたらめに散らばる点"), Line2D([], [], marker="s", ls="", color=ORANGE, ms=8, label="かたまって散らばる点"), Line2D([], [], ls=":", color=INK, label="1倍（同じ割合）")], frameon=False, fontsize=10, loc="upper right")
    save(fig, f"a{NO}_times_by_case.png", SRC + "500枚の平均どうしの比。細い横線は95%の幅", y=-.03)


if __name__ == "__main__":
    main()
