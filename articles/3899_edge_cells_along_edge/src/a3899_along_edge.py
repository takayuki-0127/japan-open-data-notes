"""記事3899：ふちのマスにある板が、ふちに沿って寝ている割合を、全部の敷き方と、順に置いて埋まった枠とで数える"""
import csv, json
from common import *

NO = 3899
SRC = "出典：作成者が置いた架空の枠と板"
gen = lambda *a: np.random.default_rng(list(a))


def wcsv(path, head, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head)
        w.writerows([[f"{x:.6f}" if isinstance(x, float) else x for x in r] for r in rows])


def wmean(x, W=None):
    return float(np.average(np.asarray(x, float), weights=W))


def band(x):
    m, a, b = mean_band(x); return {"n": len(x), "mean": m, "low": a, "high": b}


def edge_boards(K):
    """長い辺が枠のふちに付いている板の数"""
    return (K[:, [0, -1]] == LEFT).sum((1, 2)) + (K[:, :, [0, -1]] == TOP).sum((1, 2))


def parts(K, W=None):
    f = K < TOP; n = len(K); m = lambda v: wmean(v.reshape(n, -1).mean(1) * 100, W)
    return {"top": m(f[:, 0, 1:-1]), "left": m(~f[:, 1:-1, 0]), "bottom": m(f[:, -1, 1:-1]), "right": m(~f[:, 1:-1, -1]), "inside_flat": m(f[:, 1:-1, 1:-1]), "whole_flat": m(f)}


def filled(K):
    return K[left_over(K) == 0]


def by_columns(K):
    """行と列を入れかえた敷き方（横の板は縦の板になる）。これに順の重みを付けると、左上から下へ、次の列へ、と置いた値になる"""
    return np.array([TOP, BOTTOM, LEFT, RIGHT], np.uint8)[K.transpose(0, 2, 1)]


def main():
    got = rounded(field_check())
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    out["frames"], out["formula"] = {}, {}; share = lambda K: along_edge(K) * 100
    for h, w in ((4, 4), (4, 6), (5, 6), (6, 6), (6, 7), (6, 8)):
        A = all_ways(h, w); x = share(A); q = {str(p): wmean(x, order_weight(A, p)) for p in (.1, .3, .4, .5, .6, .7, .9)}
        out["frames"][f"{h}x{w}"] = {"all": wmean(x), "in_order": q["0.5"], "in_order_p": q, "edge_cells": 2 * (h + w - 4)}
        e = edge_boards(A); s, c = pairs(A), four_corners(A); W = order_weight(A); cells = np.rint(along_edge(A) * 2 * (h + w - 4)).astype(int)
        out["formula"][f"{h}x{w}"] = {"pairs_minus_corners_eq": bool((s - c == h + w - 1 - e).all()), "boards_from_cells": bool((2 * e == cells + 4).all()),
                                      "all": {"edge_boards": wmean(e), "pairs": wmean(s), "corners": wmean(c)}, "in_order": {"edge_boards": wmean(e, W), "pairs": wmean(s, W), "corners": wmean(c, W)}}
    A = all_ways(6, 6); W = order_weight(A); x = share(A); cells = np.rint(along_edge(A) * 16).astype(int)
    out["main"] = {"all": wmean(x), "in_order": wmean(x, W), "gap": wmean(x, W) - wmean(x), "minimum_cells": int(cells.min()), "maximum_cells": int(cells.max())}
    out["parts"] = {"all": parts(A), "in_order": parts(A, W), "in_order_by_columns": parts(A, order_weight(by_columns(A)))}
    out["by_columns_share"] = wmean(x, order_weight(by_columns(A)))
    out["spread"] = {str(k): {"ways": int((cells == k).sum()), "all_pct": float((cells == k).mean() * 100), "in_order_pct": wmean(cells == k, W) * 100} for k in range(0, 17) if (cells == k).any()}
    out["random_filled"] = {}
    for h, w in ((6, 6), (6, 8)):
        out["random_filled"][f"{h}x{w}"] = band(share(filled(at_random(h, w, 200000, gen(NO, h, w, 2)))))
    out["placed_6x6"] = {str(s): band(share(filled(in_order(6, 6, 20000, gen(s, 6, 6, 1))))) for s in [NO] + [NO * 100 + i for i in range(1, 6)]}
    out["bigger"] = {f"{n}x{n}": {"all": band(share(pick_ways(n, n, 20000, gen(NO, n, n, 0)))), "in_order": band(share(filled(in_order(n, n, 20000, gen(NO, n, n, 1)))))} for n in (8, 10)}
    # 別の数え方：板に番号を振り、角を除くふちのマスごとに、同じ板のもう片方のマスも同じふちにあるかを見る（6×6の全部）
    side = [((y, x), "tb") for y in (0, 5) for x in range(1, 5)] + [((y, x), "lr") for x in (0, 5) for y in range(1, 5)]
    mate = {LEFT: (0, 1), RIGHT: (0, -1), TOP: (1, 0), BOTTOM: (-1, 0)}
    other = [sum((y + mate[int(k[y, x])][0] == y) if t == "tb" else (x + mate[int(k[y, x])][1] == x) for (y, x), t in side) for k in A]
    out["other_count_same"] = bool((np.array(other) == cells).all())
    json.dump(out, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    fr = out["frames"]; ps = ["0.1", "0.3", "0.4", "0.5", "0.6", "0.7", "0.9"]
    wcsv(RES / "by_frame.csv", ["枠", "ふちのマス_角を除く", "全部の敷き方_%"] + [f"順に置いて埋まった_横を選ぶ割合{p}_%" for p in ps], [[n.replace("x", "×"), d["edge_cells"], d["all"]] + [d["in_order_p"][p] for p in ps] for n, d in fr.items()])
    wcsv(RES / "by_side_6x6.csv", ["集まり", "上のふち_%", "左のふち_%", "下のふち_%", "右のふち_%", "内側で横に寝たマス_%", "枠の全体で横に寝たマス_%"], [[t] + list(out["parts"][k].values()) for t, k in (("全部の敷き方", "all"), ("順に置いて埋まった枠", "in_order"), ("列ごとに順に置いて埋まった枠", "in_order_by_columns"))])
    wcsv(DATA / "spread_6x6.csv", ["ふちに沿うマスの数", "敷き方の数", "全部の敷き方_%", "順に置いて埋まった枠_%"], [[int(k)] + list(v.values()) for k, v in out["spread"].items()])
    wcsv(DATA / "placed_6x6.csv", ["種", "埋まった回", "ふちに沿う割合_%", "幅_下", "幅_上"], [[s] + list(d.values()) for s, d in out["placed_6x6"].items()])

    # 図1：絵（1,001通り目と、いちばん少ない・多い敷き方の並びでの初めの1つ）
    fig, ax = plt.subplots(1, 3, figsize=(11, 4.4))
    for a, i, t in zip(ax, (1000, int(np.argmin(cells)), int(np.argmax(cells))), ("全部の並びの1,001通り目", "いちばん少ない敷き方の初めの1つ", "いちばん多い敷き方の初めの1つ")):
        draw_ways(a, A[i]); f = A[i] < TOP
        for (y, x0), s in side:
            if f[y, x0] == (s == "tb"):
                a.plot(x0 + .5, y + .5, "o", color=PURPLE, ms=7, zorder=5)
        a.set_title(f"{t}\n16マスのうち{cells[i]}マス", fontsize=10)
    fig.tight_layout(); save(fig, f"a{NO}_examples.png", SRC + "。丸＝ふちに沿って寝た板のマス（角の4マスは数えない）")
    # 図2：ふちごと
    fig, ax = plt.subplots(figsize=(9, 4.5)); lab = ["4つのふち\nの合計", "上", "左", "下", "右"]; xx = np.arange(5)
    for i, (k, c, t) in enumerate((("all", BLUE, "全部の敷き方"), ("in_order", ORANGE, "順に置いて埋まった枠"))):
        v = [out["main"][k]] + [out["parts"][k][s] for s in ("top", "left", "bottom", "right")]; ax.bar(xx + (i - .5) * .38, v, .36, color=c, label=t)
        for j in range(5):
            ax.text(xx[j] + (i - .5) * .38, v[j] + 1, f"{round_half_up(v[j], 1)}", ha="center", fontsize=9)
    ax.set_xticks(xx, lab); ax.set(ylim=(0, 105), ylabel="ふちに沿って寝ているマスの割合（%）"); ax.legend(frameon=False, ncol=2, loc="upper right", fontsize=9.5); ax.set_title("6×6のふちのマス（角の4マスを除く）", loc="left")
    save(fig, f"a{NO}_by_side.png", SRC + "。どちらも数え上げた値。順に置くときは、横か縦かを半々で選ぶ", y=-0.04)
    # 図3：横を選ぶ割合と枠
    fig, ax = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True); pv = [float(p) for p in ps]
    for a, n in zip(ax, ("4x6", "6x6", "6x8")):
        v = [fr[n]["in_order_p"][p] for p in ps]; a.plot(pv, v, color=GRAY, marker="o", lw=1.5, ms=5, label="順に置く（横を選ぶ割合を変える）"); a.plot([.5], [v[3]], "o", color=ORANGE, ms=9, label="順に置く（半々、主な場）")
        a.axhline(fr[n]["all"], color=BLUE, lw=2, label="全部の敷き方"); a.set_title(n.replace("x", "×") + "の枠"); a.set_xticks([.1, .3, .5, .7, .9], ["1割", "3割", "5割", "7割", "9割"]); a.set_xlabel("横を選ぶ割合")
    ax[0].set(ylim=(0, 100), ylabel="ふちに沿って寝ているマスの割合（%）"); ax[1].legend(frameon=False, fontsize=9, loc="lower center"); fig.tight_layout()
    save(fig, f"a{NO}_p_flat.png", SRC + "。どれも数え上げた値")
    out.pop("field_check"); print(json.dumps(out, ensure_ascii=False)); print("field", got == FIELD_EXPECTED)


if __name__ == "__main__":
    main()
