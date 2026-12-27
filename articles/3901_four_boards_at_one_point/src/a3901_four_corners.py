"""3901：4枚の板の角が1点に集まる所の数（全部の敷き方の数え上げと、順に置いて埋まった枠の確率の重み）"""
import csv, json
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3901）。板を敷く枠、全部の敷き方の数え上げと、順に置いてできる確率の重み"
gen = lambda *a: np.random.default_rng(list(a))


def rh(x, n=4):
    return round_half_up(x, n)


def dump(d, name):
    f = lambda v: {str(k): f(i) for k, i in v.items()} if isinstance(v, dict) else [f(i) for i in v] if isinstance(v, (list, tuple, np.ndarray)) else bool(v) if isinstance(v, (bool, np.bool_)) else int(v) if isinstance(v, (int, np.integer)) else round(float(v), 10) if isinstance(v, (float, np.floating)) else v
    (RES / name).write_text(json.dumps(f(d), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def wcsv(path, rows):
    """csv モジュールで書き、読み直して列の数がそろうかを確かめる"""
    g = lambda v: rh(v, 6) if isinstance(v, (float, np.floating)) else v
    with open(path, "w", newline="", encoding="utf-8") as h:
        w = csv.writer(h, lineterminator="\n"); w.writerow(rows[0]); w.writerows([g(v) for v in r.values()] for r in rows)
    with open(path, newline="", encoding="utf-8") as h:
        assert {len(r) for r in csv.reader(h)} == {len(rows[0])}


def checked():
    got = rounded(field_check()); assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def wmean(x, W=None):
    return float(np.average(np.asarray(x, float), weights=W))


def filled(K):
    """全部埋まった枠だけを取り出す"""
    return K[left_over(K) == 0]


MAIN = ((5, 6), (6, 6), (6, 8))
SHAPES = ((4, 4), (4, 6), (5, 6), (4, 9), (3, 12), (6, 6), (5, 8), (6, 7), (6, 8))
FLAT = [i / 10 for i in range(1, 10)]                       # 順に置くとき、横を選ぶ割合


def edge_boards(K):
    """長い辺が枠のふちに付いている板の数"""
    return (K[:, [0, -1]] == LEFT).sum((1, 2)) + (K[:, :, [0, -1]] == TOP).sum((1, 2))


def main():
    out = {"field_check": checked(), "shapes": {}, "flat_share": {}, "random_filled": {}, "big": {}, "formula": {}}; dist = []; zero = {}
    for h, w in SHAPES:
        A = all_ways(h, w); x = four_corners(A); W = order_weight(A); n = (h - 1) * (w - 1); c = np.bincount(x); o = np.bincount(x, weights=W / W.sum()); k = f"{h}x{w}"; e = edge_boards(A); q = pairs(A)
        out["shapes"][k] = {"ways": len(A), "inner_points": n, "all_mean": wmean(x), "order_mean": wmean(x, W), "all_per_100_points": wmean(x) / n * 100, "order_per_100_points": wmean(x, W) / n * 100,
                            "all_zero_ways": int(c[0]), "all_zero_pct": c[0] / len(A) * 100, "order_zero_pct": o[0] * 100, "max": int(x.max()), "q10": int(q_inv(x, .1)), "median": int(q_inv(x, .5)), "q90": int(q_inv(x, .9))}
        out["formula"][k] = {"squares_minus_corners_equals_h_plus_w_minus_1_minus_edge_boards": bool((q - x == h + w - 1 - e).all()), "no_corner_is_one_square": bool(((x == 0) == (q == 1)).all()),
                             "all": {"squares": wmean(q), "edge_boards": wmean(e)}, "order": {"squares": wmean(q, W), "edge_boards": wmean(e, W)}}
        if (h, w) in MAIN:
            zero[k] = A[x == 0]; dist += [{"frame": k, "points": i, "ways": int(c[i]), "all_pct": c[i] / len(A) * 100, "order_pct": o[i] * 100} for i in range(len(c))]
            out["flat_share"][k] = {p: wmean(x, order_weight(A, p)) for p in FLAT}
            F = filled(at_random(h, w, 200000, gen(3901, h, w, 2))); y = four_corners(F); out["random_filled"][k] = {"runs": 200000, "filled": len(F), "mean": mean_band(y), "zero": int((y == 0).sum())}
    for n in (8, 10):
        out["big"][f"{n}x{n}"] = {"inner_points": (n - 1) ** 2, "all": mean_band(four_corners(pick_ways(n, n, 20000, gen(3901, n, n, 0)))), "order": mean_band(four_corners(filled(in_order(n, n, 20000, gen(3901, n, n, 1)))))}
    out["placed_6x6"] = {s: mean_band(four_corners(filled(in_order(6, 6, 20000, gen(s, 6, 6, 1))))) for s in [3901] + list(range(390101, 390106))}
    out["zero_examples"] = {k: ["/".join("".join(map(str, r)) for r in a) for a in v] for k, v in zero.items()}
    dump(out, "a3901_main.json")
    wcsv(RES / "shapes.csv", [{"frame": k, **v} for k, v in out["shapes"].items()])
    wcsv(RES / "flat_share.csv", [{"flat_share": p, **{k: v[p] for k, v in out["flat_share"].items()}} for p in FLAT])
    wcsv(DATA / "distribution.csv", dist)
    figures(out, zero, dist)


def mark(ax, k):
    """4枚の角が集まる点に丸を打つ"""
    draw_ways(ax, k); a, b, c = k[:-1, :-1], k[:-1, 1:], k[1:, :-1]; y, x = np.nonzero((a != LEFT) & (c != LEFT) & (a != TOP) & (b != TOP))
    ax.plot(x + 1, y + 1, "o", ms=9, color=PURPLE, zorder=5); return len(y)


def figures(out, zero, dist):
    # ---- 図1 ----
    A = all_ways(6, 6); fig, ax = plt.subplots(1, 3, figsize=(11, 4.1)); n = mark(ax[0], A[1000]); ax[0].set_title(f"4枚の角が集まる点（紫）が{n}か所\n（全部を並べた順の1,001通り目）", fontsize=11)
    for a, k, t in zip(ax[1:], zero["6x6"], ("1つ目", "2つ目")):
        assert mark(a, k) == 0; a.set_title(f"1か所もない敷き方\n（6×6の全部で2通り、その{t}）", fontsize=11)
    fig.suptitle("6×6の敷き方の例（青い板が横、白い板が縦）", fontsize=13, y=1.04); fig.tight_layout(); save(fig, "a3901_examples.png", SRC)
    # ---- 図2 ----
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, (h, w) in zip(axs, MAIN):
        d = [r for r in dist if r["frame"] == f"{h}x{w}"]; x = np.array([r["points"] for r in d]); s = out["shapes"][f"{h}x{w}"]
        ax.bar(x - .2, [r["all_pct"] for r in d], .4, color=BLUE, label="全部の敷き方"); ax.bar(x + .2, [r["order_pct"] for r in d], .4, color=ORANGE, label="順に置いて埋まった枠（半々）")
        ax.set_title(f"{h}×{w}（{s['ways']:,}通り）\n平均　全部{rh(s['all_mean'], 2):.2f}・順{rh(s['order_mean'], 2):.2f}か所", fontsize=11); ax.set_xlabel("4枚の角が集まる点（か所）"); ax.set_xticks(x[::2])
    axs[0].set_ylabel("敷き方の割合（%）"); axs[0].set_ylim(0, 32); axs[2].legend(frameon=False, fontsize=9.5, loc="upper right"); fig.tight_layout(); save(fig, "a3901_distribution.png", SRC)
    # ---- 図3 ----
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (h, w) in zip(axs, MAIN):
        k = f"{h}x{w}"; v = out["flat_share"][k]; ax.axhline(out["shapes"][k]["all_mean"], color=BLUE, lw=2, label="全部の敷き方"); ax.axhline(out["random_filled"][k]["mean"][0], color=GREEN, lw=1.5, ls="--", label="でたらめに置いて埋まった枠")
        ax.plot([p * 10 for p in FLAT], list(v.values()), "o-", color=GRAY, label="順に置いて埋まった枠（横を選ぶ割合を変える）"); ax.plot(5, v[.5], "o", ms=10, color=ORANGE, label="順に置いて埋まった枠（半々）")
        ax.set_title(f"{h}×{w}", fontsize=12); ax.set_xlabel("順に置くとき、横を選ぶ割合（割）"); ax.set_xticks(range(1, 10)); ax.set_ylim(0, max(v.values()) * 1.08)
    axs[0].set_ylabel("4枚の角が集まる点の平均（か所）"); h_, l_ = axs[0].get_legend_handles_labels(); fig.tight_layout(); fig.legend(h_, l_, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.08), fontsize=10); save(fig, "a3901_flat_share.png", SRC + "。でたらめの線は、200,000回ずつ置いた値（乱数の種 3901）")


if __name__ == "__main__":
    main()
