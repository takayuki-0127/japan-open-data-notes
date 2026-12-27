"""3902：枠の端から端まで板を切らずに通るまっすぐの切れ目の数（全部の敷き方の数え上げと、順に置いて埋まった枠の確率の重み）"""
import csv, json
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3902）。板を敷く枠、全部の敷き方の数え上げと、順に置いてできる確率の重み"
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
SHAPES = ((4, 4), (4, 6), (5, 6), (6, 6), (5, 8), (6, 7), (6, 8))
FLAT = [i / 10 for i in range(1, 10)]                       # 順に置くとき、横を選ぶ割合
total = lambda K: sum(cut_lines(K))


def main():
    out = {"field_check": checked(), "shapes": {}, "flat_share": {}, "random_filled": {}, "big": {}}; dist = []; none = {}
    for h, w in SHAPES:
        A = all_ways(h, w); a, b = cut_lines(A); x = a + b; W = order_weight(A); k = f"{h}x{w}"; c = np.bincount(x); o = np.bincount(x, weights=W / W.sum())
        out["shapes"][k] = {"ways": len(A), "lines": h + w - 2, "all_mean": wmean(x), "order_mean": wmean(x, W), "all_per_line_pct": wmean(x) / (h + w - 2) * 100, "order_per_line_pct": wmean(x, W) / (h + w - 2) * 100, "all_vertical": wmean(a), "all_horizontal": wmean(b), "order_vertical": wmean(a, W), "order_horizontal": wmean(b, W),
                            "all_zero_ways": int(c[0]), "all_zero_pct": c[0] / len(A) * 100, "order_zero_pct": o[0] * 100, "min": int(x.min()), "max": int(x.max())}
        if (h, w) in MAIN:
            none[k] = A[x == x.min()][0]; dist += [{"frame": k, "lines": i, "ways": int(c[i]), "all_pct": c[i] / len(A) * 100, "order_pct": o[i] * 100} for i in range(len(c))]
            out["flat_share"][k] = {}
            for p in FLAT:
                V = order_weight(A, p); out["flat_share"][k][p] = {"total": wmean(x, V), "vertical": wmean(a, V), "horizontal": wmean(b, V)}
            F = filled(at_random(h, w, 200000, gen(3902, h, w, 2))); out["random_filled"][k] = {"runs": 200000, "filled": len(F), "mean": mean_band(total(F))}
    for n in (8, 10):
        x = total(pick_ways(n, n, 200000, gen(3902, n, n, 5))); y = total(filled(in_order(n, n, 20000, gen(3902, n, n, 1))))
        out["big"][f"{n}x{n}"] = {"lines": 2 * n - 2, "picked": 200000, "all": mean_band(x), "zero": int((x == 0).sum()), "zero_pct": mean_band((x == 0) * 100), "order_filled": len(y), "order": mean_band(y)}
    out["big"]["8x8"]["zero_remake"] = {s: int((total(pick_ways(8, 8, 200000, gen(s, 8, 8, 5))) == 0).sum()) for s in range(390201, 390206)}
    out["placed_6x6"] = {s: mean_band(total(filled(in_order(6, 6, 20000, gen(s, 6, 6, 1))))) for s in [3902] + list(range(390201, 390206))}
    dump(out, "a3902_main.json")
    wcsv(RES / "shapes.csv", [{"frame": k, **v} for k, v in out["shapes"].items()])
    wcsv(RES / "flat_share.csv", [{"frame": k, "flat_share": p, **d} for k, v in out["flat_share"].items() for p, d in v.items()])
    wcsv(DATA / "distribution.csv", dist)
    figures(out, dist, none)


def mark(ax, k):
    """端から端まで通る切れ目に紫の線を引く"""
    draw_ways(ax, k); h, w = k.shape; v = [x + 1 for x in range(w - 1) if not (k[:, x] == LEFT).any()]; r = [y + 1 for y in range(h - 1) if not (k[y] == TOP).any()]
    for x in v:
        ax.plot([x, x], [-.25, h + .25], color=PURPLE, lw=3.5, zorder=5)
    for y in r:
        ax.plot([-.25, w + .25], [y, y], color=PURPLE, lw=3.5, zorder=5)
    ax.set_xlim(-.3, w + .3); ax.set_ylim(h + .3, -.3); return len(v) + len(r)


def figures(out, dist, none):
    # ---- 図1 ----
    A = all_ways(6, 6); fig, ax = plt.subplots(1, 3, figsize=(12, 4.1), gridspec_kw={"width_ratios": [6, 6, 8]}); n = mark(ax[0], A[1000]); ax[0].set_title(f"6×6　切れ目（紫）{n}本\n（全部を並べた順の1,001通り目）", fontsize=11)
    n = mark(ax[1], none["6x6"]); ax[1].set_title(f"6×6　切れ目{n}本\n（いちばん少ない敷き方の、並べた順の1つ目）", fontsize=11); n = mark(ax[2], none["6x8"]); ax[2].set_title(f"6×8　切れ目{n}本\n（1本もない62通りの、並べた順の1つ目）", fontsize=11)
    fig.tight_layout(); save(fig, "a3902_examples.png", SRC + "。青い板が横、白い板が縦")
    # ---- 図2 ----
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, (h, w) in zip(axs, MAIN):
        k = f"{h}x{w}"; v = out["flat_share"][k]; ax.axhline(out["shapes"][k]["all_mean"], color=BLUE, lw=2, label="全部の敷き方"); ax.axhline(out["random_filled"][k]["mean"][0], color=GREEN, lw=1.5, ls="--", label="でたらめに置いて埋まった枠")
        y = [d["total"] for d in v.values()]; ax.plot(range(1, 10), y, "o-", color=GRAY, label="順に置いて埋まった枠（横を選ぶ割合を変える）"); ax.plot(5, v[.5]["total"], "o", ms=10, color=ORANGE, label="順に置いて埋まった枠（半々）")
        ax.set_title(f"{h}×{w}（引ける線{h + w - 2}本）", fontsize=12); ax.set_xlabel("順に置くとき、横を選ぶ割合（割）"); ax.set_xticks(range(1, 10)); ax.set_ylim(0, 7.5)
    axs[0].set_ylabel("切れ目の平均（本）"); h_, l_ = axs[0].get_legend_handles_labels(); fig.tight_layout(); fig.legend(h_, l_, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.08), fontsize=10); save(fig, "a3902_flat_share.png", SRC + "。でたらめの線は、200,000回ずつ置いた値（乱数の種 3902）")
    # ---- 図3 ----
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    for ax, (h, w) in zip(axs, MAIN):
        d = [r for r in dist if r["frame"] == f"{h}x{w}"]; x = np.array([r["lines"] for r in d]); s = out["shapes"][f"{h}x{w}"]
        ax.bar(x - .2, [r["all_pct"] for r in d], .4, color=BLUE, label="全部の敷き方"); ax.bar(x + .2, [r["order_pct"] for r in d], .4, color=ORANGE, label="順に置いて埋まった枠（半々）")
        ax.set_title(f"{h}×{w}　1本もない敷き方は{s['all_zero_ways']}通り\n平均　全部{rh(s['all_mean'], 2):.2f}・順{rh(s['order_mean'], 2):.2f}本", fontsize=11); ax.set_xlabel("切れ目（本）"); ax.set_xticks(x)
    axs[0].set_ylabel("敷き方の割合（%）"); axs[2].legend(frameon=False, fontsize=9.5, loc="upper right"); fig.tight_layout(); save(fig, "a3902_distribution.png", SRC)


if __name__ == "__main__":
    main()
