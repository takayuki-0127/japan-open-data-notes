"""3904：縦の板と横の板の数が6枚以上違う敷き方の割合（全部の敷き方の数え上げと、順に置いて埋まった枠の確率の重み）"""
import csv, json
from common import *

SRC = "出典：作成者が置いた架空のデータ（記事3904）。板を敷く枠、全部の敷き方の数え上げと、順に置いてできる確率の重み"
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


SHAPES = ((4, 4), (4, 6), (5, 6), (6, 6), (4, 9), (6, 7), (6, 8))
FLAT = [i / 10 for i in range(1, 10)]                       # 順に置くとき、横を選ぶ割合
LINES = (2, 4, 6, 8, 10)
far = lambda K: (np.abs(tall_minus_flat(K)) >= 6) * 100


def main():
    out = {"field_check": checked(), "shapes": {}, "flat_share_6x6": {}, "placed_6x6": {}}; ex = None
    for h, w in SHAPES:
        A = all_ways(h, w); x = tall_minus_flat(A); d = np.abs(x); W = order_weight(A); W3, W7 = order_weight(A, .3), order_weight(A, .7); k = f"{h}x{w}"
        out["shapes"][k] = {"ways": len(A), "boards": h * w // 2, "differences": {int(i): int((d == i).sum()) for i in np.unique(d)}, "share_pct": {i: {"all": wmean(d >= i) * 100, "order": wmean(d >= i, W) * 100, "order_flat_0.3": wmean(d >= i, W3) * 100, "order_flat_0.7": wmean(d >= i, W7) * 100} for i in LINES},
                            "mean_difference": {"all": wmean(d), "order": wmean(d, W)}, "tall_more_pct": {"all": wmean(x > 0) * 100, "order": wmean(x > 0, W) * 100}, "tall_share_pct": {"all": 50 + wmean(x) / (h * w) * 100, "order": 50 + wmean(x, W) / (h * w) * 100}}
        if (h, w) == (6, 6):
            for p in FLAT:
                V = order_weight(A, p); out["flat_share_6x6"][p] = {"six_or_more_pct": wmean(d >= 6, V) * 100, "tall_more_pct": wmean(x > 0, V) * 100, "tall_share_pct": 50 + wmean(x, V) / 36 * 100}
            sg = [{"tall_minus_flat": int(i), "ways": int((x == i).sum()), "all_pct": (x == i).mean() * 100, "order_pct": wmean(x == i, W) * 100} for i in np.unique(x)]
            ex = [(A[1000], "全部を並べた順の1,001通り目"), (A[x == 6][0], "差が6枚の、並べた順の1つ目"), (A[x == 14][0], "差が14枚の、並べた順の1つ目")]
    F = filled(at_random(6, 6, 200000, gen(3904, 6, 6, 2))); out["random_filled_6x6"] = {"runs": 200000, "filled": len(F), "six_or_more_pct": mean_band(far(F))}
    out["placed_6x6"] = {s: mean_band(far(filled(in_order(6, 6, 20000, gen(s, 6, 6, 1))))) for s in [3904] + list(range(390401, 390406))}
    dump(out, "a3904_main.json")
    wcsv(RES / "shapes.csv", [{"frame": k, "ways": v["ways"], "difference_at_least": i, **q} for k, v in out["shapes"].items() for i, q in v["share_pct"].items()])
    wcsv(RES / "flat_share.csv", [{"flat_share": p, **v} for p, v in out["flat_share_6x6"].items()])
    wcsv(DATA / "differences_6x6.csv", sg)
    figures(out, sg, ex)


def figures(out, sg, ex):
    # ---- 図1 ----
    fig, ax = plt.subplots(1, 3, figsize=(11, 4.1))
    for a, (k, t) in zip(ax, ex):
        draw_ways(a, k); u, f = int((k == TOP).sum()), int((k == LEFT).sum()); a.set_title(f"縦{u}枚・横{f}枚（差{abs(u - f)}枚）\n（{t}）", fontsize=11)
    fig.suptitle("6×6の敷き方の例（白い板が縦、青い板が横）", fontsize=13, y=1.04); fig.tight_layout(); save(fig, "a3904_examples.png", SRC)
    # ---- 図2 ----
    v = out["flat_share_6x6"]; s = out["shapes"]["6x6"]["share_pct"][6]; r = out["random_filled_6x6"]["six_or_more_pct"][0]; fig, ax = plt.subplots(figsize=(10, 4.8)); y = [d["six_or_more_pct"] for d in v.values()]
    ax.axhline(s["all"], color=BLUE, lw=2, label=f"全部の敷き方　{rh(s['all'], 1):.1f}%"); ax.axhline(r, color=GREEN, lw=1.5, ls="--", label=f"でたらめに置いて埋まった枠　{rh(r, 1):.1f}%")
    ax.plot(range(1, 10), y, "o-", color=GRAY, label="順に置いて埋まった枠（横を選ぶ割合を変える）"); ax.plot(5, y[4], "o", ms=11, color=ORANGE, label=f"順に置いて埋まった枠（半々）　{rh(y[4], 1):.1f}%")
    for i, q in enumerate(y, 1):
        ax.text(i, q + 3, f"{rh(q, 1):.1f}", ha="center", fontsize=10)
    ax.set_ylim(0, 112); ax.set_xticks(range(1, 10)); ax.set_xlabel("順に置くとき、横を選ぶ割合（割）"); ax.set_ylabel("差が6枚以上の割合（%）"); ax.legend(frameon=False, loc="lower left", fontsize=10); ax.set_title("6×6で縦と横の差が6枚以上の割合は、横を選ぶ割合で大きく動く", fontsize=12); save(fig, "a3904_flat_share.png", SRC + "。でたらめの線は、200,000回置いた値（乱数の種 3904）")
    # ---- 図3 ----
    x = np.array([r["tall_minus_flat"] for r in sg]); fig, ax = plt.subplots(figsize=(10, 4.6)); ax.axvspan(-4, 4, color=GRAY, alpha=.18, lw=0); ax.text(0, 38, "差が2枚", ha="center", fontsize=10.5)
    ax.bar(x - .7, [r["all_pct"] for r in sg], 1.4, color=BLUE, label="全部の敷き方"); ax.bar(x + .7, [r["order_pct"] for r in sg], 1.4, color=ORANGE, label="順に置いて埋まった枠（半々）")
    ax.set_xticks(x); ax.set_xticklabels([f"横が{-i}枚\n多い" if i < 0 else f"縦が{i}枚\n多い" for i in x], fontsize=9.5); ax.set_ylim(0, 42); ax.set_ylabel("敷き方の割合（%）"); ax.legend(frameon=False, fontsize=10, loc="upper left"); ax.set_title("横か縦かを半々で選んで順に置くと、縦の板が多い側に寄る（6×6）", fontsize=12); save(fig, "a3904_sides.png", SRC)


if __name__ == "__main__":
    main()
