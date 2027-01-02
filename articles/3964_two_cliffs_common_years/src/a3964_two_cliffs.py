"""3964 似かたのちがう2つのがけで、片方に残った縞の年のうち、もう片方にも残っている割合"""
import csv, json
from common import *

NO = 3964
SRC = f"出典：作成者が置いた架空の場（記事{NO}、乱数の種 {NO}）"
COLOR = {1.5: GREEN, 3.0: BLUE, 6.0: ORANGE}
ALIKE = (0.3, 0.6, 0.9)                                      # 増減の似かた（相関）
r4 = lambda v: round_half_up(v, 4)
band = lambda v: [r4(q) for q in mean_ci(v)]                 # 平均・幅の下・幅の上（場所ごとの値から）
rng = lambda *a: np.random.default_rng([NO, *a])
KINDS = {"とがった山": "sharp", "まれに大きく削れる": "rare", "前の年に似る": "follow"}
span = lambda v: [r4(min(v)), r4(max(v))]


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, newline="", encoding="utf-8") as f:
        assert len({len(r) for r in csv.reader(f)}) == 1


def left(z, spread, mean=MEAN):
    """年ごとに残った縞の厚さ（µm）"""
    return kept(heights(changes(z, mean, spread)))


def left_fine(g, spread, cuts, sites=500, mean=MEAN):
    """1年を cuts 回に分けた場。1年の平均とばらつきは同じ"""
    return by_year(kept(heights(changes(draw_z(g, sites, YEARS * cuts), mean / cuts, spread / np.sqrt(cuts)))), cuts)


def cliffs(g, alike, spread, n=2, kind="bell", cuts=1, sites=SITES):
    """n か所のがけの、縞が残る年の表。増減の振れ＝√似かた×共通の振れ＋√（1−似かた）×その場所だけの振れ"""
    z = draw_z(g, sites, YEARS * cuts, kind); out = []
    for _ in range(n):
        x = changes(np.sqrt(alike) * z + np.sqrt(1 - alike) * draw_z(g, sites, YEARS * cuts, kind), MEAN / cuts, spread / np.sqrt(cuts))
        out.append(by_year(kept(heights(x)), cuts) > 0)
    return out


def share(a, b):
    """片方に残った年のうちもう片方にも残る割合ほか（1,000年の何%かは場所を合わせた値）"""
    return {"other_also_pct": band(100 * (a & b).sum(1) / a.sum(1)), "other_also_pooled_pct": r4(100 * (a & b).sum() / a.sum()), "one_pct": r4(100 * a.mean()),
            "both_pct": r4(100 * (a & b).mean()), "only_one_pct": r4(100 * (a ^ b).mean()), "either_pct": r4(100 * (a | b).mean()), "neither_pct": r4(100 * (~a & ~b).mean())}


def main():
    got = rounded(field_check()); by, rows = {}, []
    seed = lambda s, r: np.random.default_rng(NO) if (s, r) == (3.0, 0.6) else rng(int(10 * s), int(10 * r))
    for s in SPREADS:
        for r in (0.0,) + ALIKE:
            a, b = cliffs(seed(s, r), r, s); o = share(a, b)
            if (s, r) == (3.0, 0.6): A, B = a, b
            if r:
                g = [share(*cliffs(rng(i) if (s, r) == (3.0, 0.6) else rng(i, int(10 * s), int(10 * r)), r, s)) for i in range(1, 6)]
                o["again_range"] = span([q["other_also_pct"][0] for q in g]); o["again_range_pooled"] = span([q["other_also_pooled_pct"] for q in g])
                big = []
                for i in range(101, 111):
                    p, q = cliffs(rng(i, int(10 * s), int(10 * r)), r, s); big.append(100 * (p & q).sum(1) / p.sum(1))
                o["pairs_20000_other_also_pct"] = band(np.concatenate(big))
            by[f"{s:g}mm・似かた{r:g}"] = o; rows.append([f"{s:g}mm", r, "主な置き方", *o["other_also_pct"], o["either_pct"], o["neither_pct"]])
    shapes = {a: {f"{r:g}": share(*cliffs(rng(10 + j) if r == 0.6 else rng(10 + j, int(10 * r)), r, 3.0, kind=k)) for r in ALIKE} for j, (a, k) in enumerate(KINDS.items())}
    split = {q: {f"{r:g}": share(*cliffs(rng(20, q) if r == 0.6 else rng(20, q, int(10 * r)), r, 3.0, cuts=q, sites=500)) for r in ALIKE} for q in (1, 2, 4)}
    rows += [["3mm", r, n, *o["other_also_pct"], o["either_pct"], o["neither_pct"]] for n, w in [*shapes.items(), *((f"1年を{q}回に分ける（500か所）", v) for q, v in split.items())] for r, o in w.items()]
    more = {}
    for r in (0.0,) + ALIKE:
        c = cliffs(rng(40, int(10 * r)), r, 3.0, 5); any_ = np.zeros_like(c[0]); v = {}
        for j, k in enumerate(c): any_ |= k; v[j + 1] = band(100 * any_.mean(1))
        more[f"{r:g}"] = v
    json.dump({"no": NO, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, "sites": SITES, "years": YEARS, "by_setting": by, "other_shapes_3mm": shapes, "split_year_3mm": split,
               "somewhere_by_number_of_cliffs_3mm": more}, open(RES / f"a{NO}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_csv(RES / "by_setting.csv", ["ばらつき", "似かた", "場", "もう片方にもある%", "幅の下", "幅の上", "どちらかにある年（1000年の%）", "どちらにもない年（1000年の%）"], rows)
    write_csv(DATA / "years_found_by_cliffs.csv", ["がけの数", *(f"似かた{r}（1000年の%）" for r in more)], [[n, *(v[n][0] for v in more.values())] for n in range(1, 6)])

    # 図1：2つのがけの残った年（1組）
    p = 100 * (A & B).sum(1) / A.sum(1); a, b = A[:, 450:550], B[:, 450:550]; w = 100 * (a & b).sum(1) / np.maximum(a.sum(1), 1); m = p.mean()
    fit = np.abs(p - m) + np.abs(w - m) + np.abs(a.sum(1) - 100 * A.mean()) + np.abs(b.sum(1) - 100 * B.mean()); i = int(np.argmin(fit)); a, b = a[i], b[i]
    fig, ax = plt.subplots(figsize=(10, 3.3)); X = np.arange(451, 551)
    for y, q, c in ((2, a, BLUE), (1, b, BLUE), (0, a & b, INK)):
        ax.bar(X, 0.7, 1, y - 0.35, color=[c if v else "white" for v in q], edgecolor="none"); ax.add_patch(plt.Rectangle((450.5, y - 0.35), 100, 0.7, fill=False, ec=GRAY, lw=0.8))
    ax.set_yticks([2, 1, 0]); ax.set_yticklabels([f"1つ目のがけ（{a.sum()}年）", f"2つ目のがけ（{b.sum()}年）", f"両方にある（{(a & b).sum()}年）"]); ax.set_xlim(450, 551); ax.set_ylim(-0.5, 2.5); ax.set_xlabel("年（451〜550年目）"); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.set_title("縞が残った年を塗った2つのがけ（似かた0.6・ばらつき3mm）"); save(fig, f"a{NO}_two_cliffs.png", SRC + "。残る年の数と、もう片方にもある割合が平均に近い1組を選び、100年分を描いた", y=-0.1)

    # 図2：似かたとばらつき
    fig, ax = plt.subplots(figsize=(8, 4.6)); R = (0.0,) + ALIKE
    for s in SPREADS:
        v = [by[f"{s:g}mm・似かた{r:g}"]["other_also_pct"][0] for r in R]; ax.plot(R, v, color=COLOR[s], marker="o", lw=2, label=f"ばらつき{s:g}mm")
        for r, q in zip(R, v): ax.text(r, q + 2.3, f"{round_half_up(q, 0):.0f}%", ha="center", fontsize=9)
    ax.set_xticks(R); ax.set_xticklabels(["0\n（関わりなし）", "0.3", "0.6", "0.9"]); ax.set_ylim(0, 100); ax.set_xlim(-0.08, 0.98); ax.set_xlabel("2つのがけの増減の似かた"); ax.set_ylabel("もう片方にも残っている（%）"); ax.legend(frameon=False, loc="lower right")
    ax.set_title("片方に残った縞の年のうち、もう片方にもある割合"); save(fig, f"a{NO}_by_likeness.png", SRC + "。2,000組の平均", y=-0.07)

    # 図3：がけを増やす
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for (r, v), mk, ls in zip([(q, more[f"{q:g}"]) for q in ALIKE], ("o", "s", "^"), ("-", "--", ":")):
        y = [v[n][0] for n in range(1, 6)]; ax.plot(range(1, 6), y, color=BLUE, marker=mk, ls=ls, lw=2, label=f"似かた{r:g}"); ax.text(5.08, y[-1], f"{round_half_up(y[-1], 1)}%", va="center", fontsize=9)
    ax.set_xticks(range(1, 6)); ax.set_xlim(0.8, 5.5); ax.set_ylim(0, 100); ax.set_xlabel("見るがけの数"); ax.set_ylabel("どこかに縞が残る年（1,000年の%）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("がけを増やしても、似た所どうしでは埋まりにくい（ばらつき3mm）")
    save(fig, f"a{NO}_more_cliffs.png", SRC + "。2,000組の平均")
    print(got == FIELD_EXPECTED, json.dumps([by, shapes, split, more], ensure_ascii=False))


if __name__ == "__main__":
    main()
