"""3982 花が4日・7日・10日もつ林で、いちばん開いた日に、全部の花の何%ずつが開いているか"""
import csv, json
from common import *

r4 = lambda v: round_half_up(v, 4)
R = lambda *k: np.random.default_rng(list(k) if len(k) > 1 else k[0])
t1 = lambda v, nd=1: f"{round_half_up(v, nd):.{nd}f}"


def band(x, k=1.0):
    """平均と、±1.96×標準誤差"""
    x = np.asarray(x, float) * k
    return [r4(x.mean()), r4(1.96 * x.std(ddof=1) / len(x) ** 0.5)]


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)


def dump(no, obj):
    got = rounded(field_check())
    obj = {"no": no, "field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}, **obj}
    json.dump(obj, open(RES / f"a{no}_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("場の確かめ", obj["field_check"]["all_equal"])


def redo(f):
    """種を変えた5通りの、いちばん小さい値といちばん大きい値"""
    v = np.array([f(R(NO * 100 + i, 1)) for i in range(1, 6)])
    return {"low": [r4(x) for x in v.min(0)], "high": [r4(x) for x in v.max(0)]}


NO, LIVES = 3982, (4, 7, 10)
SRC = f"作成者が置いた架空の林（記事{NO}、乱数の種 {NO}）"


def tops(rng, years=400, full=False, **k):
    """もつ日数ごとの、いちばん開いた日の割合（%）（年, もつ日数）"""
    o = []
    for _ in range(years):
        x = one_year(rng, **k); o.append([100 * open_share(x, L).max() for L in LIVES])
    a = np.array(o)
    return a if full else a.mean(0)


def uneven(rng, years=200):
    """もつ日数が花ごとに違う場（標準偏差＝もつ日数の3割、短くても4分の1日）"""
    o = []
    for _ in range(years):
        x = one_year(rng).ravel(); z = rng.standard_normal(x.size)
        o.append([100 * (opened(x) - opened(x + np.maximum(L * (1 + .3 * z), .25))).max() for L in LIVES])
    return np.mean(o, 0)



def uneven_by_sum(L):
    """乱数を使わない足し算：もつ日数が花ごとにばらつく場の、いちばん開いた割合（%）"""
    s = np.hypot(TREE_SD, FLOWER_SD); z = np.linspace(-6, 6, 1201); w = np.exp(-z * z / 2); w /= w.sum(); t = np.arange(-2, 14, .02)
    gone = sum(b * below((t - max(L * (1 + .3 * a), .25)) / s) for a, b in zip(z, w))
    return 100 * float((below(t / s) - gone).max())


def main():
    a = tops(R(NO), full=True); rd = redo(tops); big = tops(R(398201, 9), 2000, full=True); F = [100 * peak_by_formula(L) for L in LIVES]
    # 決まった時刻（式でいちばん開くはずの、もつ日数の半分の時刻）で見た割合。後から選ぶ分をのぞく
    r = R(398201, 9); fixed = []; t = times()
    for _ in range(2000):
        x = one_year(r); fixed.append([100 * open_share(x, L)[int(np.argmin(np.abs(t - L / 2)))] for L in LIVES])
    fixed = np.array(fixed)
    out = {L: {"peak_pct": band(a[:, j]), "year_min": r4(a[:, j].min()), "year_max": r4(a[:, j].max()), "redo_low": rd["low"][j], "redo_high": rd["high"][j], "years_2000": band(big[:, j]), "formula": r4(F[j]),
               "fixed_time_2000": band(fixed[:, j]), "chosen_minus_fixed": band(big[:, j] - fixed[:, j])} for j, L in enumerate(LIVES)}
    var = {}
    for nm, k in (("木のずれ1.5日", dict(tree_sd=1.5)), ("木のずれ5日", dict(tree_sd=5.)), ("花のずれ1日", dict(flower_sd=1.)), ("花のずれ3日", dict(flower_sd=3.)), ("木10本", dict(trees=10)), ("木1本", dict(trees=1))):
        var[nm] = {"counted": [r4(v) for v in tops(R(NO, 2), 200 if k.get("trees", 200) > 10 else 2000, **k)], "formula": [r4(100 * peak_by_formula(L, k.get("tree_sd", 3.), k.get("flower_sd", 2.))) for L in LIVES]}
    un = uneven(R(NO, 4)); unr = redo(uneven)
    st = {}
    for s in (.5, .25, .125):
        r = R(NO, 3); st[s] = [r4(v) for v in np.mean([[100 * open_share(x, L, s).max() for L in LIVES] for x in (one_year(r) for _ in range(200))], 0)]
    need = {g: r4(next(l for l in np.arange(1, 40, .01) if peak_by_formula(l) >= g)) for g in (.5, .8, .9)}
    # 別の作り：1輪ずつ「開いて散る前か」を確かめる
    r = R(NO, 6); ok = True
    for _ in range(3):
        x = one_year(r); s = open_share(x, 7); ok &= all(round(float(s[i]) * x.size) == int(((x <= t[i]) & (t[i] < x + 7)).sum()) for i in range(80, 280, 4))
    dump(NO, {"main": out, "variants": var, "uneven_life": {"pct": [r4(v) for v in un], "redo_low": unr["low"], "redo_high": unr["high"], "sum_without_random": [r4(uneven_by_sum(L)) for L in LIVES]}, "one_tree_formula": [r4(100 * peak_by_formula(L, 0.)) for L in LIVES], "time_step": st, "life_needed_by_formula": need, "one_by_one_equal": bool(ok)})
    write_csv(RES / "by_life.csv", ["もつ日数", "いちばん開いた割合（%）", "±1.96×標準誤差", "作り直し5通りの小さい値", "作り直し5通りの大きい値", "2000年の値", "式の値"], [[L, *v["peak_pct"], v["redo_low"], v["redo_high"], v["years_2000"][0], v["formula"]] for L, v in out.items()])
    write_csv(RES / "variants.csv", ["変えた決まり"] + [f"もつ日数{L}日（%）" for L in LIVES] + [f"式の値、もつ日数{L}日（%）" for L in LIVES], [[k, *v["counted"], *v["formula"]] for k, v in var.items()])
    write_csv(DATA / "peak_by_year.csv", ["年"] + [f"もつ日数{L}日（%）" for L in LIVES], [[y + 1] + [r4(v) for v in a[y]] for y in range(len(a))])

    # 図1：1つの年の開いた割合
    y = int(np.abs(a - a.mean(0)).max(1).argmin()); r = R(NO)
    for _ in range(y + 1): x = one_year(r)
    fig, axs = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, L in zip(axs, LIVES):
        s = 100 * open_share(x, L); i = int(s.argmax()); ax.plot(t, s, color=BLUE, lw=2.6); ax.plot(t[i], s[i], "o", color=BLUE, ms=8); ax.plot(t, 100 * opened(x), color=GRAY, ls="--", lw=1.4)
        ax.text(t[i] + 1.6, s[i] + 1, f"{t1(s[i])}%", fontsize=12, ha="left"); ax.set_xlim(-14, 24); ax.set_ylim(0, 128); ax.set_yticks(range(0, 101, 20)); ax.set_xlabel("その年の日から数えた日"); ax.set_title(f"花が{L}日もつ林")
    axs[0].set_ylabel("林の全部の花に対する割合（%）"); axs[2].plot([], [], color=BLUE, lw=2.6, label="いま開いている花"); axs[2].plot([], [], color=GRAY, ls="--", label="もう開いた花（散った花も）"); axs[0].legend(*axs[2].get_legend_handles_labels(), frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout(); save(fig, f"a{NO}_open_curve.png", SRC + f"。3つの割合がどれも平均に近い年（{y + 1}年目）。同じ年の花で、もつ日数だけを変えた")

    # 図2：もつ日数と、いちばん開いた割合
    fig, ax = plt.subplots(figsize=(8.6, 4.8)); g = np.arange(0, 16.01, .1); fo = lambda sd: [100 * peak_by_formula(l, sd) for l in g]
    ax.plot(g, fo(3.), color=INK, ls=":", lw=1.8, label="式の値（木のずれ3日）"); ax.plot(g, fo(1.5), color=GRAY, ls="--", lw=1.4, label="式の値（木のずれ1.5日）"); ax.plot(g, fo(5.), color=GRAY, ls="-.", lw=1.4, label="式の値（木のずれ5日）")
    ax.plot(LIVES, var["木のずれ1.5日"]["counted"], "^", color=GRAY, ms=7); ax.plot(LIVES, var["木のずれ5日"]["counted"], "v", color=GRAY, ms=7); ax.plot(LIVES, a.mean(0), "o", color=BLUE, ms=9, label="数えた値（木のずれ3日、400年）")
    for L, v in zip(LIVES, a.mean(0)): ax.text(L - .25, v + 2.5, f"{t1(v)}%", color=INK, fontsize=11, ha="right", bbox=dict(fc="white", ec="none", pad=1.5))
    ax.set_xlim(0, 16); ax.set_ylim(0, 105); ax.set_xlabel("花のもつ日数"); ax.set_ylabel("いちばん開いた日の割合（%）"); ax.legend(frameon=False, loc="lower right"); ax.set_title("数えた値は式とほぼ重なり、木のずれで大きく動く"); save(fig, f"a{NO}_life_and_peak.png", SRC + "。▲と▼は木のずれ1.5日・5日を数えた値（200年）")

    # 図3：式から離れるとき
    fig, ax = plt.subplots(figsize=(9, 4.6)); w = .2; x = np.arange(3); names = [("主な場（200本）", a.mean(0), BLUE, None), ("木10本", var["木10本"]["counted"], GRAY, None), ("木1本", var["木1本"]["counted"], "white", None), ("もつ日数が花ごとに3割ばらつく", un, "white", "//")]
    for i, (nm, v, c, h) in enumerate(names):
        ax.bar(x + (i - 1.5) * w, v, w * .92, color=c, edgecolor=GRAY if c != BLUE else BLUE, hatch=h, label=nm)
        for k in range(3): ax.text(k + (i - 1.5) * w, v[k] + 1.8, t1(v[k]), ha="center", va="bottom", fontsize=9, zorder=5, bbox=dict(fc="white", ec="none", pad=.6))
    for k in range(3): ax.plot([k - .4, k + .4], [F[k]] * 2, color=INK, ls=":", lw=1.8, label="式の値（木と花が限りなく多い林）" if k == 0 else None)
    ax.set_xticks(x); ax.set_xticklabels([f"{L}日もつ" for L in LIVES]); ax.set_ylim(0, 138); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("いちばん開いた日の割合（%）"); ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=9.5); ax.set_title("木が少ないと式より高く、もつ日数がばらつくと低い"); save(fig, f"a{NO}_away_from_formula.png", SRC)


if __name__ == "__main__":
    main()
