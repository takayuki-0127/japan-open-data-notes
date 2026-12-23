"""3382 20場面・8人の表で、話の順のまま撮るのと入れかえで決めた順とで、待つ回の合計は何分の1になるのか？（撮影の順番）

共通の場（場の種3381）の1,000の表で、話の順と入れかえで決めた順の待つ回の合計を比べる。引きつぎの割合と人の数も変える。
"""
import csv, json
from common import *
from matplotlib.patches import Patch

SRC = "出典：作成者が置いた架空の出番の表（乱数の種 3381）"
REMAKES = (338101, 338102, 338103, 338104, 338105)


def r4(v, nd=4):
    """四捨五入。並びなら1つずつ"""
    return [r4(z, nd) for z in v] if isinstance(v, (list, tuple, np.ndarray)) else round_half_up(v, nd)


def g(*s): return np.random.default_rng(list(s))


def pct(cond): return r4(float(100 * np.mean(cond)))


def span(v): return [min(v), max(v)]


def write(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(rows[0].keys())
        for r in rows:
            w.writerow(["/".join(map(str, v)) if isinstance(v, list) else v for v in r.values()])


def dump(out, name):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def compare(name, seed, rng_no, **kw):
    """置き方を変えた1,000の表（入れかえの始まりは10通り）"""
    X = make_field(seed, 1000, **kw); u = swap_search(X, g(3382, rng_no), starts=10)[1]; b = total_wait(X); f = random_wait(counts(X, kw.get("people", PEOPLE))).sum(0)
    return {"place": name, "random_formula": r4(float(f.mean())), "story": r4(mean_band(b)), "swapped": r4(mean_band(u)), "one_nth": r4(ratio_band(b, u)), "story_over_random": r4(ratio_band(b, f))}


def grid(ax, x, order, title):
    """出番（濃いマス）と待つ回（薄いマス）の見本。x は撮る順に並べた1つの表"""
    v = waiting(x[:, None])[:, 0]
    for p in range(PEOPLE):
        for s in range(SCENES):
            on, wt = int(x[s]) >> p & 1, int(v[s]) >> p & 1
            ax.add_patch(plt.Rectangle((s, p), 1, 1, fc=INK if on else LIGHT if wt else "white", ec=GRAY, lw=.6))
    ax.set_xlim(0, SCENES); ax.set_ylim(PEOPLE, 0); ax.set_xticks(np.arange(SCENES) + .5); ax.set_xticklabels(order, fontsize=8.5); ax.set_yticks(np.arange(PEOPLE) + .5); ax.set_yticklabels("ABCDEFGH")
    ax.tick_params(length=0); [ax.spines[q].set_visible(False) for q in ("left", "bottom")]; ax.set_title(title, fontsize=11.5, loc="left")


def main():
    out = {"field_check": checked()}
    M = make_field(); P, w = base_orders(M); a = total_wait(M); f = random_wait(counts(M)).sum(0); q = a / np.maximum(w, 1)
    r = total_wait(take(M, random_orders(SCENES, TABLES, g(3382, 0))))
    pts = lambda x, nd=4: [r4(float(q_inv(x, z)), nd) for z in (.1, .5, .9)]
    out["main"] = {"random_formula": r4(mean_band(f)), "story": r4(mean_band(a)), "swapped": r4(mean_band(w)), "one_nth": r4(ratio_band(a, w)), "saved": r4(mean_band(a - w)),
                   "saved_pct": r4(boot_band(lambda x, y: 100 * (1 - y / x), a, w)), "story_over_random": r4(ratio_band(a, f)),
                   "by_table_one_nth_10_50_90": pts(q), "by_table_one_nth_least": r4(float(q.min())), "by_table_one_nth_most": r4(float(q.max())), "by_table_saved_10_50_90": pts(a - w), "by_table_saved_least": int((a - w).min()),
                   "swapped_least": int(w.min()), "random_less_than_story_pct": pct(r < a), "random_counted": r4(mean_band(r))}
    place = [compare("引きつぎ%d%%" % round(100 * c), FIELD_SEED, 1, carry=c) for c in (0, .15, .5, .7)]
    place.insert(2, {"place": "引きつぎ30%・8人（この場）", "random_formula": r4(float(f.mean())), "story": out["main"]["story"], "swapped": out["main"]["swapped"], "one_nth": out["main"]["one_nth"], "story_over_random": out["main"]["story_over_random"]})
    place += [compare("%d人" % p, FIELD_SEED, 2, people=p) for p in (4, 6, 12)]
    out["by_place"] = place; write(RES / "by_place.csv", place)

    ex = np.array([least_wait(M[:, t]) for t in range(200)]); d = w[:200] - ex
    out["true_least_200_tables"] = {"least": r4(float(ex.mean())), "swapped": r4(float(w[:200].mean())), "same_pct": pct(d == 0), "largest_gap": int(d.max())}
    redo = []
    for sd in REMAKES:
        X = make_field(sd); u = base_orders(X, sd)[1]; b = total_wait(X)
        redo.append({"seed": sd, "story": r4(float(b.mean())), "swapped": r4(float(u.mean())), "one_nth": r4(float(b.mean() / u.mean()))})
    out["remake"] = {"rows": redo, "span": {z: span([r[z] for r in redo]) for z in ("story", "swapped", "one_nth")}}
    dump(out, "a3382_main.json"); write(DATA / "by_table.csv", [{"table": t + 1, "story": int(a[t]), "swapped": int(w[t]), "random_formula": r4(float(f[t]))} for t in range(TABLES)])

    # 図1：1つ目の表の見本
    fig, ax = plt.subplots(2, 1, figsize=(8.6, 6.2), gridspec_kw={"hspace": .38})
    grid(ax[0], M[:, 0], range(1, 21), f"話の順：待つ回の合計は{a[0]}回"); grid(ax[1], M[P[:, 0], 0], P[:, 0] + 1, f"入れかえで決めた順：{w[0]}回")
    ax[1].set_xlabel("撮る順に並べた場面の番号（話の順の番号）")
    fig.legend(handles=[Patch(fc=INK, ec=GRAY, label="出番"), Patch(fc=LIGHT, ec=GRAY, label="待つ回"), Patch(fc="white", ec=GRAY, label="最初の出番より前・最後の出番より後")], frameon=False, ncol=3, fontsize=9.5, loc="lower center", bbox_to_anchor=(.5, -.03))
    save(fig, "a3382_table_example.png", SRC + "。1,000のうち1つ目の表", y=-.05)

    # 図2：3つの順の待つ回の合計
    fig, ax = plt.subplots(figsize=(7.4, 4.2)); b = np.array([out["main"][z] for z in ("random_formula", "story", "swapped")])
    ax.bar(range(3), b[:, 0], color=[ORANGE, GREEN, BLUE], width=.58); ax.vlines([0, 1, 2], b[:, 1], b[:, 2], color=INK, lw=1.3, zorder=5)
    for i in range(3): ax.text(i, b[i, 2] + 1.2, f"{b[i, 0]:.3f}回", ha="center", fontsize=10.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(["でたらめな順（式）", "話の順", "入れかえで決めた順"]); ax.set_ylim(0, 82); ax.set_ylabel("待つ回の合計（8人分）")
    ax.set_title(f"入れかえで決めた順は、話の順の{out['main']['one_nth'][0]:.4f}分の1（20場面・8人・引きつぎ30%）", fontsize=11.5)
    save(fig, "a3382_three_orders.png", SRC + "。1,000の表の平均。縦の細い線は95%の幅")

    # 図3：引きつぎの割合と人の数
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), gridspec_kw={"width_ratios": [5, 4], "wspace": .24}); base = place[2]
    for ax, sel, lab, tt in ((axes[0], place[:5], ["0%", "15%", "30%", "50%", "70%"], "引きつぎの割合を変える（8人）"), (axes[1], [place[5], place[6], base, place[7]], ["4人", "6人", "8人", "12人"], "人の数を変える（引きつぎ30%）")):
        x = np.arange(len(sel)); s, u = np.array([r["story"] for r in sel]), np.array([r["swapped"] for r in sel]); top = 118 if ax is axes[1] else 88
        ax.bar(x - .2, s[:, 0], .38, color=GREEN, label="話の順"); ax.bar(x + .2, u[:, 0], .38, color=BLUE, label="入れかえで決めた順")
        ax.vlines(x - .2, s[:, 1], s[:, 2], color=INK, lw=1.2, zorder=5); ax.vlines(x + .2, u[:, 1], u[:, 2], color=INK, lw=1.2, zorder=5)
        for i, r in enumerate(sel): ax.text(i, s[i, 2] + top * .015, f"{r['one_nth'][0]:.2f}分の1", ha="center", fontsize=9.5)
        ax.set_xticks(x); ax.set_xticklabels(lab); ax.set_ylim(0, top); ax.set_title(tt, fontsize=11.5)
    axes[0].set_ylabel("待つ回の合計"); axes[0].legend(frameon=False, fontsize=9.5, loc="upper right")
    save(fig, "a3382_by_place.png", SRC + "。1,000の表の平均。縦の細い線は95%の幅。縦の目もりは左右で違う")


if __name__ == "__main__":
    main()
