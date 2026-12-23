"""3384 待つ回の合計を増やさないまま、いちばん待つ人の待ちは何回減らせ、合計が増えてもよいとすると、さらに何回減って合計は何回増えるのか？（撮影の順番）

共通の場（場の種3381）の1,000の表で、①合計だけを見る順、②合計が同じ中でいちばん待つ人を少なくした順、③いちばん待つ人を少なくした順を比べる。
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

ONE = np.arange(8)
PACK = ((np.arange(256)[:, None] >> ONE & 1).astype(np.uint64) << (8 * ONE).astype(np.uint64)).sum(1)   # 8人分の0・1を1つの整数に


def eight(X):
    """人ごとの待つ回［表×人］。person_wait と同じ値を速く出す"""
    return PACK[waiting(X)].sum(0).view(np.uint8).reshape(-1, 8)


def worst_first(X):
    """③：いちばん待つ人の待つ回を先に、同じなら8人の合計を小さく"""
    p = eight(X); return p.max(1).astype(np.int64) * 1000 + p.sum(1, dtype=np.int64)


def total_first(X):
    """②：8人の合計を先に、同じならいちばん待つ人の待つ回を小さく"""
    p = eight(X); return p.sum(1, dtype=np.int64) * 1000 + p.max(1)


def worst_only(X):
    """いちばん待つ人だけを見る（合計は見ない）"""
    return eight(X).max(1).astype(np.int64)


def changes(p1, p2, p3):
    """①②③の人ごとの待つ回［人×表］から、減りと増え"""
    m, s = [p.max(0) for p in (p1, p2, p3)], [p.sum(0) for p in (p1, p2, p3)]
    return {"worst": [r4(mean_band(z)) for z in m], "total": [r4(mean_band(z)) for z in s], "drop_1_to_2": r4(mean_band(m[0] - m[1])), "drop_2_to_3": r4(mean_band(m[1] - m[2])), "drop_1_to_3": r4(mean_band(m[0] - m[2])),
            "total_1_to_2": r4(mean_band(s[1] - s[0])), "total_2_to_3": r4(mean_band(s[2] - s[1])), "total_1_to_3": r4(mean_band(s[2] - s[0]))}


def grid(ax, x, order, title):
    """出番（濃いマス）と待つ回（薄いマス）の見本。右に人ごとの待つ回"""
    v = waiting(x[:, None])[:, 0]; n = person_wait(x[:, None])[:, 0]
    for p in range(PEOPLE):
        for s in range(SCENES):
            on, wt = int(x[s]) >> p & 1, int(v[s]) >> p & 1
            ax.add_patch(plt.Rectangle((s, p), 1, 1, fc=INK if on else LIGHT if wt else "white", ec=GRAY, lw=.6))
        ax.text(SCENES + .3, p + .55, f"{n[p]}回", va="center", fontsize=9.5, fontweight="bold" if n[p] == n.max() else "normal")
    ax.set_xlim(0, SCENES); ax.set_ylim(PEOPLE, 0); ax.set_xticks(np.arange(SCENES) + .5); ax.set_xticklabels(order, fontsize=8.5); ax.set_yticks(np.arange(PEOPLE) + .5); ax.set_yticklabels("ABCDEFGH")
    ax.tick_params(length=0); [ax.spines[q].set_visible(False) for q in ("left", "bottom")]; ax.set_title(title, fontsize=11.5, loc="left")


def main():
    out = {"field_check": checked()}; pw = lambda X, Q: person_wait(take(X, Q))
    M = make_field(); P, w = base_orders(M); assert (eight(take(M, P)).T == person_wait(take(M, P))).all()
    R = swap_search(M, g(3384, FIELD_SEED, 1), total_first, begin=[P])[0]; Q = swap_search(M, g(3384, FIELD_SEED), worst_first, begin=[P])[0]
    p1, p2, p3 = pw(M, P), pw(M, R), pw(M, Q); m1, m2, m3 = p1.max(0), p2.max(0), p3.max(0); s1, s2, s3 = p1.sum(0), p2.sum(0), p3.sum(0); c = changes(p1, p2, p3)
    out["main"] = {**c, "total_2_to_3_pct": r4(boot_band(lambda a, b: 100 * (b / a - 1), s2, s3)), "total_1_to_3_pct": r4(boot_band(lambda a, b: 100 * (b / a - 1), s1, s3)),
                   "tables_drop_1_to_2_pct": pct(m2 < m1), "tables_total_less_1_to_2_pct": pct(s2 < s1), "tables_total_more_1_to_2_pct": pct(s2 > s1), "tables_drop_2_to_3_pct": pct(m3 < m2), "tables_worst_rises_2_to_3_pct": pct(m3 > m2),
                   "tables_total_not_more_1_to_3_pct": pct(s3 <= s1), "tables_worst_same_1_to_3_pct": pct(m3 == m1), "drop_1_to_2_only_same_total": r4(mean_band((m1 - m2)[s1 == s2])), "drop_1_to_2_counts": {str(d): int((m1 - m2 == d).sum()) for d in np.unique(m1 - m2)},
                   "people_waiting": [r4(mean_band((p > 0).sum(0))) for p in (p1, p2, p3)]}
    S = pw(M, swap_search(M, g(3384, FIELD_SEED, 3), worst_only, begin=[P])[0]); z = swap_search(M, g(3384, FIELD_SEED, 2), worst_first)[1]; rd = pw(M, random_orders(SCENES, TABLES, g(3384, 9)))
    A = pw(M, swap_search(M, g(3384, 7))[0])
    out["others"] = {"worst_only": {"worst": r4(mean_band(S.max(0))), "total": r4(mean_band(S.sum(0)))}, "3_without_1_as_start": {"worst": r4(float((z // 1000).mean())), "total": r4(float((z % 1000).mean()))},
                     "random": {"worst": r4(mean_band(rd.max(0))), "total": r4(mean_band(rd.sum(0)))}, "story": {"worst": r4(mean_band(person_wait(M).max(0))), "total": r4(mean_band(person_wait(M).sum(0)))},
                     "1_picked_with_other_numbers": {"worst": r4(mean_band(A.max(0))), "total": r4(mean_band(A.sum(0))), "drop_to_2": r4(mean_band(A.max(0) - m2)), "worst_differs_tables_pct": pct(A.max(0) != m1)}}
    rows = [{"order": n, "worst": r4(mean_band(p.max(0))), "total": r4(mean_band(p.sum(0)))} for n, p in (("①合計だけを見る", p1), ("②合計が同じ中で選ぶ", p2), ("③いちばん待つ人を少なく", p3), ("いちばん待つ人だけを見る", S), ("話の順", person_wait(M)), ("でたらめな順（数えた値）", rd))]
    write(RES / "orders.csv", rows)
    down = lambda p: -np.sort(-p, 0); rank = [{"rank": i + 1, **{n: r4(mean_band(down(p)[i])) for n, p in (("order1", p1), ("order2", p2), ("order3", p3))}} for i in range(8)]
    out["by_rank"] = rank; write(DATA / "by_rank.csv", rank)

    place = []
    for ra in (.2, .5):
        X = make_field(FIELD_SEED, 1000, rate=ra); O = swap_search(X, g(3384, 4))[0]; V = swap_search(X, g(3384, 5), worst_first, begin=[O])[0]; U = swap_search(X, g(3384, 6), total_first, begin=[O])[0]
        place.append({"place": "出番の割合%d%%" % round(100 * ra), **changes(pw(X, O), pw(X, U), pw(X, V))})
    out["by_place"] = place
    redo = []
    for sd in REMAKES:
        X = make_field(sd); O = base_orders(X, sd)[0]; V = swap_search(X, g(3384, sd), worst_first, begin=[O])[0]; U = swap_search(X, g(3384, sd, 1), total_first, begin=[O])[0]; d = changes(pw(X, O), pw(X, U), pw(X, V))
        redo.append({"seed": sd, **{q: v[0] for q, v in d.items() if q not in ("worst", "total")}})
    out["remake"] = {"rows": redo, "span": {q: span([r[q] for r in redo]) for q in redo[0] if q != "seed"}}; write(RES / "remake.csv", redo)
    t = int(np.flatnonzero((s1 == s2) & (m1 - m2 >= 3))[0]); out["example"] = {"table": t + 1, "total": int(s1[t]), "waits_1": p1[:, t].tolist(), "waits_2": p2[:, t].tolist(), "order_1": (P[:, t] + 1).tolist(), "order_2": (R[:, t] + 1).tolist()}
    dump(out, "a3384_main.json")

    # 図1：3つの順の、いちばん待つ人と合計
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.3), gridspec_kw={"wspace": .25}); sty = [dict(color=BLUE), dict(fc="white", ec=BLUE, hatch="//", lw=1.2), dict(color=BROWN)]
    for ax, key, top, lab in ((axes[0], "worst", 8, "いちばん待つ人の待つ回"), (axes[1], "total", 29, "8人の待つ回の合計")):
        b = np.array(c[key])
        for i in range(3): ax.bar(i, b[i, 0], width=.6, **sty[i]); ax.text(i, b[i, 2] + top * .015, f"{b[i, 0]:.3f}回", ha="center", fontsize=10.5)
        ax.vlines(range(3), b[:, 1], b[:, 2], color=INK, lw=1.3, zorder=5); ax.set_ylim(0, top); ax.set_xticks(range(3)); ax.set_xticklabels(["①合計だけを\n見る", "②合計が同じ\n中で選ぶ", "③いちばん待つ\n人を少なく"], fontsize=9.5); ax.set_title(lab, fontsize=12)
    axes[0].set_ylabel("待つ回")
    save(fig, "a3384_three_orders.png", SRC + "。1,000の表の平均。縦の細い線は95%の幅。縦の目もりは左右で違う", y=-.07)

    # 図2：合計が同じで、いちばん待つ人だけが違う表の見本
    fig, ax = plt.subplots(2, 1, figsize=(8.8, 6.2), gridspec_kw={"hspace": .38})
    grid(ax[0], M[P[:, t], t], P[:, t] + 1, f"①合計だけを見る：合計{s1[t]}回、いちばん待つ人は{m1[t]}回"); grid(ax[1], M[R[:, t], t], R[:, t] + 1, f"②合計が同じ中で選ぶ：合計{s2[t]}回、いちばん待つ人は{m2[t]}回"); ax[1].set_xlabel("撮る順に並べた場面の番号（話の順の番号）")
    fig.legend(handles=[Patch(fc=INK, ec=GRAY, label="出番"), Patch(fc=LIGHT, ec=GRAY, label="待つ回"), Patch(fc="white", ec=GRAY, label="最初の出番より前・最後の出番より後")], frameon=False, ncol=3, fontsize=9.5, loc="lower center", bbox_to_anchor=(.5, -.03))
    save(fig, "a3384_same_total_example.png", SRC + f"。{t + 1:,}番目の表（いちばん待つ人が3回以上減る、番号のいちばん若い表）。右の数は人ごとの待つ回", y=-.05)

    # 図3：待つ回の多い順に並べた8人
    fig, ax = plt.subplots(figsize=(8.4, 4.3)); x = np.arange(8)
    for j, n in enumerate(("order1", "order2", "order3")):
        z = np.array([r[n] for r in rank]); ax.bar(x + .27 * (j - 1), z[:, 0], .25, **sty[j]); ax.vlines(x + .27 * (j - 1), z[:, 1], z[:, 2], color=INK, lw=1.1, zorder=5)
    ax.set_xticks(x); ax.set_xticklabels([f"{i + 1}番目" for i in x]); ax.set_xlabel("その表で待つ回の多い順"); ax.set_ylabel("1人の待つ回の平均"); ax.set_ylim(0, 7.6)
    ax.legend(handles=[Patch(color=BLUE, label="①合計だけを見る"), Patch(fc="white", ec=BLUE, hatch="//", label="②合計が同じ中で選ぶ"), Patch(color=BROWN, label="③いちばん待つ人を少なく")], frameon=False, fontsize=9.5)
    ax.set_title(f"いちばん待つ人の待ちが減り、待ちの少ない人の待ちは増える", fontsize=12)
    save(fig, "a3384_by_rank.png", SRC + "。1,000の表の平均。縦の細い線は95%の幅")


if __name__ == "__main__":
    main()
