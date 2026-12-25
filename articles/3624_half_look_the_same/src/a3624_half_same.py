"""3624 傘の半分が同じ見た目だと、違う傘を持ち帰る人は何%増え、ほかの見た目の人では増えるのか減るのか（傘の取り違え）

種類の数は10のまま、1つの見た目を50%にし、残りを9種類に均等に分ける。同じ乱数で、均等に分かれた場と比べる。
"""
import json
from math import comb
from common import *

SRC = "出典：作成者が置いた架空の場（記事3624、乱数の種 3621）"
REMAKE = (362101, 362102, 362103, 362104, 362105)

def pc(x):
    """1回の集まりごとの割合（%）"""
    return 100 * x.mean(1)


def span(rows):
    """作り直し5通りの、いちばん小さい値といちばん大きい値"""
    return {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in rows[0]}


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        ks = list(rows[0]); f.write(",".join(ks) + "\n")
        for x in rows:
            f.write(",".join(f"{x[k]:.6f}" if isinstance(x[k], float) else str(x[k]) for k in ks) + "\n")


def by_hand(d, group, slip, tell, runs):
    """残った傘の一覧から1本ずつ除く、別の作り（照らし合わせ用）。slip・tell は人ごとの表"""
    out = np.full((runs, group.shape[1]), -1)
    for r in range(runs):
        left = list(range(group.shape[1]))
        for i in d["order"][r]:
            like = [u for u in left if group[r, u] == group[r, i] and u != i]
            if i in left:
                j = i if not like or d["slip"][r, i] >= slip[r, i] else like[int(d["pick"][r, i] * len(like))]
            elif tell[r, i] or not like:
                continue
            else:
                j = like[int(d["pick"][r, i] * len(like))]
            out[r, i] = j; left.remove(j)
    return out


def check_field(out):
    got = rounded(field_check())
    out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    assert out["field_check"]["all_equal"]


def write_json(name, out):
    with open(RES / name, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


def uneven(d, share, kinds=KINDS):
    """1つの見た目（0番）が share、残りを均等に分ける"""
    u = d["look"]
    return np.where(u < share, 0, 1 + np.minimum(((u - share) / (1 - share) * (kinds - 1)).astype(np.int64), kinds - 2))


def calc_look(q, people=PEOPLE):
    """割合 q の見た目の人が、違う傘を持ち帰る割合（%）の見込み（起こりうる場合を全部足す計算）"""
    return 100 / (people * q) * sum(comb(people, k) * q ** k * (1 - q) ** (people - k) * expected_wrong(k) for k in range(1, people + 1))


def compare(d, share=0.5, **kw):
    a = is_wrong(go_home(d, kinds_even(d), **kw)); g = uneven(d, share); b = is_wrong(go_home(d, g, **kw)); many = g == 0
    r = ratio_band(b.sum(1), a.sum(1)); even = ratio_band(100 * (a & ~many).sum(1), (~many).sum(1))
    other_gap = ratio_band(100 * ((b & ~many).sum(1) - (a & ~many).sum(1)), (~many).sum(1))
    return {"even_pct": band(pc(a)), "uneven_pct": band(pc(b)), "times": r, "more_pct": [100 * (v - 1) for v in r], "gap_pt": band(pc(b) - pc(a)),
            "many_pct": ratio_band(100 * (b & many).sum(1), many.sum(1)), "other_pct": ratio_band(100 * (b & ~many).sum(1), (~many).sum(1)),
            "other_same_people_even_pct": even, "other_gap_pt": other_gap}


def flat(m):
    r = {}
    for k, v in m.items():
        r[k], r[k + "_low"], r[k + "_high"] = map(float, v)
    return r


def main():
    out = {}; check_field(out)
    d = draws(); m = out["main"] = compare(d)
    c5, c18 = calc_look(.5), calc_look(.5 / 9)
    out["calc"] = {"even_pct": expected_pct(), "many_pct": c5, "other_pct": c18, "uneven_pct": .5 * c5 + .5 * c18, "times": (.5 * c5 + .5 * c18) / expected_pct()}
    out["umbrellas_per_look"] = {"even": PEOPLE / KINDS, "many": PEOPLE * .5, "other": PEOPLE * .5 / 9}

    # ---- 多い見た目の割合 ----
    rows = [{"share_pct": 100 * s, **flat(compare(d, s))} for s in (.1, .2, .3, .5, .7, .9)]
    out["by_share"] = rows; write_csv(DATA / "by_share.csv", rows)

    # ---- 均等なまま種類の数を変える ----
    base = is_wrong(go_home(d, kinds_even(d))).sum(1); kinds = []
    for k in (2, 3, 5, 6, 7, 8, 10, 15, 20):
        w = is_wrong(go_home(d, kinds_even(d, k))); b, r = band(pc(w)), ratio_band(w.sum(1), base)
        kinds.append({"kinds": k, "wrong_pct": b[0], "low": b[1], "high": b[2], "calc_pct": expected_pct(kinds=k), "times": r[0], "times_low": r[1], "times_high": r[2]})
    out["by_kinds"] = kinds; write_csv(DATA / "by_kinds.csv", kinds)

    # ---- 取り違えの決まりを変える ----
    n = (RUNS, PEOPLE); half = np.random.default_rng([FIELD_SEED, 9]).random(n) < 0.5; cases = []
    for name, kw in (("主な置き方", {}), ("取り違え2%", {"slip": .02}), ("取り違え10%", {"slip": .10}), ("似た傘が多いほど間違える（1本につき2%）", {"per_similar": .02}),
                     ("いちばん近い似た傘を取る", {"nearest": True}), ("自分の傘がない人の半分は受付へ言う", {"tell": half})):
        cases.append({"case": name, **flat(compare(d, **kw))})
    out["cases"] = cases; write_csv(RES / "cases.csv", cases)

    # ---- 場の作り直し5通り ----
    redo = []
    for s in REMAKE:
        e = draws(s); c = compare(e)
        redo.append({"seed": s, **{k: float(c[k][0]) for k in ("even_pct", "uneven_pct", "more_pct", "many_pct", "other_pct", "other_gap_pt")}})
    out["remake"] = span([{k: v for k, v in r.items() if k != "seed"} for r in redo]); write_csv(RES / "remake.csv", redo)

    # ---- 別の作りとの照らし合わせ ----
    g = uneven(d, .5); part = {k: v[:300] for k, v in d.items()}
    same = bool((by_hand(d, g, np.full(n, SLIP), np.zeros(n, bool), 300) == go_home(part, g[:300])).all())
    out["by_hand"] = {"runs": 300, "all_equal": same}; assert same
    write_json("a3624_main.json", out)
    f2 = lambda v: f"{round_half_up(v, 2):.2f}%"

    # ---- 図1：全体と内わけ ----
    fig, ax = plt.subplots(figsize=(8.6, 4.6)); bars = (("even_pct", "均等な10種類\n全員", dict(color=BLUE)), ("uneven_pct", "半分が同じ見た目\n全員", dict(color=ORANGE, alpha=.55)),
                                                        ("many_pct", "半分が同じ見た目\n多い見た目の人", dict(color=ORANGE)), ("other_pct", "半分が同じ見た目\nほかの見た目の人", dict(color="white", edgecolor=ORANGE, lw=2)))
    for x, (k, lab, st) in enumerate(bars):
        v = m[k]; ax.bar([x], [v[0]], .56, label=lab.replace("\n", "："), **st); ax.errorbar([x], [v[0]], yerr=[[v[0] - v[1]], [v[2] - v[0]]], color=INK, capsize=4); ax.text(x, v[2] + .3, f2(v[0]), ha="center", fontsize=10.5)
    ax.axhline(m["even_pct"][0], color=BLUE, ls="--", lw=1.2)
    ax.set_xticks(range(4)); ax.set_xticklabels([b[1] for b in bars], fontsize=9.5); ax.set_ylim(0, 20); ax.set_ylabel("違う傘を持ち帰る割合（%）")
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center"); ax.set_title("多い見た目の人では増え、ほかの見た目の人では減る")
    save(fig, "a3624_inside.png", SRC + "。60人・10種類・取り違え5%、20,000回の平均。線は平均の幅、点線は均等なときの高さ")

    # ---- 図2：決まりで動く倍率 ----
    fig, ax = plt.subplots(figsize=(8.8, 4.4)); y = np.arange(len(cases))[::-1]
    for yi, c in zip(y, cases):
        col = ORANGE if c["case"] == "主な置き方" else BROWN if c["case"][:2] in ("似た", "いち") else GRAY
        ax.errorbar([c["times"]], [yi], xerr=[[c["times"] - c["times_low"]], [c["times_high"] - c["times"]]], fmt="o", color=col, capsize=3, ms=8)
        ax.text(c["times_high"] + .03, yi, f"{round_half_up(c['times'], 3):.3f}倍", va="center", fontsize=10)
    for c, lab in ((ORANGE, "主な置き方"), (BROWN, "倍率が大きく変わる決まり"), (GRAY, "ほかの決まり")):
        ax.plot([], [], "o", color=c, label=lab)
    ax.axvline(1, color=INK, ls=":", lw=1.4, label="均等なときと同じ"); ax.set_yticks(y); ax.set_yticklabels([c["case"] for c in cases], fontsize=9.5); ax.set_xlim(.8, 2.6); ax.set_ylim(-.6, 5.6)
    ax.set_xlabel("半分が同じ見た目のとき ÷ 均等な10種類のとき（違う傘の人、倍）"); ax.legend(frameon=False, fontsize=9, loc="lower right"); ax.set_title("増え方は、取り違えの決まりで1.005倍にも2.28倍にもなる")
    save(fig, "a3624_rules.png", SRC + "。60人・10種類、20,000回。横の線は幅（点より短いものもある）")

    # ---- 図3：多い見た目の割合ごと ----
    fig, ax = plt.subplots(figsize=(8.2, 4.6)); x = np.array([r["share_pct"] for r in rows])
    for k, lab, st in (("many_pct", "多い見た目の人", dict(fmt="o-", color=ORANGE)), ("uneven_pct", "全員", dict(fmt="s-", color=ORANGE, alpha=.55)), ("other_pct", "ほかの見た目の人", dict(fmt="o--", color=ORANGE, mfc="white"))):
        v = np.array([[r[k], r[k + "_low"], r[k + "_high"]] for r in rows]); ax.errorbar(x, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], capsize=3, ms=7, label=lab, **st)
    ax.axhline(m["even_pct"][0], color=BLUE, ls="--", lw=1.4, label="均等な10種類のときの全員"); ax.set_ylim(0, 17); ax.set_xlim(5, 95); ax.set_xlabel("いちばん多い見た目の割合（%。残りは9種類に均等）"); ax.set_ylabel("違う傘を持ち帰る割合（%）")
    ax.legend(frameon=False, fontsize=9, loc="lower left"); ax.set_title("1つの見た目が増えるほど、ほかの見た目の人の割合は下がる")
    save(fig, "a3624_by_share.png", SRC + "。60人・10種類・取り違え5%、20,000回。縦の線は平均の幅")


if __name__ == "__main__":
    main()
