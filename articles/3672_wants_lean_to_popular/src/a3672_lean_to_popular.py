"""3672 ほしい品の票の4割・6割・8割が人気の10品に集まると、輪の取りかえで取りかえられる人は、偏りのないときの93%から何%ずつに下がるのか？（ほしい物の交換会）

共通の場（場の種3669）の、人気の品と選ばれる重みを使う。この場面だけの乱数は引かない。
どんな長さの輪でもよいときの人数に、だれかがほしいと書いた品の割合・残る人の内わけ・2人の組だけの人数を並べる。
"""
import itertools
import json
import numpy as np
import matplotlib.pyplot as plt
import common
from common import (draw_wants, hot_items, best_any, best_short, rings_of, short_rings, people_in, field_check, rounded, FIELD_EXPECTED,
                    mean_band, ratio_band, q_inv, round_half_up, RES, DATA, save, BLUE, ORANGE, GRAY, INK, LIGHT, GREEN, BROWN)

SRC = "出典：作成者が置いた架空のデータ（記事3672）。50人が1品ずつ持ち寄る架空の会（乱数の種 3669）"
REDO = range(366901, 366906)


def r4(v): return round_half_up(v, 4)
def band(v): return [r4(t) for t in mean_band(v)]
def rband(a, b): return [r4(t) for t in ratio_band(a, b)]
def two(w): return people_in(best_short(w, 2))
def any_ring(w): return people_in(rings_of(best_any(w)))
def spread(rows, key): return [min(r[key] for r in rows), max(r[key] for r in rows)]


def wcsv(path, rows):
    """値・幅の下・幅の上の3つが並んだ所は、_low・_high の列に分けて書く"""
    flat = []
    for r in rows:
        o = {}
        for k, v in r.items():
            if isinstance(v, list): o[k], o[k + "_low"], o[k + "_high"] = v
            else: o[k] = v
        flat.append(o)
    with open(path, "w", encoding="utf-8") as f:
        ks = list(flat[0]); f.write(",".join(ks) + "\n")
        for x in flat:
            f.write(",".join(str(x[k]) for k in ks) + "\n")


def bar_line(ax, x, b):
    """幅の線"""
    ax.plot([x, x], b[1:], color=INK, lw=1.3)


def check_field(out):
    got = rounded(field_check())
    out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    assert out["field_check"]["all_equal"]


def small_check(limit, share=None, fairs=100):
    """7人の会で、5,040通りの並べ方を全部調べた答えと照らす。返り値：合った会の数"""
    perms = np.array(list(itertools.permutations(range(7)))); me = np.arange(7); moved = perms != me
    good = np.ones(len(perms), bool)
    if limit:                     # 輪の長さが limit 人までの並べ方だけを残す
        step, size = perms.copy(), np.where(perms == me, 1, 0)
        for k in range(2, 8):
            step = np.take_along_axis(perms, step, 1); size = np.where((size == 0) & (step == me), k, size)
        good = size.max(1) <= limit
    hit = 0
    for w in draw_wants(3669, fairs, 7, 3, share):
        ok = np.eye(7, dtype=bool); ok[np.repeat(me, 3), w.ravel()] = True
        best = int(moved[good & ok[me, perms].all(1)].sum(1).max())
        hit += best == (people_in(best_short(w, limit)) if limit else any_ring(w))
    return hit


SHARES = (None, .4, .6, .8)
LABS = ("偏りなし", "4割", "6割", "8割")


def draw(seed=3669, share=None, part=.2, **k):
    """人気の品の割合 part を変えられるようにした場。part=0.2 なら共通の場のまま"""
    old = common.HOT_PART; common.HOT_PART = part
    try: return draw_wants(seed, share=share, **k), hot_items(seed, k.get("fairs", 1000), k.get("people", 50))
    finally: common.HOT_PART = old


def count(W, hot):
    """1つの偏りについて、輪・2人だけ・書かれた品・残る人の内わけ"""
    n = W.shape[1]; F = len(W); left = np.array([[x == i for i, x in enumerate(best_any(w))] for w in W]); a = np.array([two(w) for w in W])
    wanted = np.zeros((F, n), bool); wanted[np.arange(F)[:, None], W.reshape(F, -1)] = True
    b = n - left.sum(1); hw = hot[np.arange(F)[:, None, None], W].sum(2); all3 = hw == W.shape[2]
    pairs = [[tuple(p) for p in short_rings(w, 2)] for w in W]; np_ = sum(map(len, pairs)); nh = sum(bool(h[list(p)].any()) for ps, h in zip(pairs, hot) for p in ps)
    return {"any_pct": band(b / n * 100), "wanted_pct": band(wanted.sum(1) / n * 100), "gap_point": band((wanted.sum(1) - b) / n * 100), "two_pct": band(a / n * 100),
            "real_vote_pct": r4(100 * hw.sum() / W.size), "left_people": band(left.sum(1)), "left_unwanted": band((~wanted).sum(1)), "left_wanted": band((left & wanted).sum(1)),
            "all_hot_writers_pct": r4(100 * all3.mean()), "all_hot_left_pct": r4(100 * left[all3].mean()), "left_all_pct": r4(100 * left.mean()), "not_all_hot_left_pct": r4(100 * left[~all3].mean()),
            "pairs": band([len(p) for p in pairs]), "pairs_with_hot_owner_pct": r4(100 * nh / np_)}, b


def main():
    out = {}; check_field(out); rows, B = [], []
    for s, nm in zip(SHARES, LABS):
        r, b = count(*draw(share=s)); rows.append({"case": nm, **r}); B.append(b)
    for r, b in zip(rows, B):
        r["drop_point"] = band((B[0] - b) * 2); r["fairs_not_less_than_even"] = int((b >= B[0]).sum())
    out["main"] = rows; wcsv(RES / "by_share.csv", rows)
    out["small_check_100_fairs"] = {"any_even": small_check(None), "any_60": small_check(None, .6)}
    def pct(**k):
        return [band([any_ring(w) / k.get("people", 50) * 100 for w in draw(share=s, **k)[0]]) for s in SHARES]
    redo = [{"seed": s, **{f"any_{l}": v[0] for l, v in zip(("even", 40, 60, 80), pct(seed=s))}} for s in REDO]
    out["remake"] = {"runs": redo, "range": {k: spread(redo, k) for k in redo[0] if k != "seed"}}
    V = [("人気の品が1割（5品）", dict(part=.1)), ("主な場（2割・10品）", None), ("人気の品が4割（20品）", dict(part=.4)), ("書く数2つ", dict(top=2, fairs=300)), ("書く数5つ", dict(top=5, fairs=300)), ("100人", dict(people=100, fairs=300))]
    cases = [{"case": nm, "fairs": (k or {}).get("fairs", 1000), **dict(zip(("even", "share40", "share60", "share80"), pct(**k) if k else [r["any_pct"] for r in rows]))} for nm, k in V]
    out["cases"] = cases; wcsv(RES / "cases.csv", cases)
    wcsv(DATA / "per_fair.csv", [{"fair": i + 1, **{f"any_{l}": int(b[i]) for l, b in zip(("even", 40, 60, 80), B)}} for i in range(1000)])

    x = np.arange(4); xl = "人気の10品に集まる票（置いた重み）"
    # ---- 図1：割合と上限 ----
    fig, ax = plt.subplots(figsize=(8.2, 4.7)); ax.bar(x, [r["any_pct"][0] for r in rows], width=.56, color=ORANGE, label="どんな長さの輪でも")
    for i, (xi, r) in enumerate(zip(x, rows)):
        ax.plot([xi - .36, xi + .36], [r["wanted_pct"][0]] * 2, color=INK, ls=":", lw=2, label="だれかが書いた品の割合（上限）" if i == 0 else None); bar_line(ax, xi, r["any_pct"])
        ax.text(xi, r["any_pct"][0] - 6, f"{round_half_up(r['any_pct'][0], 1)}%", ha="center", color="white", fontsize=11)
        ax.text(xi, r["wanted_pct"][0] + 1.5, f"{round_half_up(r['wanted_pct'][0], 1)}%", ha="center", fontsize=9.5)
        ax.plot([xi + .18] * 5, [d[k] for d in redo for k in [("any_even", "any_40", "any_60", "any_80")[i]]], "o", ms=3.5, color=GRAY, label="作り直し5通り" if i == 0 else None)
    ax.set_xticks(x); ax.set_xticklabels(LABS); ax.set_xlabel(xl); ax.set_ylabel("50人のうちの割合（%）"); ax.set_ylim(0, 119); ax.set_yticks(range(0, 101, 20))
    ax.legend(frameon=False, fontsize=9.5, loc="upper right", ncol=3); ax.set_title("票が集まるほど下がり、上限との差も開く")
    save(fig, "a3672_by_share.png", SRC + "、1,000回。黒い線は平均の幅")

    # ---- 図2：残る人の内わけ ----
    fig, ax = plt.subplots(figsize=(8.2, 4.4)); u = np.array([r["left_unwanted"][0] for r in rows]); v = np.array([r["left_wanted"][0] for r in rows])
    ax.bar(x, u, width=.56, color=GRAY, label="品をだれにも書かれなかった人"); ax.bar(x, v, bottom=u, width=.56, color=ORANGE, alpha=.45, label="品を書かれたのに残る人")
    for xi, p, q in zip(x, u, v):
        if p > 3: ax.text(xi, p / 2, f"{round_half_up(p, 1)}人", ha="center", va="center", fontsize=10); ax.text(xi, p + q / 2, f"{round_half_up(q, 1)}人", ha="center", va="center", fontsize=10)
        ax.text(xi, p + q + .6, f"計{round_half_up(p + q, 1)}人", ha="center", fontsize=10)
    ax.set_xticks(x); ax.set_xticklabels(LABS); ax.set_xlabel(xl); ax.set_ylabel("取りかえられずに残る人（50人のうち）"); ax.set_ylim(0, 34)
    ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("品を書かれたのに残る人も、偏るほど増える")
    save(fig, "a3672_who_is_left.png", SRC + "、1,000回の平均")

    # ---- 図3：2人の組だけ・置き方 ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6)); ax = axes[0]
    for k, col, nm in (("any_pct", ORANGE, "どんな長さの輪でも"), ("two_pct", BLUE, "2人の組だけ")):
        ax.plot(x, [r[k][0] for r in rows], "o-", color=col, lw=2.2, label=nm)
        for xi, r in zip(x, rows): bar_line(ax, xi, r[k]); ax.text(xi, r[k][0] + (3.5 if xi < 3 or k == "two_pct" else -8), f"{round_half_up(r[k][0], 1)}%", ha="center", fontsize=9)
    ax.set_title("偏りが効くのは、おもに輪の取りかえ", fontsize=12)
    ax = axes[1]
    for r, ls, mk in zip(cases, ("--", "-", ":", "--", ":", "-."), ("s", "o", "^", "v", "D", "x")):
        main_ = r["case"].startswith("主な"); ax.plot(x, [r[k][0] for k in ("even", "share40", "share60", "share80")], ls=ls, marker=mk, ms=5, color=ORANGE if main_ else GRAY, lw=2.4 if main_ else 1.4, label=r["case"], zorder=3 if main_ else 2)
    ax.set_title("置き方を変えても、8割が集まれば大きく下がる", fontsize=12)
    for ax in axes: ax.set_xticks(x); ax.set_xticklabels(LABS); ax.set_xlabel("人気の品に集まる票（置いた重み）"); ax.set_ylim(0, 106); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("取りかえられた人の割合（%）")
    axes[0].legend(frameon=False, fontsize=9.5, loc="center left", bbox_to_anchor=(0, .45)); axes[1].legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout(); save(fig, "a3672_pairs_and_cases.png", SRC + "。黒い線は平均の幅")
    (RES / "a3672_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
