"""3019 元の同じ2つの言葉で子音のいくつかがそろって別の子音に変わると、同じ音だけを数えたとき本物の組の何割を見落とし、
音の対応を一覧から選んで数えると偶然の組は何倍に増えるのか？（似た語の偶然）

架空の言葉A・Bの共通の場（場の種3009、20,000組、100語・型2）で、言葉Bの音2→音4→音6→音8→音10→音2 をそろって変える。
同じ音だけの数え方と、一覧で多い音の組から対応を選ぶ数え方を、4千年前に分かれた言葉とつながりのない言葉で比べる。場面で足す乱数はない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3019
SRC = "出典：作成者が置いた架空のデータ（記事3019）。架空の言葉A・Bの場（乱数の種 3009）"
Q = chance_one()                                   # つながりのない1組がそろう割合（式）
L100, L200 = line_of(100, Q), line_of(200, Q)       # 線：5組・7組
REDO = [300901, 300902, 300903, 300904, 300905]     # 場を作り直す種


def band(x, scale=1.0):
    m, lo, hi = mean_band(np.asarray(x, dtype=float) * scale)
    return {"mean": m, "lo": lo, "hi": hi}


def pct(x):
    return band(x, 100.0)


def count(x):
    return {**band(x), "p05": float(q_inv(x, .05)), "p95": float(q_inv(x, .95))}


def ratio(x, y):
    r, lo, hi = ratio_band(x, y)
    return {"ratio": r, "lo": lo, "hi": hi}


def span(rows, key):
    v = [r[key] for r in rows]
    return {"min": min(v), "max": max(v)}


def wcsv(path, rows):
    ks = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, d):
    return {f"{name}_{k}": v for k, v in d.items()}


def err(ds, key="mean"):
    m = np.array([d[key] for d in ds])
    return m, [m - np.array([d["lo"] for d in ds]), np.array([d["hi"] for d in ds]) - m]


EB = dict(ecolor=INK, elinewidth=1, capsize=3)
SETS = {0: [], 3: [1, 3, 5], 5: [1, 3, 5, 7, 9], 7: list(range(7)), 12: list(range(12))}   # そろって変わる子音（音1が0）


def turn_of(k):
    t = np.arange(12, dtype=np.int8); c = SETS[k]
    if c:
        t[c] = np.roll(c, -1)
    return t


def pick_map(a, b, excess=False):
    """一覧の同じ場所に並んだ「Aの音とBの音の組」を数え、多い順に、1つの音は1回だけ使って12の対応を決める。
    同じ数なら、Aの音の番号の小さい方、次にBの音の番号の小さい方。返り値：Bの音→Aの音"""
    n = len(a); rows = np.arange(n)
    code = a.astype(np.int64) * 12 + b + rows[:, None, None] * 144
    t = np.bincount(code.ravel(), minlength=n * 144).reshape(n, 12, 12).astype(float)
    if excess:                                        # 見込み（行の合計×列の合計÷全体）より多い分で選ぶ
        t -= t.sum(2, keepdims=True) * t.sum(1, keepdims=True) / t.sum((1, 2), keepdims=True)
    mp = np.zeros((n, 12), np.int8)
    for _ in range(12):
        j = t.reshape(n, -1).argmax(1); i, k = j // 12, j % 12
        mp[rows, k] = i; t[rows, i, :] = -1e9; t[rows, :, k] = -1e9
    return mp


def by_map(a, b, mp):
    return same(a[..., :2], mp[np.arange(len(a))[:, None, None], b[..., :2]])


def counts(a, b, excess=False, half=True):
    """u 同じ音だけ、v 100語で選び同じ100語で数える、own 前半50語で選び前半で数える、h 前半で選び後半50語で数える"""
    a, b = a[:, :100, :2], b[:, :100, :2]
    r = {"u": same(a, b), "v": by_map(a, b, pick_map(a, b, excess))}
    if half:
        mp = pick_map(a[:, :50], b[:, :50], excess)
        r["own"], r["h"] = by_map(a[:, :50], b[:, :50], mp).sum(1), by_map(a[:, 50:], b[:, 50:], mp).sum(1)
    return r


def first_line(x):
    return next(k for k in range(101) if (x >= k).mean() <= LEVEL)


def f_true(years, k, shift=SHIFT):
    """本物の組が同じ音だけでそろう割合（式）：元の音ごとに、A・Bの変わり方を足し合わせる"""
    s, t = shifted_rate(years, shift), turn_of(k); p = 0.0
    for r in range(12):
        for da, pa in ((0, 1 - s), (1, s)):
            for db, pb in ((0, 1 - s), (1, s)):
                p += SHARE[r] * pa * pb * ((r ^ da) == t[r ^ db])
    return float(p ** 2)


def f_chance(k):
    t = turn_of(k); sb = np.zeros(12); sb[t] = SHARE
    return chance_one(SHARE, sb)


def study(f, k, excess=False, years=(4, 6, 8, 10)):
    """そろって変わる子音が k 個のときの、つながりなしと同じ元の値"""
    t = turn_of(k)
    c = counts(f["a"][:, :100], t[f["b"][:, :100]], excess); u, v = c["u"].sum(1), c["v"].sum(1)
    ls, lv, lh = first_line(u), first_line(v), first_line(c["h"])
    o = {"changed": k, "changed_share_pct": float(SHARE[SETS[k]].sum() * 100),
         "unrelated": {"same": count(u), "same_formula": 100 * f_chance(k), "mapped": count(v), "times": ratio(v, u), "own_first50": count(c["own"]), "other_last50": count(c["h"]),
                       "same_last50": count(c["u"][:, 50:].sum(1)), "other_minus_same_last50": band(c["h"].astype(float) - c["u"][:, 50:].sum(1)),
                       "own_vs_other": ratio(c["own"], c["h"]),
                       "mapped_seen_line5": pct(v >= L100), "same_seen_line5": pct(u >= L100)},
         "lines": {"same": ls, "mapped": lv, "split": lh}, "line_real_pct": {"same": float((u >= ls).mean() * 100), "mapped": float((v >= lv).mean() * 100), "split": float((c["h"] >= lh).mean() * 100)},
         "related": []}
    for y in years:
        a, b, both = related(f, y, words=100)
        c = counts(a, t[b], excess); n = both.sum(1); u, v = c["u"], c["v"]
        o["related"].append({"years": y, "true_words": count(n), "same_all": count(u.sum(1)), "mapped_all": count(v.sum(1)),
                             "missed_same": ratio((~u & both).sum(1), n), "missed_same_formula": 1 - f_true(y, k), "missed_mapped": ratio((~v & both).sum(1), n),
                             "seen_same": pct(u.sum(1) >= ls), "seen_mapped": pct(v.sum(1) >= lv), "seen_split": pct(c["h"] >= lh),
                             "seen_mapped_minus_same": pct((v.sum(1) >= lv).astype(float) - (u.sum(1) >= ls))})
    return o


def main():
    f = make_field()
    got = rounded(field_check(f))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    M = study(f, 5); out["main"] = M
    out["missed_parts_formula"] = {"only_regular_change": 1 - f_true(4, 5, 0.0), "only_near_change": 1 - f_true(4, 0), "both": 1 - f_true(4, 5)}
    out["by_changed"] = [study(f, 0)] + [M if k == 5 else study(f, k, years=(4,)) for k in (3, 5, 7, 12)]
    ex = study(f, 5, True, years=(4,)); out["excess"] = ex
    redo = []
    t = turn_of(5)
    for s in REDO:
        g = make_field(s); c = counts(g["a"][:, :100], t[g["b"][:, :100]])
        a, b, both = related(g, 4, words=100); d = counts(a, t[b], half=False)
        redo.append({"seed": s, "missed_same_pct": float((~d["u"] & both).sum() / both.sum() * 100), "missed_mapped_pct": float((~d["v"] & both).sum() / both.sum() * 100),
                     "chance_times": float(c["v"].sum() / c["u"].sum()), "other_last50": float(c["h"].mean()), "same_last50": float(c["u"][:, 50:].sum(1).mean())})
        del g, a, b, both, c, d
    out["redo"] = {"rows": redo, "span": {k: span(redo, k) for k in ("missed_same_pct", "missed_mapped_pct", "chance_times", "other_last50", "same_last50")}}
    json.dump(out, open(RES / "a3019_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    B = out["by_changed"]
    r1 = []
    for o in B + [ex]:
        for r in o["related"]:
            d = {"changed": o["changed"], "picked_by": "excess" if o is ex else "count", "years": r["years"]}
            for k, v in r.items():
                if k != "years":
                    d.update(flat(k, v) if isinstance(v, dict) else {k: v})
            r1.append(d)
    wcsv(RES / "related.csv", r1)
    r2 = []
    for o in B + [ex]:
        d = {"changed": o["changed"], "picked_by": "excess" if o is ex else "count", "changed_share_pct": o["changed_share_pct"], **flat("line", o["lines"]), **flat("line_real_pct", o["line_real_pct"])}
        for k, v in o["unrelated"].items():
            d.update(flat(k, v) if isinstance(v, dict) else {k: v})
        r2.append(d)
    wcsv(RES / "unrelated.csv", r2); wcsv(RES / "redo.csv", redo)
    c = counts(f["a"][:, :100], t[f["b"][:, :100]]); u, v = c["u"].sum(1), c["v"].sum(1)
    wcsv(DATA / "unrelated_pairs_distribution.csv", [{"pairs": i, "same_only": int((u == i).sum()), "mapped": int((v == i).sum())} for i in range(int(max(u.max(), v.max())) + 1)])

    # 図1
    R, U = M["related"][0], M["unrelated"]
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.5))
    v, e = err([R["missed_same"], R["missed_mapped"]], "ratio"); v, e = v * 100, [q * 100 for q in e]
    w, h = err([U["same"], U["mapped"]])
    for ax, v, e, col, lb, yl, tt, fm in ((axes[0], v, e, BLUE, "4千年前に分かれた2つの言葉", "本物の組のうち見落とす割合（%）", "本物の見落としは減る", "{:.2f}%"), (axes[1], w, h, ORANGE, "つながりのない2つの言葉", "そろう組（100語あたり・平均）", "偶然の組は増える", "{:.2f}組")):
        ax.bar([0, 1], v, .55, color=col, yerr=e, error_kw=EB, label=lb)
        for i, z in enumerate(v):
            ax.text(i, z + max(v) * .035, fm.format(round_half_up(z, 2)), ha="center")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["同じ音だけ\nを数える", "一覧から対応を\n選んで数える"]); ax.set_ylim(0, max(v) * 1.35); ax.set_ylabel(yl); ax.set_title(tt, fontsize=12); ax.legend(frameon=False, fontsize=9, loc="upper right" if col == BLUE else "upper left")
    fig.tight_layout()
    save(fig, "a3019_missed_and_chance.png", SRC)
    # 図2
    fig, ax = plt.subplots(figsize=(8, 4.4))
    v, e = err([U["same_last50"], U["own_first50"], U["other_last50"]])
    ax.bar(range(3), v, .55, color=ORANGE, yerr=e, error_kw=EB, label="つながりのない2つの言葉")
    for i, z in enumerate(v):
        ax.text(i, z + .07, f"{round_half_up(z, 3):.3f}組", ha="center")
    ax.set_xticks(range(3)); ax.set_xticklabels(["同じ音だけ\n（後半50語）", "前半50語で選び、\n同じ前半50語で数える", "前半50語で選び、\n後半50語で数える"]); ax.set_ylim(0, max(v) * 1.25)
    ax.set_ylabel("そろう組（50語あたり・平均）"); ax.set_title("5つの子音が変わった場では、選ぶ語と数える語を分けると\n偶然の組は増えない"); ax.legend(frameon=False, loc="upper right", fontsize=9)
    save(fig, "a3019_split_half.png", SRC)
    # 図3
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)
    for ax, o, tt in ((axes[0], M, "5つの子音がそろって変わった場"), (axes[1], B[0], "そろった変化がない場")):
        for k, nm, ls, mk in (("seen_same", "同じ音だけ", "-", "o"), ("seen_mapped", "対応を選び、同じ100語で数える", "--", "s"), ("seen_split", "前半で選び、後半で数える", ":", "^")):
            ln = o["lines"][k[5:]]
            ax.plot([r["years"] for r in o["related"]], [r[k]["mean"] for r in o["related"]], ls=ls, marker=mk, color=BLUE, mfc="white" if mk != "o" else BLUE, label=f"{nm}（線{ln}組）")
        ax.set_title(tt, fontsize=12); ax.set_xlabel("分かれてからの年数（千年）"); ax.set_xticks([4, 6, 8, 10]); ax.set_ylim(0, 105); ax.legend(frameon=False, fontsize=8, loc="lower left")
    axes[0].set_ylabel("「つながりあり」と見る割合（%）")
    fig.suptitle("線を引き直して比べると、対応を選ぶ良さは場で変わる", y=1.0); fig.tight_layout()
    save(fig, "a3019_seen_by_years.png", SRC)
    # 図4
    fig, ax = plt.subplots(figsize=(8, 4.4)); xx = np.arange(5)
    for j, (k, nm, ht) in enumerate((("missed_same", "同じ音だけ", ""), ("missed_mapped", "対応を選ぶ", "///"))):
        z = [o["related"][0][k]["ratio"] * 100 for o in B]; ax.bar(xx + (j - .5) * .38, z, .36, color=BLUE, hatch=ht, edgecolor="white", label=nm)
        for p, q in zip(xx + (j - .5) * .38, z):
            ax.text(p, q + 1.5, f"{round_half_up(q, 1):.1f}", ha="center", fontsize=9)
    ax.set_xticks(xx); ax.set_xticklabels([f"{o['changed']}個" for o in B]); ax.set_xlabel("そろって変わった子音の数"); ax.set_ylabel("本物の組のうち見落とす割合（%）"); ax.set_ylim(0, 112)
    ax.set_title("そろって変わる子音が多いほど、同じ音だけでは見落とす（4千年）"); ax.legend(frameon=False, loc="upper left")
    save(fig, "a3019_by_changed.png", SRC)


if __name__ == "__main__":
    main()
