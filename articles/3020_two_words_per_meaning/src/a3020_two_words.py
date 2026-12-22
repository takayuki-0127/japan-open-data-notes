"""3020 1つの意味に言い方が2つずつあり、似ているほうを選んで一覧に入れると、偶然にそろう組は何倍になるのか？（似た語の偶然）

架空の言葉A・Bの共通の場（場の種3009、20,000組、100の意味・型2）に、2つめの言い方を足す（乱数の種3020）。
2×2の4通りのうち1つでもそろえば、その意味は1組と数える。片方だけ2つ、一部の意味だけ2つ、似ているかを見ずに選ぶ形と比べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3020
SRC = "出典：作成者が置いた架空のデータ（記事3020）。架空の言葉A・Bの場（乱数の種 3009）"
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
p = np.outer(SHARE, SHARE).ravel()                    # 型2の144通りの割合
Q_ONE = float((p * (1 - (1 - p) ** 2)).sum())         # 片方だけ2つ（式）
_P = p[:, None] + p[None, :]
np.fill_diagonal(_P, p)                               # Aの2語が同じ型になったとき
Q_BOTH = float((np.outer(p, p) * (1 - (1 - _P) ** 2)).sum())   # 両方2つ（式）
L_BOTH = line_of(100, Q_BOTH)


def rng(seed, k):
    return np.random.default_rng([seed, k])


def second(seed=NO, ks=(4, 5)):
    return [draw_sounds(rng(seed, k), (PAIRS, 100, 2)) for k in ks]


def any4(a, b, a2, b2):
    return same(a, b) | same(a, b2) | same(a2, b) | same(a2, b2)


def second_from_root(years, a2, b2):
    """2つめの言い方も、元の言葉にあった2つめの語から分かれたとき（乱数 [3020,10]〜[3020,14]）。入れかわった語は a2・b2"""
    root = draw_sounds(rng(NO, 10), (PAIRS, 100, 2)); s = shifted_rate(years)
    ka, kb = (rng(NO, k).random((PAIRS, 100), dtype=np.float32) < KEEP ** years for k in (11, 12))
    va, vb = (rng(NO, k).random((PAIRS, 100, 2), dtype=np.float32) < s for k in (13, 14))
    return np.where(ka[..., None], np.where(va, root ^ 1, root), a2), np.where(kb[..., None], np.where(vb, root ^ 1, root), b2)


def main():
    f = make_field()
    got = rounded(field_check(f))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    a, b = f["a"][:, :100, :2], f["b"][:, :100, :2]; a2, b2 = second()
    m00, m01, m10, m11 = same(a, b), same(a, b2), same(a2, b), same(a2, b2)
    x, one, both = m00.sum(1), (m00 | m01).sum(1), (m00 | m01 | m10 | m11).sum(1)
    pick = rng(NO, 9).random((PAIRS, 100, 2)) < .5
    blind = same(np.where(pick[..., :1], a, a2), np.where(pick[..., 1:], b, b2)).sum(1)
    a3, b3 = second(ks=(7, 8))
    three = np.any([same(i, j) for i in (a, a2, a3) for j in (b, b2, b3)], axis=0).sum(1)
    four = (m00.astype(int) + m01 + m10 + m11).sum(1)
    out["main"] = {"one_each": count(x), "one_side": count(one), "both_sides": count(both), "three_each": count(three), "blind": count(blind), "all_four_combos": count(four),
                   "times": {"one_side": ratio(one, x), "both_sides": ratio(both, x), "three_each": ratio(three, x), "blind": ratio(blind, x), "all_four_combos": ratio(four, x)},
                   "formula": {"one_each": 100 * Q, "one_side": 100 * Q_ONE, "both_sides": 100 * Q_BOTH, "one_side_times": Q_ONE / Q, "both_sides_times": Q_BOTH / Q},
                   "seen_line5": {"one_each": pct(x >= L100), "one_side": pct(one >= L100), "both_sides": pct(both >= L100), "blind": pct(blind >= L100)},
                   "seen_line5_formula": {"one_each": tail(100, Q, L100) * 100, "one_side": tail(100, Q_ONE, L100) * 100, "both_sides": tail(100, Q_BOTH, L100) * 100},
                   "line": {"one_each": L100, "both_sides": L_BOTH}, "line_real_pct_formula": {"one_each": tail(100, Q, L100) * 100, "both_sides": tail(100, Q_BOTH, L_BOTH) * 100},
                   "both_sides_seen_new_line": pct(both >= L_BOTH)}
    # 2つある意味が一部だけ
    part = []
    for sh in (0.0, .1, .2, .5, 1.0):
        g = rng(NO, 6); ha, hb = g.random((PAIRS, 100)) < sh, g.random((PAIRS, 100)) < sh
        y = (m00 | (m01 & hb) | (m10 & ha) | (m11 & ha & hb)).sum(1)
        q = (1 - sh) ** 2 * Q + 2 * sh * (1 - sh) * Q_ONE + sh ** 2 * Q_BOTH
        part.append({"share_pct": sh * 100, **flat("pairs", count(y)), **flat("times", ratio(y, x)), "times_formula": q / Q, **flat("seen_line5", pct(y >= L100)), "seen_line5_formula": tail(100, q, L100) * 100})
    out["by_share"] = part
    # 同じ元から分かれた言葉を見分ける割合
    seen = []
    for t in (4, 6, 8, 10, 12):
        ra, rb, _ = related(f, t, words=100); ra, rb = ra[..., :2], rb[..., :2]
        u, v = same(ra, rb).sum(1), any4(ra, rb, a2, b2).sum(1); r2a, r2b = second_from_root(t, a2, b2); w = any4(ra, rb, r2a, r2b).sum(1)
        seen.append({"years": t, **flat("one_each", pct(u >= L100)), **flat("two_each_unrelated_second", pct(v >= L_BOTH)), **flat("two_each_shared_second", pct(w >= L_BOTH)),
                     **flat("diff_unrelated_second", pct((v >= L_BOTH).astype(float) - (u >= L100))), **flat("diff_shared_second", pct((w >= L_BOTH).astype(float) - (u >= L100))),
                     "pairs_one": float(u.mean()), "pairs_unrelated_second": float(v.mean()), "pairs_shared_second": float(w.mean())})
    out["seen_by_years"] = seen
    redo = []
    for s in REDO:
        g = make_field(s); c, d = g["a"][:, :100, :2], g["b"][:, :100, :2]; c2, d2 = second(s + 12); y = same(c, d).sum()
        z = any4(c, d, c2, d2).sum(1)
        redo.append({"seed": s, "both_sides_times": float(z.sum() / y), "one_side_times": float((same(c, d) | same(c, d2)).sum() / y), "both_sides_seen_line5": float((z >= L100).mean() * 100)}); del g
    out["redo"] = {"rows": redo, "span": {k: span(redo, k) for k in ("both_sides_times", "one_side_times", "both_sides_seen_line5")}}
    json.dump(out, open(RES / "a3020_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    wcsv(RES / "by_share.csv", part); wcsv(RES / "seen_by_years.csv", seen); wcsv(RES / "redo.csv", redo)
    wcsv(DATA / "pairs_distribution.csv", [{"pairs": i, "one_each": int((x == i).sum()), "one_side_two": int((one == i).sum()), "both_two": int((both == i).sum())} for i in range(int(both.max()) + 1)])

    M = out["main"]
    # 図1
    fig, ax = plt.subplots(figsize=(8.8, 4.6)); ks = ["one_each", "blind", "one_side", "both_sides"]
    v, e = err([M[k] for k in ks]); ax.bar(range(4), v, .55, color=ORANGE, yerr=e, error_kw=EB, label="数えた値（20,000組の平均）")
    ax.plot([.2, 2.2, 3.2], [M["formula"][k] for k in ("one_each", "one_side", "both_sides")], "D", color=GRAY, mec="white", ms=7, label="式の値")
    for i, k in enumerate(ks):
        tm = "" if k == "one_each" else f"\n（{round_half_up(M['times'][k]['ratio'], 2):.2f}倍）"
        ax.text(i, v[i] + .18, f"{round_half_up(v[i], 2):.2f}組{tm}", ha="center", va="bottom")
    ax.set_xticks(range(4)); ax.set_xticklabels(["言い方が\n1つずつ", "2つずつから、似ている\nかを見ずに1つ選ぶ", "片方の言葉だけ2つ、\n似ているほうを選ぶ", "どちらも2つ、\n似ているほうを選ぶ"], fontsize=9.5)
    ax.set_ylim(0, 8); ax.set_ylabel("そろう組（100の意味あたり・平均）"); ax.set_title("似ているほうを選ぶと、つながりのない言葉でも組が増える"); ax.legend(frameon=False, loc="upper left", fontsize=9)
    save(fig, "a3020_times.png", SRC)
    # 図2
    fig, ax = plt.subplots(figsize=(8, 4.4))
    v, e = err([{"mean": r["seen_line5_mean"], "lo": r["seen_line5_lo"], "hi": r["seen_line5_hi"]} for r in part])
    ax.bar(range(5), v, .55, color=ORANGE, yerr=e, error_kw=EB, label="数えた割合（つながりのない2つの言葉）")
    ax.plot(np.arange(5) + .2, [r["seen_line5_formula"] for r in part], "D", color=GRAY, mec="white", ms=7, label="式の値"); ax.axhline(5, color=INK, ls=":", lw=1.2, label="線を引いたときのつもり（5%以下）")
    for i, r in enumerate(part):
        ax.text(i, max(v[i] + 3, 6.5), f"{round_half_up(v[i], 3):.3f}%", ha="center")
    ax.set_xticks(range(5)); ax.set_xticklabels([f"{r['share_pct']:.0f}%\n（{round_half_up(r['times_ratio'], 2):.2f}倍）" for r in part]); ax.set_ylim(0, 85)
    ax.set_xlabel("言い方が2つある意味の割合（かっこの中は、そろう組が1つずつの何倍か）"); ax.set_ylabel("「つながりあり」と見える割合（%）"); ax.set_title("線を5組のままにすると、2つある意味が多いほど\nつながりのない言葉が「あり」と見える"); ax.legend(frameon=False, loc="upper left", fontsize=9)
    save(fig, "a3020_by_share.png", SRC, y=-0.07)
    # 図3
    fig, ax = plt.subplots(figsize=(8, 4.5)); yy = [r["years"] for r in seen]
    for k, nm, ls, mk in (("one_each", f"1つずつ（線{L100}組）", "-", "o"), ("two_each_unrelated_second", f"2つずつ・2つめは元の語とつながりなし（線{L_BOTH}組）", "--", "s"), ("two_each_shared_second", f"2つずつ・2つめも元の言葉から分かれた（線{L_BOTH}組）", ":", "^")):
        ax.plot(yy, [r[k + "_mean"] for r in seen], ls=ls, marker=mk, color=BLUE, mfc=BLUE if mk == "o" else "white", label=nm)
    ax.set_ylim(0, 105); ax.set_xticks(yy); ax.set_xlabel("分かれてからの年数（千年）"); ax.set_ylabel("「つながりあり」と見る割合（%）")
    ax.set_title("線を引き直したとき見分けやすくなるかは、\n2つめの言い方の由来で逆になる"); ax.legend(frameon=False, loc="lower left", fontsize=8.5)
    save(fig, "a3020_seen_by_years.png", SRC)


if __name__ == "__main__":
    main()
