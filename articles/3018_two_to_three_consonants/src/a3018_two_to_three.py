"""3018 比べる語の型を子音2つから3つに延ばすと、偶然にそろう組は何分の1になり、同じ元から分かれた組は何割残るのか？（似た語の偶然）

架空の言葉A・Bの共通の場（場の種3009、20,000組）で、前の2つの子音で比べる型2と、3つとも比べる型3を並べる。
偶然の側はつながりのない言葉の200語、同じ元の側は5千年前に分かれた言葉の100語で数える。場面で足す乱数はない。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import *

NO = 3018
SRC = "出典：作成者が置いた架空のデータ（記事3018）。架空の言葉A・Bの場（乱数の種 3009）"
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
Q3 = chance_one(cons=3)
L3 = line_of(100, Q3)


def stay(years, shift=SHIFT):
    """両方に元の語が残る意味で、子音1つがそろっている割合（式）"""
    return (1 + (1 - 2 * shift) ** (2 * years)) / 2


def f_seen(words, years, cons, shift=SHIFT):
    r = KEEP ** (2 * years); q0 = chance_one(cons=cons)
    return tail(words, r * stay(years, shift) ** cons + (1 - r) * q0, line_of(words, q0)) * 100


def short_or_long(f, words, years, shift):
    """一覧の長さを変えたときの、つながりありと見る割合（型2・型3）"""
    a, b, _ = related(f, years, shift=shift, words=words); l2, l3 = line_of(words, Q), line_of(words, Q3)
    x, y = same(a, b, 2).sum(1) >= l2, same(a, b, 3).sum(1) >= l3
    return {"words": words, "shift_pct": shift * 100, "years": years, "line2": l2, "line3": l3, **flat("seen2", pct(x)), **flat("seen3", pct(y)),
            **flat("diff", pct(y.astype(float) - x)), "seen2_formula": f_seen(words, years, 2, shift), "seen3_formula": f_seen(words, years, 3, shift)}


def one_time(f, years, shift=SHIFT):
    a, b, both = related(f, years, shift=shift, words=100)
    u, v = same(a, b, 2), same(a, b, 3)
    n2, n3, t2, t3 = u.sum(1), v.sum(1), (u & both).sum(1), (v & both).sum(1)
    return {"years": years, "shift_pct": shift * 100, "both_kept": count(both.sum(1)), "all2": count(n2), "all3": count(n3), "true2": count(t2), "true3": count(t3),
            "chance2": count(n2 - t2), "chance3": count(n3 - t3),
            "true_left": ratio(t3, t2), "true_left_formula": stay(years, shift), "all_left": ratio(n3, n2),
            "chance_share2": ratio(n2 - t2, n2), "chance_share3": ratio(n3 - t3, n3),
            "seen2": pct(n2 >= L100), "seen3": pct(n3 >= L3), "seen_diff": pct((n3 >= L3).astype(float) - (n2 >= L100)),
            "seen2_formula": f_seen(100, years, 2, shift), "seen3_formula": f_seen(100, years, 3, shift)}


def main():
    f = make_field()
    got = rounded(field_check(f))
    out = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
    x2, x3 = same(f["a"], f["b"], 2).sum(1), same(f["a"], f["b"], 3).sum(1)
    r = ratio_band(x3, x2)
    c2, c3 = same(f["a"], f["b"], 2)[:, :100].sum(1), same(f["a"], f["b"], 3)[:, :100].sum(1)
    base = one_time(f, 5)
    out["main"] = {"chance_one_in": {"value": 1 / r[0], "lo": 1 / r[2], "hi": 1 / r[1]}, "chance_one_in_formula": Q / Q3, "chance_one_in_flat": 12.0,
                   "chance200_type2": count(x2), "chance200_type3": count(x3), "chance200_formula": {"type2": 200 * Q, "type3": 200 * Q3},
                   "chance100_type2": count(c2), "chance100_type3": count(c3), "five": base,
                   "line": {"type2": L100, "type3": L3}, "line_real_pct_formula": {"type2": tail(100, Q, L100) * 100, "type3": tail(100, Q3, L3) * 100},
                   "unrelated_seen": {"type2": pct(c2 >= L100), "type3": pct(c3 >= L3)}}
    out["by_years"] = [base if t == 5 else one_time(f, t) for t in (1, 3, 5, 8, 9, 10, 12)]
    out["by_shift"] = [one_time(f, t, s) for s in (0.0, .02, .04) for t in (5, 8, 10)]
    # 型3が型2より低くなる置き方があるか（式だけ）
    scan = []
    for w in (50, 100, 200):
        for s in (0, .01, .02, .04, .08):
            for t in range(1, 17):
                a, b = f_seen(w, t, 2, s), f_seen(w, t, 3, s)
                scan.append({"words": w, "shift_pct": s * 100, "years": t, "line2": line_of(w, Q), "line3": line_of(w, Q3), "seen2_formula": a, "seen3_formula": b, "diff": b - a})
    low = [q for q in scan if q["diff"] < 0]
    out["scan_formula"] = {"cases": len(scan), "type3_lower": len(low), "type3_lower_by_1pt": sum(q["diff"] <= -1 for q in scan), "worst": min(scan, key=lambda q: q["diff"]),
                           "lower_by_words": {str(w): sum(q["words"] == w for q in low) for w in (50, 100, 200)}}
    out["by_length"] = [short_or_long(f, w, t, s) for w, s, ts in ((50, .01, (5, 8, 10, 12)), (50, .04, (5, 6, 8, 10)), (200, .01, (8, 10, 12)), (200, .04, (8, 10, 12))) for t in ts]
    out["line_by_length_formula"] = [{"words": w, "line2": line_of(w, Q), "line3": line_of(w, Q3), "real2_pct": tail(w, Q, line_of(w, Q)) * 100, "real3_pct": tail(w, Q3, line_of(w, Q3)) * 100} for w in (50, 100, 200)]
    redo = []
    for s in REDO:
        g = make_field(s); y2, y3 = same(g["a"], g["b"], 2).sum(1), same(g["a"], g["b"], 3).sum(1)
        a, b, both = related(g, 5, words=100); u, v = same(a, b, 2), same(a, b, 3)
        redo.append({"seed": s, "chance_one_in": float(y2.mean() / y3.mean()), "true_left_pct": float((v & both).sum() / (u & both).sum() * 100), "all_left_pct": float(v.sum() / u.sum() * 100)})
        del g, a, b, both, u, v
    out["redo"] = {"rows": redo, "span": {k: span(redo, k) for k in ("chance_one_in", "true_left_pct", "all_left_pct")}}
    json.dump(out, open(RES / "a3018_main.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    def line(o):
        d = {}
        for k, v in o.items():
            d.update(flat(k, v) if isinstance(v, dict) else {k: v})
        return d
    wcsv(RES / "by_years.csv", [line(o) for o in out["by_years"]]); wcsv(RES / "by_shift.csv", [line(o) for o in out["by_shift"]])
    wcsv(RES / "by_length.csv", out["by_length"]); wcsv(RES / "scan_formula.csv", scan); wcsv(RES / "redo.csv", redo)
    top = int(max(x2.max(), x3.max()))
    wcsv(DATA / "chance_pairs_200words.csv", [{"pairs": i, "type2": int((x2 == i).sum()), "type3": int((x3 == i).sum())} for i in range(top + 1)])

    # 図1
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4))
    for ax, ds, col, tt, yl, nd in ((axes[0], [out["main"]["chance200_type2"], out["main"]["chance200_type3"]], ORANGE, f"偶然の組は約{round_half_up(1 / r[0], 1):.1f}分の1に減る", "そろう組（200語あたり・平均）", 3),
                                (axes[1], [base["true2"], base["true3"]], BLUE, f"本物の組は約{round_half_up(base['true_left']['ratio'] * 100, 0):.0f}%残る", "本物の組（100語あたり・平均）", 2)):
        v, e = err(ds)
        ax.bar([0, 1], v, .55, color=col, yerr=e, error_kw=EB, label="つながりのない2つの言葉" if col == ORANGE else "5千年前に分かれた2つの言葉")
        for i, t in enumerate(v):
            ax.text(i, t + max(v) * .035, f"{round_half_up(t, nd):.{nd}f}組", ha="center")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["型2\n（子音2つ）", "型3\n（子音3つ）"]); ax.set_ylim(0, max(v) * 1.32); ax.set_ylabel(yl); ax.set_title(tt, fontsize=12); ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    save(fig, "a3018_chance_and_true.png", SRC)
    # 図2
    fig, ax = plt.subplots(figsize=(8.5, 4.6)); lab, p = [], 0
    yy = {o["years"]: o for o in out["by_years"]}
    for t in (5, 8, 10):
        for c in (2, 3):
            tr, ch = yy[t][f"true{c}"]["mean"], yy[t][f"chance{c}"]["mean"]
            ax.bar(p, tr, .7, color=BLUE, label="本物の組" if p == 0 else None); ax.bar(p, ch, .7, bottom=tr, color=ORANGE, label="偶然の組" if p == 0 else None)
            ax.text(p, tr + ch + .3, f"偶然 {round_half_up(yy[t][f'chance_share{c}']['ratio'] * 100, 1):.1f}%", ha="center", fontsize=9.5)
            lab.append((p, f"型{c}")); p += 1
        ax.text(p - 1.5, -2.7, f"{t}千年", ha="center"); p += .6
    ax.set_xticks([q[0] for q in lab]); ax.set_xticklabels([q[1] for q in lab]); ax.set_ylabel("そろう組（100語あたり・平均）"); ax.set_ylim(0, 20)
    ax.set_title("型3にすると、そろった組の中の偶然の割合が下がる"); ax.legend(frameon=False)
    save(fig, "a3018_share_of_chance.png", SRC, y=-0.07)
    # 図3
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), sharey=True)
    for ax, w, s, tt in ((axes[0], 100, .01, "主な場\n（100語・1千年に1%で近い音へ）"), (axes[1], 100, .04, "音が変わりやすい場\n（100語・1千年に4%）"), (axes[2], 50, .04, "一覧も短い場\n（50語・1千年に4%）")):
        q = [o for o in scan if o["words"] == w and abs(o["shift_pct"] - s * 100) < 1e-9]
        ax.plot([o["years"] for o in q], [o["seen2_formula"] for o in q], "-", color=GRAY, label=f"型2・式（線{q[0]['line2']}組）"); ax.plot([o["years"] for o in q], [o["seen3_formula"] for o in q], "--", color=GRAY, label=f"型3・式（線{q[0]['line3']}組）")
        src = out["by_years"] + out["by_shift"] if w == 100 else [{"years": o["years"], "shift_pct": o["shift_pct"], "seen2": {"mean": o["seen2_mean"]}, "seen3": {"mean": o["seen3_mean"]}} for o in out["by_length"] if o["words"] == w]
        d = [o for o in src if abs(o["shift_pct"] - s * 100) < 1e-9]
        ax.plot([o["years"] for o in d], [o["seen2"]["mean"] for o in d], "o", color=BLUE, label="型2・数えた値"); ax.plot([o["years"] for o in d], [o["seen3"]["mean"] for o in d], "s", color=BLUE, mfc="white", mew=1.5, label="型3・数えた値")
        ax.axhline(50, color=INK, ls=":", lw=1); ax.set_xlabel("分かれてからの年数（千年）"); ax.set_title(tt, fontsize=12); ax.set_xlim(0, 17); ax.set_xticks(range(0, 17, 4)); ax.set_ylim(0, 105)
    axes[0].set_ylabel("「つながりあり」と見る割合（%）"); axes[0].legend(frameon=False, fontsize=8.5, loc="lower left"); axes[2].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.tight_layout()
    save(fig, "a3018_seen_by_years.png", SRC)


if __name__ == "__main__":
    main()
