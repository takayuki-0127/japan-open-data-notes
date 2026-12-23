"""3161 20枚の図の説明が文書のはじめの4分の1にかたまると、離れる図の割合は、全体に散らばるときの何倍になるのか？（図の送り）

同じ文書20,000本・同じ高さの図20枚で、説明の行を1〜600行目に散らばらせたときと、1〜150行目に集めたときを比べる。
文を先に流す決まりと、図を入れるまで文を止める決まりの両方で、離れる図の割合と、前の図を待って離れた図の割合を数える。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
from common import (make_field, in_order, flow, away, lag, blank_sum, mean_band, ratio_band, round_half_up, field_check, rounded, save,
                    FIELD_EXPECTED, FIELD_SEED, DOCS, FIGS, FIGS_MAX, LINES, PAGE, DATA, RES, BLUE, ORANGE, GRAY, INK)


def show(v, nd=1):
    """図の数字（四捨五入）"""
    return f"{round_half_up(round(v, 9), nd):.{nd}f}"


def pct(t):
    """割合の［値, 下, 上］を%にする"""
    return [100 * v for v in t]


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def check_field():
    """共通の場の確かめの値と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def err(rows, key):
    """棒や点に付ける幅の線（下と上の長さ）"""
    return np.maximum(np.array([[r[key] - r[key + "_lo"] for r in rows], [r[key + "_hi"] - r[key] for r in rows]]), 0)


def rate(F):
    """文書ごとの、離れる図の割合"""
    return away(F).mean(1)


def even_field(n=FIGS, seed=FIELD_SEED):
    """文章を n 個の等しい区間に分け、1区間に1枚ずつ説明の行を置く。高さは場と同じ"""
    u = np.random.default_rng([seed, 0]).random((DOCS, FIGS_MAX))[:, :n]; h = make_field(seed)[1]
    return 1 + np.floor((np.arange(n) + u) * LINES / n).astype(np.int64), h[:, :n]


REMAKE = (315301, 315302, 315303, 315304, 315305)      # 場を作り直すときの種
SETTINGS = (("主な場", {}, {}), ("1ページ30行", {}, dict(page=30)), ("1ページ50行", {}, dict(page=50)), ("文章300行", dict(lines=300), dict(lines=300)),
            ("文章1200行", dict(lines=1200), dict(lines=1200)), ("高さ4〜12行", dict(low=4, high=12), {}), ("高さ14〜26行", dict(low=14, high=26), {}),
            ("高さ全部14行", dict(low=14, high=14), {}), ("ちょうどは入れない", {}, dict(exact=False)))      # 名前・場の置き方・流し方
SRC = "出典：作成者が置いた架空の文書（乱数の種 3153）。"


def place(u, high, first, last, n=FIGS):
    """説明の行を first〜last 行目に置き、説明の行の順に並べる"""
    return in_order(first + np.floor(u * (last - first + 1)).astype(np.int64), high, n)


def alone(first, last):
    """図が1枚だけのとき、説明の行が first〜last 行目のどれも同じ割合なら離れる割合（%）。行と高さの組を全部数える"""
    left = PAGE - 1 - (np.arange(first, last + 1) - 1) % PAGE; return float(100 * np.mean([(left < h).mean() for h in range(8, 21)]))


def queued(F):
    """離れた図のうち、前の図がまだ待っていた（自分の説明のページより後ろに置かれた）図か"""
    w = np.zeros(F["say_page"].shape, bool); w[:, 1:] = F["fig_page"][:, :-1] > F["say_page"][:, 1:]
    return w & away(F)


def one(F, form, base):
    """1つの置き方・1つの決まりの値。form は文書ごとの式の値（高さの平均÷ページの行の数）、base は全体に散らばるときの割合"""
    a = rate(F); r = {**flat("away_pct", pct(mean_band(a))), **flat("queued_pct", pct(mean_band(queued(F).mean(1)))), **flat("not_queued_pct", pct(mean_band((away(F) & ~queued(F)).mean(1)))),
                      **flat("over_formula_pt", pct(mean_band(a - form))), **flat("farthest_pages", mean_band(lag(F).max(1))), **flat("pages", mean_band(F["pages"])), **flat("blank_pct", pct(ratio_band(*blank_sum(F))))}
    return {**r, **flat("times", ratio_band(a, base)), **flat("diff_pt", pct(mean_band(a - base)))}


def compare(u, high, n=FIGS, lines=LINES, **kw):
    """全体に散らばるときと、はじめの4分の1にかたまるとき（先に流す・止める）"""
    r = {"formula_pct": float(100 * high[:, :n].mean() / kw.get("page", PAGE))}
    for nm, stop in (("go", False), ("stop", True)):
        a, b = (rate(flow(*place(u, high, 1, k, n), stop, lines=lines, **kw)) for k in (lines, lines // 4))
        r.update({nm + "_whole_pct": float(100 * a.mean()), nm + "_quarter_pct": float(100 * b.mean()), **flat(nm + "_times", ratio_band(b, a))})
    return r


def main():
    out = {"field_check": check_field()}; high = make_field()[1]; u = np.random.default_rng([FIELD_SEED, 0]).random((DOCS, FIGS_MAX))
    out["formula_pct"] = float(100 * high[:, :FIGS].mean() / PAGE)
    # ---- かたまりの強さ ----
    rows, base, keep = [], {}, {}
    spans = (("1区間に1枚ずつ", None), ("全体（1〜600行目）", (1, 600)), ("はじめの半分（1〜300行目）", (1, 300)), ("はじめの3分の1（1〜200行目）", (1, 200)), ("はじめの4分の1（1〜150行目）", (1, 150)),
             ("はじめの6分の1（1〜100行目）", (1, 100)), ("はじめの8分の1（1〜75行目）", (1, 75)), ("終わりの4分の1（451〜600行目）", (451, 600)))
    for nm, stop in (("先に流す", False), ("止める", True)):
        base[stop] = rate(flow(*place(u, high, 1, 600), stop))
        for t, k in spans:
            F = flow(*(even_field() if k is None else place(u, high, *k)), stop); rows.append({"rule": nm, "span": t, "one_figure_pct": alone(*(k or (1, 600))), **one(F, high[:, :FIGS].mean(1) / PAGE, base[stop])})
            if k in ((1, 600), (1, 150)): keep[stop, k] = rate(F)
    pick = lambda nm, t: next(x for x in rows if x["rule"] == nm and x["span"].startswith(t))
    out["main"] = {"go_whole": pick("先に流す", "全体"), "go_quarter": pick("先に流す", "はじめの4"), "stop_whole": pick("止める", "全体"), "stop_quarter": pick("止める", "はじめの4")}
    # ---- 置き方・枚数・作り直し ----
    rob = []
    for nm, fk, pk in SETTINGS:
        rob.append({"setting": nm, **compare(u, make_field(**fk)[1], **pk)})
    rob += [{"setting": "図%d枚" % n, **compare(u, high, n)} for n in (10, 30)]
    remake = [{"seed": s, **compare(np.random.default_rng([s, 0]).random((DOCS, FIGS_MAX)), make_field(s)[1])} for s in REMAKE]
    e = {}                                                   # 1区間に1枚ずつ、図30枚（主な場と、場の作り直し）
    for sd in (FIELD_SEED,) + REMAKE:
        x, y = (rate(flow(*even_field(FIGS_MAX, sd), stop)) for stop in (False, True)); e[sd] = {"seed": sd, **flat("go_pct", pct(mean_band(x))), **flat("stop_pct", pct(mean_band(y))), **flat("stop_minus_go_pt", pct(mean_band(y - x)))}
    out["one_per_span_30"] = list(e.values())
    out.update(by_span=rows, robust=rob, remake=remake)
    with open(RES / "a3161_main.json", "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, indent=1)
    write_csv(RES / "by_span.csv", rows); write_csv(RES / "robust.csv", rob); write_csv(RES / "remake.csv", remake)
    cnt = lambda s, k: np.rint(keep[s, k] * FIGS).astype(int)
    c = [cnt(s, k) for s in (False, True) for k in ((1, 600), (1, 150))]
    write_csv(DATA / "away_by_document.csv", [{"document": i + 1, "go_whole": c[0][i], "go_quarter": c[1][i], "stop_whole": c[2][i], "stop_quarter": c[3][i]} for i in range(DOCS)])

    # ---- 図1：主な比べ ----
    fig, ax = plt.subplots(figsize=(8.4, 4.6)); m = out["main"]
    for i, (k, col, ht) in enumerate((("go_whole", BLUE, None), ("go_quarter", BLUE, "//"), ("stop_whole", ORANGE, None), ("stop_quarter", ORANGE, "//"))):
        x = i + (i > 1) * .5; r = m[k]
        ax.bar(x, r["away_pct"], color=col, width=.7, hatch=ht, edgecolor="white", yerr=err([r], "away_pct"), ecolor=INK, error_kw={"elinewidth": 1})
        ax.text(x, r["away_pct"] + 1.2, show(r["away_pct"]) + "%" + ("\n（%s倍）" % show(r["times"], 2) if ht else ""), ha="center", fontsize=11)
    ax.axhline(out["formula_pct"], color=GRAY, lw=1.6, ls="--", zorder=0)
    ax.set_xticks([.5, 3]); ax.set_xticklabels(["文を先に流す", "図を入れるまで文を止める"]); ax.set_ylim(0, 78); ax.set_ylabel("離れる図の割合（%）")
    ax.legend(handles=[Patch(fc=BLUE, label="先に流す・全体に散らばる"), Patch(fc=BLUE, ec="white", hatch="//", label="先に流す・はじめの4分の1にかたまる"), Patch(fc=ORANGE, label="止める・全体に散らばる"),
                       Patch(fc=ORANGE, ec="white", hatch="//", label="止める・はじめの4分の1にかたまる"), Line2D([], [], color=GRAY, ls="--", label="目安（高さの平均÷40行）")], frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.02, 1.0))
    ax.set_title("かたまりで大きく増えるのは、先に流す決まりの方", fontsize=12.5)
    save(fig, "a3161_main.png", SRC + "図20枚・1ページ40行。文書20,000本の平均。細い線は値の幅（±1.96×標準誤差）")

    # ---- 図2：かたまりの強さ ----
    fig, ax = plt.subplots(figsize=(9.4, 4.8)); lab = ["1区間に\n1枚ずつ", "全体\n（600行）", "はじめの\n半分", "はじめの\n3分の1", "はじめの\n4分の1", "はじめの\n6分の1", "はじめの\n8分の1", "終わりの\n4分の1"]
    for nm, col, mk, up in (("先に流す", BLUE, "o", 2.2), ("止める", ORANGE, "s", -4.6)):
        z = [x for x in rows if x["rule"] == nm]; v = [x["away_pct"] for x in z]
        ax.plot(range(7), v[:7], color=col, marker=mk, lw=1.8, ms=6, label={"先に流す": "文を先に流す", "止める": "図を入れるまで文を止める"}[nm]); ax.plot([7.4], v[7:], color=col, marker=mk, ms=6, ls="none")
        for x, q in zip([*range(7), 7.4], v): ax.text(x, q + up if up > 0 else 27.8 if x == 0 else 30.2, show(q), ha="center", fontsize=9.5, color=INK)
    ax.axhline(out["formula_pct"], color=GRAY, lw=1.5, ls="--", label="目安（高さの平均÷40行）", zorder=0)
    ax.set_xticks([*range(7), 7.4]); ax.set_xticklabels(lab, fontsize=9.5); ax.set_ylim(0, 85); ax.set_ylabel("離れる図の割合（%）"); ax.set_xlabel("20枚の図の説明の行を置く範囲"); ax.legend(frameon=False, fontsize=9.5, loc="upper left")
    ax.set_title("狭い範囲に集まるほど、先に流す決まりだけが大きく増える", fontsize=12.5)
    save(fig, "a3161_by_span.png", SRC + "図20枚・1ページ40行。どの置き方でも図の高さは同じ")

    # ---- 図3：前の図を待って離れた分 ----
    fig, ax = plt.subplots(figsize=(8.4, 4.4)); ks = (("go_whole", BLUE), ("go_quarter", BLUE), ("stop_whole", ORANGE), ("stop_quarter", ORANGE))
    for i, (k, col) in enumerate(ks):
        x = i + (i > 1) * .5; r = m[k]; a, b = r["not_queued_pct"], r["queued_pct"]
        ax.bar(x, a, color=col, width=.7); ax.bar(x, b, bottom=a, color="white", edgecolor=col, hatch="..", width=.7, lw=1.4)
        ax.text(x, a / 2, show(a) + "%", ha="center", va="center", color="white", fontsize=10.5); ax.text(x, a + b + 1, "うち待ち " + show(b) + "%", ha="center", fontsize=10)
    ax.set_xticks([0, 1, 2.5, 3.5]); ax.set_xticklabels(["先に流す\n全体に散らばる", "先に流す\n4分の1にかたまる", "止める\n全体に散らばる", "止める\n4分の1にかたまる"]); ax.set_ylim(0, 75); ax.set_ylabel("全部の図の中の割合（%）")
    ax.legend(handles=[Patch(fc="white", ec=INK, hatch="..", label="前の図がまだ待っていて離れた"), Patch(fc=INK, label="前は待っていないのに入らず離れた\n（色は決まりの色）")], frameon=False, fontsize=9, loc="upper right")
    ax.set_title("先に流すと、かたまるほど順番待ちで離れる図が増える", fontsize=12.5)
    save(fig, "a3161_waiting.png", SRC + "図20枚・1ページ40行。文書20,000本の平均", y=-0.04)


if __name__ == "__main__":
    main()
