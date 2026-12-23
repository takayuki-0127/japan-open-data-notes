"""3163 図を章の終わりにまとめて置くと、説明から図まで平均何ページ離れ、文を先に流す決まりの何倍なのか？（図の送り）

600行の文書を同じ行の数の章に分け、その章の図を章の最後の行のあとに順に置く。入らなければ残りを空けてページを変える。
説明から図までのページの数を、同じページの図を0として全部の図で平均し、章の長さを50〜600行の6通りに変えて並べる。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (make_field, in_order, chapter_end, flow, away, lag, blank_sum, mean_band, ratio_band, gap_band, round_half_up, field_check,
                    rounded, save, FIELD_EXPECTED, FIELD_SEED, DOCS, FIGS, FIGS_MAX, LINES, PAGE, DATA, RES, BLUE, ORANGE, GREEN, GRAY, INK)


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

CHAPTERS = (50, 100, 150, 200, 300, 600)               # 1章の行の数


def guide(c, n=FIGS, lines=LINES, page=PAGE, high=14):
    """式の目安：章の残りの文（章の半分）＋先に置く同じ章の図の半分＋その図の高さ、をページの行の数で割る"""
    return (c / 2 + (n - 1) * c / lines / 2 * high + high) / page


def ends(s, h, c=150, lines=LINES, wait=False, **kw):
    """章の終わりに置く。wait なら、入らない図を待たせて次の章の文を先に流す"""
    return flow(s, h, not wait, call=chapter_end(s, c, lines), lines=lines, **kw)


def one(F, a, b, B):
    """平均の離れと、先に流す（a）・止める（b）の何倍か。B は止める決まりの流し込み（ページの数と空きの差に使う）"""
    x = lag(F).mean(1)
    return {**flat("lag_pages", mean_band(x)), **flat("times_go", ratio_band(x, a)), **flat("times_stop", ratio_band(x, b)), **flat("away_pct", pct(mean_band(rate(F)))), **flat("farthest_pages", mean_band(lag(F).max(1))),
            **flat("pages", mean_band(F["pages"])), **flat("blank_pct", pct(ratio_band(*blank_sum(F)))),
            **flat("pages_more_than_stop", mean_band(F["pages"] - B["pages"])), **flat("blank_more_than_stop_pt", pct(gap_band(*blank_sum(F), *blank_sum(B))))}


def small(s, h, high, n=FIGS, **kw):
    """置き方を変えたときの比べ（1章150行）"""
    a, b, c = lag(flow(s, h, **kw)).mean(1), lag(flow(s, h, True, **kw)).mean(1), lag(ends(s, h, **kw)).mean(1)
    return {"go_lag_pages": float(a.mean()), "stop_lag_pages": float(b.mean()), **flat("lag_pages", mean_band(c)), **flat("times_go", ratio_band(c, a)), "guide_pages": guide(150, n, kw.get("lines", LINES), kw.get("page", PAGE), high)}


def main():
    out = {"field_check": check_field()}; say, high = make_field(); s, h = in_order(say, high); A, B = flow(s, h), flow(s, h, True); a, b = lag(A).mean(1), lag(B).mean(1)
    rows, keep = [], {}
    for c in CHAPTERS:
        F = keep[c] = ends(s, h, c); W = ends(s, h, c, wait=True)
        rows.append({"chapter_lines": c, **one(F, a, b, B), "guide_pages": guide(c), "wait_lag_pages": float(lag(W).mean()), "wait_pages": float(W["pages"].mean()), "wait_blank_pct": float(100 * np.divide(*[v.sum() for v in blank_sum(W)]))})
    out["main"] = {"go": one(A, a, b, B), "stop": one(B, a, b, B), "chapter150": rows[2], "pages_more_than_go": mean_band(keep[150]["pages"] - A["pages"])}
    rob = [{"setting": "主な場", **small(s, h, 14)}]
    for n in (10, 30):
        rob.append({"setting": "図%d枚" % n, **small(*in_order(say, high, n), 14, n)})
    for nm, fk, pk in SETTINGS[1:]:
        rob.append({"setting": nm, **small(*in_order(*make_field(**fk)), (fk.get("low", 8) + fk.get("high", 20)) / 2, **pk)})
    rob += [{"setting": "1区間に1枚ずつ" + "・図30枚" * (n == 30), **small(*even_field(n), 14, n)} for n in (20, 30)]
    remake = []
    for sd in REMAKE:
        x, y = in_order(*make_field(sd)); G = flow(x, y, True); p, q = lag(flow(x, y)).mean(1), lag(G).mean(1)
        remake += [{"seed": sd, "chapter_lines": c, **one(ends(x, y, c), p, q, G)} for c in CHAPTERS]
    out.update(by_chapter=rows, robust=rob, remake=remake)
    with open(RES / "a3163_main.json", "w", encoding="utf-8") as g:
        json.dump(out, g, ensure_ascii=False, indent=1)
    write_csv(RES / "by_chapter.csv", rows); write_csv(RES / "robust.csv", rob); write_csv(RES / "remake.csv", remake)
    v = {"go": lag(A).sum(1), "stop": lag(B).sum(1), **{"chapter%d" % c: lag(keep[c]).sum(1) for c in CHAPTERS}}
    write_csv(DATA / "lag_sum_by_document.csv", [{"document": i + 1, **{k: x[i] for k, x in v.items()}} for i in range(DOCS)])

    # ---- 図1：章の長さごとの離れ ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.6)); t = list(CHAPTERS); lab = ["%d" % c for c in t]
    ax = axes[0]; ax.plot(t, [x["lag_pages"] for x in rows], color=GREEN, marker="o", lw=1.8, label="章の終わりにまとめる"); ax.plot(t, [x["guide_pages"] for x in rows], color=GRAY, marker="x", ls="--", lw=1.3, label="式の目安")
    ax.axhline(a.mean(), color=BLUE, lw=1.8, label="文を先に流す"); ax.text(612, a.mean() + .25, show(a.mean(), 2), ha="right", fontsize=9.5)
    for x in rows: ax.text(x["chapter_lines"] - 8, x["lag_pages"] + .45, show(x["lag_pages"], 1), ha="right" if x["chapter_lines"] > 60 else "center", fontsize=9.5)
    ax.set_xticks(t); ax.set_xticklabels(lab, fontsize=9); ax.set_ylim(0, 13.5); ax.set_xlim(20, 625); ax.set_xlabel("1章の行の数"); ax.set_ylabel("説明から図までの平均（ページ）"); ax.legend(frameon=False, fontsize=9.5, loc="upper left"); ax.set_title("平均の離れ", fontsize=12)
    ax = axes[1]; ax.bar(range(6), [x["times_go"] for x in rows], color=GREEN, width=.6, yerr=err(rows, "times_go"), ecolor=INK, error_kw={"elinewidth": 1})
    for i, x in enumerate(rows): ax.text(i, x["times_go"] + .6, show(x["times_go"]) + "倍", ha="center", fontsize=10)
    ax.set_xticks(range(6)); ax.set_xticklabels(lab); ax.set_ylim(0, 31); ax.set_xlabel("1章の行の数"); ax.set_ylabel("文を先に流すときの何倍か"); ax.set_title("先に流すときと比べた倍", fontsize=12)
    fig.suptitle("何ページ離れるかは、章の長さでほぼ決まる", y=1.0, fontsize=13); fig.tight_layout()
    save(fig, "a3163_by_chapter.png", SRC + "図20枚・1ページ40行・文章600行。600行は、文書の終わりにまとめる置き方。細い線は値の幅")

    # ---- 図2：ページの数と空き ----
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.5)); names = ["先に\n流す", "止める"] + ["章%d行" % c for c in t]; col = [BLUE, ORANGE] + [GREEN] * 6; z = [out["main"]["go"], out["main"]["stop"], *rows]
    for ax, k, yl, top, un in ((axes[0], "pages", "1本のページの数（平均）", 29, ""), (axes[1], "blank_pct", "ページの空き（%）", 8.5, "%")):
        ax.bar(range(8), [x[k] for x in z], color=col, width=.65, yerr=err(z, k), ecolor=INK, error_kw={"elinewidth": 1})
        for i, x in enumerate(z): ax.text(i, x[k] + top * .015, show(x[k]) + un if x[k] >= .1 else show(x[k], 2) + un, ha="center", fontsize=9.5)
        ax.set_xticks(range(8)); ax.set_xticklabels(names, fontsize=8.5); ax.set_ylim(0, top); ax.set_ylabel(yl)
    fig.legend(handles=[Patch(fc=BLUE, label="文を先に流す"), Patch(fc=ORANGE, label="図を入れるまで文を止める"), Patch(fc=GREEN, label="章の終わりにまとめる")], frameon=False, fontsize=9.5, ncol=3, loc="upper center", bbox_to_anchor=(.5, .97))
    fig.suptitle("章の終わりにまとめたときのページの数と空きは、止めるときに近い", y=1.03, fontsize=13); fig.tight_layout(rect=(0, 0, 1, .93))
    save(fig, "a3163_pages_and_blank.png", SRC + "図20枚・1ページ40行。空きは最後のページを除く。まとめた図が入らなければ、残りを空けてページを変える")

    # ---- 図3：置き方ごとの倍 ----
    fig, ax = plt.subplots(figsize=(9.4, 4.9)); q = rob[::-1]; y = np.arange(len(q))
    ax.barh(y, [x["times_go"] for x in q], color=GREEN, height=.62, xerr=err(q, "times_go"), ecolor=INK, error_kw={"elinewidth": 1}, label="章の終わりにまとめる（1章150行）")
    for i, x in zip(y, q): ax.text(x["times_go_hi"] + .15, i, "%s倍（%s÷%sページ）" % (show(x["times_go"]), show(x["lag_pages"], 2), show(x["go_lag_pages"], 2)), va="center", fontsize=9.5)
    ax.set_yticks(y); ax.set_yticklabels([x["setting"].replace("1区間に1枚ずつ・図30枚", "30枚を1区間に1枚ずつ") for x in q]); ax.set_xlim(0, 15.5); ax.set_xlabel("平均の離れが、文を先に流すときの何倍か"); ax.legend(frameon=False, fontsize=9.5, loc="lower right", bbox_to_anchor=(1, 1.0))
    ax.set_title("同じ1章150行でも、倍は図の高さで大きく変わる", fontsize=12.5, loc="left", y=1.06)
    save(fig, "a3163_settings.png", SRC + "カッコの中は、章の終わりにまとめるとき÷文を先に流すとき。細い線は値の幅")


if __name__ == "__main__":
    main()
