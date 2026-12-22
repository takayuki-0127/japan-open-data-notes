"""3038 書きぶりの違う手本40,000字と、同じ書きぶりの手本1,000字とで、補った字の当たる割合はどちらが何ポイント高いか（欠け文字の補い）

書きぶりの違いの大きさ（0＝同じ、1＝続きやすさがまったく別）を9通り動かし、小0.2・中0.4・大0.6 を並べる。
書きぶりの違う続き方は200組それぞれ別に引く（種の並び[3038, 20]、その手本は[3038, 12]）。
"""
import json
import numpy as np
import matplotlib.pyplot as plt
from common import (make_field, make_texts, other_links, blank_runs, count_book, make_table, book_table, hit, rate_band, diff_band, rounded, round_half_up,
                    field_check, save, FIELD_EXPECTED, FIELD_SEED, BOOK_LEN, LINK_SD, RATE50, DATA, RES, BLUE, GREEN, INK)

NO = 3038
SRC = "出典：作成者が置いた架空のデータ（記事3038）。"
REMAKE = (303301, 303302, 303303)      # 場を作り直すときの、続き方の種
GAPS = (0, .1, .2, .3, .4, .5, .6, .8, 1)
THREE = ((.2, "小"), (.4, "中"), (.6, "大"))


def pct(b):
    """割合か差の［値, 幅の下, 幅の上］を100倍する（%・ポイント）"""
    return [100 * float(x) for x in b]


def num(v, nd=2):
    """図の数字（四捨五入）"""
    return f"{round_half_up(v, nd):.{nd}f}"


def write_csv(path, rows):
    ks = list(rows[0])
    with open(path, "w", encoding="utf-8") as h:
        h.write(",".join(ks) + "\n")
        for r in rows:
            h.write(",".join(f"{r[k]:.6f}" if isinstance(r[k], float) else str(r[k]) for k in ks) + "\n")


def flat(name, m):
    """［値, 下, 上］を csv の3列に広げる"""
    return {name: m[0], name + "_lo": m[1], name + "_hi": m[2]}


def check_field():
    """共通の場の確かめの値（場の種3033）と照らす"""
    raw = field_check(); got = rounded(raw)
    return {"expected": FIELD_EXPECTED, "got": got, "got_raw": raw, "all_equal": got == FIELD_EXPECTED}


def low_high(v):
    """作り直した場の値の、いちばん小さい値と大きい値"""
    return [min(v), max(v)]


def remade(j, sets=100):
    """場を作り直す：続き方の種 j、手本と資料の種は j×10＋記事の番号の下から決めた数"""
    return make_field(seed=j * 10 + NO - 3032, sets=sets, link_seed=j)


def compare(f, gap, seed, same, link_seed=FIELD_SEED, sd=LINK_SD, more=False):
    """違いの大きさ gap の手本40,000字で補い、同じ書きぶりの1,000字（same＝組ごとの当たりと欠けの数）と比べる"""
    n = len(f["doc"]); m = blank_runs(n)
    c = count_book(make_texts(other_links(gap, n, seed, link_seed, sd), n, BOOK_LEN, seed, 12)); h = hit(f["doc"], m, make_table(*c))
    e = 100 * (h[0] / h[1] - same[0] / same[1])
    r = {"gap": gap, "other": pct(rate_band(*h)), "diff": pct(diff_band(*h, *same)), "sets_other_higher_pct": float(100 * (e > 0).mean()), "sets_equal_pct": float(100 * (e == 0).mean()),
         "set_diff_min_max": [float(e.min()), float(e.max())], "letter_share_gap": float(100 * np.abs(c[0] / BOOK_LEN - RATE50).mean())}
    if more:
        d = count_book(f["book"][:, :1000]); b = hit(f["doc"], m, make_table(c[0] + d[0], c[1] + d[1]))
        r["added"] = pct(rate_band(*b)); r["added_minus_other"] = pct(diff_band(*b, *h)); r["added_minus_same"] = pct(diff_band(*b, *same))
        r["vs_same"] = {}
        for L in (500, 1000, 2000, 5000, 40000):
            s = hit(f["doc"], m, book_table(f["book"], L)); r["vs_same"][str(L)] = {"same": pct(rate_band(*s)), "diff": pct(diff_band(*h, *s))}
    return r, e


def main():
    out = {"field_check": check_field()}
    f = make_field(seed=NO); n = len(f["doc"]); same = hit(f["doc"], blank_runs(n), book_table(f["book"], 1000))
    out["blanks"] = int(same[1].sum()); out["same_1000"] = pct(rate_band(*same)); out["by_gap"] = []; E = {}
    for g in GAPS:
        r, E[g] = compare(f, g, NO, same, more=g in (.2, .4, .6)); out["by_gap"].append(r); print(g, flush=True)
    out["strength"] = []
    for sd in (1.5, 3.5):
        q = make_field(seed=NO, sets=100, sd=sd); s = hit(q["doc"], blank_runs(100), book_table(q["book"], 1000))
        out["strength"].append({"sd": sd, "same_1000": pct(rate_band(*s)), "by_gap": [compare(q, g, NO, s, sd=sd)[0] for g, _ in THREE]}); print("sd", sd, flush=True)
    out["remake"] = []
    for j in REMAKE:
        q = remade(j); s = hit(q["doc"], blank_runs(100), book_table(q["book"], 1000))
        out["remake"].append({"link_seed": j, "same_1000": pct(rate_band(*s)), "by_gap": [compare(q, g, j * 10 + NO - 3032, s, link_seed=j)[0] for g, _ in THREE]}); print("remake", j, flush=True)
    out["remake_range"] = {"same_1000": low_high([r["same_1000"][0] for r in out["remake"]]), "diff": {str(g): low_high([r["by_gap"][i]["diff"][0] for r in out["remake"]]) for i, (g, _) in enumerate(THREE)}}
    (RES / "a3038_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    row = lambda r: {"gap": r["gap"], **flat("other", r["other"]), **flat("diff", r["diff"]), "sets_other_higher_pct": r["sets_other_higher_pct"], "letter_share_gap": r["letter_share_gap"]}
    write_csv(RES / "by_gap.csv", [row(r) for r in out["by_gap"]])
    write_csv(RES / "other_fields.csv", [{"field": k, **row(x)} for k, r in [(f"strength{r['sd']}", r) for r in out["strength"]] + [(f"remake{r['link_seed']}", r) for r in out["remake"]] for x in r["by_gap"]])
    write_csv(DATA / "by_set.csv", [{"set": i + 1, **{f"diff_gap{g}": float(E[g][i]) for g, _ in THREE}} for i in range(n)])

    # ---- 図1：小・中・大 ----
    R = {r["gap"]: r for r in out["by_gap"]}; fig, ax = plt.subplots(figsize=(8, 4.6)); s = out["same_1000"]
    for i, (g, nm) in enumerate(THREE):
        o = R[g]["other"]; d = R[g]["diff"][0]
        ax.bar(i - .2, s[0], width=.36, color=BLUE, label="同じ書きぶりの手本1,000字" if i == 0 else None); ax.bar(i + .2, o[0], width=.36, color=GREEN, label="書きぶりの違う手本40,000字" if i == 0 else None)
        for x, m in ((i - .2, s), (i + .2, o)):
            ax.plot([x, x], m[1:], color=INK, lw=1.4); ax.text(x, m[2] + 1, num(m[0]) + "%", ha="center", fontsize=9.5)
        ax.text(i, 72, f"違う手本が{num(abs(d))}ポイント{'高い' if d > 0 else '低い'}", ha="center", fontsize=10)
    ax.set_xticks(range(3)); ax.set_xticklabels([f"違いが{nm}（{g}）" for g, nm in THREE]); ax.set_ylim(0, 90); ax.set_yticks(range(0, 81, 20)); ax.set_ylabel("当たる割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper center", ncol=2); ax.set_title("どちらの手本が当たるかは、書きぶりの違いの大きさで入れかわる")
    save(fig, "a3038_small_mid_large.png", SRC + "細い縦線は95%の幅。0.2・0.4・0.6 は作成者が置いた目盛り")

    # ---- 図2：入れかわる所 ----
    fig, ax = plt.subplots(figsize=(8, 4.6)); x = [r["gap"] for r in out["by_gap"]]
    ax.plot(x, [r["other"][0] for r in out["by_gap"]], color=GREEN, marker="o", label="書きぶりの違う手本40,000字")
    ax.axhline(s[0], color=BLUE, lw=1.8, label="同じ書きぶりの手本1,000字")
    for r in out["by_gap"]:
        ax.text(r["gap"] + (-.012 if r["gap"] == .4 else .012), r["other"][0] + (-5 if r["gap"] == .4 else 2), num(r["other"][0], 1), fontsize=9, ha="right" if r["gap"] == .4 else "left", bbox={"fc": "white", "ec": "none", "pad": .8})
    ax.axvspan(.3, .4, facecolor="none", edgecolor=INK, hatch="..", lw=0, alpha=.35, label="この間で入れかわる")
    ax.set_xlim(-.03, 1.07); ax.set_ylim(0, 85); ax.set_xticks(np.arange(0, 1.01, .1)); ax.set_xlabel("書きぶりの違いの大きさ（0＝同じ、1＝続きやすさがまったく別）"); ax.set_ylabel("当たる割合（%）")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("違いが大きいほど、長い手本でも当たらなくなる")
    save(fig, "a3038_where_it_flips.png", SRC + "横軸は作成者が置いた目盛り。つながりの強さ2.5の場で、強さを変えると入れかわる所も動く")

    # ---- 図3：組ごとの差 ----
    fig, ax = plt.subplots(3, 1, figsize=(8, 6), sharex=True); lo = min(E[g].min() for g, _ in THREE); hi = max(E[g].max() for g, _ in THREE); bins = np.arange(np.floor(lo) - .5, np.ceil(hi) + 1.5, 1)
    for a, (g, nm) in zip(ax, THREE):
        a.hist(E[g], bins=bins, color=GREEN, label="組の数"); a.axvline(0, color=INK, ls=":", lw=1.4, label="差がない"); a.set_ylabel("組の数")
        a.set_title(f"違いが{nm}（{g}）：違う手本の方が高い組は{num(R[g]['sets_other_higher_pct'], 1)}%", fontsize=11, loc="left")
    ax[0].legend(frameon=False, fontsize=9.5, loc="upper left"); ax[2].set_xlabel("書きぶりの違う手本40,000字 − 同じ書きぶりの手本1,000字（ポイント、1組500か所）")
    fig.tight_layout(); save(fig, "a3038_by_set.png", SRC + "200組、それぞれ別の書きぶり")
    print("all_equal", out["field_check"]["all_equal"])


if __name__ == "__main__":
    main()
