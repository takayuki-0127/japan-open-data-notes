"""3481 5種類の決まり文句が文章にまざるとき、先に100本を読んで2本以上に出た続きを除くと、偶然の組は何割減り、使い回しの組は何%落ちるのか？（似た文章探し）

共通の場の文章に、16字の決まり文句5種類を文章の20・10・5・2・1%へ上書きで入れてから、使い回し50組を写す。
線は12字。番号0〜99の文章を先に読み、12字の切れ端のうち2本以上に出たものを一覧にして、1,000本の全部でその切れ端を使わずに比べる。
読む本数・「3本以上」・線16字・30字の文句・作り直し5通りも数える。
"""
import json, time
import numpy as np
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from common import (make_habit, one_set, write_texts, pieces, same_places, pair_no, mean_band, field_check, rounded, round_half_up, save,
                    FIELD_SEED, FIELD_EXPECTED, SETS, CHANGE, RES, DATA, BLUE, ORANGE, PURPLE, GRAY, INK)

NO = 3481
SRC = "出典：作成者が置いた架空の文章（記事3481。乱数の種 3477、決まり文句は 3481）"
REMAKE = [347701, 347702, 347703, 347704, 347705]
RATES = (.2, .1, .05, .02, .01)     # 決まり文句5種類が入る文章の割合
READS = (20, 50, 100, 200, 500, 1000)


def r4(z):
    if isinstance(z, dict):
        return {str(k): r4(v) for k, v in z.items()}
    if isinstance(z, (list, tuple, np.ndarray)):
        return [r4(v) for v in z]
    if isinstance(z, (float, np.floating)):
        return round_half_up(z, 4) + 0.0
    return int(z) if isinstance(z, (np.integer, np.bool_)) else z


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(rows[0]) + "\n")
        for x in rows:
            f.write(",".join(str(r4(v)) for v in x.values()) + "\n")


def boot(f, *cols, times=2000):
    """集まりを選び直した幅（2,000回、種1。2.5%点〜97.5%点）"""
    cols = [np.asarray(c, float) for c in cols]; g = np.random.default_rng(1); n = len(cols[0]); v = []
    for _ in range(times):
        w = g.integers(0, n, n); v.append(f(*[c[w] for c in cols]))
    return float(f(*cols)), float(np.quantile(v, .025)), float(np.quantile(v, .975))


def cut(x, y):
    return 100 * (1 - y.mean() / x.mean())


def stamper(rep, habit, seed, size=16, rates=RATES):
    """決まり文句を同じ続き方で5種類作り、文章の rates の割合へ、でたらめな位置に上書きで入れる"""
    def put(T):
        g = np.random.default_rng([NO, seed, rep]); W = write_texts(g, habit, len(rates), size)
        for w, q in zip(W, rates):
            who = np.flatnonzero(g.random(len(T)) < q); at = g.integers(0, T.shape[1] - size + 1, len(T))
            for i in who:
                T[i, at[i]:at[i] + size] = w
    return put


def go(sd, reads, sets, line=12, size=16, times=2, habit=None):
    """集まりごとに：一覧なしの偶然の組・見つかった使い回し、読む本数ごとの同じ2つと一覧の切れ端の種類、
    落ちた使い回しのうち2本とも読んだ中にある組、2本とも読んだ中にある使い回しの組"""
    h = habit or make_habit(sd); o = []
    for r in range(sets):
        s = one_set(r, sd, h, before=stamper(r, h, sd, size), change=CHANGE); T = s["texts"]; n = len(T)
        c = pieces(T, line); t = pair_no(s["src"], s["dst"]); v = []; base = None
        for m in (0,) + reads:
            keep = None; listed = 0
            if m:
                w = c.shape[1]; cc = np.unique(c[:m].ravel() * m + np.repeat(np.arange(m), w)) // m
                u, q = np.unique(cc, return_counts=True); bad = u[q >= times]; listed = bad.size; keep = ~np.isin(c, bad)
            a, b, _, _ = same_places(T, line, keep); p = np.unique(a * n + b); found = np.isin(t, p); hit = found.sum()
            if m == 0:
                base = found; v += [p.size - hit, hit]
            else:
                both = (s["src"] < m) & (s["dst"] < m); lost = base & ~found
                v += [p.size - hit, hit, listed, (lost & both).sum(), both.sum()]
        o.append(v)
    return np.array(o, float)


def col(a, i, j):
    """読む本数 i 番目（0から）の j 列目（0 残る偶然の組、1 見つかった使い回し、2 一覧の種類、3 落ちて2本とも読んだ組、4 2本とも読んだ組）"""
    return a[:, 2 + 5 * i + j]


def summary(a, i=0):
    return {"chance_before": mean_band(a[:, 0]), "chance_after": mean_band(col(a, i, 0)), "chance_cut_pct": boot(cut, a[:, 0], col(a, i, 0)),
            "made_before": mean_band(a[:, 1]), "made_after": mean_band(col(a, i, 1)), "made_lost_pct": boot(cut, a[:, 1], col(a, i, 1)),
            "listed_pieces": float(col(a, i, 2).mean()), "lost_both_read": float(col(a, i, 3).mean()),
            "lost_all": float((a[:, 1] - col(a, i, 1)).mean()), "both_read": float(col(a, i, 4).mean())}


def main():
    t0 = time.time(); out = {"field_check": None}
    got = rounded(field_check()); out["field_check"] = {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}
    h = make_habit(FIELD_SEED)
    a = go(FIELD_SEED, (100,), SETS, habit=h); m = summary(a)
    m["both_read_expected"] = 50 * 100 * 99 / (1000 * 999)
    out["main"] = m
    with open(DATA / "per_set.csv", "w", encoding="utf-8") as f:
        f.write("set,chance_before,chance_after,made_before,made_after,listed_pieces,both_read\n")
        for r, v in enumerate(a):
            f.write("%d,%d,%d,%d,%d,%d,%d\n" % (r, v[0], v[2], v[1], v[3], v[4], v[6]))
    b = go(FIELD_SEED, READS, 60, habit=h); rows = []
    for i, k in enumerate(READS):
        x = summary(b, i); x["reads"] = k; rows.append(x)
    out["by_reads"] = rows
    write_csv(DATA / "by_reads.csv", [{"reads": x["reads"], "chance_before": x["chance_before"][0], "chance_after": x["chance_after"][0],
                                       "chance_cut_pct": x["chance_cut_pct"][0], "chance_cut_low": x["chance_cut_pct"][1], "chance_cut_high": x["chance_cut_pct"][2],
                                       "made_before": x["made_before"][0], "made_after": x["made_after"][0], "made_lost_pct": x["made_lost_pct"][0],
                                       "made_lost_low": x["made_lost_pct"][1], "made_lost_high": x["made_lost_pct"][2], "lost_all": x["lost_all"],
                                       "lost_both_read": x["lost_both_read"], "both_read": x["both_read"], "listed_pieces": x["listed_pieces"]} for x in rows])
    cases = []
    for name, kw in (("3本以上に出た続きを除く", {"times": 3}), ("線16字", {"line": 16}), ("決まり文句30字", {"size": 30})):
        c = summary(go(FIELD_SEED, (100,), 60, habit=h, **kw)); c["name"] = name; cases.append(c)
    out["cases"] = cases
    write_csv(RES / "cases.csv", [{"name": c["name"], "chance_before": c["chance_before"][0], "chance_after": c["chance_after"][0],
                                   "chance_cut_pct": c["chance_cut_pct"][0], "chance_cut_low": c["chance_cut_pct"][1], "chance_cut_high": c["chance_cut_pct"][2],
                                   "made_before": c["made_before"][0], "made_after": c["made_after"][0], "made_lost_pct": c["made_lost_pct"][0],
                                   "made_lost_low": c["made_lost_pct"][1], "made_lost_high": c["made_lost_pct"][2]} for c in cases])
    rem = []
    for sd in REMAKE:
        x = summary(go(sd, (100,), 100)); x["seed"] = sd; rem.append(x)
    out["remake"] = {"each": rem, "chance_cut_pct": [min(x["chance_cut_pct"][0] for x in rem), max(x["chance_cut_pct"][0] for x in rem)],
                     "made_lost_pct": [min(x["made_lost_pct"][0] for x in rem), max(x["made_lost_pct"][0] for x in rem)],
                     "chance_before": [min(x["chance_before"][0] for x in rem), max(x["chance_before"][0] for x in rem)]}
    write_csv(RES / "remake.csv", [{"seed": x["seed"], "chance_before": x["chance_before"][0], "chance_after": x["chance_after"][0], "chance_cut_pct": x["chance_cut_pct"][0],
                                    "made_before": x["made_before"][0], "made_after": x["made_after"][0], "made_lost_pct": x["made_lost_pct"][0]} for x in rem])
    with open(RES / "a3481_main.json", "w", encoding="utf-8") as f:
        json.dump(r4(out), f, ensure_ascii=False, indent=1)
    figures()
    print("sec", round(time.time() - t0, 1))


def fmt(x, nd=2):
    """四捨五入して、3桁ごとの区切りを付け、末尾の0を除く"""
    s = "{:,.{}f}".format(round_half_up(x, nd), nd)
    return s.rstrip("0").rstrip(".") if "." in s else s


def figures():
    """図は results の json（丸めた値）から描く（図だけを描き直しても同じ図になるように）"""
    with open(RES / "a3481_main.json", encoding="utf-8") as f:
        out = json.load(f)
    m = out["main"]
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.2))
    v = [m["chance_before"][0], m["chance_after"][0]]
    ax[0].bar([0, 1], v, color=ORANGE, width=.55)
    for x, y in enumerate(v):
        ax[0].text(x, y, "%s組" % fmt(y), ha="center", va="bottom", fontsize=10, color=INK)
    ax[0].set_xticks([0, 1], ["一覧なし", "100本の一覧を除く"]); ax[0].set_ylabel("偶然の組（集まり1つの平均）"); ax[0].set_ylim(0, max(v) * 1.15)
    ax[0].set_title("偶然の組（線12字）")
    v = [m["made_before"][0], m["made_after"][0]]
    ax[1].bar([0, 1], v, color=BLUE, width=.55); ax[1].bar([0, 1], [50 - y for y in v], bottom=v, color="white", edgecolor=BLUE, width=.55)
    for x, y in enumerate(v):
        ax[1].text(x, y / 2, "%s組" % fmt(y), ha="center", va="center", fontsize=10, color="white")
    ax[1].set_xticks([0, 1], ["一覧なし", "100本の一覧を除く"]); ax[1].set_ylabel("使い回し50組のうち"); ax[1].set_ylim(0, 55)
    ax[1].legend(handles=[Patch(color=BLUE, label="見つかった"), Patch(facecolor="white", edgecolor=BLUE, label="見逃した")], loc="upper right", fontsize=9, frameon=False, ncol=2)
    ax[1].set_title("使い回しの組（線12字）")
    fig.suptitle("100本の一覧で、偶然の組は大きく減り、使い回しは少し落ちる（主な場）", fontsize=13)
    fig.tight_layout(); save(fig, "a3481_before_after.png", "作成者が置いた架空の文章（記事3481、乱数の種 3477。決まり文句は 3481）。集まり200個の平均")

    rows = out["by_reads"]; k = [x["reads"] for x in rows]; xs = np.arange(len(k))
    fig, ax = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    for a, key, col_, ttl in ((ax[0], "chance_cut_pct", ORANGE, "偶然の組の減り"), (ax[1], "made_lost_pct", BLUE, "使い回しの組の落ち")):
        y = [x[key][0] for x in rows]; lo = [x[key][0] - x[key][1] for x in rows]; hi = [x[key][2] - x[key][0] for x in rows]
        a.errorbar(xs, y, yerr=[lo, hi], color=col_, marker="o", capsize=3)
        for i, z in enumerate(y):
            up = col_ == BLUE                                   # 線と重ならない側に置く
            a.text(i - .1 if up else i + .1, z + 2 if up else z - 3, "%s%%" % fmt(z, 1), ha="right" if up else "left", va="bottom" if up else "top", fontsize=8.5, color=INK)
        a.set_xticks(xs, ["%s本" % fmt(z) for z in k]); a.set_xlim(-.6, len(k) - .3); a.set_title(ttl); a.set_ylim(0, 112); a.set_xlabel("先に読む本数")
    ax[0].set_ylabel("一覧なしからの割合（%）")
    fig.suptitle("多く読むほど、使い回しまで一緒に落ちる（主な場、集まり60個）", fontsize=13)
    fig.tight_layout(); save(fig, "a3481_by_reads.png", "作成者が置いた架空の文章（記事3481、乱数の種 3477。決まり文句は 3481）。幅は集まりを選び直した2.5%点〜97.5%点")

    fig, ax = plt.subplots(1, 2, figsize=(10.4, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
    ax[0].bar(xs, [x["listed_pieces"] for x in rows], color=PURPLE, width=.6)
    for i, x in enumerate(rows):
        ax[0].text(i, x["listed_pieces"] + 20, fmt(x["listed_pieces"], 1), ha="center", va="bottom", fontsize=8, color=INK)
    ax[0].set_xticks(xs, ["%s本" % fmt(z) for z in k], fontsize=9); ax[0].set_xlabel("先に読む本数"); ax[0].set_ylabel("一覧に載った12字の切れ端（種類）")
    ax[0].set_title("一覧の大きさ", fontsize=12); ax[0].set_ylim(0, 2050)
    both = [x["lost_both_read"] for x in rows]; other = [x["lost_all"] - x["lost_both_read"] for x in rows]
    ax[1].bar(xs, both, color=BLUE, width=.6, label="2本とも読んだ中にある組")
    ax[1].bar(xs, other, bottom=both, color="white", edgecolor=BLUE, hatch="//", width=.6, label="それ以外の組")
    for i, (p, q) in enumerate(zip(both, other)):
        ax[1].text(i, p + q + .6, fmt(p + q), ha="center", va="bottom", fontsize=8.5, color=INK)
    ax[1].set_xticks(xs, ["%s本" % fmt(z) for z in k], fontsize=9); ax[1].set_xlabel("先に読む本数"); ax[1].set_ylabel("落ちた使い回し（50組のうち）")
    ax[1].set_ylim(0, 55); ax[1].legend(fontsize=9, frameon=False, loc="upper left"); ax[1].set_title("落ちた使い回しの内わけ", fontsize=12)
    fig.suptitle("落ちる使い回しは、ほぼ2本とも読んだ中にある組（主な場、集まり60個）", fontsize=13)
    fig.tight_layout(); save(fig, "a3481_lost_pairs.png", "作成者が置いた架空の文章（記事3481、乱数の種 3477。決まり文句は 3481）。集まり60個の平均")


if __name__ == "__main__":
    figures() if "--figures" in sys.argv else main()
