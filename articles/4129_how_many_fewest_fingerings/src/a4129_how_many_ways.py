"""4129 16音の旋律で、置き直しが最少になる手の場所の決め方は真ん中の値で何通りあり、1通りに決まる旋律は何%なのか？（鍵盤の指使い）

共通の場（場の種4125）の4,000曲。場の曲の始めの16音で、手の場所の並びを1音でも違えば別と数える。
"""
import csv, json, math, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import *

NO = 4129
SRC = "出典：作成者が置いた架空のデータ（記事%d、場の乱数の種4125）" % NO


def r(x, nd=4):
    """四捨五入（半分は上へ）"""
    return round_half_up(x, nd)


def wcsv(path, rows):
    """1行目に列の名前を書き、書いたあと読み直して列の数を確かめる"""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n"); w.writeheader(); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert len({len(x) for x in csv.reader(f)}) == 1


def redo(notes=NOTES):
    """作り直し5通りの旋律（種 [記事番号×100＋1〜5, 1]）"""
    for i in range(1, 6):
        yield "作り直し%d" % i, melody(np.random.default_rng([NO * 100 + i, 1]), TUNES, notes)


def walks(notes=NOTES):
    """歩き方を変えた旋律（種 [記事番号, 2]）"""
    for n, k in WALKS.items():
        if k:
            yield n, melody(np.random.default_rng([NO, 2]), TUNES, notes, **k)


def checked():
    got = rounded(field_check())
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


def draw(ax, tune, place, color, filled=None, width=WIDTH):
    """旋律（点）と手の場所（5鍵ぶんの帯）。場所が変わる所に縦の線を引く。filled は塗りつぶす音"""
    t = len(tune); a = 0
    for i in range(1, t + 1):
        if i == t or place[i] != place[a]:
            ax.add_patch(Rectangle((a + .5, place[a] - .5), i - a, width, color=color, alpha=.3, lw=0))
            if i < t:
                ax.axvline(i + .5, color=color, lw=1)
            a = i
    x = np.arange(1, t + 1); f = np.ones(t, bool) if filled is None else np.asarray(filled)
    ax.plot(x[~f], tune[~f], "o", mfc="white", mec=INK, ms=4.5, mew=1)
    ax.plot(x[f], tune[f], "o", color=INK, ms=4.5)
    ax.set_xlim(.3, t + .7)


def cuts(tunes, width=WIDTH):
    """置き直す所（何音目か）の選び方が何通りあるか。最少の数の続きに切る切り方を数える"""
    m = np.asarray(tunes); n, t = m.shape
    least = np.full((n, t + 1), FAR); many = np.zeros((n, t + 1)); least[:, 0] = 0; many[:, 0] = 1
    for e in range(1, t + 1):
        lo, hi = m[:, e - 1].copy(), m[:, e - 1].copy()
        for a in range(e - 1, -1, -1):
            lo, hi = np.minimum(lo, m[:, a]), np.maximum(hi, m[:, a]); ok = hi - lo < width
            new = np.where(ok, least[:, a] + 1, FAR)
            many[:, e] = np.where(new < least[:, e], many[:, a], many[:, e] + np.where(ok & (new == least[:, e]), many[:, a], 0))
            least[:, e] = np.minimum(least[:, e], new)
    return least[:, t].astype(np.int64) - 1, many[:, t]


def stats(name, m, **k):
    v = ways(m, **k); one = (v == 1).mean()
    q = np.quantile(v, [.1, .9], method="inverted_cdf")
    return {"name": name, "tunes": len(m), "notes": m.shape[1], "median_ways": r(np.median(v), 1), "q10_ways": int(q[0]), "q90_ways": int(q[1]),
            "one_way_tunes": int((v == 1).sum()), "one_way_pct": r(one * 100), "one_way_half_width": r(196 * math.sqrt(one * (1 - one) / len(v))),
            "two_to_nine_pct": r(((v > 1) & (v < 10)).mean() * 100), "over_100_pct": r((v >= 100).mean() * 100),
            "mean_ways": r(v.mean()), "max_ways": int(v.max())}


def every(tune, width=WIDTH):
    """1曲の指の並びを全部（5の音の数乗通り）並べ、最少の回数と、その通り数を返す（別の作り）"""
    n = len(tune); grid = np.indices((width,) * n).reshape(n, -1)
    at = np.asarray(tune)[:, None] - grid
    move = (at[1:] != at[:-1]).sum(0)
    return int(move.min()), int((move == move.min()).sum())


def listing(tune, width=WIDTH):
    """最少になる手の場所の並びを全部書き出す（1音ずつのばす）"""
    best = int(fewest(tune[None])[0]); rows = [((int(tune[0]) - f,), 0) for f in range(width)]
    for i in range(1, len(tune)):
        rows = [(p + (int(tune[i]) - f,), c + (int(tune[i]) - f != p[-1])) for p, c in rows for f in range(width)]
        rest = int(fewest(tune[None, i:])[0])
        rows = [(p, c) for p, c in rows if c + rest <= best]
    return sorted(p for p, c in rows if c == best)


def main():
    t0 = time.time(); M = field(); m = M[:, :16]; v = ways(m); s = fewest(m)
    out = {"field_check": checked(), "main": stats("主な場", m)}
    least, place = cuts(m)
    out["where_to_move"] = {"same_fewest": int((least == s).sum()), "median": r(np.median(place), 1), "one_way_pct": r((place == 1).mean() * 100),
                            "one_way_tunes": int((place == 1).sum()), "q90": int(np.quantile(place, .9, method="inverted_cdf"))}
    zero = s == 0; span = m.max(1) - m.min(1)
    out["no_move_formula"] = {"tunes": int(zero.sum()), "equal_5_minus_span": int((v[zero] == 5 - span[zero]).sum())}
    by = [{"moves": int(c), "tunes": int((s == c).sum()), "median_ways": r(np.median(v[s == c]), 1), "one_way_tunes": int((v[s == c] == 1).sum()),
           "one_way_pct": r((v[s == c] == 1).mean() * 100), "median_where": r(np.median(place[s == c]), 1)} for c in range(6) if (s == c).any()]
    by.append({"moves": "6以上", "tunes": int((s > 5).sum()), "median_ways": "", "one_way_tunes": int((v[s > 5] == 1).sum()), "one_way_pct": "", "median_where": ""})
    out["by_moves"] = by
    same = [every(x) for x in M[:200, :8]]
    out["all_written_out_8_notes"] = {"tunes": 200, "different": int(((fewest(M[:200, :8]) != [a for a, _ in same]) | (ways(M[:200, :8]) != [b for _, b in same])).sum())}
    rows = [out["main"]] + [stats(n, q) for n, q in redo(16)]
    rows.append(stats("4万曲", melody(np.random.default_rng([NO, 3]), 40000, 16)))
    rows.append(stats("手を22鍵の中だけに置く", m, inside=True))
    rows += [stats(n, q) for n, q in walks(16)]
    rows += [stats("手の幅%d鍵" % w, m, width=w) for w in (4, 6, 8)]
    length = [stats("%d音" % t, M[:, :t]) for t in (8, 12, 16, 24, 32, 64)]
    out["robust"], out["by_length"] = rows, length
    wcsv(RES / "robust.csv", rows); wcsv(RES / "by_length.csv", length); wcsv(RES / "by_moves.csv", by)
    wcsv(DATA / "ways_by_tune.csv", [{"tune": i + 1, "fewest_moves": int(a), "ways": int(b), "ways_where": int(c)} for i, (a, b, c) in enumerate(zip(s, v, place))])

    # 図1：通り数の分布
    fig, ax = plt.subplots(figsize=(8, 4.3))
    edge = np.array([1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 20000])
    h = np.array([((v >= a) & (v < b)).mean() * 100 for a, b in zip(edge[:-1], edge[1:])])
    name = ["1", "2", "3〜4", "5〜9", "10〜19", "20〜49", "50〜99", "100〜\n199", "200〜\n499", "500〜\n999", "1千〜\n1,999", "2千〜\n4,999", "5千\n以上"]
    ax.bar(range(len(h)), h, color=BLUE, width=.85)
    for i, y in enumerate(h):
        ax.text(i, y + .3, "%.1f" % r(r(y), 1), ha="center", fontsize=8.5)
    ax.annotate("真ん中の値 25通り", (5, h[5] + 1.4), (7.3, h[5] + 2), fontsize=10, va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=.8))
    ax.set_xticks(range(len(h))); ax.set_xticklabels(name, fontsize=8.5); ax.set_ylim(0, h.max() + 4)
    ax.set_xlabel("置き直しが最少になる、手の場所の決め方（通り。右ほど広い幅でまとめた）"); ax.set_ylabel("曲の割合（%）")
    ax.set_title("16音の曲で、最少の決め方が1通りなのは約6%（4,000曲）")
    save(fig, "a4129_distribution.png", SRC, y=-.04)
    out["histogram_pct"] = {a.replace("\n", ""): r(b, 2) for a, b in zip(name, h)}

    # 図2：置き直しの回数ごと・音の数ごと
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    for a, x, y, lab in ((ax[0], [b["moves"] for b in by[:6]], [b["median_ways"] for b in by[:6]], "その曲の最少の置き直し（回）"),
                         (ax[1], [b["notes"] for b in length], [b["median_ways"] for b in length], "音の数")):
        a.plot(x, y, "o-", color=BLUE); a.set_yscale("log"); a.set_xlabel(lab); a.set_xticks(x)
        for p, q in zip(x, y):
            a.annotate("%s" % format(int(q), ",") if q < 1e4 else "約11万2千", (p, q), (-6, 7), textcoords="offset points", ha="right", fontsize=9)
        a.margins(x=.16); a.set_ylim(.6, max(y) * 6)
    ax[0].set_ylabel("決め方の真ん中の値（通り、10倍ごとの目盛り）")
    ax[0].set_title("16音。置き直しが多い曲ほど増える", fontsize=11.5); ax[1].set_title("音の数を増やすと急に増える", fontsize=11.5)
    save(fig, "a4129_by_moves_length.png", SRC)

    # 図3：1曲の中の違う決め方
    k = int(np.flatnonzero((v == 25) & (s == 2))[0]); L = listing(m[k]); assert len(L) == 25
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.7), sharey=True)
    pick = [0, 12, 24]
    for a, j in zip(ax, pick):
        draw(a, m[k], L[j], BLUE); a.set_title("25通りの%d番目" % (j + 1), fontsize=11); a.set_xlabel("音の順"); a.set_xticks([1, 4, 8, 12, 16])
    lo, hi = min(min(L[j]) for j in pick), max(max(L[j]) for j in pick) + 4
    ax[0].set_ylim(lo - 1, hi + 1); ax[0].set_yticks(range(lo, hi + 1, 2)); ax[0].set_ylabel("鍵の番号")
    fig.suptitle("同じ16音、どれも置き直しは2回（決め方が真ん中の25通りで、置き直し2回の最初の曲）", fontsize=12, y=1.03)
    save(fig, "a4129_three_of_25.png", SRC + "。点は音、帯は5鍵ぶんの手の場所、縦の線は置き直し")
    out["example"] = {"tune": k + 1, "notes": [int(x) for x in m[k]], "shown": {str(j + 1): list(L[j]) for j in pick}}
    (RES / "a4129_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("%.1f秒" % (time.time() - t0))


if __name__ == "__main__":
    main()
