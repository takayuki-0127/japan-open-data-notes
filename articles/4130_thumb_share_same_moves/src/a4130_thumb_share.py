"""4130 置き直しが最少のままでも、親指の受け持つ音の割合は、手の場所の選び方で何%から何%まで動くのか？（鍵盤の指使い）

共通の場（場の種4125）の4,000曲。最少の置き方の中から、ある指の音がいちばん少ない物と多い物を1曲ずつ探す。
"""
import csv, json, math, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import *

NO = 4130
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


FINGERS = ("親指", "人差し指", "中指", "薬指", "小指")


def one(f):
    """f 番目の指（0が親指）で弾く音を1と数える"""
    return lambda x, s: (x == s + f) * 1


def ends(x, s):
    """親指か小指で弾く音を1と数える"""
    return ((x == s) | (x == s + WIDTH - 1)) * 1


def span(m, count):
    """最少の置き方の中での、count の合計のいちばん少ない数と多い数（曲ごと）"""
    return search(m, extra=count)[1], -search(m, extra=lambda x, s: -count(x, s))[1]


def share(m, count):
    lo, hi = span(m, count)
    return lo.mean() / m.shape[1] * 100, hi.mean() / m.shape[1] * 100


def inside(m, pick, rng=None):
    """続けて弾ける所まで弾く置き方で、置ける所のどこへ置くかを決めたときの、5本の指の割合（%）"""
    g = np.cumsum(places(m).ravel()) - 1; x = m.ravel(); n = g[-1] + 1
    hi = np.full(n, -99); lo = np.full(n, 99); np.maximum.at(hi, g, x); np.minimum.at(lo, g, x)
    a, b = hi - WIDTH + 1, lo
    p = rng.integers(a, b + 1) if rng is not None else {"middle": (a + b) // 2, "low": a, "high": b}[pick]
    return np.bincount(x - p[g], minlength=WIDTH) / len(x) * 100


def by_middle(m):
    """手の外の音が来るたびに中指で取り直す人の、5本の指の割合（%）"""
    p = m[:, 0] - 2; c = np.zeros(WIDTH)
    for i in range(m.shape[1]):
        x = m[:, i]; p = np.where((p > x) | (x >= p + WIDTH), x - 2, p); c += np.bincount(x - p, minlength=WIDTH)
    return c / c.sum() * 100


def loosened(m, sign, extra_moves, cap=24):
    """置き直しを最少より extra_moves 回まで多くしてよいときの、親指の音の数（sign が1ならいちばん少ない数、−1なら多い数）"""
    s = spots()[None]; c = None; big = 999
    for i in range(m.shape[1]):
        x = m[:, i][:, None]; ok = (s <= x) & (x < s + WIDTH); a = (x == s) * sign
        if c is None:
            c = np.full((len(m), s.shape[1], cap), big, dtype=np.int32); c[:, :, 0] = np.where(ok, a, big)
        else:
            j = np.full_like(c, big); j[:, :, 1:] = c.min(1, keepdims=True)[:, :, :-1]
            c = np.where(ok[:, :, None], np.minimum(c, j) + a[:, :, None], big).astype(np.int32)
    b = np.minimum.accumulate(c.min(1), axis=1); base = fewest(m)
    assert base.max() + max(extra_moves) < cap
    return [sign * b[np.arange(len(m)), base + e] for e in extra_moves]


def every(tune):
    """1曲の指の並びを全部並べ、最少の置き直しの中での親指の音のいちばん少ない数・多い数を返す（別の作り）"""
    n = len(tune); grid = np.indices((WIDTH,) * n).reshape(n, -1); at = np.asarray(tune)[:, None] - grid
    move = (at[1:] != at[:-1]).sum(0); k = (grid == 0).sum(0)[move == move.min()]
    return int(k.min()), int(k.max())


def trace(tune, sign):
    """最少の置き方の中で、親指の音がいちばん少ない（sign が1）・多い（−1）手の場所の並びを1つ書き出す"""
    s = spots(); rows = []; c = None
    for x in tune:
        ok = (s <= x) & (x < s + WIDTH); a = (x == s) * sign
        if c is None:
            c = np.where(ok, a, 10**7); rows.append(np.arange(len(s)))
        else:
            k = int(c.argmin()); stay = c <= c[k] + 1000
            rows.append(np.where(stay, np.arange(len(s)), k)); c = np.where(ok, np.where(stay, c, c[k] + 1000) + a, 10**7)
    k = int(c.argmin()); path = []
    for back in rows[::-1]:
        path.append(int(s[k])); k = int(back[k])
    return path[::-1]


def table(name, m, parts=range(WIDTH)):
    d = {"name": name, "tunes": len(m)}
    for f in parts:
        a, b = share(m, one(f)); d["%s_least_pct" % FINGERS[f]], d["%s_most_pct" % FINGERS[f]] = r(a), r(b)
    return d


def main():
    t0 = time.time(); M = field(); out = {"field_check": checked()}
    lo, hi = span(M, one(0)); w = (hi - lo) / NOTES * 100; q = np.quantile(w, [.1, .9], method="inverted_cdf")
    out["fingers"] = {n: dict(zip(("least_pct", "least_half_width", "most_pct", "most_half_width"),
                                  [r(g(x / NOTES * 100)) for x in span(M, one(f)) for g in (np.mean, half_width)])) for f, n in enumerate(FINGERS)}
    out["thumb_width_in_one_tune"] = {"mean_pt": r(w.mean()), "q10_pt": r(q[0]), "q90_pt": r(q[1]), "min_pt": r(w.min()), "max_pt": r(w.max()),
                                      "no_thumb_tunes": int((lo == 0).sum()), "no_thumb_pct": r((lo == 0).mean() * 100)}
    a, b = share(M, ends); out["thumb_or_little"] = {"least_pct": r(a), "most_pct": r(b)}
    how = [("置ける所の真ん中に置く", inside(M, "middle")), ("いちばん低い側に置く", inside(M, "low")), ("いちばん高い側に置く", inside(M, "high")),
           ("置ける所からでたらめに選ぶ", inside(M, "", np.random.default_rng([NO, 1]))), ("中指で取り直す人（最少ではない）", by_middle(M))]
    how = [{"name": n, **{f: r(y) for f, y in zip(FINGERS, v)}} for n, v in how]; out["ways_to_place"] = how
    few = np.array([every(x) for x in M[:200, :8]]); s8 = span(M[:200, :8], one(0))
    out["all_written_out_8_notes"] = {"tunes": 200, "different": int(((few[:, 0] != s8[0]) | (few[:, 1] != s8[1])).sum())}
    print("主", round(time.time() - t0, 1))
    rows = [table("主な場", M)] + [table(n, m) for n, m in redo()]
    B = melody(np.random.default_rng([NO, 4]), 40000)
    parts = [table("", B[i:i + 4000], (0, 2, 4)) for i in range(0, 40000, 4000)]
    big = {k: r(np.mean([p[k] for p in parts])) for k in list(parts[0])[2:]}      # 4万曲は親指・中指・小指だけ
    rows.append({"name": "4万曲", "tunes": 40000, **{k: big.get(k, "") for k in list(rows[0])[2:]}})
    rows += [table(n, m) for n, m in walks()]; out["robust"] = rows
    print("作り直し", round(time.time() - t0, 1))
    more = (0, 1, 2, 4); x, y = loosened(M, 1, more), loosened(M, -1, more)
    assert (x[0] == lo).all() and (y[0] == hi).all()
    loose = [{"more_moves": e, "least_pct": r(c.mean() / NOTES * 100), "most_pct": r(d.mean() / NOTES * 100)} for e, c, d in zip(more, x, y)]
    out["more_moves_allowed"] = loose
    wcsv(RES / "robust.csv", rows); wcsv(RES / "ways_to_place.csv", how); wcsv(RES / "more_moves_allowed.csv", loose)
    wcsv(DATA / "thumb_by_tune.csv", [{"tune": i + 1, "fewest_moves": int(c), "thumb_notes_least": int(a), "thumb_notes_most": int(b)} for i, (a, b, c) in enumerate(zip(lo, hi, fewest(M)))])

    # 図1：5本の指の幅
    fig, ax = plt.subplots(figsize=(8, 4.5)); F = out["fingers"]
    for i, n in enumerate(FINGERS):
        a, b = F[n]["least_pct"], F[n]["most_pct"]
        ax.bar(i, b - a, bottom=a, color=BLUE, width=.5, label="最少の置き方の中の、いちばん少ない〜多い" if i == 0 else None)
        ax.text(i, a - .7, "%.1f" % r(a, 1), ha="center", va="top", fontsize=10); ax.text(i, b + .5, "%.1f" % r(b, 1), ha="center", fontsize=10)
        ax.plot(i, how[0][n], "o", color=INK, ms=7, label="続けて弾ける所まで弾き、置ける所の真ん中に置く" if i == 0 else None)
    ax.axhline(20, color=INK, lw=1, ls=":", label="5本で同じに分けた20%")
    ax.set_xticks(range(5)); ax.set_xticklabels(FINGERS); ax.set_ylim(0, 50); ax.set_ylabel("受け持つ音の割合（%、4,000曲の平均）")
    ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.set_title("置き直しが最少のまま、指の受け持ちが動く幅（指ごとに別々に探した）")
    save(fig, "a4130_finger_ranges.png", SRC)

    # 図2：1曲の例
    k = int(np.argmin(np.abs(lo - lo.mean()) + np.abs(hi - hi.mean()) + np.abs(fewest(M) - fewest(M).mean())))
    P = [trace(M[k], 1), trace(M[k], -1)]
    for p, e in zip(P, (lo[k], hi[k])):
        assert (M[k] == p).sum() == e and (np.diff(p) != 0).sum() == fewest(M)[k] and all(0 <= c - d < WIDTH for c, d in zip(M[k], p))
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, sharey=True)
    for a, p, n in zip(ax, P, ("いちばん少ない", "いちばん多い")):
        t = M[k] == p; draw(a, M[k], p, BLUE, t); a.set_ylabel("鍵の番号")
        a.set_title("親指の音が%s置き方：64音のうち%d音" % (n, t.sum()), fontsize=11.5)
    low, high = min(map(min, P)), max(map(max, P)) + 4
    ax[0].set_ylim(low - 1, high + 1); ax[1].set_xlabel("音の順"); ax[1].set_xticks([1, 16, 32, 48, 64])
    fig.suptitle("同じ曲、どちらも置き直しは%d回（親指の音の数と置き直しが4,000曲の平均に近い曲）" % fewest(M)[k], fontsize=12, y=.97)
    save(fig, "a4130_one_tune.png", SRC + "。塗った点は親指の音、白い点はほかの指の音、帯は手の場所、縦の線は置き直し")
    out["example"] = {"tune": k + 1, "moves": int(fewest(M)[k]), "thumb_least": int(lo[k]), "thumb_most": int(hi[k])}

    # 図3：歩き方と、置き直しを多くしてよいとき
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3), gridspec_kw={"width_ratios": [1.5, 1], "wspace": .12}, sharey=True)
    short = ["主な場", "細かい", "大きい", "向きを\n続ける", "行き来\nする", "真ん中へ\n戻る"]
    sets = [(short, [(t["親指_least_pct"], t["親指_most_pct"]) for t in [rows[0]] + rows[-5:]], "歩き方を変える（置き直しは最少のまま）"),
            (["最少", "＋1回\nまで", "＋2回\nまで", "＋4回\nまで"], [(t["least_pct"], t["most_pct"]) for t in loose], "主な場で、置き直しを多くしてよい")]
    for a, (lab, val, tt) in zip(ax, sets):
        for i, (c, d) in enumerate(val):
            a.bar(i, d - c, bottom=c, color=BLUE if i == 0 else GRAY, width=.55)
            a.text(i, c + .6, "%.1f" % r(c, 1), ha="center", color="white" if i == 0 else INK, fontsize=9); a.text(i, d + .5, "%.1f" % r(d, 1), ha="center", fontsize=9)
        a.set_xticks(range(len(lab))); a.set_xticklabels(lab, fontsize=9.5); a.set_title(tt, fontsize=11.5); a.set_ylim(0, 48)
    ax[0].set_ylabel("親指の受け持つ音の割合（%）")
    save(fig, "a4130_thumb_by_rule.png", SRC)
    (RES / "a4130_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("%.1f秒" % (time.time() - t0))


if __name__ == "__main__":
    main()
