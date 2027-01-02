"""4131 旋律を真ん中の高さで分けて両手で弾くと、置き直しの合計は、右手だけのときの何割になるのか？（鍵盤の指使い）

共通の場（場の種4125）の4,000曲。低い音を左手、同じ高さと高い音を右手に分け、手ごとの最少を足す。
"""
import csv, json, math, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import *

NO = 4131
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


def hand(m, on, width=WIDTH):
    """on が True の音だけを1つの手で弾くときの最少の置き直し（最初に置くのは数えない。弾かない間は動かない）"""
    lo = np.full(len(m), 99); hi = np.full(len(m), -99); used = np.zeros(len(m), dtype=bool); n = np.zeros(len(m), dtype=np.int64)
    for i in range(m.shape[1]):
        x, go = m[:, i], on[:, i]; a, b = np.minimum(lo, x), np.maximum(hi, x)
        cut = go & used & (b - a > width - 1); n += cut
        lo = np.where(go, np.where(cut, x, a), lo); hi = np.where(go, np.where(cut, x, b), hi); used |= go
    return n


def both(m, left, width=WIDTH):
    return hand(m, left, width) + hand(m, ~left, width)


def border(m, k):
    """高さの順で k 番目と k＋1 番目の平均（端数は切り捨て）。これより低い音を左へ分ける"""
    q = np.sort(m, axis=1); return ((q[:, k - 1] + q[:, k]) // 2)[:, None]


def best_border(m, width=WIDTH):
    """境を1〜21の21通りから曲ごとに選ぶときの最少"""
    return np.stack([both(m, m < c, width) for c in range(1, KEYS)]).min(0)


def any_hand(m):
    """1音ごとに好きな手で弾いてよいときの最少（2つの手の場所の組を全部並べる）"""
    s = spots(); c = np.zeros((len(m), len(s), len(s)), dtype=np.int16)
    for i in range(m.shape[1]):
        ok = (s <= m[:, i][:, None]) & (m[:, i][:, None] < s + WIDTH)
        a = np.where(ok[:, :, None], np.minimum(c, c.min(1, keepdims=True) + 1), 999)
        b = np.where(ok[:, None, :], np.minimum(c, c.min(2, keepdims=True) + 1), 999)
        c = np.minimum(a, b).astype(np.int16)
    return c.reshape(len(m), -1).min(1)


def one_by_one(tune):
    """1曲を2つの列に分け、列ごとに手の場所を全部並べて最少を探す（別の作り）"""
    q = sorted(int(x) for x in tune); mid = (q[31] + q[32]) // 2; total = 0
    for part in ([int(x) for x in tune if x < mid], [int(x) for x in tune if x >= mid]):
        cost = None
        for x in part:
            reach = range(x - WIDTH + 1, x + 1)
            if cost is None:
                cost = {p: 0 for p in reach}
            else:
                low = min(cost.values()); cost = {p: min(cost.get(p, 999), low + 1) for p in reach}
        total += min(cost.values()) if cost else 0
    return total


def stats(name, m, width=WIDTH, best=True):
    s = fewest(m, width); v = both(m, m < border(m, NOTES // 2), width)
    d = {"name": name, "tunes": len(m), "right_only": r(s.mean()), "two_hands": r(v.mean()), "two_hands_half_width": r(half_width(v)),
         "ratio_pct": r(v.sum() / s.sum() * 100), "mean_of_ratios_pct": r(np.mean(v / np.maximum(s, 1)) * 100),
         "half_or_less_pct": r((2 * v <= s).mean() * 100), "same_pct": r((v == s).mean() * 100), "more_pct": r((v > s).mean() * 100), "more_tunes": int((v > s).sum())}
    k = both(m, m < 11, width); d["keyboard_middle"], d["keyboard_middle_pct"] = r(k.mean()), r(k.sum() / s.sum() * 100)
    if best:
        b = best_border(m, width); d["best_border"], d["best_border_pct"], d["middle_is_best_pct"] = r(b.mean()), r(b.sum() / s.sum() * 100), r((v == b).mean() * 100)
    else:
        d["best_border"] = d["best_border_pct"] = d["middle_is_best_pct"] = ""
    return d


def main():
    t0 = time.time(); M = field(); s = fewest(M); mid = border(M, 32); left = M < mid; out = {"field_check": checked()}
    assert (mid[:, 0] == np.floor(np.median(M, axis=1))).all()
    out["main"] = stats("主な場", M); L, R = hand(M, left), hand(M, ~left)
    out["each_hand"] = {"left_moves": r(L.mean()), "right_moves": r(R.mean()), "left_notes_pct": r(left.mean() * 100),
                        "hand_changes": r((left[:, 1:] != left[:, :-1]).sum(1).mean()), "one_hand_only_tunes": int((left.all(1) | (~left).all(1)).sum())}
    rng = np.random.default_rng([NO, 1]); how = []
    def put(name, v, base=s):
        how.append({"name": name, "tunes": len(v), "moves": r(v.mean()), "right_only": r(base.mean()), "ratio_pct": r(v.sum() / base.sum() * 100), "more_pct": r((v > base).mean() * 100)})
    put("右手だけ", s); put("真ん中の高さで分ける", L + R); put("真ん中と同じ高さの音を左手に入れる", both(M, M <= mid))
    put("鍵盤の真ん中で分ける", both(M, M < 11)); put("曲ごとにいちばん良い高さで分ける", best_border(M))
    for k, n in ((26, "低い方の約4割を左手に"), (19, "低い方の約3割を左手に"), (13, "低い方の約2割を左手に")):
        g = M < border(M, k); put(n, both(M, g)); how[-1]["name"] += "（左手の音は%s%%）" % r(g.mean() * 100, 1)
    a, b = border(M, 21), border(M, 43); put("高さで3つに分けて3つの手で弾く", hand(M, M < a) + hand(M, (M >= a) & (M < b)) + hand(M, M >= b))
    put("1音ごとにでたらめに左右へ分ける", both(M, rng.random(M.shape) < .5))
    put("左右交互に弾く", both(M, np.broadcast_to(np.arange(NOTES) % 2 == 0, M.shape)))
    five = M[:500]; put("1音ごとに好きな手で弾く（始めの500曲）", any_hand(five), s[:500]); put("真ん中の高さで分ける（同じ500曲）", (L + R)[:500], s[:500])
    out["ways_to_split"] = how
    x = [one_by_one(t) for t in M[:500]]; out["written_out_one_by_one"] = {"tunes": 500, "sum_here": int((L + R)[:500].sum()), "sum_other": sum(x), "different": int((np.array(x) != (L + R)[:500]).sum())}
    rows = [out["main"]] + [stats(n, m) for n, m in redo()] + [stats("4万曲", melody(np.random.default_rng([NO, 4]), 40000), best=False)]
    rows += [stats(n, m) for n, m in walks()] + [stats("向きを9割続ける", melody(np.random.default_rng([NO, 2]), keep=.9))]
    rows += [stats("手の幅%d鍵" % w, M, w) for w in (4, 6, 8)]; out["robust"] = rows
    wcsv(RES / "robust.csv", rows); wcsv(RES / "ways_to_split.csv", how)
    wcsv(DATA / "moves_by_tune.csv", [{"tune": i + 1, "right_only": int(a), "left_hand": int(b), "right_hand": int(c), "border": int(d)} for i, (a, b, c, d) in enumerate(zip(s, L, R, mid[:, 0]))])

    # 図1：分け方ごとの回数
    fig, ax = plt.subplots(figsize=(9, 4.5)); H = {h["name"]: h["moves"] for h in how}
    bars = [("右手だけ", H["右手だけ"], BLUE), ("真ん中の高さで\n分ける", 0, None), ("曲ごとに良い\n高さで分ける", H["曲ごとにいちばん良い高さで分ける"], LIGHT),
            ("1音ごとに\nでたらめに分ける", H["1音ごとにでたらめに左右へ分ける"], ORANGE), ("左右交互に\n弾く", H["左右交互に弾く"], GRAY)]
    for i, (n, y, c) in enumerate(bars):
        if c is None:
            p, q = out["each_hand"]["right_moves"], out["each_hand"]["left_moves"]; y = H["真ん中の高さで分ける"]
            ax.bar(i, p, color=BLUE, width=.6); ax.bar(i, q, bottom=p, color=PURPLE, width=.6)
            ax.text(i, p / 2, "右手 %.1f" % r(p, 1), ha="center", va="center", color="white", fontsize=10); ax.text(i, p + q / 2, "左手 %.1f" % r(q, 1), ha="center", va="center", color="white", fontsize=10)
        else:
            ax.bar(i, y, color=c, width=.6)
        ax.text(i, y + .2, "%.1f回" % r(y, 1), ha="center", fontsize=10.5)
    ax.axhline(H["右手だけ"], color=INK, lw=1, ls=":"); ax.set_xticks(range(5)); ax.set_xticklabels([b[0] for b in bars], fontsize=10)
    ax.set_ylim(0, 16); ax.set_ylabel("置き直しの合計（回、4,000曲の平均）"); ax.set_title("この場では、高さで分けると約3分の2、でたらめに分けると右手だけより多い")
    save(fig, "a4131_by_split.png", SRC)

    # 図2：1曲の例
    v = L + R; k = int(np.argmin(np.abs(s - s.mean()) + np.abs(v - v.mean()) + np.abs(L - L.mean()) / 100))
    def spot(x, on):
        """続けて弾ける所ごとの、手の場所（置ける所の真ん中）と、始まりと終わりの音の番号"""
        i = np.flatnonzero(on); new = places(x[i][None])[0]; g = np.cumsum(new) - 1
        for j in range(g[-1] + 1):
            p = i[g == j]; yield p[0] + 1, p[-1] + 1, (x[p].max() - 4 + x[p].min()) // 2
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, sharey=True)
    for a, sets, n in ((ax[0], [(np.ones(64, bool), BLUE)], "右手だけ：%d回" % s[k]), (ax[1], [(~left[k], BLUE), (left[k], PURPLE)], "両手：右手%d回＋左手%d回＝%d回" % (R[k], L[k], v[k]))):
        for on, c in sets:
            for j, (b, e, p) in enumerate(spot(M[k], on)):
                a.add_patch(Rectangle((b - .5, p - .5), e - b + 1, 5, color=c, alpha=.3, lw=0))
                if j:
                    a.plot([b - .5] * 2, [p - .5, p + 4.5], color=c, lw=2)
        a.plot(np.arange(1, 65), M[k], "o", color=INK, ms=4); a.set_ylabel("鍵の番号"); a.set_title(n, fontsize=11.5)
    ax[1].axhline(mid[k, 0] - .5, color=INK, lw=1, ls=":"); ax[1].text(64.9, mid[k, 0] - .5, "境", va="center", fontsize=10)
    ax[0].set_xlim(0, 65); ax[0].set_ylim(M[k].min() - 4, M[k].max() + 4); ax[1].set_xlabel("音の順"); ax[1].set_xticks([1, 16, 32, 48, 64])
    fig.suptitle("同じ64音の曲（右手だけの回数も両手の合計も、4,000曲の平均に近い曲）", fontsize=12, y=.97)
    save(fig, "a4131_one_tune.png", SRC + "。帯は手の場所（青は右手、紫は左手。その手が弾き始めてから弾き終わるまで）、帯の左の太い線は置き直し")
    out["example"] = {"tune": k + 1, "right_only": int(s[k]), "left": int(L[k]), "right": int(R[k]), "border": int(mid[k, 0])}

    # 図3：歩き方と手の幅
    fig, ax = plt.subplots(figsize=(9, 4.4)); N = {t["name"]: t["ratio_pct"] for t in rows}
    lab = ["主な場", "細かい", "大きい", "7割\n続ける", "9割\n続ける", "行き来\nする", "真ん中へ\n戻る", "幅4鍵", "幅6鍵", "幅8鍵"]
    w = list(WALKS); y = [N[n] for n in ["主な場", w[1], w[2], w[3], "向きを9割続ける", w[4], w[5], "手の幅4鍵", "手の幅6鍵", "手の幅8鍵"]]
    ax.bar(range(10), y, color=[BLUE] + [GRAY] * 9, width=.65)
    for i, t in enumerate(y):
        ax.text(i, t + 1.5, "%.0f" % r(t, 0), ha="center", fontsize=10)
    ax.axhline(100, color=INK, lw=1, ls=":"); ax.text(9.45, 101, "右手だけ", ha="right", fontsize=9); ax.axhline(50, color=INK, lw=.8, ls=":"); ax.text(9.45, 51, "半分", ha="right", fontsize=9, zorder=5)
    ax.set_xticks(range(10)); ax.set_xticklabels(lab, fontsize=9.5); ax.set_ylim(0, 112); ax.set_ylabel("右手だけのときの何%か")
    ax.set_title("真ん中の高さで分けた両手の合計は、歩き方と手の幅で動く")
    save(fig, "a4131_by_walk_width.png", SRC)
    (RES / "a4131_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("%.1f秒" % (time.time() - t0))


if __name__ == "__main__":
    main()
