"""4132 親指と小指を黒い鍵に置かない決まりにすると、黒い鍵が2つの調・5つの調では、最少の置き直しは白い鍵だけの調の何倍ずつになるのか？（鍵盤の指使い）

共通の場（場の種4125）の4,000曲。同じ旋律を半音で0〜11個上げ、黒い鍵の音を親指か小指で弾く置き方を除いて最少を探す。
"""
import csv, json, math, time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from common import *

NO = 4132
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


UPS = (0, 7, 5, 2, 10, 9, 3, 4, 8, 1, 6, 11)            # 黒い鍵の少ない順
FOCUS = (2, 10, 1, 6, 11)


def keyed(m, up, thumb=True, little=True, width=WIDTH):
    """半音で up 個上げた調で、黒い鍵の音を親指（thumb）・小指（little）に当てない決まりの最少の置き直し"""
    t = black_table(up)
    def ok(x, s):
        return ~(t[x + 7] & ((thumb & (x == s)) | (little & (x == s + width - 1))))
    out = []
    for i in range(0, len(m), 4000):
        out.append(search(m[i:i + 4000], width, allowed=ok)[0])
    return np.concatenate(out)


def every(tune, up):
    """1曲の指の並びを全部並べ、半音の高さで黒い鍵を見分けて、決まりを守る並びの最少を返す（別の作り）"""
    n = len(tune); grid = np.indices((5,) * n).reshape(n, -1); at = np.asarray(tune)[:, None] - grid
    pitch = [12 * (x // 7) + (0, 2, 4, 5, 7, 9, 11)[x % 7] + up for x in map(int, tune)]
    good = np.ones(grid.shape[1], bool)
    for i, p in enumerate(pitch):
        if p % 12 in (1, 3, 6, 8, 10):
            good &= (grid[i] != 0) & (grid[i] != 4)
    return int((at[1:] != at[:-1]).sum(0)[good].min())


def trace(tune, up):
    """決まりを守る最少の手の場所の並びを1つ書き出す（up が None なら決まりなし）"""
    s = spots(); rows = []; c = None; t = black_table(up or 0)
    for x in tune:
        ok = (s <= x) & (x < s + WIDTH)
        if t[x + 7]:
            ok &= (x != s) & (x != s + WIDTH - 1)
        if c is None:
            c = np.where(ok, 0, 10**6); rows.append(np.arange(len(s)))
        else:
            k = int(c.argmin()); stay = c <= c[k] + 1
            rows.append(np.where(stay, np.arange(len(s)), k)); c = np.where(ok, np.where(stay, c, c[k] + 1), 10**6)
    k = int(c.argmin()); path = []
    for back in rows[::-1]:
        path.append(int(s[k])); k = int(back[k])
    return path[::-1]


def ratios(name, m, width=WIDTH, ups=FOCUS, **rule):
    s = fewest(m, width).sum(); d = {"name": name, "tunes": len(m), "no_rule_moves": r(s / len(m))}
    for u in ups:
        d["up%d_times" % u] = r(keyed(m, u, width=width, **rule).sum() / s)
    return d


def main():
    t0 = time.time(); M = field(); s = fewest(M); out = {"field_check": checked()}; A = {u: keyed(M, u) for u in range(12)}
    thumb = {u: keyed(M, u, little=False) for u in range(12)}; little = {u: keyed(M, u, thumb=False) for u in range(12)}
    rows = []
    for u in UPS:
        a = A[u]
        rows.append({"up": u, "black_in_octave": black_count(u), "black_notes_pct": r(black_table(u)[M + 7].mean() * 100), "moves": r(a.mean()), "more": r((a - s).mean()),
                     "more_half_width": r(half_width(a - s)), "times": r(a.sum() / s.sum()), "mean_of_times": r(np.mean(a / s)), "never_more_pct": r((a == s).mean() * 100),
                     "thumb_only_times": r(thumb[u].sum() / s.sum()), "little_only_times": r(little[u].sum() / s.sum())})
    out["keys"] = rows; out["white_key_equals_no_rule"] = int((A[0] == s).sum()); out["less_than_no_rule"] = int(sum((A[u] < s).sum() for u in range(12)))
    print("主", round(time.time() - t0, 1))
    e = [(every(x, u), y) for u in (2, 11) for x, y in zip(M[:200, :8], keyed(M[:200, :8], u))]
    out["all_written_out_8_notes"] = {"tunes": 200, "ups": [2, 11], "different": int(sum(a != b for a, b in e))}
    again = [ratios(n, m, ups=UPS) for n, m in redo()]; first = ratios("主な場", M)
    rob = [first] + [{k: a[k] for k in first} for a in again] + [ratios("4万曲", melody(np.random.default_rng([NO, 4]), 40000))]
    rob += [ratios(n, m) for n, m in walks()] + [ratios("手の幅%d鍵" % w, M, w) for w in (4, 6, 8)]
    rob += [ratios("親指だけ禁じる", M, little=False), ratios("小指だけ禁じる", M, thumb=False)]
    out["robust"] = rob; out["remade_range"] = {str(u): [f(a["up%d_times" % u] for a in again) for f in (min, max)] for u in UPS}
    wcsv(RES / "by_key.csv", rows); wcsv(RES / "robust.csv", rob)
    wcsv(DATA / "moves_by_tune.csv", [{"tune": i + 1, "no_rule": int(s[i]), **{"up%d" % u: int(A[u][i]) for u in FOCUS}} for i in range(len(M))])

    # 図1：調ごとの回数
    fig, ax = plt.subplots(figsize=(10, 4.6)); x = []; p = 0; last = 0
    for q in rows:
        p += 1 + .6 * (q["black_in_octave"] != last); last = q["black_in_octave"]; x.append(p)
    ax.bar(x, [q["moves"] for q in rows], color=[BLUE] + [BROWN] * 11, width=.75); ax.axhline(s.mean(), color=INK, lw=1, ls=":")
    for a, q in zip(x, rows):
        ax.text(a, q["moves"] + .25, "%.1f回\n%.2f倍" % (r(q["moves"], 1), r(q["times"], 2)), ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["上げない" if q["up"] == 0 else "＋%d" % q["up"] for q in rows], fontsize=9.5)
    for c in range(6):
        g = [a for a, q in zip(x, rows) if q["black_in_octave"] == c]; ax.text(np.mean(g), -2.4, "黒い鍵%d" % c if c else "白だけ", ha="center", fontsize=10)
    ax.set_xlabel("半音で上げた数と、7つの音のうちの黒い鍵の数", labelpad=22); ax.set_ylim(0, 18); ax.set_ylabel("最少の置き直し（回、4,000曲の平均）")
    ax.set_title("この場では黒い鍵が多い調ほど増え、数が同じでも回数の違う調がある")
    save(fig, "a4132_by_key.png", SRC, y=-.06)

    # 図2：1曲の例
    a = A[11]; k = int(np.argmin(np.abs(s - s.mean()) + np.abs(a - a.mean()))); P = [trace(M[k], None), trace(M[k], 11)]; b = black_table(11)[M[k] + 7]
    assert [(np.diff(q) != 0).sum() for q in P] == [s[k], a[k]] and not (b & ((M[k] == P[1]) | (M[k] == np.array(P[1]) + 4))).any()
    fig, ax = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True, sharey=True)
    draw(ax[0], M[k], P[0], BLUE, np.zeros(64, bool)); draw(ax[1], M[k], P[1], BROWN, b)
    ax[0].set_title("白い鍵だけの調：%d回" % s[k], fontsize=11.5); ax[1].set_title("半音で11上げた調（黒い鍵5つ。塗った点が黒い鍵の音）：%d回" % a[k], fontsize=11.5)
    low, high = min(map(min, P)), max(map(max, P)) + 4; ax[0].set_ylim(low - 1, high + 1)
    for q in ax:
        q.set_ylabel("音階の順の番号")
    ax[1].set_xlabel("音の順"); ax[1].set_xticks([1, 16, 32, 48, 64])
    fig.suptitle("同じ旋律を2つの調で（どちらの回数も4,000曲の平均に近い曲）", fontsize=12, y=.97)
    save(fig, "a4132_one_tune.png", SRC + "。帯は手の場所、縦の線は置き直し。下の段では、塗った点が帯のいちばん上と下の段に来ない")
    out["example"] = {"tune": k + 1, "white": int(s[k]), "up11": int(a[k])}

    # 図3：決まりを変える
    fig, ax = plt.subplots(figsize=(10, 4.6)); N = {t["name"]: t for t in rob}; w = list(WALKS)
    lab = ["主な場", "細かい", "大きい", "向きを\n続ける", "行き来\nする", "真ん中へ\n戻る", "幅4鍵", "幅6鍵", "幅8鍵", "親指だけ\n禁じる", "小指だけ\n禁じる"]
    key = ["主な場"] + w[1:] + ["手の幅4鍵", "手の幅6鍵", "手の幅8鍵", "親指だけ禁じる", "小指だけ禁じる"]
    for j, (us, mk, nm) in enumerate((((2, 10), "s", "黒い鍵2つの調（2つ）"), ((1, 6, 11), "o", "黒い鍵5つの調（3つ）"))):
        for i, n in enumerate(key):
            y = [N[n]["up%d_times" % u] for u in us]; c = BROWN if i == 0 else GRAY; d = i + (j - .5) * .3
            ax.plot([d, d], [min(y), max(y)], color=c, lw=2); ax.plot([d] * len(y), y, mk, color=c, mfc=c if j else "white", ms=6, label=nm if i == 0 else None)
    ax.axhline(1, color=INK, lw=1, ls=":"); ax.text(10.5, 1.01, "白い鍵だけの調", ha="right", fontsize=9)
    ax.set_xticks(range(len(lab))); ax.set_xticklabels(lab, fontsize=9.5); ax.set_ylim(.95, 1.9); ax.set_ylabel("白い鍵だけの調の何倍か")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right"); ax.set_title("歩き方・手の幅・禁じる指を変えた倍率")
    save(fig, "a4132_by_rule.png", SRC)
    (RES / "a4132_main.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("%.1f秒" % (time.time() - t0))


if __name__ == "__main__":
    main()
