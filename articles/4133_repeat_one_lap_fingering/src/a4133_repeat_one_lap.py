"""4133 16音を4回くり返す曲で、1回分だけを見て決めた最少の指を4回使うと、全体の最少より何回増えるか"""
import csv, itertools, json, math
from common import *

NO, LAP, LAPS = 4133, 16, 4
SRC = "作成者が置いた架空の旋律（乱数の種 4125、4,000曲の始めの16音）"
R4 = lambda x: round_half_up(x, 4)
M = field()
m16 = M[:, :LAP]


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def one_lap(m, pick="middle", rng=None, w=WIDTH):
    """1回分だけを見て決めた指：続けて弾ける所まで弾き、置ける所の真ん中・低い側・高い側・でたらめ に置く。
    返り値：1回分の置き直し、終わりの場所と始めの場所が違うか"""
    lo, hi = m[:, 0].copy(), m[:, 0].copy()
    n = np.zeros(len(m), dtype=np.int64)
    start, done = n.copy(), np.zeros(len(m), dtype=bool)

    def put(lo, hi):
        a, b = hi - w + 1, lo
        return rng.integers(a, b + 1) if rng is not None else {"middle": (a + b) // 2, "low": a, "high": b}[pick]
    for i in range(1, m.shape[1]):
        x = m[:, i]
        a, b = np.minimum(lo, x), np.maximum(hi, x)
        cut = b - a > w - 1
        now = cut & ~done
        if now.any():
            start = np.where(now, put(lo, hi), start)
        done |= cut
        n += cut
        lo, hi = np.where(cut, x, a), np.where(cut, x, b)
    end = put(lo, hi)
    return n, end != np.where(done, start, end)


def joined(m, w=WIDTH):
    """1回分は最少のまま、終わりの場所と始めの場所がそろう物があれば選ぶ。
    返り値：1回分の置き直し、それでも戻る所で置き直しが要るか（0か1）"""
    s = spots(w); best = np.full(len(m), 10**9)
    for f in range(w):
        st = m[:, 0] - f
        c = np.where(s[None] == st[:, None], 0, 10**8)
        for i in range(1, m.shape[1]):
            x = m[:, i][:, None]
            ok = (s <= x) & (x < s + w)
            c = np.where(ok, np.minimum(c, c.min(1, keepdims=True) + 100), 10**8)
        best = np.minimum(best, (c + (s[None] != st[:, None])).min(1))
    return best // 100, best % 100


def measure(m, laps=LAPS, w=WIDTH, pick="middle", rng=None):
    """全体の最少、1回分だけを見た指、始めと終わりをそろえた指 の置き直しと、増えた曲"""
    a = fewest(np.tile(m, (1, laps)), w)
    k, back = one_lap(m, pick, rng, w)
    b = laps * k + (laps - 1) * back
    d = b - a
    assert d.min() >= 0
    k2, b2 = joined(m, w)
    d2 = laps * k2 + (laps - 1) * b2 - a
    up = (d > 0).mean()
    o = {"tunes": len(m), "fewest_all": R4(a.mean()), "one_lap_used": R4(b.mean()), "more": R4(d.mean()), "more_half_width": R4(half_width(d)),
         "tunes_more_pct": R4(up * 100), "tunes_more_half_width": R4(196 * math.sqrt(up * (1 - up) / len(d))),
         "more_values": sorted(int(x) for x in set(d[d > 0].tolist())), "return_pct": R4(back.mean() * 100),
         "joined_mean": R4((d2 + a).mean()), "joined_tunes_more": int((d2 > 0).sum()), "joined_return_pct": R4(b2.mean() * 100)}
    return o, d, k


# ---- 別の作り（1曲ずつ、指を書き出して並べる） ----
def least(m, w=WIDTH):
    c = None
    for x in m:
        here = range(x - w + 1, x + 1)
        c = {p: 0 for p in here} if c is None else {p: min(v + (p != q) for q, v in c.items()) for p in here}
    return min(c.values())


def write_one(m, w=WIDTH):
    """1回分の手の場所を、音の数だけ書き出す"""
    out, seg = [], []
    for x in list(m) + [None]:
        if x is None or (seg and max(seg + [x]) - min(seg + [x]) > w - 1):
            out += [math.floor((max(seg) - w + 1 + min(seg)) / 2)] * len(seg)
            seg = []
        seg.append(x)
    return out


def best_join(m, w=WIDTH):
    """1回分の置き直しを先に、戻る所の置き直しを後に少なくする手の場所の列（図の例に使う）"""
    best = None
    for first in range(m[0] - w + 1, m[0] + 1):
        c = {first: (0, (first,))}
        for x in m[1:]:
            c = {p: min((v + (p != q), path + (p,)) for q, (v, path) in c.items()) for p in range(x - w + 1, x + 1)}
        for p, (v, path) in c.items():
            new = (v, p != first, path)
            best = min(best, new) if best else new
    return best


def changes(p):
    return sum(a != b for a, b in zip(p, p[1:]))


def naive_check():
    t = [[int(x) for x in r] for r in m16[:300]]
    d = [changes(write_one(x) * LAPS) - least(x * LAPS) for x in t]
    _, e, _ = measure(m16[:300])
    small = {}
    for w in (2, 3):                                  # 5鍵の小さな盤。2〜6音の曲の全部
        n = up = 0
        for k in range(2, 7):
            g = np.array(list(itertools.product(range(5), repeat=k)))
            k2, b2 = joined(g, w)
            n += len(g)
            up += int((LAPS * k2 + (LAPS - 1) * b2 > fewest(np.tile(g, (1, LAPS)), w)).sum())
        small["width%d" % w] = {"tunes": n, "joined_more": up}
    return {"tunes": 300, "other_way_more": sum(d), "other_way_tunes_more": sum(x > 0 for x in d), "main_more": int(e.sum()),
            "main_tunes_more": int((e > 0).sum()), "same_each_tune": bool((np.array(d) == e).all()), "all_small_tunes": small}


got = rounded(field_check())
res = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
main, D, K = measure(m16)
res["main"] = main
rows = [["主な場", main]]
redo = []
for i in range(1, 6):
    o = measure(melody(np.random.default_rng([NO * 100 + i, 1]), TUNES, LAP))[0]
    redo.append(o); rows.append(["作り直し%d" % i, o])
res["remake"] = {k: [min(o[k] for o in redo), max(o[k] for o in redo)] for k in ("fewest_all", "one_lap_used", "more", "tunes_more_pct", "return_pct")}
res["big_40000"] = measure(melody(np.random.default_rng([NO, 3]), 40000, LAP))[0]
rows.append(["4万曲", res["big_40000"]])
for n, a in (("置ける所の低い側", dict(pick="low")), ("置ける所の高い側", dict(pick="high")), ("置ける所のでたらめな所", dict(rng=np.random.default_rng([NO, 1])))):
    rows.append([n, measure(m16, **a)[0]])
for n, k in list(WALKS.items())[1:]:
    rows.append([n, measure(melody(np.random.default_rng([NO, 2]), TUNES, LAP, **k))[0]])
for t in (8, 12, 24, 32):
    rows.append(["%d音の節" % t, measure(M[:, :t])[0]])
for w in (4, 6, 8, 10):
    rows.append(["手の幅%d鍵" % w, measure(m16, w=w)[0]])
for l in (2, 3, 8, 16):
    rows.append(["%d回くり返す" % l, measure(m16, laps=l)[0]])
head = ["setting", "tunes", "fewest_all", "one_lap_used", "more", "more_half_width", "tunes_more_pct", "tunes_more_half_width", "return_pct",
        "joined_mean", "joined_tunes_more", "joined_return_pct"]
write(RES / "by_setting.csv", head, [[n] + [o[h] for h in head[1:]] for n, o in rows])
T = dict((n, o) for n, o in rows)
res["every_setting_more_values"] = {n: o["more_values"] for n, o in rows}
res["joined_more_any_setting"] = max(o["joined_tunes_more"] for o in T.values())

gap = np.abs(m16[:, 0] - m16[:, -1])
by = []
for name, c in [("%d鍵" % g, gap == g) for g in range(5)] + [("5鍵以上", gap >= 5), ("0〜2鍵", gap <= 2), ("3〜4鍵", (gap > 2) & (gap < 5))]:
    by.append(["始めと終わりの音の離れ", name, int(c.sum()), int((D[c] > 0).sum()), R4((D[c] > 0).mean() * 100)])
for k in range(0, 8):
    c = K == k
    if c.any():
        by.append(["1回分の最少の置き直し", "%d回" % k, int(c.sum()), int((D[c] > 0).sum()), R4((D[c] > 0).mean() * 100)])
write(RES / "which_tunes.csv", ["grouped_by", "group", "tunes", "tunes_more", "tunes_more_pct"], by)
res["which_tunes"] = {"%s %s" % (a, b): {"tunes": n, "tunes_more_pct": p} for a, b, n, _, p in by}
res["naive_check"] = naive_check()

# ---- 図1：増える曲の例 ----
ex = int(np.flatnonzero((D > 0) & (K == 2))[0])
t = [int(x) for x in m16[ex]]
one, join = write_one(t), list(best_join(t)[2])
res["example"] = {"tune": ex + 1, "keys": t, "one_lap_places": one, "joined_places": join, "one_lap_total": changes(one * LAPS),
                  "joined_total": changes(join * LAPS), "fewest_all": least(t * LAPS)}
assert changes(join * LAPS) == least(t * LAPS)
write(DATA / "example_tune.csv", ["note", "key", "place_one_lap", "place_joined"], [[i + 1, a, b, c] for i, (a, b, c) in enumerate(zip(t, one, join))])
fig, axes = plt.subplots(2, 1, figsize=(9, 6.6), sharex=True, sharey=True)
for ax, p, col, name in ((axes[0], one, ORANGE, "1回分だけを見て決めた指：4回で%d回置き直す" % changes(one * LAPS)),
                         (axes[1], join, LIGHT, "1回分は最少のまま、終わりと始めの場所をそろえた指：4回で%d回" % changes(join * LAPS))):
    q, x = p * 2, t * 2
    for i, a in enumerate(q):
        ax.fill_between([i + .5, i + 1.5], a - .5, a + WIDTH - .5, color=col, alpha=.45 if col == ORANGE else .75, lw=0)
        if i and q[i - 1] != a:
            ax.axvline(i + .5, color=INK, lw=1.3)
    ax.axvline(LAP + .5, color=GRAY, lw=1.4, ls="--")
    ax.plot(range(1, 33), x, "o", color=INK, ms=4.5)
    ax.set_title(name, loc="left"); ax.set_ylabel("鍵の番号（大きいほど高い）", fontsize=10)
    ax.yaxis.get_major_locator().set_params(integer=True)
low, top = axes[0].get_ylim()
axes[0].set_ylim(low, top + 1.8)
for ax in axes:
    ax.text(LAP / 2 + .5, top + 1.6, "1回目", ha="center", va="top", fontsize=9.5)
    ax.text(LAP * 1.5 + .5, top + 1.6, "2回目", ha="center", va="top", fontsize=9.5)
axes[1].set_xlabel("音の順（16音を2回分。点は旋律、帯は手の届く5鍵、黒い縦線は置き直し、灰色の点線は始めへ戻る所）", fontsize=10)
axes[1].set_xticks([1, 8, 16, 17, 24, 32], ["1", "8", "16", "1", "8", "16"]); axes[1].set_xlim(.3, 32.7)
fig.tight_layout()
save(fig, "a4133_example.png", SRC + "。1回分の最少が2回で、置き直しが増える曲のうち、始めの1曲を描いた")

# ---- 図2：始めと終わりの音の離れごと ----
fig, ax = plt.subplots(figsize=(8, 4.5))
b6 = by[:6]
ax.bar(range(6), [r[4] for r in b6], color=ORANGE, width=.62)
for i, r in enumerate(b6):
    ax.text(i, r[4] + 1, "%.1f%%\n（%s曲）" % (round_half_up(r[4], 1), format(r[2], ",")), ha="center", va="bottom", fontsize=9.5)
ax.set_xticks(range(6), [r[1] for r in b6]); ax.set_ylim(0, max(r[4] for r in b6) * 1.22)
ax.set_xlabel("1回分の、始めの音と終わりの音の離れ"); ax.set_ylabel("置き直しが増える曲（%）")
ax.set_title("増えるのは、始めと終わりの音が4鍵以内の曲だけ（手の幅5鍵）", loc="left")
save(fig, "a4133_by_gap.png", SRC, y=-.04)

# ---- 図3：置き方を変えた増える曲の割合 ----
names = ["主な場"] + list(WALKS)[1:] + ["8音の節", "12音の節", "24音の節", "32音の節", "手の幅4鍵", "手の幅6鍵", "手の幅8鍵", "手の幅10鍵"]
fig, ax = plt.subplots(figsize=(8.4, 5.6))
v = [T[n]["tunes_more_pct"] for n in names]
ax.barh(range(len(names)), v, color=[ORANGE] + [GRAY] * (len(names) - 1), height=.66)
for i, x in enumerate(v):
    ax.text(x + .3, i, "%.1f%%" % round_half_up(x, 1), va="center", fontsize=9.5)
ax.set_yticks(range(len(names)), names, fontsize=10); ax.invert_yaxis(); ax.set_xlim(0, max(v) * 1.15)
ax.set_xlabel("1回分だけを見た指を4回使うと、全体の最少より増える曲（%）")
ax.set_title("増える曲の割合は、置き方で約3%から約25%まで動く", loc="left")
save(fig, "a4133_by_setting.png", "作成者が置いた架空の旋律（乱数の種 4125 と 4133、4,000曲ずつ）。主な場は16音・手の幅5鍵")
(RES / "a4133_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
