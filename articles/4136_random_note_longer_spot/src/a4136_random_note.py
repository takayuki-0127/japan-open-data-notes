"""4136 でたらめに選んだ音の所で手を置いている場所では、平均何音を弾くか。1か所あたりの平均の何倍か"""
import csv, json
from common import *

NO = 4136
SRC = "作成者が置いた架空の旋律（乱数の種 4125、4,000曲・64音）"
R4 = lambda x: round_half_up(x, 4)
M = field()


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def summary(new, tunes):
    """1か所で弾く音の数の平均と、どの音も同じ割合で選んだときの、その音の所の音の数の平均"""
    L = lengths(new); a = L.mean(); b = (L ** 2).sum() / L.sum()
    return {"tunes": tunes, "places": len(L), "per_place": R4(a), "at_random_note": R4(b), "times": R4(b / a), "spread_over_mean": R4(L.std() / a), "formula_times": R4(1 + (L.std() / a) ** 2)}, L


def middle(m):
    """手の外の音が来るたびに、その音を中指で取り直す人の、新しく手を置いた所"""
    new = np.zeros(m.shape, bool); p = np.full(len(m), FAR)
    for i in range(m.shape[1]):
        x = m[:, i]; out = (p > x) | (x >= p + WIDTH)
        p = np.where(out, x - WIDTH // 2, p); new[:, i] = out
    return new


def naive(tunes):
    """別の作り：1曲ずつ、1音ずつ進めて数える"""
    places_, notes = [], []
    for m in tunes:
        seg, at = [], []
        for x in m:
            if seg and max(seg + [x]) - min(seg + [x]) > WIDTH - 1:
                at.append(len(seg)); seg = []
            seg.append(x)
        at.append(len(seg)); places_ += at
        notes += [z for z in at for _ in range(z)]
    return R4(np.mean(places_)), R4(np.mean(notes))


got = rounded(field_check())
res = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
NEW = places(M)
main, L = summary(NEW, TUNES)
at = np.cumsum(NEW.ravel()) - 1                      # 音ごとの、何か所目か
here = L[at].reshape(M.shape)
own = NOTES / NEW.sum(1)
main["at_random_note_half_width"] = R4(half_width(here.mean(1)))
main["per_place_half_width"] = R4(1.96 * (NOTES - main["per_place"] * NEW.sum(1)).std(ddof=1) / math.sqrt(TUNES) / NEW.sum(1).mean())
res["main"] = main
res["each_tune_first"] = {"per_place": R4(own.mean()), "at_random_note": R4(here.mean()), "times": R4((here.mean(1) / own).mean())}
res["lengths"] = {"median": int(np.median(L)), "shorter_than_mean_pct": R4((L < L.mean()).mean() * 100), "max": int(L.max()), "one_note_pct": R4((L == 1).mean() * 100),
                  "ten_or_more_places_pct": R4((L >= 10).mean() * 100), "ten_or_more_notes_pct": R4(L[L >= 10].sum() / L.sum() * 100)}
start = np.maximum.accumulate(np.where(NEW.ravel(), np.arange(NEW.size), 0)).reshape(M.shape)
left = here - (np.arange(NEW.size).reshape(M.shape) - start)      # 気づいた音も入れて、その場所で残っている音
res["left_after_noticing"] = {"mean": R4(left.mean()), "median": int(np.median(left)), "only_that_note_pct": R4((left == 1).mean() * 100), "five_or_fewer_pct": R4((left <= 5).mean() * 100), "ten_or_more_pct": R4((left >= 10).mean() * 100)}
rows = [["主な場", main]]
redo = []
for i in range(1, 6):
    o = summary(places(melody(np.random.default_rng([NO * 100 + i, 1]))), TUNES)[0]
    redo.append(o); rows.append(["作り直し%d" % i, o])
res["remake"] = {k: [min(o[k] for o in redo), max(o[k] for o in redo)] for k in ("per_place", "at_random_note", "times")}
res["big_40000"] = summary(places(melody(np.random.default_rng([NO, 4]), 40000)), 40000)[0]
rows.append(["4万曲", res["big_40000"]])
rng = np.random.default_rng([NO, 1])
pick = np.take_along_axis(here, rng.integers(0, NOTES, (TUNES, 10)), 1).mean(1)
res["ten_picks"] = {"mean": R4(pick.mean()), "half_width": R4(half_width(pick))}
rows.append(["曲の終わりから逆に弾ける所まで", summary(places(M[:, ::-1]), TUNES)[0]])
rows.append(["中指で取り直す人", summary(middle(M), TUNES)[0]])
for n, k in list(WALKS.items())[1:]:
    rows.append([n, summary(places(melody(np.random.default_rng([NO, 2]), **k)), TUNES)[0]])
rows.append(["向きを9割続ける", summary(places(melody(np.random.default_rng([NO, 2]), keep=.9)), TUNES)[0]])
rows.append(["いつも3〜7鍵とぶ", summary(places(melody(np.random.default_rng([NO, 2]), leap=1.)), TUNES)[0]])
rows.append(["1鍵ずつ同じ向きに端まで行って戻る", summary(places(melody(np.random.default_rng([NO, 2]), leap=0., step=(0., 1., 0.), keep=1.)), TUNES)[0]])
for w in (4, 6, 8):
    rows.append(["手の幅%d鍵" % w, summary(places(M, w), TUNES)[0]])
Z = melody(np.random.default_rng([NO, 3]), 1000, 1024)
for t in (16, 256, 1024):
    rows.append(["%d音の曲" % t, summary(places(Z[:, :t]), 1000)[0]])
inner = np.ones(len(L), bool); inner[np.cumsum(NEW.sum(1)) - 1] = False      # 曲の終わりで切れた所を除く
q = L[inner]
rows.append(["曲の終わりで切れた所を除く", {"tunes": TUNES, "places": len(q), "per_place": R4(q.mean()), "at_random_note": R4((q ** 2).sum() / q.sum()), "times": R4((q ** 2).sum() / q.sum() / q.mean()), "spread_over_mean": R4(q.std() / q.mean()), "formula_times": R4(1 + (q.std() / q.mean()) ** 2)}])
head = ["tunes", "places", "per_place", "at_random_note", "times", "spread_over_mean", "formula_times"]
write(RES / "by_setting.csv", ["setting"] + head, [[n] + [o[h] for h in head] for n, o in rows])
T = dict((n, o) for n, o in rows)
top = int(L.max())
cp, cn, cl = np.bincount(L, minlength=top + 1), np.bincount(here.ravel(), minlength=top + 1), np.bincount(left.ravel(), minlength=top + 1)
write(DATA / "lengths.csv", ["notes_in_place", "places", "places_pct", "notes", "notes_pct", "notes_left_count", "notes_left_pct"],
      [[k, int(cp[k]), R4(cp[k] / cp.sum() * 100), int(cn[k]), R4(cn[k] / cn.sum() * 100), int(cl[k]), R4(cl[k] / cl.sum() * 100)] for k in range(1, top + 1)])
res["naive_check"] = {"tunes": TUNES, "other_way": list(naive(M.tolist())), "main": [main["per_place"], main["at_random_note"]]}

# ---- 図1：1曲の例 ----
r = here.mean(1) / own
near = np.abs(own - main["per_place"]) + np.abs(here.mean(1) - main["at_random_note"])
ex = int(near.argmin()); t = M[ex]; c = np.append(np.flatnonzero(NEW[ex]), NOTES)
res["example"] = {"tune": ex + 1, "places": int(NEW[ex].sum()), "per_place": R4(own[ex]), "at_random_note": R4(here[ex].mean()), "times": R4(r[ex]), "lengths": [int(x) for x in np.diff(c)]}
fig, ax = plt.subplots(figsize=(10, 4.6))
for a, b in zip(c, c[1:]):
    p = (t[a:b].max() - WIDTH + 1 + t[a:b].min()) // 2
    ax.fill_between([a + .5, b + .5], p - .5, p + WIDTH - .5, color=BLUE, alpha=.28, lw=0)
    ax.text((a + b) / 2 + .5, p + WIDTH - .3, "%d" % (b - a), ha="center", va="bottom", fontsize=10, color=BLUE)
    if a:
        ax.axvline(a + .5, color=INK, lw=.8)
ax.plot(range(1, 65), t, "o", color=INK, ms=3.8)
ax.set_xlim(0, 65); ax.set_ylim(t.min() - 4, t.max() + 5.5); ax.yaxis.get_major_locator().set_params(integer=True)
ax.set_xlabel("音の順（点は旋律、帯は手の届く5鍵、縦線は置き直し、青い数はその場所で弾く音の数）"); ax.set_ylabel("鍵の番号（大きいほど高い）")
ax.set_title("この曲では、1か所あたり平均%.1f音。でたらめな音の所は平均%.1f音" % (round_half_up(own[ex], 1), round_half_up(here[ex].mean(), 1)), loc="left")
save(fig, "a4136_example.png", SRC + "。2つの平均が、4,000曲の全部の値にいちばん近い曲を描いた", y=-.03)

# ---- 図2：所の割合と音の割合 ----
fig, ax = plt.subplots(figsize=(9, 4.8))
K = 20; x = np.arange(1, K + 2)
f = lambda v: np.r_[v[1:K + 1], v[K + 1:].sum()] / v.sum() * 100
ax.bar(x - .21, f(cp), .4, color=BLUE, label="所の割合（1か所を1つと数える）")
ax.bar(x + .21, f(cn), .4, color="white", edgecolor=BLUE, hatch="////", lw=.8, label="音の割合（でたらめな音の所）")
for v, y, s, ha in ((main["per_place"], 14.3, "1か所の平均\n%.1f音", "right"), (main["at_random_note"], 14.3, "でたらめな音の所の平均\n%.1f音", "left")):
    ax.axvline(v, color=INK, ls=":", lw=1.4); ax.text(v + (.15 if ha == "left" else -.15), y, s % round_half_up(v, 1), ha=ha, va="top", fontsize=10)
ax.set_ylim(0, 14.6); ax.set_xticks(x, [str(k) for k in range(1, K + 1)] + ["21\n以上"])
ax.set_xlabel("1か所に手を置いたまま弾く音の数"); ax.set_ylabel("割合（%）"); ax.legend(frameon=False, loc="center right")
ax.set_title("長い所ほど音を多く持つので、でたらめな音は長い所に当たりやすい", loc="left")
save(fig, "a4136_lengths.png", SRC + "。手の幅5鍵、続けて弾ける所まで弾く置き方", y=-.04)

# ---- 図3：置き方を変えた倍 ----
names = ["主な場"] + list(WALKS)[1:] + ["向きを9割続ける", "いつも3〜7鍵とぶ", "1鍵ずつ同じ向きに端まで行って戻る", "手の幅4鍵", "手の幅8鍵", "中指で取り直す人"]
fig, ax = plt.subplots(figsize=(9.2, 5.2))
v = [T[n]["times"] for n in names]
ax.barh(range(len(names)), v, color=[BLUE] + [GRAY] * (len(names) - 2) + [ORANGE], height=.66)
for i, y in enumerate(v):
    o = T[names[i]]
    ax.text(y + .02, i, "%.2f倍（%.1f→%.1f音）" % (round_half_up(y, 2), round_half_up(o["per_place"], 1), round_half_up(o["at_random_note"], 1)), va="center", fontsize=9.5)
ax.axvline(1, color=INK, lw=1, ls=":")
ax.set_yticks(range(len(names)), names, fontsize=10); ax.invert_yaxis(); ax.set_xlim(0, 2.05)
ax.set_xlabel("でたらめな音の所で弾く音の数÷1か所あたりの平均（倍）")
ax.set_title("倍は1.04〜1.57倍。長さがそろうほど1倍に近づく", loc="left")
save(fig, "a4136_by_setting.png", "作成者が置いた架空の旋律（乱数の種 4125 と 4136、4,000曲ずつ）")
(RES / "a4136_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
