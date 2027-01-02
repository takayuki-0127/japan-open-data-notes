"""4135 4音に1つだけ2つ下の鍵も一緒に弾くと、最少の置き直しは何倍になり、増えは全部に足したときの4分の1より多いか"""
import csv, json
from common import *

NO = 4135
SRC = "作成者が置いた架空の旋律（乱数の種 4125、4,000曲・64音）"
R4 = lambda x: round_half_up(x, 4)
M = field()


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def every(notes, step=4, down=2, first=0):
    """step 音に1つ、down 鍵下の鍵を足す。first は足し始める音（0が1音目）"""
    return np.where(np.arange(notes) % step == first, down, 0)


def measure(m, w=WIDTH, step=4, down=2, below=None, added=None):
    """1音だけ・step 音に1つ・全部の音 の最少の置き直し。増えの割合は 合計どうしで割る"""
    b = every(m.shape[1], step, down) if below is None else below
    one, some, full = fewest(m, w), fewest(m, w, b), fewest(m, w, down)
    add = ((b > 0).mean() if added is None else added) * 100
    return {"tunes": len(m), "one_key": R4(one.mean()), "some": R4(some.mean()), "some_half_width": R4(half_width(some)), "some_times": R4(some.sum() / one.sum()),
            "full": R4(full.mean()), "full_half_width": R4(half_width(full)), "full_times": R4(full.sum() / one.sum()),
            "notes_added_pct": R4(add), "share_of_rise_pct": R4((some - one).sum() / (full - one).sum() * 100)}, one, some, full


def least(m, below, w=WIDTH):
    """別の作り：2つの鍵が両方とも入る手の場所を1つずつ試して最少を探す"""
    c = None
    for x, d in zip(m, below):
        here = [p for p in range(-15, KEYS) if p <= x - d and x <= p + w - 1]
        if c is None:
            c = {p: 0 for p in here}
        else:
            low = min(c.values()) + 1
            c = {p: min(low, c.get(p, FAR)) for p in here}
    return min(c.values())


got = rounded(field_check())
res = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
main, ONE, SOME, FULL = measure(M)
res["main"] = main
res["each_tune"] = {"mean_of_times": R4((SOME / ONE).mean()), "same_pct": R4((SOME == ONE).mean() * 100), "fewer_tunes": int((SOME < ONE).sum()),
                    "rise_mean": R4((SOME - ONE).mean()), "rise_max": int((SOME - ONE).max())}
rows = [["主な場", main]]
redo = []
for i in range(1, 6):
    o = measure(melody(np.random.default_rng([NO * 100 + i, 1])))[0]
    redo.append(o); rows.append(["作り直し%d" % i, o])
res["remake"] = {k: [min(o[k] for o in redo), max(o[k] for o in redo)] for k in ("one_key", "some", "some_times", "full", "full_times", "share_of_rise_pct")}
res["big_40000"] = measure(melody(np.random.default_rng([NO, 4]), 40000))[0]
rows.append(["4万曲", res["big_40000"]])
STEPS = (2, 3, 6, 8)
for s in STEPS:
    rows.append(["%d音に1つ" % s, measure(M, step=s)[0]])
for d in (1, 3, 4):
    rows.append(["%d鍵下を足す" % d, measure(M, down=d)[0]])
for k in (1, 2, 3):
    rows.append(["4音に1つ（%d番目の音から）" % (k + 1), measure(M, below=every(64, first=k))[0]])
rng = np.random.default_rng([NO, 1])
rng.integers(2, 5, M.shape)                         # 引く順をそろえるための分（使わない）
rows.append(["でたらめに4分の1の音", measure(M, below=np.where(rng.random(M.shape) < .25, 2, 0), added=.25)[0]])
for n, k in list(WALKS.items())[1:]:
    rows.append([n, measure(melody(np.random.default_rng([NO, 2]), **k))[0]])
for n, p in (("とぶ0%", 0.), ("とぶ40%", .4), ("とぶ100%（いつも3〜7鍵動く）", 1.)):
    rows.append([n, measure(melody(np.random.default_rng([NO, 2]), leap=p))[0]])
for w in (3, 4, 6, 8):
    rows.append(["手の幅%d鍵" % w, measure(M, w)[0]])
L = melody(np.random.default_rng([NO, 3]), TUNES, 256)
for t in (16, 256):
    rows.append(["%d音の曲" % t, measure(L[:, :t])[0]])
head = list(main)
write(RES / "by_setting.csv", ["setting"] + head, [[n] + [o[h] for h in head] for n, o in rows])
T = dict((n, o) for n, o in rows)
# 4分の1を下回った2つの置き方を、種を変えて5通り作り直す
low = {"手の幅3鍵": [], "とぶ100%": []}
for i in range(1, 6):
    low["手の幅3鍵"].append(measure(melody(np.random.default_rng([NO * 100 + i, 1])), 3)[0]["share_of_rise_pct"])
    low["とぶ100%"].append(measure(melody(np.random.default_rng([NO * 100 + i, 1]), leap=1.))[0]["share_of_rise_pct"])
res["below_quarter_remake"] = {k: [min(v), max(v)] for k, v in low.items()}
# 作りどおりの照らし：全部の音に2つ下を足すのは、手の幅を2鍵せまくするのと同じ
res["same_as_narrow_hand"] = {"full_width5_equals_one_key_width3": bool((FULL == fewest(M, 3)).all()), "full_width8_equals_one_key_width6": bool((fewest(M, 8, 2) == fewest(M, 6)).all()),
                              "one_key_width3": R4(fewest(M, 3).mean()), "one_key_width6": R4(fewest(M, 6).mean())}
# 足した音の所と、そうでない所の置き直し
a, b = places(M)[:, 1:], places(M, below=every(64))[:, 1:]
on = (every(64) > 0)[1:]
res["where"] = {"one_key_on_added_notes": R4(a[:, on].sum(1).mean()), "one_key_elsewhere": R4(a[:, ~on].sum(1).mean()), "some_on_added_notes": R4(b[:, on].sum(1).mean()), "some_elsewhere": R4(b[:, ~on].sum(1).mean())}
t = M[:300].tolist()
res["naive_check"] = {"tunes": 300, "other_way": [sum(least(m, [2] * 64) for m in t), sum(least(m, every(64).tolist()) for m in t)], "main": [int(FULL[:300].sum()), int(SOME[:300].sum())]}

# ---- 図1：1音だけと4音に1つの例 ----
N = 32
m32 = M[:, :N]
s1, s2 = fewest(m32), fewest(m32, below=every(N))
ex = int(np.flatnonzero((s1 == 4) & (s2 == 6))[0])
tune = M[ex, :N]
res["example"] = {"tune": ex + 1, "notes": N, "one_key": int(s1[ex]), "some": int(s2[ex])}


def hold(t, below):
    """続けて弾ける所まで弾く置き方の、音ごとの手の場所（置ける所の真ん中）"""
    at = list(np.flatnonzero(places(t[None], below=below)[0])) + [len(t)]
    lo = t - below
    return np.concatenate([np.full(q - p, (t[p:q].max() - WIDTH + 1 + lo[p:q].min()) // 2) for p, q in zip(at, at[1:])])


fig, axes = plt.subplots(2, 1, figsize=(9.4, 6.6), sharex=True, sharey=True)
tab = []
for ax, bl, col, name in ((axes[0], np.zeros(N, int), BLUE, "1音だけ：始めの32音で、最少%d回の置き直し" % s1[ex]), (axes[1], every(N), BROWN, "4音に1つ、2つ下の鍵も弾く：最少%d回" % s2[ex])):
    p = hold(tune, bl); tab.append(p)
    for k, q in enumerate(p):
        ax.fill_between([k + .5, k + 1.5], q - .5, q + WIDTH - .5, color=col, alpha=.28, lw=0)
        if k and p[k - 1] != q:
            ax.axvline(k + .5, color=INK, lw=1.1)
    ax.plot(range(1, N + 1), tune, "o", color=INK, ms=4.5)
    k = np.flatnonzero(bl)
    ax.plot(k + 1, tune[k] - 2, "s", color=BROWN, ms=6)
    for c in k:
        ax.plot([c + 1] * 2, [tune[c] - 2, tune[c]], color=BROWN, lw=1.3)
    ax.set_title(name, loc="left"); ax.set_ylabel("鍵の番号（大きいほど高い）", fontsize=10)
    ax.yaxis.get_major_locator().set_params(integer=True)
axes[1].set_xlabel("音の順（丸は旋律、四角は足した2つ下の鍵、帯は手の届く5鍵、縦線は置き直し）"); axes[1].set_xlim(.3, N + .7); axes[1].set_xticks([1, 5, 9, 13, 17, 21, 25, 29])
fig.tight_layout()
save(fig, "a4135_example.png", SRC + "。始めの32音で、最少が4回から6回に増える曲のうち、始めの1曲を描いた")
write(DATA / "example_tune.csv", ["note", "key", "added_key", "place_one_key", "place_some"], [[k + 1, int(tune[k]), int(tune[k] - 2) if k % 4 == 0 else "", int(tab[0][k]), int(tab[1][k])] for k in range(N)])

# ---- 図2：足す音を増やす ----
lab = ["1音だけ", "8音に\n1つ", "6音に\n1つ", "4音に\n1つ", "3音に\n1つ", "2音に\n1つ", "全部の音\n（作りどおり）"]
val = [main["one_key"]] + [T[n]["some"] for n in ("8音に1つ", "6音に1つ", "主な場", "3音に1つ", "2音に1つ")] + [main["full"]]
fig, ax = plt.subplots(figsize=(8.6, 4.7))
bars = ax.bar(range(7), val, color=[BLUE] + [BROWN] * 5 + ["white"], edgecolor=[BLUE] + [BROWN] * 6, width=.66)
bars[6].set_hatch("////")
for i, v in enumerate(val):
    ax.text(i, v + .3, "%.1f回" % round_half_up(v, 1), ha="center", fontsize=10)
ax.axhline(val[0], color=INK, ls=":", lw=1)
ax.set_xticks(range(7), lab); ax.set_ylim(0, 20.5); ax.set_ylabel("最少の置き直し（64音、回）")
ax.set_title("2つ下の鍵を足す音が増えるほど、置き直しは増える", loc="left")
save(fig, "a4135_by_step.png", SRC + "。手の幅5鍵", y=-.05)

# ---- 図3：足した音の割合と、増えの割合 ----
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.9), gridspec_kw=dict(width_ratios=(1.05, 1)))
pts = [("8音に1つ", T["8音に1つ"]), ("6音に1つ", T["6音に1つ"]), ("4音に1つ", main), ("3音に1つ", T["3音に1つ"]), ("2音に1つ", T["2音に1つ"])]
x = np.arange(len(pts))
for off, key, kw, lab in ((-.2, "notes_added_pct", dict(color="white", edgecolor=INK), "足した音の割合"), (.2, "share_of_rise_pct", dict(color=BROWN), "増えの割合（全部に足したときの増えを100とする）")):
    v = [o[key] for _, o in pts]
    ax.bar(x + off, v, .38, label=lab, **kw)
    for i, y in zip(x + off, v):
        ax.text(i, y + 1, "%.1f" % round_half_up(y, 1), ha="center", fontsize=9.5)
ax.set_xticks(x, [n.replace("に", "に\n") for n, _ in pts]); ax.set_ylim(0, 86); ax.set_ylabel("割合（%）")
ax.legend(frameon=False, loc="upper left", fontsize=9.5); ax.set_title("主な場：増えの割合の方が大きい", loc="left", fontsize=12)
names = ["主な場"] + list(WALKS)[1:] + ["手の幅8鍵", "手の幅3鍵", "とぶ100%（いつも3〜7鍵動く）"]
show = ["主な場", "細かい", "大きい", "向きを続ける", "行き来する", "真ん中へ戻る", "手の幅8鍵", "手の幅3鍵", "いつも3〜7鍵動く"]
v = [T[n]["share_of_rise_pct"] for n in names]
bx.barh(range(len(v)), v, color=[BROWN] + [GRAY] * (len(v) - 1), height=.66)
for i, y in enumerate(v):
    bx.text(y + .6 if y > 25 else 25.6, i, "%.1f%%" % round_half_up(y, 1), va="center", fontsize=9.5)
bx.axvline(25, color=INK, ls=":", lw=1.4)
bx.set_yticks(range(len(v)), show, fontsize=10); bx.invert_yaxis(); bx.set_xlim(0, 52)
bx.set_xlabel("4音に1つ足したときの増えの割合（%）。点線は4分の1")
bx.set_title("決まりを変えると、4分の1を下回ることもある", loc="left", fontsize=12)
fig.tight_layout()
save(fig, "a4135_share.png", "作成者が置いた架空の旋律（乱数の種 4125 と 4135、4,000曲ずつ）。主な場は手の幅5鍵")
(RES / "a4135_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
