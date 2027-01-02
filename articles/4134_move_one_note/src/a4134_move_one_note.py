"""4134 64音のうち1音だけを2鍵以内で動かすと、最少の置き直しが減る曲は何%か。でたらめな1音なら何%か"""
import csv, json
from common import *

NO = 4134
SRC = "作成者が置いた架空の旋律（乱数の種 4125、4,000曲・64音）"
R4 = lambda x: round_half_up(x, 4)
M = field()
OUT = 99                                # 22鍵の外へ出る動かし方の印


def write(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8", newline="") as f:
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def change(m, reach=2, w=WIDTH):
    """1音を reach 鍵以内で動かした全部の曲の最少の置き直し（曲×音×動かし方）。外へ出る動かし方は OUT"""
    ds = [d for d in range(-reach, reach + 1) if d]
    n, t = m.shape
    out = np.full((n, t, len(ds)), OUT, dtype=np.int16)
    for j, d in enumerate(ds):
        for i in range(t):
            q = m.copy(); q[:, i] += d
            ok = (q[:, i] >= 0) & (q[:, i] < KEYS)
            out[:, i, j] = np.where(ok, fewest(q, w), OUT)
    return out


def measure(m, reach=2, w=WIDTH):
    """いちばん良い1音を選んだときと、でたらめな1音を動かしたとき（全部の動かし方で平均した割合）"""
    s = fewest(m, w); v = change(m, reach, w); ok = v < OUT
    g = s - v.min((1, 2)); now = s[:, None, None]
    down, up = (v < now) & ok, (v > now) & ok
    r, u = (down.sum(2) / ok.sum(2)).mean(1), (up.sum(2) / ok.sum(2)).mean(1)
    hit = down.any(2)
    p = (g > 0).mean()
    o = {"tunes": len(m), "fewest_before": R4(s.mean()), "can_cut_pct": R4(p * 100), "can_cut_half_width": R4(196 * math.sqrt(p * (1 - p) / len(m))),
         "cut_two_pct": R4((g == 2).mean() * 100), "biggest_cut": int(g.max()), "mean_cut": R4(g.mean()),
         "random_cut_pct": R4(r.mean() * 100), "random_cut_half_width": R4(half_width(r) * 100),
         "random_more_pct": R4(u.mean() * 100), "random_more_half_width": R4(half_width(u) * 100), "notes_that_cut": R4(hit.sum(1).mean()),
         "biggest_rise": int((np.where(ok, v, 0) - now).max())}
    return o, s, v, g, hit


def least(m, w=WIDTH):
    """別の作り：手の場所を1つずつ試して最少を探す"""
    c = None
    for x in m:
        here = range(x - w + 1, x + 1)
        if c is None:
            c = {p: 0 for p in here}
        else:
            low = min(c.values()) + 1
            c = {p: min(low, c.get(p, FAR)) for p in here}
    return min(c.values())


def naive_check(n=60):
    cut = two = 0; rate = []
    for m in M[:n].tolist():
        b = least(m); v = []
        for i in range(len(m)):
            own = []
            for d in (-2, -1, 1, 2):
                if 0 <= m[i] + d < KEYS:
                    q = m[:]; q[i] += d
                    own.append(least(q) - b)
            v.append(own)
        low = min(min(x) for x in v)
        cut += low < 0; two += low < -1
        rate.append(np.mean([np.mean([y < 0 for y in x]) for x in v]) * 100)
    o, *_ = measure(M[:n])
    return {"tunes": n, "other_way": [R4(cut / n * 100), R4(two / n * 100), R4(np.mean(rate))], "main": [o["can_cut_pct"], o["cut_two_pct"], o["random_cut_pct"]]}


got = rounded(field_check())
res = {"field_check": {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}}
main, S, V, G, HIT = measure(M)
res["main"] = main
rows = [["主な場", main]]
redo = []
for i in range(1, 6):
    o = measure(melody(np.random.default_rng([NO * 100 + i, 1])))[0]
    redo.append(o); rows.append(["作り直し%d" % i, o])
res["remake"] = {k: [min(o[k] for o in redo), max(o[k] for o in redo)] for k in ("can_cut_pct", "cut_two_pct", "random_cut_pct", "random_more_pct", "notes_that_cut")}
m1 = M[:1000]
rows.append(["主な場の始めの1000曲", measure(m1)[0]])
for r in (1, 3):
    rows.append(["%d鍵以内で動かす" % r, measure(m1, r)[0]])
rows.append(["7鍵以内で動かす", measure(m1[:500], 7)[0]])
for n, k in list(WALKS.items())[1:]:
    rows.append([n, measure(melody(np.random.default_rng([NO, 2]), 1000, **k))[0]])
for n, p in (("とぶ0%", 0.), ("とぶ40%", .4), ("とぶ100%（いつも3〜7鍵動く）", 1.)):
    rows.append([n, measure(melody(np.random.default_rng([NO, 2]), 1000, leap=p))[0]])
for t in (16, 32):
    rows.append(["%d音の曲" % t, measure(m1[:, :t])[0]])
for w in (4, 6, 8):
    rows.append(["手の幅%d鍵" % w, measure(m1, w=w)[0]])
head = ["setting", "tunes", "fewest_before", "can_cut_pct", "can_cut_half_width", "cut_two_pct", "biggest_cut", "mean_cut", "random_cut_pct", "random_cut_half_width",
        "random_more_pct", "random_more_half_width", "notes_that_cut", "biggest_rise"]
write(RES / "by_setting.csv", head, [[n] + [o[h] for h in head[1:]] for n, o in rows])
T = dict((n, o) for n, o in rows)

# ---- 動かせば減る音の数と、とぶ音のとなりか ----
cnt = HIT.sum(1)
write(DATA / "notes_that_cut.csv", ["notes_that_cut", "tunes", "tunes_pct"], [[k, int((cnt == k).sum()), R4((cnt == k).mean() * 100)] for k in range(int(cnt.max()) + 1)])
leap = np.abs(np.diff(M, axis=1)) >= 3
side = np.zeros(M.shape, bool); side[:, 1:] |= leap; side[:, :-1] |= leap       # とんで着いた音と、とぶ前の音
res["next_to_leap"] = {"all_notes_pct": R4(side.mean() * 100), "notes_that_cut_pct": R4(side[HIT].mean() * 100),
                       "cut_pct_next_to_leap": R4(HIT[side].mean() * 100), "cut_pct_elsewhere": R4(HIT[~side].mean() * 100)}
res["notes_that_cut"] = {"median": int(np.median(cnt)), "max": int(cnt.max()), "three_or_fewer_pct": R4((cnt <= 3).mean() * 100), "one_pct": R4((cnt == 1).mean() * 100)}
ok = V < OUT
ds = (-2, -1, 1, 2)
res["by_distance"] = {"%+d鍵" % d: {"cut_pct": R4((V[:, :, j] < S[:, None])[ok[:, :, j]].mean() * 100), "more_pct": R4((V[:, :, j] > S[:, None])[ok[:, :, j]].mean() * 100)} for j, d in enumerate(ds)}
res["naive_check"] = naive_check()

# ---- 図1：1音を動かす前と後 ----
ex = int(np.flatnonzero((G == 1) & (cnt == 4))[0])
i, j = np.unravel_index(int(V[ex].argmin()), V[ex].shape)
before, after = M[ex].copy(), M[ex].copy(); after[i] += ds[j]
res["example"] = {"tune": ex + 1, "note": int(i) + 1, "move": ds[j], "before": int(S[ex]), "after": int(fewest(after[None])[0])}


def hold(t):
    """続けて弾ける所まで弾く置き方の、音ごとの手の場所（置ける所の真ん中）"""
    at = list(np.flatnonzero(places(t[None])[0])) + [len(t)]
    return np.concatenate([np.full(b - a, (t[a:b].max() - WIDTH + 1 + t[a:b].min()) // 2) for a, b in zip(at, at[1:])])


write(DATA / "example_tune.csv", ["note", "key_before", "place_before", "key_after", "place_after"], [[k + 1, int(a), int(b), int(c), int(d)] for k, (a, b, c, d) in enumerate(zip(before, hold(before), after, hold(after)))])
fig, axes = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True, sharey=True)
for ax, t, col, name in ((axes[0], before, BLUE, "動かす前：最少で%d回置き直す" % S[ex]), (axes[1], after, LIGHT, "%d音目を%d鍵%sへ動かした後：最少で%d回" % (i + 1, abs(ds[j]), "上" if ds[j] > 0 else "下", res["example"]["after"]))):
    p = hold(t)
    for k, a in enumerate(p):
        ax.fill_between([k + .5, k + 1.5], a - .5, a + WIDTH - .5, color=col, alpha=.3 if col == BLUE else .75, lw=0)
        if k and p[k - 1] != a:
            ax.axvline(k + .5, color=INK, lw=.9)
    ax.plot(range(1, 65), t, "o", color=INK, ms=3.6)
    ax.plot([i + 1], [t[i]], "o", ms=11, mfc="none", mec=ORANGE if col == BLUE else INK, mew=1.8)
    ax.set_title(name, loc="left"); ax.set_ylabel("鍵の番号（大きいほど高い）", fontsize=10)
    ax.yaxis.get_major_locator().set_params(integer=True)
axes[1].set_xlabel("音の順（点は旋律、帯は手の届く5鍵、縦線は置き直し、丸で囲んだ音が動かした1音）"); axes[1].set_xlim(0, 65)
fig.tight_layout()
save(fig, "a4134_example.png", SRC + "。1回減らせて、動かせば減る音が4つある曲のうち、始めの1曲を描いた")

# ---- 図2：よく選んだ1音とでたらめな1音 ----
names = ["主な場", "細かい（隣70%・とぶ5%）", "大きい（2つ隣60%・とぶ20%）", "16音の曲", "手の幅8鍵", "とぶ100%（いつも3〜7鍵動く）"]
show = ["主な場", "細かく\n動く", "大きく\n動く", "16音の曲", "手の幅\n8鍵", "いつも\n3〜7鍵動く"]
fig, ax = plt.subplots(figsize=(9, 4.9))
x = np.arange(len(names))
for off, key, col, hat, lab in ((-.27, "can_cut_pct", LIGHT, None, "いちばん良い1音を選べば減る曲"), (0, "random_cut_pct", ORANGE, None, "でたらめな1音で減る回"), (.27, "random_more_pct", "white", "////", "でたらめな1音で増える回")):
    v = [T[n][key] for n in names]
    ax.bar(x + off, v, .25, color=col, hatch=hat, edgecolor=ORANGE if hat else col, label=lab, lw=.8)
    for a, b in zip(x + off, v):
        ax.text(a, b + 1.2, "%.1f" % round_half_up(b, 1), ha="center", fontsize=9)
ax.set_xticks(x, show); ax.set_ylim(0, 122); ax.set_yticks(range(0, 101, 20)); ax.set_ylabel("割合（%）")
ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=9.5, columnspacing=1.2)
ax.set_title("選べば減る曲は多くても、でたらめな1音が減らすことは少ない", loc="left")
save(fig, "a4134_best_or_random.png", "作成者が置いた架空の旋律（乱数の種 4125 と 4134）。主な場は4,000曲、ほかは1,000曲ずつ", y=-.03)

# ---- 図3：動かせば減る音の数 ----
fig, ax = plt.subplots(figsize=(8, 4.4))
top = int(cnt.max())
h = [(cnt == k).mean() * 100 for k in range(top + 1)]
ax.bar(range(top + 1), h, color=LIGHT, edgecolor=BLUE, lw=.6, width=.8)
for k, v in enumerate(h):
    ax.text(k, v + .25, "%.1f" % round_half_up(v, 1), ha="center", fontsize=8.5)
ax.axvline(cnt.mean(), color=INK, ls=":", lw=1.4); ax.text(cnt.mean() + .15, max(h) * 1.1, "平均%.1f個" % round_half_up(cnt.mean(), 1), fontsize=10)
ax.set_xticks(range(top + 1)); ax.set_ylim(0, max(h) * 1.2)
ax.set_xlabel("64音のうち、2鍵以内で動かせば最少の置き直しが減る音の数"); ax.set_ylabel("曲の割合（%）")
ax.set_title("動かして効く音は、64音のうち平均3〜4個", loc="left")
save(fig, "a4134_notes_that_cut.png", SRC, y=-.04)
(RES / "a4134_main.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
