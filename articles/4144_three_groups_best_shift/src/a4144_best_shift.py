"""4144：違う型3つを重ねるとき、始まりをよく選ぶと埋まる拍が何拍増えるか"""
import csv, json, math, itertools
from collections import Counter
from common import *


def r4(v):
    return round_half_up(v, 4)


def pct(a):
    return r4(float(np.mean(a)) * 100)


def write_csv(path, head, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(head); w.writerows(rows)
    with open(path, encoding="utf-8") as f:            # 読み直して、列の数がそろっているか確かめる
        assert {len(r) for r in csv.reader(f)} == {len(head)}


def dump(path, d):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)


def check():
    got = rounded(field_check())
    assert got == FIELD_EXPECTED
    return {"expected": FIELD_EXPECTED, "got": got, "all_equal": got == FIELD_EXPECTED}


SEED, N = 4144, 20000
ORDERS = list(itertools.permutations(range(3)))


def three(rng, k, n=N, same=False):
    """k 拍の型を3つずつ n 組。同じ型が入った組は、2つ目と3つ目を引き直す（same なら3つとも1つ目と同じ型）"""
    a, b, c = (draw(rng, k, n) for _ in range(3))
    if same:
        return a, a, a
    bad = (a == b) | (b == c) | (a == c)
    while bad.any():
        m = int(bad.sum()); b[bad], c[bad] = draw(rng, k, m), draw(rng, k, m); bad = (a == b) | (b == c) | (a == c)
    return a, b, c


def all_shifts(a, b, c, limit=15):
    """2組目・3組目の始まりを0〜limit 拍ずつ、全部試した、最多と最少の埋まる拍"""
    best = np.zeros(len(a), int); worst = np.full(len(a), 99)
    for s in range(limit + 1):
        u = a | turn(b, s)
        for t in range(limit + 1):
            v = COUNT[u | turn(c, t)]; best = np.maximum(best, v); worst = np.minimum(worst, v)
    return best, worst


def in_order(a, b, c):
    """a を置き、b をいちばんよい始まりに決めてから、c をいちばんよい始まりにする（同点は小さい拍）"""
    u = a | turn(b, np.stack([COUNT[a | turn(b, s)] for s in range(16)], 1).argmax(1))
    return np.stack([COUNT[u | turn(c, s)] for s in range(16)], 1).max(1)


def summary(g, k):
    a, b, c = g; base = COUNT[a | b | c]; best, worst = all_shifts(a, b, c); q = in_order(a, b, c); d = best - base
    return {"claps": k, "as_is": r4(base.mean()), "as_is_formula": r4(16 * (1 - (1 - k / 16) ** 3)), "best": r4(best.mean()), "gain": r4(d.mean()), "gain_half_width": r4(half_width(d)), "in_order": r4(q.mean()), "in_order_gain": r4((q - base).mean()), "worst": r4(worst.mean()),
            "all_16_as_is_pct": pct(base == 16), "all_16_best_pct": pct(best == 16), "in_order_equals_best_pct": pct(q == best), "in_order_short_by": {str(int(v)): pct(best - q == v) for v in np.unique(best - q)},
            "gain_dist_pct": {str(int(v)): pct(d == v) for v in np.unique(d)}}, base, best, q


g = three(np.random.default_rng([SEED, 1]), 6); main, base, best, q = summary(g, 6); a, b, c = g
by_base = [{"as_is": int(v), "sets_pct": pct(base == v), "gain": r4((best - base)[base == v].mean()), "best": r4(best[base == v].mean())} for v in np.unique(base)]
redo = [{"seed": [SEED * 100 + i, 1], **summary(three(np.random.default_rng([SEED * 100 + i, 1]), 6), 6)[0]} for i in range(1, 6)]
big = summary(three(np.random.default_rng([SEED, 2]), 6, 200000), 6)[0]
claps = [summary(three(np.random.default_rng([SEED, 1]), k), k)[0] for k in (4, 5)] + [main] + [summary(three(np.random.default_rng([SEED, 1]), 8), 8)[0]]
same = summary(three(np.random.default_rng([SEED, 1]), 6, same=True), 6)[0]
limits = []
for n in (1, 2, 4, 8, 15):
    h = all_shifts(a, b, c, n)[0]; limits.append({"limit": n, "best": r4(h.mean()), "gain": r4((h - base).mean()), "ways": (n + 1) ** 2})
o = np.stack([in_order(*(g[i] for i in p)) for p in ORDERS], 1); first = o[:, [0, 2, 4]]      # 始めに置く型が1つ目・2つ目・3つ目（残りは番号の若い順）
assert [ORDERS[i][0] for i in (0, 2, 4)] == [0, 1, 2]
order = {"first_changes_result_pct": pct(first.max(1) > first.min(1)), "any_order_changes_result_pct": pct(o.max(1) > o.min(1)), "mean_by_first": [r4(v) for v in first.mean(0)],
         "best_of_3_first_mean": r4(first.max(1).mean()), "best_of_6_mean": r4(o.max(1).mean()), "best_of_3_equals_best_pct": pct(first.max(1) == best), "best_of_6_equals_best_pct": pct(o.max(1) == best), "worst_of_6_mean": r4(o.min(1).mean()),
         "spread_6_pct": {str(int(v)): pct(o.max(1) - o.min(1) == v) for v in np.unique(o.max(1) - o.min(1))}}
rng = np.random.default_rng([SEED, 9]); t = 0                     # 別の作り：集合で256通りを試す
for _ in range(1500):
    A, B, C = (set(rng.choice(16, 6, replace=False).tolist()) for _ in range(3))
    t += max(len(A | {(i + s) % 16 for i in B} | {(i + u) % 16 for i in C}) for s in range(16) for u in range(16)) - len(A | B | C)

dump(RES / "a4144_main.json", {"field_check": check(), "main": main, "remakes": redo, "more_sets_200000": big, "by_claps": claps, "same_type_3_groups": same, "limits": limits, "by_as_is": by_base, "order": order, "another_method_1500_gain": r4(t / 1500)})
keys = ["claps", "as_is", "as_is_formula", "best", "gain", "gain_half_width", "in_order", "in_order_gain", "worst", "all_16_as_is_pct", "all_16_best_pct", "in_order_equals_best_pct"]
write_csv(RES / "by_claps.csv", ["setting"] + keys, [[n] + [r[k] for k in keys] for n, r in [("different types", r) for r in claps] + [("same type", same)]])
write_csv(RES / "remakes.csv", ["seed", "sets"] + keys, [[s, n] + [r[k] for k in keys] for s, n, r in [("4144-1", N, main)] + [("-".join(map(str, r["seed"])), N, r) for r in redo] + [("4144-2", 200000, big)]])
write_csv(RES / "limits.csv", ["limit_beats", "best", "gain", "ways"], [list(r.values()) for r in limits])
write_csv(DATA / "gain_by_as_is.csv", ["as_is_beats", "sets_pct", "gain", "best"], [list(r.values()) for r in by_base])

# ---------------- 図 ----------------
SRC = "作成者が置いた架空の型（1周16拍のうち6拍を打つ違う型3つ、2万組。乱数の種 4144。記事4144）"
COL = [BLUE, ORANGE, GREEN]
i = int(np.flatnonzero((base == 12) & (best == 15) & (q == 15))[0]); T = [int(v[i]) for v in g]
s, u = next((s, u) for s in range(16) for u in range(16) if COUNT[T[0] | turn(T[1], s) | turn(T[2], u)] == 15)
fig, axs = plt.subplots(2, 1, figsize=(8.6, 5.4), gridspec_kw={"hspace": .5})
for ax, G, ti in ((axs[0], T, "そのまま重ねる：埋まる拍は12"), (axs[1], [T[0], int(turn(T[1], s)), int(turn(T[2], u))], f"2組目を{s}拍、3組目を{u}拍遅らせる：埋まる拍は15")):
    n = np.zeros(16, int)
    for j, v in enumerate(G):
        for p in range(16):
            on = v >> p & 1; n[p] += on; ax.scatter(p + 1, -j, s=120 if on else 10, color=COL[j] if on else GRAY)
        ax.text(.2, -j, f"{j + 1}組目", ha="right", va="center", fontsize=9.5)
    for p in range(16):
        k = BROWN if n[p] > 1 else GRAY if n[p] == 0 else COL[next(j for j, v in enumerate(G) if v >> p & 1)]
        ax.scatter(p + 1, -3.35, s=120 if n[p] else 10, color=k, marker="s" if n[p] else "o")
    ax.text(.2, -3.35, "重ねる", ha="right", va="center", fontsize=9.5); ax.set_title(ti, fontsize=11, loc="left")
    ax.set_xlim(-1.3, 16.6); ax.set_ylim(-3.9, .6); ax.set_yticks([]); ax.set_xticks(range(1, 17)); ax.tick_params(length=0, labelsize=8.5)
    for z in ("left", "bottom"):
        ax.spines[z].set_visible(False)
axs[1].set_xlabel("拍（茶色は2組以上が打つ拍。平均と同じくらい増える、12拍から15拍になる始めの組を選んだ）", fontsize=9.5)
save(fig, "a4144_one_set.png", SRC, y=-.02)

fig, ax = plt.subplots(figsize=(8.4, 4.2)); w = .2
for d, k, kw, t in ((-1.5 * w, "worst", dict(color="white", edgecolor=GRAY), "いちばんわるい始まり"), (-.5 * w, "as_is", dict(color=BLUE), "そのまま重ねる"), (.5 * w, "in_order", dict(color="white", edgecolor=LIGHT, hatch="///"), "順に決める"), (1.5 * w, "best", dict(color=LIGHT), "いちばんよい始まり")):
    v = [r[k] for r in claps]; ax.bar(np.arange(4) + d, v, width=w * .92, label=t, **kw)
    for j, m in enumerate(v):
        ax.text(j + d, m + .2, f"{round_half_up(m, 1):.1f}", ha="center", fontsize=8.5)
ax.axhline(16, color=INK, ls=":", lw=1); ax.text(-.48, 16.1, "1周の16拍", ha="left", va="bottom", fontsize=9)
ax.set_xticks(range(4)); ax.set_xticklabels([f"{r['claps']}拍の型" for r in claps]); ax.set_ylabel("埋まる拍の平均"); ax.set_ylim(0, 20.5); ax.set_yticks(range(0, 17, 4)); ax.legend(frameon=False, ncol=4, loc="upper center", fontsize=9, columnspacing=1.2, handlelength=1.5)
save(fig, "a4144_by_claps.png", SRC.replace("6拍を打つ違う型3つ、2万組", "4・5・6・8拍を打つ違う型3つ、2万組ずつ"), y=-.03)

fig, ax = plt.subplots(figsize=(8.2, 3.9)); v = main["gain_dist_pct"]
ax.bar([int(k) for k in v], list(v.values()), color=LIGHT, width=.7)
for k, m in v.items():
    ax.text(int(k), m + .7, f"{round_half_up(m, 1):g}" if m >= .05 else "0.05未満", ha="center", fontsize=9.5)
ax.plot([main["gain"]] * 2, [35.5, 39], color=INK, ls=":"); ax.text(main["gain"] + .1, 37, f"平均{round_half_up(main['gain'], 1):g}拍", va="center")
ax.set_xticks([int(k) for k in v]); ax.set_ylim(0, 40); ax.set_xlabel("始まりをよく選ぶと増える、埋まる拍の数"); ax.set_ylabel("組の割合（%）"); ax.set_title("6拍の型3つでは、2〜4拍増える組が多い")
save(fig, "a4144_gain.png", SRC, y=-.04)
